"""`GradCache` 2스텝 학습, `±10%` 스케일 클램핑, 스킵 동결, 원자적 재개, 병합 재보정 및 HPS 평가 통합 테스트."""

from __future__ import annotations

from dataclasses import replace
import gzip
import json
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from dq_embedder.config import Phase1Config, load_phase1_config
from dq_embedder.data import write_normalized_miracl_split_atomic
from dq_embedder.eval_hps import (
    evaluate_full_corpus_hps,
    evaluate_judged_pool_hps,
    evaluate_ko_full_corpus_hps,
)
from dq_embedder.loss import compute_corpus_score_stats
from dq_embedder.schedule import (
    build_cosine_warmup_scheduler,
    build_four_group_adamw_optimizer,
    is_quant_scale_parameter_name,
)
from dq_embedder.shard_io import TeacherShardRecord, write_teacher_shard_atomic
from dq_embedder.student_qat import inject_mixed_kquant_qat
from dq_embedder.teacher_extract import (
    compute_binary_file_digest,
    compute_manifest_jsonl_digest,
    save_json_atomic,
)
from dq_embedder.train_qat import (
    _restore_full_qat_checkpoint,
    _save_full_qat_checkpoint_atomic,
    build_epoch_monolingual_batches,
    create_grad_scaler,
    load_joined_qat_samples_by_language,
    run_gradcache_qat_step,
    run_phase1c_dryrun,
    run_phase1c_qat_training,
)
from dq_embedder.cursor import StreamCursor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
PHASE1_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase1_cjk.toml"


class _TinyTokenizer:
    """외부 다운로드 없이 결정론적으로 우측 패딩 토큰 텐서를 반환하는 테스트용 토크나이저."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size
        self.padding_side = "right"

    def __call__(
        self,
        texts: Sequence[str],
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 32,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, return_tensors
        token_rows: list[list[int]] = []
        for text in texts:
            words = text.strip().split()
            ids = [1] + [2 + (sum(ord(ch) for ch in w) % (self.vocab_size - 3)) for w in words]
            ids = ids[: max(2, min(max_length, len(ids)))]
            token_rows.append(ids)

        max_len = max(len(r) for r in token_rows)
        padded_ids: list[list[int]] = []
        masks: list[list[int]] = []
        for row in token_rows:
            pad_len = max_len - len(row)
            if self.padding_side == "right":
                padded_ids.append(row + [0] * pad_len)
                masks.append([1] * len(row) + [0] * pad_len)
            else:
                padded_ids.append([0] * pad_len + row)
                masks.append([0] * pad_len + [1] * len(row))

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _TinySelfAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / (x.shape[-1] ** 0.5), dim=-1)
        return self.o_proj(attn @ v)


class _TinyMlp(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.up_gate_proj = nn.Linear(dim, ffn_dim * 2, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.up_gate_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(g) * u)


class _TinyLayer(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.self_attn = _TinySelfAttn(dim)
        self.mlp = _TinyMlp(dim, ffn_dim)
        self.input_layernorm = nn.LayerNorm(dim)
        self.post_attention_layernorm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyGteStudent(nn.Module):
    def __init__(self, vocab_size: int = 64, dim: int = 256, ffn_dim: int = 512, num_layers: int = 4) -> None:
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(vocab_size, dim)
        self.embeddings.LayerNorm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([_TinyLayer(dim, ffn_dim) for _ in range(num_layers)])
        self.is_gc_enabled = False

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict[str, object] | None = None,
    ) -> None:
        assert gradient_checkpointing_kwargs == {"use_reentrant": False}
        self.is_gc_enabled = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.embeddings.LayerNorm(self.embeddings.word_embeddings(input_ids))
        for layer in self.layers:
            hidden = layer(hidden)
        if attention_mask is not None:
            hidden = hidden * attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        return {"last_hidden_state": hidden}


def _create_mini_qat_workspace(tmp_path: Path) -> Phase1Config:
    base_cfg = load_phase1_config(PHASE1_CONFIG_PATH)
    prep_dir = tmp_path / "miracl_prep"
    shards_dir = tmp_path / "shards"
    ckpts_dir = tmp_path / "checkpoints"
    logs_dir = tmp_path / "logs"
    scratch_tmp = tmp_path / "tmp"
    for d in (prep_dir, shards_dir, ckpts_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest_shards: dict[str, object] = {}
    for lang_idx, lang in enumerate(("ko", "ja")):
        queries: dict[str, str] = {}
        positives: dict[str, list[str]] = {}
        negatives: dict[str, list[str]] = {}
        docs: dict[str, str] = {}
        shard_records: list[TeacherShardRecord] = []

        for q_num in range(4):
            qid = f"{lang}_q{q_num}"
            p0 = f"{lang}_d{q_num}_p0"
            p1 = f"{lang}_d{q_num}_p1"
            n0 = f"{lang}_d{q_num}_n0"
            n1 = f"{lang}_d{q_num}_n1"
            queries[qid] = f"{lang} search query number {q_num} alpha beta"
            positives[qid] = [p0, p1]
            negatives[qid] = [n0, n1]
            docs[p0] = f"{lang} positive document zero for {q_num} alpha"
            docs[p1] = f"{lang} sibling positive document one for {q_num} beta"
            docs[n0] = f"{lang} hard negative passage zero for {q_num}"
            docs[n1] = f"{lang} easy negative passage one for {q_num}"

            qwen_s = torch.tensor([0.85, 0.78, 0.55, 0.20], dtype=torch.float32) + 0.02 * float(q_num)
            bge_s = torch.tensor([19.0, 17.5, 11.0, 4.0], dtype=torch.float32) + 0.3 * float(lang_idx)
            shard_records.append(
                TeacherShardRecord(
                    query_id=qid,
                    lang=lang,
                    positive_doc_id=p0,
                    top_k_doc_ids=(p0, p1, n0, n1),
                    embeddings_fp16=torch.randn(4, 16, dtype=torch.float16),
                    qwen_scores_fp32=qwen_s,
                    bge_scores_fp32=bge_s,
                    extra_metadata={"positive_doc_ids_json": json.dumps([p0, p1])},
                )
            )

        for split_name in ("train", "dev"):
            write_normalized_miracl_split_atomic(
                lang=lang,
                eligible_query_ids=sorted(queries.keys()),
                queries_by_id=queries,
                positives_by_query=positives,
                negatives_by_query=negatives,
                matched_docs=docs,
                output_jsonl_path=prep_dir / f"{split_name}_{lang}.jsonl",
            )

        shard_id = f"{lang}_b000_c0000"
        m_path = shards_dir / f"{shard_id}.manifest.jsonl"
        t_path = shards_dir / f"{shard_id}.safetensors"
        written = write_teacher_shard_atomic(shard_records, m_path, t_path)
        m_sha, m_bytes, _ = compute_manifest_jsonl_digest(m_path)
        t_sha, t_bytes = compute_binary_file_digest(t_path)
        manifest_shards[shard_id] = {
            "shard_id": shard_id,
            "lang": lang,
            "record_count": written,
            "passage_count": written * 4,
            "manifest_filename": m_path.name,
            "manifest_bytes": m_bytes,
            "manifest_sha256": m_sha,
            "safetensors_filename": t_path.name,
            "safetensors_bytes": t_bytes,
            "safetensors_sha256": t_sha,
        }

    save_json_atomic(
        {
            "schema_version": "0.1.0-phase1b",
            "dataset": "miracl",
            "split": "train",
            "shards": manifest_shards,
        },
        shards_dir / "extract_manifest.json",
    )

    return replace(
        base_cfg,
        model=replace(base_cfg.model, num_layers=4, hidden_dim=256, ffn_dim=512),
        quantization=replace(base_cfg.quantization, early_layer_cutoff=1),
        loss=replace(base_cfg.loss, self_teacher_layer_index=2, lambda_ad=0.1),
        data=replace(base_cfg.data, languages=("ko", "ja"), batch_size=4),
        training=replace(
            base_cfg.training,
            epochs=2,
            micro_batch_size=2,
            effective_batch_size=4,
            dry_run_steps=2,
            save_every_steps=1,
            merge_last_k_epochs=2,
            eval_batch_size=4,
            dryrun_eval_queries=6,
            bootstrap_resamples=50,
            student_max_seq_length=24,
        ),
        paths=replace(
            base_cfg.paths,
            prepared_dir=str(prep_dir),
            shards_dir=str(shards_dir),
            checkpoints_dir=str(ckpts_dir),
            tmp_dir=str(scratch_tmp),
        ),
        storage=replace(
            base_cfg.storage,
            drive_root=str(tmp_path),
            logs_dir=str(logs_dir),
        ),
    )


def test_gradcache_step_scale_clamping_overflow_freeze_and_resume_parity(tmp_path: Path) -> None:
    cfg = _create_mini_qat_workspace(tmp_path)
    stats = compute_corpus_score_stats(cfg.paths.shards_dir)
    samples_by_lang = load_joined_qat_samples_by_language(cfg)
    batches = build_epoch_monolingual_batches(
        samples_by_lang,
        effective_batch_size=cfg.training.effective_batch_size,
        seed=cfg.training.seed,
        epoch=0,
    )
    assert len(batches) == 2

    tokenizer = _TinyTokenizer()
    torch.manual_seed(101)
    student = _TinyGteStudent()
    inject_mixed_kquant_qat(student, cfg)

    # 1. 극단적으로 큰 스케일 학습률에서도 스텝당 ±10% 상대 클램핑 및 >= 1e-7 보장 확인
    optimizer = build_four_group_adamw_optimizer(
        student,
        lr_linear=1.5e-5,
        lr_embedding=1.0e-5,
        lr_quant_scale=5.0,
        lr_norm_bias=1.5e-5,
        wd_linear=0.01,
    )
    scheduler = build_cosine_warmup_scheduler(optimizer, warmup_steps=1, total_steps=10)
    scaler = create_grad_scaler(
        amp_dtype="fp16",
        device_type="cpu",
        init_scale=8192.0,
        growth_interval=2000,
        force_enable_on_cpu=True,
    )

    before_scales = {
        name: p.detach().clone()
        for name, p in student.named_parameters()
        if is_quant_scale_parameter_name(name)
    }
    step1 = run_gradcache_qat_step(
        student_model=student,
        tokenizer=tokenizer,
        batch=batches[0],
        config=cfg,
        corpus_stats=stats,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device="cpu",
        step_number=1,
        epoch_number=0,
        lambda_ad=0.0,
    )
    assert not step1.was_step_skipped
    assert step1.did_advance_scheduler

    for name, p in student.named_parameters():
        if is_quant_scale_parameter_name(name):
            prev = before_scales[name]
            cur = p.detach()
            assert bool((cur >= 1.0e-7).all())
            assert bool((cur <= prev * 1.100001).all())
            assert bool((cur >= torch.clamp(prev * 0.899999, min=1.0e-7)).all())

    # 2. 오버플로우 스킵 시뮬레이션 시 GradScaler 반감(8192 -> 4096) 및 스케줄러 동결 검증
    lr_before_skip = float(optimizer.param_groups[0]["lr"])
    scales_before_skip = {
        name: p.detach().clone()
        for name, p in student.named_parameters()
        if is_quant_scale_parameter_name(name)
    }
    skipped_metrics = run_gradcache_qat_step(
        student_model=student,
        tokenizer=tokenizer,
        batch=batches[1],
        config=cfg,
        corpus_stats=stats,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device="cpu",
        step_number=2,
        epoch_number=0,
        lambda_ad=0.0,
        simulate_overflow_skip=True,
    )
    assert skipped_metrics.was_step_skipped
    assert not skipped_metrics.did_advance_scheduler
    assert skipped_metrics.scale_after < skipped_metrics.scale_before
    assert float(optimizer.param_groups[0]["lr"]) == lr_before_skip
    for name, p in student.named_parameters():
        if is_quant_scale_parameter_name(name):
            assert torch.equal(p.detach(), scales_before_skip[name])

    # 3. 원자적 체크포인트 저장 -> 복원 후 다음 스텝 손실 일치 검증
    ckpt_file = tmp_path / "checkpoints" / "step_probe.pt"
    cursor_s1 = StreamCursor(step=1, epoch=0, shard_id=0, record_offset=1)
    _save_full_qat_checkpoint_atomic(
        checkpoint_path=ckpt_file,
        student_model=student,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        cursor=cursor_s1,
        corpus_stats=stats,
        skipped_steps=1,
        lambda_ad=0.0,
    )
    ref_next = run_gradcache_qat_step(
        student_model=student,
        tokenizer=tokenizer,
        batch=batches[1],
        config=cfg,
        corpus_stats=stats,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device="cpu",
        step_number=2,
        epoch_number=0,
        lambda_ad=0.0,
    )

    torch.manual_seed(999)
    resumed_student = _TinyGteStudent()
    inject_mixed_kquant_qat(resumed_student, cfg)
    resumed_opt = build_four_group_adamw_optimizer(
        resumed_student,
        lr_linear=1.5e-5,
        lr_embedding=1.0e-5,
        lr_quant_scale=5.0,
        lr_norm_bias=1.5e-5,
        wd_linear=0.01,
    )
    resumed_sched = build_cosine_warmup_scheduler(resumed_opt, warmup_steps=1, total_steps=10)
    resumed_scaler = create_grad_scaler(
        amp_dtype="fp16",
        device_type="cpu",
        init_scale=8192.0,
        growth_interval=2000,
        force_enable_on_cpu=True,
    )
    restored_cursor, _ = _restore_full_qat_checkpoint(
        checkpoint_path=ckpt_file,
        student_model=resumed_student,
        optimizer=resumed_opt,
        scheduler=resumed_sched,
        scaler=resumed_scaler,
    )
    assert restored_cursor == cursor_s1

    resumed_next = run_gradcache_qat_step(
        student_model=resumed_student,
        tokenizer=tokenizer,
        batch=batches[1],
        config=cfg,
        corpus_stats=stats,
        optimizer=resumed_opt,
        scheduler=resumed_sched,
        scaler=resumed_scaler,
        device="cpu",
        step_number=2,
        epoch_number=0,
        lambda_ad=0.0,
    )
    assert abs(resumed_next.loss_total - ref_next.loss_total) < 1.0e-6


def test_end_to_end_dryrun_6gates_full_training_merge_and_hps_evaluators(tmp_path: Path) -> None:
    cfg = _create_mini_qat_workspace(tmp_path)

    def _backbone_factory() -> nn.Module:
        torch.manual_seed(314)
        return _TinyGteStudent()

    dryrun_report = run_phase1c_dryrun(
        cfg,
        backbone_factory=_backbone_factory,
        tokenizer_factory=_TinyTokenizer,
        device="cpu",
        max_step0_ndcg_drop=1.0,
    )
    assert dryrun_report.all_gates_passed
    assert Path(dryrun_report.report_path or "").is_file()

    train_summary = run_phase1c_qat_training(
        cfg,
        auto_resume_latest=False,
        backbone_factory=_backbone_factory,
        tokenizer_factory=_TinyTokenizer,
        device="cpu",
    )
    assert train_summary.completed_epochs == 2
    assert train_summary.total_steps == 4
    assert train_summary.merged_recalibrated_checkpoint_path is not None
    assert Path(train_summary.merged_recalibrated_checkpoint_path).is_file()

    # Judged-Pool 및 로컬 gzip 분할 ko Full-Corpus 스트리밍 FP32 HPS 평가 검증
    eval_model = _backbone_factory()
    eval_tok = _TinyTokenizer()
    base_judged = evaluate_judged_pool_hps(
        eval_model,
        eval_tok,
        prepared_dir=cfg.paths.prepared_dir,
        languages=("ko", "ja"),
        model_label="baseline",
        eval_batch_size=4,
        max_seq_length=24,
        device="cpu",
        bootstrap_resamples=30,
    )
    assert base_judged.scores_dtype == "torch.float32"
    assert 0.0 <= base_judged.macro_ndcg_at_10 <= 1.0

    gz_shard = tmp_path / "docs-0.jsonl.gz"
    with gzip.open(gz_shard, mode="wt", encoding="utf-8") as gz_out:
        for idx in range(4):
            gz_out.write(
                json.dumps(
                    {
                        "docid": f"ko_d{idx}_p0",
                        "title": f"Title {idx}",
                        "text": f"ko positive document zero for {idx} alpha",
                    }
                )
                + "\n"
            )
            gz_out.write(
                json.dumps(
                    {
                        "docid": f"ko_extra_{idx}",
                        "title": "",
                        "text": f"unrelated distractor passage {idx}",
                    }
                )
                + "\n"
            )

    full_ko = evaluate_ko_full_corpus_hps(
        eval_model,
        eval_tok,
        config=cfg,
        local_corpus_shard_paths=[gz_shard],
        eval_batch_size=4,
        corpus_chunk_size=3,
        max_seq_length=24,
        top_k_depth=10,
        device="cpu",
    )
    assert full_ko.scores_dtype == "torch.float32"
    assert full_ko.total_streamed_docs == 8
    assert 0.0 <= full_ko.ndcg_at_10 <= 1.0


def test_phase2_bf16_prefix_isolation_heldout_exclusion_and_shared_full_corpus(tmp_path: Path) -> None:
    cfg = _create_mini_qat_workspace(tmp_path)
    prep_dir = Path(cfg.paths.prepared_dir)
    shards_dir = Path(cfg.paths.shards_dir)

    # 1. Phase 1 체크포인트 더미 파일을 기존 checkpoints/에 두고 Phase 2는 checkpoints_phase2/ + phase2c 접두사로 격리
    phase1_ckpt_dir = Path(cfg.paths.checkpoints_dir)
    phase1_sentinel = phase1_ckpt_dir / "phase1c_latest.pt"
    phase1_sentinel.write_bytes(b"PHASE1_PROTECTED")
    phase2_ckpt_dir = tmp_path / "checkpoints_phase2"

    # 2. 봉인 미학습 언어 de(dev-only) 및 ar(train+dev) 추가 + 오염 검증용 de 이상치 샤드 주입
    for extra_lang, has_train in (("ar", True), ("de", False)):
        q_map = {f"{extra_lang}_q0": f"{extra_lang} query zero alpha", f"{extra_lang}_q1": f"{extra_lang} query one beta"}
        pos_map = {f"{extra_lang}_q0": [f"{extra_lang}_p0"], f"{extra_lang}_q1": [f"{extra_lang}_p1"]}
        neg_map = {f"{extra_lang}_q0": [f"{extra_lang}_n0"], f"{extra_lang}_q1": [f"{extra_lang}_n1"]}
        doc_map = {
            f"{extra_lang}_p0": f"{extra_lang} positive zero alpha",
            f"{extra_lang}_p1": f"{extra_lang} positive one beta extra long text",
            f"{extra_lang}_n0": f"{extra_lang} negative zero",
            f"{extra_lang}_n1": f"{extra_lang} negative one",
        }
        splits_to_write = ("train", "dev") if has_train else ("dev",)
        for sp in splits_to_write:
            write_normalized_miracl_split_atomic(
                lang=extra_lang,
                eligible_query_ids=sorted(q_map.keys()),
                queries_by_id=q_map,
                positives_by_query=pos_map,
                negatives_by_query=neg_map,
                matched_docs=doc_map,
                output_jsonl_path=prep_dir / f"{sp}_{extra_lang}.jsonl",
            )

    # ar 정상 학습 샤드와 de 오염 이상치(점수 99999.0) 샤드를 디스크에 생성
    manifest_path = shards_dir / "extract_manifest.json"
    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    for extra_lang, outlier_val in (("ar", 0.0), ("de", 99999.0)):
        recs = [
            TeacherShardRecord(
                query_id=f"{extra_lang}_q{i}",
                lang=extra_lang,
                positive_doc_id=f"{extra_lang}_p{i}",
                top_k_doc_ids=(f"{extra_lang}_p{i}", f"{extra_lang}_n{i}"),
                embeddings_fp16=torch.randn(2, 16, dtype=torch.float16),
                qwen_scores_fp32=torch.tensor([0.80 + outlier_val, 0.25 + outlier_val], dtype=torch.float32),
                bge_scores_fp32=torch.tensor([18.0 + outlier_val, 5.0 + outlier_val], dtype=torch.float32),
            )
            for i in range(2)
        ]
        sid = f"{extra_lang}_b000_c0000"
        mp = shards_dir / f"{sid}.manifest.jsonl"
        tp = shards_dir / f"{sid}.safetensors"
        cnt = write_teacher_shard_atomic(recs, mp, tp)
        m_sha, m_bytes, _ = compute_manifest_jsonl_digest(mp)
        t_sha, t_bytes = compute_binary_file_digest(tp)
        manifest_obj["shards"][sid] = {
            "shard_id": sid,
            "lang": extra_lang,
            "record_count": cnt,
            "passage_count": cnt * 2,
            "manifest_filename": mp.name,
            "manifest_bytes": m_bytes,
            "manifest_sha256": m_sha,
            "safetensors_filename": tp.name,
            "safetensors_bytes": t_bytes,
            "safetensors_sha256": t_sha,
        }
    save_json_atomic(manifest_obj, manifest_path)

    phase2_cfg = replace(
        cfg,
        data=replace(
            cfg.data,
            languages=("ko", "ja", "ar"),
            heldout_eval_languages=("de",),
        ),
        training=replace(
            cfg.training,
            checkpoint_prefix="phase2c",
            epochs=2,
        ),
        paths=replace(
            cfg.paths,
            checkpoints_dir=str(phase2_ckpt_dir),
        ),
        runtime=replace(
            cfg.runtime,
            amp_dtype="bf16",
            phase1c_dryrun_report_filename="phase2c_dryrun_report.json",
            final_eval_report_filename="phase2c_final_eval_report.json",
            full_corpus_eval_languages=("ko", "ar"),
            full_corpus_eval_batch_size=4,
            full_corpus_eval_models=("1_fp16_original", "4_qat_merged_recalibrated"),
        ),
    )

    # de 이상치(99999.0)가 코퍼스 Z-점수 통계와 학습 샘플에서 100% 배제되는지 확인
    clean_stats = compute_corpus_score_stats(
        shards_dir,
        allowed_languages=phase2_cfg.data.languages,
        excluded_languages=phase2_cfg.data.heldout_eval_languages,
    )
    assert clean_stats.mu_qwen < 5.0
    assert clean_stats.mu_bge < 50.0

    joined_samples = load_joined_qat_samples_by_language(phase2_cfg)
    assert set(joined_samples.keys()) == {"ko", "ja", "ar"}
    assert "de" not in joined_samples

    # 3. BF16 모드(GradScaler 비활성) 드라이런·본 학습·재개·접두사 격리 검증
    def _backbone_factory() -> nn.Module:
        torch.manual_seed(777)
        return _TinyGteStudent()

    dryrun_rep = run_phase1c_dryrun(
        phase2_cfg,
        backbone_factory=_backbone_factory,
        tokenizer_factory=_TinyTokenizer,
        device="cpu",
        max_step0_ndcg_drop=1.0,
    )
    assert dryrun_rep.all_gates_passed
    assert dryrun_rep.amp_dtype == "bf16"
    assert not dryrun_rep.gate4_fp16_stability["grad_scaler_enabled"]
    assert dryrun_rep.gate4_fp16_stability["did_advance_scheduler_all_steps"]
    assert dryrun_rep.gate5_vram_and_throughput_budget["num_training_languages"] == 3
    assert "estimated_2epoch_hours" in dryrun_rep.gate5_vram_and_throughput_budget
    assert "estimated_3epoch_hours" in dryrun_rep.gate5_vram_and_throughput_budget

    # 2스텝만 먼저 돌린 뒤 auto_resume_latest=True로 완주
    partial_train = run_phase1c_qat_training(
        phase2_cfg,
        auto_resume_latest=False,
        max_steps_override=2,
        backbone_factory=_backbone_factory,
        tokenizer_factory=_TinyTokenizer,
        device="cpu",
        progress_fn=None,
    )
    assert partial_train.total_steps == 2
    assert (phase2_ckpt_dir / "phase2c_latest.pt").is_file()

    full_train = run_phase1c_qat_training(
        phase2_cfg,
        auto_resume_latest=True,
        backbone_factory=_backbone_factory,
        tokenizer_factory=_TinyTokenizer,
        device="cpu",
        progress_fn=None,
    )
    assert full_train.resumed_from_step == 2
    assert full_train.completed_epochs == 2
    assert (phase2_ckpt_dir / "phase2c_epoch_1.pt").is_file()
    assert (phase2_ckpt_dir / "phase2c_epoch_2.pt").is_file()
    assert (phase2_ckpt_dir / "phase2c_merged_recalibrated.pt").is_file()
    assert (Path(phase2_cfg.storage.logs_dir) / "phase2c_train_summary.json").is_file()
    assert phase1_sentinel.read_bytes() == b"PHASE1_PROTECTED"

    # 4. Judged-Pool seen(ko, ja, ar) vs heldout(de) 분리 요약 및 Bootstrap CI 검증
    tok = _TinyTokenizer()
    m_orig = _backbone_factory()
    m_qat = _backbone_factory()
    inject_mixed_kquant_qat(m_qat, phase2_cfg)

    jp_orig = evaluate_judged_pool_hps(
        m_orig,
        tok,
        prepared_dir=prep_dir,
        languages=phase2_cfg.data.languages,
        heldout_eval_languages=phase2_cfg.data.heldout_eval_languages,
        model_label="1_fp16_original",
        eval_batch_size=4,
        max_seq_length=24,
        amp_dtype="bf16",
        device="cpu",
        bootstrap_resamples=30,
    )
    jp_qat = evaluate_judged_pool_hps(
        m_qat,
        tok,
        prepared_dir=prep_dir,
        languages=phase2_cfg.data.languages,
        heldout_eval_languages=phase2_cfg.data.heldout_eval_languages,
        model_label="4_qat_merged_recalibrated",
        eval_batch_size=4,
        max_seq_length=24,
        amp_dtype="bf16",
        device="cpu",
        baseline_report=jp_orig,
        bootstrap_resamples=30,
    )
    assert jp_qat.seen_languages == ("ko", "ja", "ar")
    assert jp_qat.heldout_eval_languages == ("de",)
    assert jp_qat.seen_macro_ndcg_at_10 is not None
    assert jp_qat.heldout_macro_ndcg_at_10 is not None
    assert jp_qat.seen_ndcg_bootstrap_vs_baseline is not None
    assert jp_qat.heldout_ndcg_bootstrap_vs_baseline is not None

    # 5. 다언어 공유 파일 기반 가속 Full-Corpus 평가: 원시 분할 1회 다운로드/읽기 + 중간 저장 + 재개 스킵 검증
    remote_hub_dir = tmp_path / "fake_miracl_corpus_hub"
    remote_hub_dir.mkdir(parents=True, exist_ok=True)
    for fc_lang, pos_prefix in (("ko", "ko_d0_p0"), ("ar", "ar_p0")):
        gz_file = remote_hub_dir / f"{fc_lang}_docs-0.jsonl.gz"
        with gzip.open(gz_file, mode="wt", encoding="utf-8") as gz_out:
            gz_out.write(
                json.dumps({"docid": pos_prefix, "title": "Pos", "text": f"{fc_lang} matching positive alpha"}) + "\n"
            )
            for d_idx in range(5):
                gz_out.write(
                    json.dumps(
                        {
                            "docid": f"{fc_lang}_dist_{d_idx}",
                            "title": "",
                            "text": " ".join(["distractor"] * (d_idx + 1)),
                        }
                    )
                    + "\n"
                )

    download_counts: dict[str, int] = {}

    def _fake_lister(_repo_id: str) -> list[str]:
        return [
            "miracl-corpus-v1.0-ko/docs-0.jsonl.gz",
            "miracl-corpus-v1.0-ar/docs-0.jsonl.gz",
        ]

    def _fake_downloader(_repo_id: str, remote_filename: str, target_dir: Path) -> Path:
        download_counts[remote_filename] = download_counts.get(remote_filename, 0) + 1
        lang_tag = "ko" if "-ko/" in remote_filename else "ar"
        src_gz = remote_hub_dir / f"{lang_tag}_docs-0.jsonl.gz"
        target_dir.mkdir(parents=True, exist_ok=True)
        dst_gz = target_dir / "docs-0.jsonl.gz"
        dst_gz.write_bytes(src_gz.read_bytes())
        return dst_gz

    partial_fc_report_path = Path(phase2_cfg.storage.logs_dir) / "phase2c_fc_partial.json"

    # 1차 실행: ko만 먼저 평가해 중간 리포트를 원자적 저장 (2개 모델 평가에도 ko 분할 다운로드는 정확히 1회!)
    first_fc = evaluate_full_corpus_hps(
        {"1_fp16_original": m_orig, "4_qat_merged_recalibrated": m_qat},
        tok,
        config=phase2_cfg,
        languages=("ko",),
        eval_batch_size=3,
        corpus_chunk_size=4,
        max_seq_length=24,
        top_k_depth=10,
        amp_dtype="bf16",
        sort_by_length=True,
        device="cpu",
        intermediate_report_path=partial_fc_report_path,
        resume_completed_languages=True,
        progress_fn=None,
        bootstrap_resamples=30,
        list_repo_files_fn=_fake_lister,
        download_file_fn=_fake_downloader,
    )
    assert download_counts == {"miracl-corpus-v1.0-ko/docs-0.jsonl.gz": 1}
    assert partial_fc_report_path.is_file()
    assert not Path(phase2_cfg.paths.tmp_dir).exists()
    assert first_fc["ko"]["4_qat_merged_recalibrated"].ndcg_bootstrap_vs_baseline is not None

    # 2차 재개 실행: ("ko", "ar") 전체 지정 시 이미 완료된 ko는 0회 다운로드로 스킵되고 ar만 정확히 1회 다운로드!
    resumed_fc = evaluate_full_corpus_hps(
        {"1_fp16_original": m_orig, "4_qat_merged_recalibrated": m_qat},
        tok,
        config=phase2_cfg,
        languages=("ko", "ar"),
        eval_batch_size=3,
        corpus_chunk_size=4,
        max_seq_length=24,
        top_k_depth=10,
        amp_dtype="bf16",
        sort_by_length=True,
        device="cpu",
        intermediate_report_path=partial_fc_report_path,
        resume_completed_languages=True,
        progress_fn=None,
        bootstrap_resamples=30,
        list_repo_files_fn=_fake_lister,
        download_file_fn=_fake_downloader,
    )
    assert download_counts == {
        "miracl-corpus-v1.0-ko/docs-0.jsonl.gz": 1,
        "miracl-corpus-v1.0-ar/docs-0.jsonl.gz": 1,
    }
    assert set(resumed_fc.keys()) == {"ko", "ar"}
    assert resumed_fc["ko"]["4_qat_merged_recalibrated"].ndcg_at_10 == first_fc["ko"]["4_qat_merged_recalibrated"].ndcg_at_10
    assert resumed_fc["ar"]["1_fp16_original"].scores_dtype == "torch.float32"
    assert resumed_fc["ar"]["4_qat_merged_recalibrated"].total_streamed_docs == 6
