"""`GradCache` 혼합 K-Quant QAT 학습기, 원자적 재개·병합 및 10스텝 6대 합격 게이트 (`D-006`, `D-010`).

로컬 표준 라이브러리 환경에서도 임포트 경계를 침범하지 않도록 `torch`, `transformers`,
`safetensors` 의존 모듈은 실행 함수 내부에서만 지연 임포트한다 (`D-007`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import logging
import math
from pathlib import Path
import random
import shutil
import time
from typing import TYPE_CHECKING, Any

from dq_embedder.config import Phase1Config, is_allowed_dataset
from dq_embedder.cursor import StreamCursor, serialize_cursor_to_dict
from dq_embedder.data import (
    compute_multinomial_language_weights,
    iter_miracl_records,
)
from dq_embedder.eval_hps import (
    evaluate_judged_pool_hps,
    serialize_judged_pool_report,
)
from dq_embedder.schedule import (
    build_cosine_warmup_scheduler,
    build_four_group_adamw_optimizer,
    compute_warmup_steps,
    is_quant_scale_parameter_name,
    should_advance_scheduler,
)
from dq_embedder.student_qat import (
    FrozenSelfTeacher,
    LayerAttentionRelationCapture,
    QuantizationAudit,
    enable_qat_gradient_checkpointing,
    extract_student_cls_embeddings_hps,
    inject_mixed_kquant_qat,
    load_gte_student_backbone,
    load_gte_student_tokenizer,
    maybe_create_frozen_self_teacher,
)
from dq_embedder.teacher_extract import save_json_atomic

if TYPE_CHECKING:
    import torch
    from dq_embedder.loss import CorpusScoreStats

logger = logging.getLogger(__name__)

PHASE1C_DRYRUN_SCHEMA_VERSION: str = "0.2.0-phase1c2"
PHASE1C_TRAIN_SCHEMA_VERSION: str = "0.2.0-phase1c2"
_VRAM_HEADROOM_MIN_RATIO: float = 0.15
_GRAD_SCALER_MIN_SAFE_SCALE: float = 512.0


@dataclass(frozen=True)
class JoinedQatSample:
    """교사 샤드 점수(`qwen`, `bge`)와 정규화 MIRACL 본문 텍스트가 결합된 단일 질의 학습 샘플."""

    query_id: str
    lang: str
    shard_numeric_id: int
    query_text: str
    candidate_doc_ids: tuple[str, ...]
    candidate_texts: tuple[str, ...]
    positive_indices: tuple[int, ...]
    primary_positive_index: int
    qwen_scores_fp32: Any
    bge_scores_fp32: Any


@dataclass(frozen=True)
class MonolingualQatBatch:
    """`D-005`/`D-010` 단일 언어 제약이 검증된 `GradCache` 유효 미니배치."""

    lang: str
    shard_numeric_id: int
    batch_offset_in_epoch: int
    samples: tuple[JoinedQatSample, ...]

    def __post_init__(self) -> None:
        if not self.lang.strip():
            raise ValueError("MonolingualQatBatch.lang must be non-empty")
        if not self.samples:
            raise ValueError("MonolingualQatBatch.samples must be non-empty")
        for sample in self.samples:
            if sample.lang != self.lang:
                raise ValueError(
                    f"Cross-language contamination in QAT batch ({self.lang!r}): "
                    f"query {sample.query_id!r} has lang={sample.lang!r}"
                )


@dataclass(frozen=True)
class QatStepMetrics:
    """단일 `GradCache` 옵티마이저 스텝의 손실·기울기·스케일러·스킵 상태 기록."""

    step: int
    epoch: int
    lang: str
    num_queries: int
    loss_total: float
    loss_sd_kl: float
    loss_mp_nce: float
    loss_quarto: float
    loss_ad_kl: float
    grad_norm: float
    scale_before: float
    scale_after: float
    was_step_skipped: bool
    did_advance_scheduler: bool
    lr_linear: float


@dataclass(frozen=True)
class Phase1CDryRunReport:
    """QAT 10스텝 드라이런 및 6대 합격 게이트 종합 리포트 (`STOP #2`)."""

    schema_version: str
    all_gates_passed: bool
    device_name: str
    amp_dtype: str
    corpus_score_stats: dict[str, float]
    gate1_step0_quant_integrity: dict[str, Any]
    gate2_module_mapping_audit: dict[str, Any]
    gate3_gradient_flow_and_ratios: dict[str, Any]
    gate4_fp16_stability: dict[str, Any]
    gate5_vram_and_throughput_budget: dict[str, Any]
    gate6_hps_and_resume_parity: dict[str, Any]
    step_history: list[dict[str, Any]]
    report_path: str | None
    timestamp_utc: str

    @property
    def gate4_amp_stability(self) -> dict[str, Any]:
        return self.gate4_fp16_stability


QatDryRunReport = Phase1CDryRunReport


@dataclass(frozen=True)
class Phase1CTrainSummary:
    """본 학습 + 후반 에폭 `FP32MasterState` 병합 및 MSE 재보정 결과 요약."""

    schema_version: str
    completed_epochs: int
    total_steps: int
    skipped_steps: int
    final_grad_scaler_scale: float
    lambda_ad_used: float
    corpus_score_stats: dict[str, float]
    latest_checkpoint_path: str
    epoch_checkpoint_paths: tuple[str, ...]
    merged_recalibrated_checkpoint_path: str | None
    resumed_from_step: int
    elapsed_sec: float
    timestamp_utc: str


QatTrainSummary = Phase1CTrainSummary


def discover_shard_pairs_with_lang(
    shards_dir: str | Path,
    *,
    extract_manifest_filename: str = "extract_manifest.json",
    allowed_languages: Sequence[str] | None = None,
    excluded_languages: Sequence[str] = (),
) -> list[tuple[int, str, str, Path, Path]]:
    """`extract_manifest.json` 또는 샤드 폴더에서 `(numeric_idx, shard_id, lang, jsonl, safetensors)` 목록을 반환한다."""
    base_dir = Path(shards_dir)
    manifest_file = (
        base_dir if base_dir.is_file() else (base_dir / extract_manifest_filename)
    )
    root_dir = base_dir.parent if base_dir.is_file() else base_dir
    allowed_set = frozenset(allowed_languages) if allowed_languages is not None else None
    excluded_set = frozenset(excluded_languages)
    if allowed_set is not None and (allowed_set & excluded_set):
        overlap = sorted(allowed_set & excluded_set)
        raise ValueError(
            f"allowed_languages and excluded_languages must be disjoint, overlap: {overlap}"
        )

    discovered: list[tuple[int, str, str, Path, Path]] = []
    if manifest_file.is_file():
        with manifest_file.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("shards"), Mapping):
            raise ValueError(f"Invalid extract_manifest.json structure at {manifest_file}")
        shards_map = payload["shards"]
        assert isinstance(shards_map, Mapping)
        for numeric_idx, shard_id in enumerate(sorted(shards_map.keys())):
            entry = shards_map[shard_id]
            if not isinstance(entry, Mapping):
                raise ValueError(f"Invalid shard entry {shard_id!r} in {manifest_file}")
            lang = str(entry.get("lang") or shard_id.split("_", 1)[0])
            if lang in excluded_set:
                continue
            if allowed_set is not None and lang not in allowed_set:
                continue
            raw_jsonl = (
                entry.get("manifest_filename")
                or entry.get("manifest_path")
                or (
                    f"{shard_id}.manifest.jsonl"
                    if (root_dir / f"{shard_id}.manifest.jsonl").is_file()
                    else f"{shard_id}.jsonl"
                )
            )
            raw_tensors = (
                entry.get("safetensors_filename")
                or entry.get("safetensors_path")
                or f"{shard_id}.safetensors"
            )
            jsonl_path = Path(str(raw_jsonl))
            tensors_path = Path(str(raw_tensors))
            if not jsonl_path.is_absolute():
                jsonl_path = (
                    (root_dir / jsonl_path)
                    if (root_dir / jsonl_path).is_file()
                    else (root_dir / jsonl_path.name)
                )
            if not tensors_path.is_absolute():
                tensors_path = (
                    (root_dir / tensors_path)
                    if (root_dir / tensors_path).is_file()
                    else (root_dir / tensors_path.name)
                )
            if not jsonl_path.is_file() or not tensors_path.is_file():
                raise FileNotFoundError(
                    f"Missing shard files for {shard_id!r}: {jsonl_path}, {tensors_path}"
                )
            discovered.append((numeric_idx, str(shard_id), lang, jsonl_path, tensors_path))
    else:
        if not root_dir.is_dir():
            raise FileNotFoundError(f"Shards directory not found: {root_dir}")
        candidates: list[tuple[str, Path, Path]] = []
        seen_tensors: set[Path] = set()
        for jsonl_path in sorted(root_dir.glob("*.manifest.jsonl")):
            shard_id = jsonl_path.name[: -len(".manifest.jsonl")]
            tensors_path = root_dir / f"{shard_id}.safetensors"
            if tensors_path.is_file():
                candidates.append((shard_id, jsonl_path, tensors_path))
                seen_tensors.add(tensors_path)
        for jsonl_path in sorted(root_dir.glob("*.jsonl")):
            if jsonl_path.name.endswith(".manifest.jsonl"):
                continue
            shard_id = jsonl_path.stem
            tensors_path = jsonl_path.with_suffix(".safetensors")
            if tensors_path.is_file() and tensors_path not in seen_tensors:
                candidates.append((shard_id, jsonl_path, tensors_path))

        for numeric_idx, (shard_id, jsonl_path, tensors_path) in enumerate(candidates):
            lang = shard_id.split("_", 1)[0]
            if lang in excluded_set:
                continue
            if allowed_set is not None and lang not in allowed_set:
                continue
            discovered.append((numeric_idx, shard_id, lang, jsonl_path, tensors_path))

    if not discovered:
        raise ValueError(f"No teacher shards discovered under {shards_dir}")
    return discovered


def load_joined_qat_samples_by_language(
    config: Phase1Config,
    *,
    shards_dir_override: str | Path | None = None,
    prepared_dir_override: str | Path | None = None,
    max_samples_per_language: int | None = None,
) -> dict[str, list[JoinedQatSample]]:
    """교사 샤드(`.manifest.jsonl` + `.safetensors`)와 `train_{lang}.jsonl`을 `(lang, query_id)`로 스트리밍 조인한다.

    297MB에 달하는 Qwen FP16 문서 임베딩(`embeddings_fp16`)은 즉시 폐기하고 FP32 교사 점수와
    후보 문서 텍스트만 보존해 RAM 점유를 최소화한다.
    """
    from dq_embedder.shard_io import iter_teacher_shard_records

    if not is_allowed_dataset(config.data.dataset_name):
        raise ValueError(f"Disallowed dataset: {config.data.dataset_name!r}")
    heldout_set = frozenset(config.data.heldout_eval_languages)
    overlap_langs = sorted(set(config.data.languages) & heldout_set)
    if overlap_langs:
        raise ValueError(
            f"Heldout evaluation-only languages {overlap_langs} must never enter QAT training (D-011)"
        )

    shards_dir = Path(shards_dir_override) if shards_dir_override is not None else Path(config.paths.shards_dir)
    prepared_dir = (
        Path(prepared_dir_override) if prepared_dir_override is not None else Path(config.paths.prepared_dir)
    )
    shard_entries = discover_shard_pairs_with_lang(
        shards_dir,
        extract_manifest_filename=config.teacher_extract.extract_manifest_filename,
        allowed_languages=config.data.languages,
        excluded_languages=config.data.heldout_eval_languages,
    )

    shards_by_lang: dict[str, list[tuple[int, str, Path, Path]]] = {}
    for num_idx, shard_id, lang, jsonl_p, tensors_p in shard_entries:
        shards_by_lang.setdefault(lang, []).append((num_idx, shard_id, jsonl_p, tensors_p))

    joined_by_lang: dict[str, list[JoinedQatSample]] = {}
    for lang in config.data.languages:
        lang_shards = shards_by_lang.get(lang, [])
        if not lang_shards:
            continue

        # 1단계: 해당 언어 샤드에서 필요한 query_id와 교사 점수만 먼저 스트리밍 추출 (FP16 벡터 폐기)
        pending_shard_meta: dict[str, tuple[int, str, tuple[str, ...], tuple[str, ...], Any, Any]] = {}
        ordered_qids: list[str] = []
        for num_idx, _shard_id, jsonl_p, tensors_p in lang_shards:
            for shard_rec in iter_teacher_shard_records(jsonl_p, tensors_p):
                if shard_rec.lang != lang:
                    raise ValueError(
                        f"Cross-language record in shard {_shard_id!r}: expected {lang!r}, got {shard_rec.lang!r}"
                    )
                extra_pos_ids: tuple[str, ...] = (shard_rec.positive_doc_id,)
                if shard_rec.extra_metadata and "positive_doc_ids_json" in shard_rec.extra_metadata:
                    parsed_pos = json.loads(shard_rec.extra_metadata["positive_doc_ids_json"])
                    if isinstance(parsed_pos, list) and all(isinstance(x, str) for x in parsed_pos):
                        extra_pos_ids = tuple(parsed_pos)

                pending_shard_meta[shard_rec.query_id] = (
                    num_idx,
                    shard_rec.positive_doc_id,
                    shard_rec.top_k_doc_ids,
                    extra_pos_ids,
                    shard_rec.qwen_scores_fp32.detach().cpu().clone(),
                    shard_rec.bge_scores_fp32.detach().cpu().clone(),
                )
                ordered_qids.append(shard_rec.query_id)
                if (
                    max_samples_per_language is not None
                    and len(ordered_qids) >= max_samples_per_language
                ):
                    break
            if (
                max_samples_per_language is not None
                and len(ordered_qids) >= max_samples_per_language
            ):
                break

        # 2단계: train_{lang}.jsonl을 라인 단위 제너레이터로 순회하며 필요한 query_id만 매칭
        train_jsonl = prepared_dir / f"train_{lang}.jsonl"
        matched_texts: dict[str, tuple[str, tuple[str, ...], dict[str, str]]] = {}
        for miracl_rec in iter_miracl_records(
            train_jsonl,
            max_corrupt_row_ratio=config.data.max_corrupt_row_ratio,
        ):
            if miracl_rec.query_id not in pending_shard_meta:
                continue
            _, _, top_k_ids, _, _, _ = pending_shard_meta[miracl_rec.query_id]
            subset_docs: dict[str, str] = {}
            for doc_id in top_k_ids:
                if doc_id not in miracl_rec.documents:
                    raise KeyError(
                        f"Candidate doc_id {doc_id!r} for query {miracl_rec.query_id!r} "
                        f"missing from {train_jsonl}"
                    )
                subset_docs[doc_id] = miracl_rec.documents[doc_id].strip()
            matched_texts[miracl_rec.query_id] = (
                miracl_rec.query_text.strip(),
                miracl_rec.positive_doc_ids,
                subset_docs,
            )
            if len(matched_texts) == len(pending_shard_meta):
                break

        lang_samples: list[JoinedQatSample] = []
        for qid in ordered_qids:
            if qid not in matched_texts:
                raise KeyError(
                    f"Shard query_id {qid!r} (lang={lang!r}) not found in prepared file {train_jsonl}"
                )
            num_idx, primary_pos_doc, top_k_ids, shard_pos_ids, qwen_s, bge_s = pending_shard_meta[qid]
            query_text, prep_pos_ids, doc_map = matched_texts[qid]
            known_pos_set = frozenset(shard_pos_ids) | frozenset(prep_pos_ids) | {primary_pos_doc}
            pos_indices = tuple(
                idx for idx, doc_id in enumerate(top_k_ids) if doc_id in known_pos_set
            )
            if not pos_indices:
                raise ValueError(f"Query {qid!r} resolved zero positive indices in top_k_doc_ids")

            primary_idx = (
                top_k_ids.index(primary_pos_doc)
                if primary_pos_doc in top_k_ids
                else pos_indices[0]
            )
            cand_texts = tuple(doc_map[doc_id] for doc_id in top_k_ids)
            lang_samples.append(
                JoinedQatSample(
                    query_id=qid,
                    lang=lang,
                    shard_numeric_id=num_idx,
                    query_text=query_text,
                    candidate_doc_ids=top_k_ids,
                    candidate_texts=cand_texts,
                    positive_indices=pos_indices,
                    primary_positive_index=primary_idx,
                    qwen_scores_fp32=qwen_s,
                    bge_scores_fp32=bge_s,
                )
            )

        if lang_samples:
            joined_by_lang[lang] = lang_samples

    if not joined_by_lang:
        raise ValueError("Zero joined QAT training samples were loaded across configured languages")
    return joined_by_lang


def build_epoch_monolingual_batches(
    samples_by_lang: Mapping[str, Sequence[JoinedQatSample]],
    *,
    effective_batch_size: int,
    multinomial_alpha: float = 0.5,
    seed: int = 42,
    epoch: int = 0,
    forbidden_languages: Sequence[str] = (),
) -> list[MonolingualQatBatch]:
    """시드 기반 언어 내부 셔플과 `alpha = 0.5` 다항 샘플링으로 에폭의 단일 언어 미니배치 스케줄을 생성한다."""
    if isinstance(effective_batch_size, bool) or effective_batch_size <= 0:
        raise ValueError(f"effective_batch_size must be positive, got {effective_batch_size!r}")
    if not samples_by_lang:
        raise ValueError("samples_by_lang must be non-empty")
    forbidden_set = frozenset(forbidden_languages)
    leaked_langs = sorted(set(samples_by_lang.keys()) & forbidden_set)
    if leaked_langs:
        raise ValueError(
            f"Heldout evaluation-only languages {leaked_langs} detected in training batch builder "
            f"(Fail-Loud per D-011)"
        )

    epoch_seed = int(seed) + int(epoch) * 10007
    lang_counts = {lang: len(items) for lang, items in sorted(samples_by_lang.items()) if items}
    sampling_weights = compute_multinomial_language_weights(lang_counts, alpha=multinomial_alpha)

    per_lang_queues: dict[str, list[tuple[JoinedQatSample, ...]]] = {}
    for lang_idx, lang in enumerate(sorted(lang_counts.keys())):
        shuffled = list(samples_by_lang[lang])
        lang_rng = random.Random(epoch_seed + (lang_idx + 1) * 7919)
        lang_rng.shuffle(shuffled)

        chunks: list[tuple[JoinedQatSample, ...]] = []
        for start in range(0, len(shuffled), effective_batch_size):
            batch_slice = tuple(shuffled[start : start + effective_batch_size])
            if batch_slice:
                chunks.append(batch_slice)
        if chunks:
            per_lang_queues[lang] = chunks

    schedule_rng = random.Random(epoch_seed)
    active_langs = sorted(per_lang_queues.keys())
    cursors: dict[str, int] = {lang: 0 for lang in active_langs}
    planned_batches: list[MonolingualQatBatch] = []

    while active_langs:
        weights = [sampling_weights[lang] for lang in active_langs]
        chosen_lang = schedule_rng.choices(active_langs, weights=weights, k=1)[0]
        q_idx = cursors[chosen_lang]
        batch_samples = per_lang_queues[chosen_lang][q_idx]
        cursors[chosen_lang] = q_idx + 1
        if cursors[chosen_lang] >= len(per_lang_queues[chosen_lang]):
            active_langs.remove(chosen_lang)

        planned_batches.append(
            MonolingualQatBatch(
                lang=chosen_lang,
                shard_numeric_id=batch_samples[0].shard_numeric_id,
                batch_offset_in_epoch=len(planned_batches),
                samples=batch_samples,
            )
        )

    return planned_batches


def create_grad_scaler(
    *,
    amp_dtype: str,
    device_type: str,
    init_scale: float = 8192.0,
    growth_interval: int = 2000,
    force_enable_on_cpu: bool = False,
) -> Any:
    """`D-010` T4 FP16(`init_scale=8192.0`, `growth_interval=2000`) 및 L4 BF16(`enabled=False`) `GradScaler` 생성."""
    import torch

    should_enable = (amp_dtype == "fp16") and (device_type == "cuda" or force_enable_on_cpu)
    amp_mod = getattr(torch, "amp", None)
    scaler_cls = getattr(amp_mod, "GradScaler", None) if amp_mod is not None else None
    if scaler_cls is not None:
        scaler_dev = "cuda" if device_type == "cuda" else "cpu"
        return scaler_cls(
            scaler_dev,
            init_scale=float(init_scale),
            growth_interval=int(growth_interval),
            enabled=should_enable,
        )
    return torch.cuda.amp.GradScaler(
        init_scale=float(init_scale),
        growth_interval=int(growth_interval),
        enabled=should_enable,
    )


def _tokenize_right_padded(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_seq_length: int,
    device: Any,
) -> dict[str, Any]:
    import torch

    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError("Student QAT requires tokenizer.padding_side == 'right' (D-010)")

    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    return {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in encoded.items()
    }


def _forward_student_cls_hps(
    model: Any,
    encoded_inputs: Mapping[str, Any],
    *,
    device_type: str,
    amp_dtype: str,
) -> torch.Tensor:
    import torch

    use_cuda_amp = device_type == "cuda" and amp_dtype in {"fp16", "bf16"}
    ac_dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16
    if use_cuda_amp:
        with torch.autocast(device_type="cuda", dtype=ac_dtype):
            outputs = model(**encoded_inputs)
    else:
        outputs = model(**encoded_inputs)
    return extract_student_cls_embeddings_hps(outputs)


def run_gradcache_qat_step(
    *,
    student_model: Any,
    tokenizer: Any,
    batch: MonolingualQatBatch,
    config: Phase1Config,
    corpus_stats: CorpusScoreStats,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    device: Any,
    step_number: int,
    epoch_number: int,
    lambda_ad: float,
    student_attn_capture: LayerAttentionRelationCapture | None = None,
    frozen_self_teacher: FrozenSelfTeacher | None = None,
    last_checkpoint_path: Path | None = None,
    simulate_overflow_skip: bool = False,
) -> QatStepMetrics:
    """`D-010` 2-Pass `GradCache` 순전파·역전파 및 안전 옵티마이저 업데이트를 1스텝 수행한다."""
    import torch
    from dq_embedder.checkpoint import capture_rng_state, restore_rng_state
    from dq_embedder.loss import (
        align_teacher_scores_zscore,
        build_multi_positive_false_negative_mask,
        compute_attention_relation_kl_loss,
        compute_multi_positive_infonce_loss,
        compute_quarto_loss_from_embeddings,
        compute_sd_kl_loss,
        compute_total_distill_loss,
    )
    from dq_embedder.quant import clamp_quant_scale_updates

    resolved_device = torch.device(device)
    student_model.train()
    samples = batch.samples
    num_queries = len(samples)
    micro_bs = config.training.micro_batch_size
    max_seq_len = config.training.student_max_seq_length
    amp_dtype = config.runtime.amp_dtype
    loss_cfg = config.loss
    quant_cfg = config.quantization

    # 1. 마이크로배치 분할 및 토크나이징 (쿼리 청크 + 문서 서브청크)
    query_chunks: list[dict[str, Any]] = []
    query_lengths_list: list[torch.Tensor] = []
    for start in range(0, num_queries, micro_bs):
        q_texts = [s.query_text for s in samples[start : start + micro_bs]]
        enc_q = _tokenize_right_padded(
            tokenizer,
            q_texts,
            max_seq_length=max_seq_len,
            device=resolved_device,
        )
        query_chunks.append(enc_q)
        query_lengths_list.append(enc_q["attention_mask"].to(dtype=torch.float32).sum(dim=-1))

    flat_doc_texts: list[str] = []
    doc_spans: list[tuple[int, int]] = []
    for sample in samples:
        d_start = len(flat_doc_texts)
        flat_doc_texts.extend(sample.candidate_texts)
        doc_spans.append((d_start, len(sample.candidate_texts)))

    doc_sub_bs = max(4, micro_bs * 2)
    doc_chunks: list[dict[str, Any]] = []
    for start in range(0, len(flat_doc_texts), doc_sub_bs):
        enc_d = _tokenize_right_padded(
            tokenizer,
            flat_doc_texts[start : start + doc_sub_bs],
            max_seq_length=max_seq_len,
            device=resolved_device,
        )
        doc_chunks.append(enc_d)

    # ---------------- Pass A: no_grad 임베딩 캐싱 (청크별 RNG 스냅샷 기록) ----------------
    q_rng_states: list[dict[str, Any]] = []
    cached_q_parts: list[torch.Tensor] = []
    d_rng_states: list[dict[str, Any]] = []
    cached_d_parts: list[torch.Tensor] = []

    with torch.no_grad():
        for enc_q in query_chunks:
            q_rng_states.append(capture_rng_state())
            q_emb = _forward_student_cls_hps(
                student_model,
                enc_q,
                device_type=resolved_device.type,
                amp_dtype=amp_dtype,
            )
            cached_q_parts.append(q_emb.detach())

        for enc_d in doc_chunks:
            d_rng_states.append(capture_rng_state())
            d_emb = _forward_student_cls_hps(
                student_model,
                enc_d,
                device_type=resolved_device.type,
                amp_dtype=amp_dtype,
            )
            cached_d_parts.append(d_emb.detach())

    all_cached_q = torch.cat(cached_q_parts, dim=0)
    all_cached_d = torch.cat(cached_d_parts, dim=0)
    all_query_lengths = torch.cat(query_lengths_list, dim=0)

    # ---------------- Cache Loss: 유효 배치 전체 FP32 HPS 손실 및 캐시 기울기 ----------------
    q_leaf = all_cached_q.detach().to(dtype=torch.float32).requires_grad_(True)
    d_leaf = all_cached_d.detach().to(dtype=torch.float32).requires_grad_(True)

    sd_kl_terms: list[torch.Tensor] = []
    mp_nce_terms: list[torch.Tensor] = []
    primary_pos_doc_vecs: list[torch.Tensor] = []

    for q_idx, sample in enumerate(samples):
        d_start, d_count = doc_spans[q_idx]
        cand_vecs = d_leaf[d_start : d_start + d_count]
        student_scores = cand_vecs @ q_leaf[q_idx]
        assert student_scores.dtype == torch.float32

        qwen_dev = sample.qwen_scores_fp32.to(device=resolved_device, dtype=torch.float32)
        bge_dev = sample.bge_scores_fp32.to(device=resolved_device, dtype=torch.float32)
        aligned_t = align_teacher_scores_zscore(
            qwen_dev,
            bge_dev,
            mu_qwen=corpus_stats.mu_qwen,
            sigma_qwen=corpus_stats.sigma_qwen,
            mu_bge=corpus_stats.mu_bge,
            sigma_bge=corpus_stats.sigma_bge,
            qwen_weight=loss_cfg.teacher_qwen_weight,
            bge_weight=loss_cfg.teacher_bge_weight,
            eps=loss_cfg.zscore_eps,
        )
        fn_mask = build_multi_positive_false_negative_mask(
            aligned_t,
            sample.positive_indices,
            margin=loss_cfg.false_negative_margin,
        )
        sd_kl_terms.append(
            compute_sd_kl_loss(aligned_t, student_scores, tau_kd=loss_cfg.tau_kd)
        )
        mp_nce_terms.append(
            compute_multi_positive_infonce_loss(
                student_scores,
                fn_mask,
                sample.positive_indices,
                tau_nce=loss_cfg.tau_nce,
            )
        )
        primary_pos_doc_vecs.append(cand_vecs[sample.primary_positive_index])

    loss_sd_kl = torch.stack(sd_kl_terms).mean()
    loss_mp_nce = torch.stack(mp_nce_terms).mean()
    pos_doc_stack = torch.stack(primary_pos_doc_vecs, dim=0)
    loss_quarto = compute_quarto_loss_from_embeddings(
        q_leaf,
        pos_doc_stack,
        all_query_lengths,
        ref_length=loss_cfg.quarto_ref_length,
        min_weight=loss_cfg.quarto_min_weight,
        max_weight=loss_cfg.quarto_max_weight,
    )

    try:
        cache_loss = compute_total_distill_loss(
            loss_sd_kl,
            loss_mp_nce,
            loss_quarto,
            None,
            weight_sd_kl=loss_cfg.weight_sd_kl,
            weight_mp_nce=loss_cfg.weight_mp_nce,
            weight_quarto=loss_cfg.weight_quarto,
            weight_attention_kl=0.0,
        )
    except FloatingPointError:
        logger.error(
            "Non-finite cache loss at step %d; last valid checkpoint: %s",
            step_number,
            last_checkpoint_path,
        )
        raise

    cache_loss.backward()
    if q_leaf.grad is None or d_leaf.grad is None:
        raise RuntimeError("GradCache failed to populate leaf embedding gradients")
    grad_q_all = q_leaf.grad.detach()
    grad_d_all = d_leaf.grad.detach()

    # ---------------- Pass B: 마이크로배치 재순전파 + L_AD 결합 역전파 ----------------
    optimizer.zero_grad(set_to_none=True)
    use_ad = (
        float(lambda_ad) > 0.0
        and frozen_self_teacher is not None
        and student_attn_capture is not None
    )
    num_q_chunks = len(query_chunks)
    ad_loss_values: list[float] = []

    q_cursor = 0
    for chunk_idx, (enc_q, rng_snap) in enumerate(zip(query_chunks, q_rng_states)):
        chunk_width = int(enc_q["input_ids"].shape[0])
        grad_q_slice = grad_q_all[q_cursor : q_cursor + chunk_width]
        q_cursor += chunk_width

        teacher_probs: torch.Tensor | None = None
        if use_ad:
            assert frozen_self_teacher is not None
            assert student_attn_capture is not None
            teacher_probs = frozen_self_teacher.extract_attention_probs(
                enc_q["input_ids"],
                enc_q.get("attention_mask"),
            )
            student_attn_capture.arm()

        restore_rng_state(rng_snap)
        try:
            live_q = _forward_student_cls_hps(
                student_model,
                enc_q,
                device_type=resolved_device.type,
                amp_dtype=amp_dtype,
            )
            surrogate_q = (live_q * grad_q_slice).sum()

            if use_ad:
                assert student_attn_capture is not None
                assert teacher_probs is not None
                student_probs = student_attn_capture.pop_attention_probs(
                    attention_mask=enc_q.get("attention_mask"),
                    should_detach=False,
                )
                ad_chunk_loss = compute_attention_relation_kl_loss(
                    teacher_probs,
                    student_probs,
                    attention_mask=enc_q.get("attention_mask"),
                )
                ad_loss_values.append(float(ad_chunk_loss.detach().item()))
                chunk_objective = surrogate_q + (float(lambda_ad) / float(num_q_chunks)) * ad_chunk_loss
            else:
                chunk_objective = surrogate_q
        finally:
            if student_attn_capture is not None:
                student_attn_capture.clear()

        scaler.scale(chunk_objective).backward()

    d_cursor = 0
    for enc_d, rng_snap in zip(doc_chunks, d_rng_states):
        sub_width = int(enc_d["input_ids"].shape[0])
        grad_d_slice = grad_d_all[d_cursor : d_cursor + sub_width]
        d_cursor += sub_width

        restore_rng_state(rng_snap)
        live_d = _forward_student_cls_hps(
            student_model,
            enc_d,
            device_type=resolved_device.type,
            amp_dtype=amp_dtype,
        )
        surrogate_d = (live_d * grad_d_slice).sum()
        scaler.scale(surrogate_d).backward()

    mean_ad_loss = sum(ad_loss_values) / float(len(ad_loss_values)) if ad_loss_values else 0.0
    total_loss_val = float(cache_loss.detach().item()) + float(lambda_ad) * mean_ad_loss
    if not math.isfinite(total_loss_val):
        logger.error(
            "Non-finite total loss (%s) at step %d; last valid checkpoint: %s",
            total_loss_val,
            step_number,
            last_checkpoint_path,
        )
        raise FloatingPointError(
            f"Non-finite total loss at step {step_number} (last_checkpoint={last_checkpoint_path})"
        )

    # ---------------- T4 FP16 / L4 BF16 안전 업데이트 순서 (D-010) ----------------
    trainable_params = [p for p in student_model.parameters() if p.requires_grad]
    quant_scale_named_params = [
        (name, p)
        for name, p in student_model.named_parameters()
        if p.requires_grad and is_quant_scale_parameter_name(name)
    ]

    if simulate_overflow_skip and trainable_params:
        target_p = trainable_params[0]
        if target_p.grad is None:
            target_p.grad = torch.full_like(target_p, float("inf"))
        else:
            target_p.grad.fill_(float("inf"))

    scaler.unscale_(optimizer)
    grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
        trainable_params,
        max_norm=config.training.max_grad_norm,
    )
    grad_norm_val = float(grad_norm_tensor.detach().item())

    is_scaler_enabled = bool(scaler.is_enabled())
    if not is_scaler_enabled and not math.isfinite(grad_norm_val):
        logger.error(
            "Non-finite grad_norm (%s) with GradScaler disabled at step %d; last valid checkpoint: %s",
            grad_norm_val,
            step_number,
            last_checkpoint_path,
        )
        raise FloatingPointError(
            f"Non-finite gradient norm at step {step_number} (last_checkpoint={last_checkpoint_path})"
        )

    prev_scale_snapshots = {
        name: param.detach().clone() for name, param in quant_scale_named_params
    }
    scale_before = float(scaler.get_scale()) if is_scaler_enabled else 1.0
    scaler.step(optimizer)
    scaler.update()
    scale_after = float(scaler.get_scale()) if is_scaler_enabled else 1.0

    can_advance = should_advance_scheduler(scale_before, scale_after)
    was_skipped = not can_advance

    if can_advance:
        with torch.no_grad():
            for name, param in quant_scale_named_params:
                clamped = clamp_quant_scale_updates(
                    prev_scale_snapshots[name],
                    param.detach(),
                    max_rel_delta=quant_cfg.scale_max_rel_step,
                    min_scale=quant_cfg.min_quant_scale,
                )
                param.copy_(clamped.to(device=param.device, dtype=param.dtype))

        for name, param in student_model.named_parameters():
            if not bool(torch.isfinite(param).all()):
                logger.error(
                    "Non-finite parameter %s after step %d; last valid checkpoint: %s",
                    name,
                    step_number,
                    last_checkpoint_path,
                )
                raise FloatingPointError(
                    f"Non-finite parameter {name!r} after step {step_number} "
                    f"(last_checkpoint={last_checkpoint_path})"
                )
        if scheduler is not None:
            scheduler.step()

    current_lr = float(optimizer.param_groups[0]["lr"])
    return QatStepMetrics(
        step=step_number,
        epoch=epoch_number,
        lang=batch.lang,
        num_queries=num_queries,
        loss_total=total_loss_val,
        loss_sd_kl=float(loss_sd_kl.detach().item()),
        loss_mp_nce=float(loss_mp_nce.detach().item()),
        loss_quarto=float(loss_quarto.detach().item()),
        loss_ad_kl=mean_ad_loss,
        grad_norm=grad_norm_val,
        scale_before=scale_before,
        scale_after=scale_after,
        was_step_skipped=was_skipped,
        did_advance_scheduler=can_advance,
        lr_linear=current_lr,
    )


def _save_full_qat_checkpoint_atomic(
    *,
    checkpoint_path: Path,
    student_model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    cursor: StreamCursor,
    corpus_stats: CorpusScoreStats,
    skipped_steps: int,
    lambda_ad: float,
) -> Path:
    """`FP32MasterState` 컨테이너 안에 LR 스케줄러·`GradScaler`·코퍼스 통계를 함께 담아 원자적 저장한다."""
    from dq_embedder.checkpoint import (
        FP32MasterState,
        build_master_state_from_training,
        save_checkpoint_atomic,
    )

    base_state = build_master_state_from_training(student_model, optimizer, None, cursor)
    composite_scheduler_state: dict[str, Any] = {
        "lr_scheduler": copy.deepcopy(scheduler.state_dict()) if scheduler is not None else {},
        "grad_scaler": copy.deepcopy(scaler.state_dict()) if scaler is not None else {},
        "corpus_stats": {
            "mu_qwen": corpus_stats.mu_qwen,
            "sigma_qwen": corpus_stats.sigma_qwen,
            "mu_bge": corpus_stats.mu_bge,
            "sigma_bge": corpus_stats.sigma_bge,
        },
        "skipped_steps": int(skipped_steps),
        "lambda_ad": float(lambda_ad),
    }
    packed_state = FP32MasterState(
        master_weights=base_state.master_weights,
        quant_scales=base_state.quant_scales,
        optimizer_state=base_state.optimizer_state,
        scheduler_state=composite_scheduler_state,
        rng_state=base_state.rng_state,
        cursor=base_state.cursor,
    )
    saved = save_checkpoint_atomic(packed_state, checkpoint_path)
    meta_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".meta.json")
    save_json_atomic(
        {
            "checkpoint_path": str(saved),
            "cursor": serialize_cursor_to_dict(cursor),
            "corpus_stats": composite_scheduler_state["corpus_stats"],
            "skipped_steps": int(skipped_steps),
            "lambda_ad": float(lambda_ad),
            "grad_scaler_scale": float(scaler.get_scale()) if scaler.is_enabled() else 1.0,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        meta_path,
    )
    return saved


def _restore_full_qat_checkpoint(
    *,
    checkpoint_path: Path,
    student_model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
) -> tuple[StreamCursor, dict[str, Any]]:
    """원자적 체크포인트로부터 마스터 가중치·스케일·옵티마이저·스케줄러·`GradScaler`·RNG·커서를 복원한다."""
    from dq_embedder.checkpoint import (
        apply_master_state_to_training,
        load_checkpoint_for_resume,
    )

    loaded = load_checkpoint_for_resume(checkpoint_path)
    sched_bundle = dict(loaded.scheduler_state)
    cursor = apply_master_state_to_training(
        loaded,
        student_model,
        optimizer,
        scheduler=None,
        should_restore_rng=False,
    )
    if scheduler is not None and isinstance(sched_bundle.get("lr_scheduler"), Mapping):
        lr_sd = dict(sched_bundle["lr_scheduler"])
        if lr_sd:
            scheduler.load_state_dict(copy.deepcopy(lr_sd))
    if (
        scaler is not None
        and bool(scaler.is_enabled())
        and isinstance(sched_bundle.get("grad_scaler"), Mapping)
    ):
        gs_sd = dict(sched_bundle["grad_scaler"])
        if gs_sd:
            scaler.load_state_dict(copy.deepcopy(gs_sd))
    if loaded.rng_state:
        from dq_embedder.checkpoint import restore_rng_state

        restore_rng_state(loaded.rng_state)
    return cursor, sched_bundle


def _measure_four_term_gradient_norms(
    *,
    student_model: Any,
    tokenizer: Any,
    sample_slice: Sequence[JoinedQatSample],
    config: Phase1Config,
    corpus_stats: CorpusScoreStats,
    student_attn_capture: LayerAttentionRelationCapture | None,
    frozen_self_teacher: FrozenSelfTeacher | None,
    lambda_ad: float,
    device: Any,
) -> dict[str, Any]:
    """단일 마이크로배치에서 4개 손실 항별 순수 기울기 L2 노름과 권장 `lambda_ad`(15% 목표)를 측정한다."""
    import torch
    from dq_embedder.loss import (
        align_teacher_scores_zscore,
        build_multi_positive_false_negative_mask,
        compute_attention_relation_kl_loss,
        compute_multi_positive_infonce_loss,
        compute_quarto_loss_from_embeddings,
        compute_sd_kl_loss,
    )

    resolved_device = torch.device(device)
    loss_cfg = config.loss
    max_seq_len = config.training.student_max_seq_length
    amp_dtype = config.runtime.amp_dtype
    trainable_params = [p for p in student_model.parameters() if p.requires_grad]

    q_texts = [s.query_text for s in sample_slice]
    enc_q = _tokenize_right_padded(
        tokenizer,
        q_texts,
        max_seq_length=max_seq_len,
        device=resolved_device,
    )
    q_lengths = enc_q["attention_mask"].to(dtype=torch.float32).sum(dim=-1)

    flat_docs: list[str] = []
    spans: list[tuple[int, int]] = []
    for s in sample_slice:
        st = len(flat_docs)
        flat_docs.extend(s.candidate_texts)
        spans.append((st, len(s.candidate_texts)))

    enc_d = _tokenize_right_padded(
        tokenizer,
        flat_docs,
        max_seq_length=max_seq_len,
        device=resolved_device,
    )

    use_ad = (
        float(lambda_ad) > 0.0
        and frozen_self_teacher is not None
        and student_attn_capture is not None
    )
    teacher_probs: torch.Tensor | None = None
    if use_ad:
        assert frozen_self_teacher is not None
        assert student_attn_capture is not None
        teacher_probs = frozen_self_teacher.extract_attention_probs(
            enc_q["input_ids"],
            enc_q.get("attention_mask"),
        )
        student_attn_capture.arm()

    try:
        q_vecs = _forward_student_cls_hps(
            student_model,
            enc_q,
            device_type=resolved_device.type,
            amp_dtype=amp_dtype,
        )
        ad_unweighted: torch.Tensor | None = None
        if use_ad:
            assert student_attn_capture is not None
            assert teacher_probs is not None
            student_probs = student_attn_capture.pop_attention_probs(
                attention_mask=enc_q.get("attention_mask"),
                should_detach=False,
            )
            ad_unweighted = compute_attention_relation_kl_loss(
                teacher_probs,
                student_probs,
                attention_mask=enc_q.get("attention_mask"),
            )
    finally:
        if student_attn_capture is not None:
            student_attn_capture.clear()

    d_vecs = _forward_student_cls_hps(
        student_model,
        enc_d,
        device_type=resolved_device.type,
        amp_dtype=amp_dtype,
    )

    sd_list: list[torch.Tensor] = []
    nce_list: list[torch.Tensor] = []
    pos_d_list: list[torch.Tensor] = []
    for idx, sample in enumerate(sample_slice):
        st, cnt = spans[idx]
        c_vecs = d_vecs[st : st + cnt]
        s_scores = c_vecs @ q_vecs[idx]
        aligned_t = align_teacher_scores_zscore(
            sample.qwen_scores_fp32.to(device=resolved_device, dtype=torch.float32),
            sample.bge_scores_fp32.to(device=resolved_device, dtype=torch.float32),
            mu_qwen=corpus_stats.mu_qwen,
            sigma_qwen=corpus_stats.sigma_qwen,
            mu_bge=corpus_stats.mu_bge,
            sigma_bge=corpus_stats.sigma_bge,
            qwen_weight=loss_cfg.teacher_qwen_weight,
            bge_weight=loss_cfg.teacher_bge_weight,
            eps=loss_cfg.zscore_eps,
        )
        fn_mask = build_multi_positive_false_negative_mask(
            aligned_t,
            sample.positive_indices,
            margin=loss_cfg.false_negative_margin,
        )
        sd_list.append(compute_sd_kl_loss(aligned_t, s_scores, tau_kd=loss_cfg.tau_kd))
        nce_list.append(
            compute_multi_positive_infonce_loss(
                s_scores,
                fn_mask,
                sample.positive_indices,
                tau_nce=loss_cfg.tau_nce,
            )
        )
        pos_d_list.append(c_vecs[sample.primary_positive_index])

    weighted_sd = float(loss_cfg.weight_sd_kl) * torch.stack(sd_list).mean()
    weighted_nce = float(loss_cfg.weight_mp_nce) * torch.stack(nce_list).mean()
    weighted_quarto = float(loss_cfg.weight_quarto) * compute_quarto_loss_from_embeddings(
        q_vecs,
        torch.stack(pos_d_list, dim=0),
        q_lengths,
        ref_length=loss_cfg.quarto_ref_length,
        min_weight=loss_cfg.quarto_min_weight,
        max_weight=loss_cfg.quarto_max_weight,
    )

    def _grad_l2_norm(scalar_loss: torch.Tensor, *, retain: bool) -> float:
        grads = torch.autograd.grad(
            scalar_loss,
            trainable_params,
            retain_graph=retain,
            allow_unused=True,
        )
        sq_sum = 0.0
        for g in grads:
            if g is not None:
                gf = g.detach().to(dtype=torch.float32)
                sq_sum += float((gf * gf).sum().item())
        return math.sqrt(sq_sum)

    norm_sd = _grad_l2_norm(weighted_sd, retain=True)
    norm_nce = _grad_l2_norm(weighted_nce, retain=True)
    norm_quarto = _grad_l2_norm(weighted_quarto, retain=bool(ad_unweighted is not None))

    unit_norm_ad = 0.0
    weighted_norm_ad = 0.0
    if ad_unweighted is not None:
        unit_norm_ad = _grad_l2_norm(ad_unweighted, retain=False)
        weighted_norm_ad = float(lambda_ad) * unit_norm_ad

    ratio_ad_to_sd = weighted_norm_ad / max(norm_sd, 1.0e-12)
    ratio_quarto_to_nce = norm_quarto / max(norm_nce, 1.0e-12)
    recommended_lambda_ad = (
        (0.15 * norm_sd) / unit_norm_ad if (unit_norm_ad > 1.0e-12 and norm_sd > 0.0) else 0.0
    )

    return {
        "weighted_grad_norm_sd": norm_sd,
        "weighted_grad_norm_mp_nce": norm_nce,
        "weighted_grad_norm_quarto": norm_quarto,
        "weighted_grad_norm_ad": weighted_norm_ad,
        "unit_grad_norm_ad": unit_norm_ad,
        "ratio_grad_ad_to_sd": ratio_ad_to_sd,
        "ratio_grad_quarto_to_nce": ratio_quarto_to_nce,
        "recommended_lambda_ad_for_15pct_band": recommended_lambda_ad,
    }


def _inspect_component_gradient_flow(
    student_model: Any,
    early_layer_cutoff: int,
) -> dict[str, Any]:
    """`word_embeddings`, 초반/후반 선형 가중치, 양자화 `group_scales`의 유한 비영 기울기 흐름을 점검한다."""
    import torch
    from dq_embedder.student_qat import classify_backbone_linear_path

    has_word_emb_grad = False
    has_early_linear_grad = False
    has_late_linear_grad = False
    total_scale_tensors = 0
    nonzero_scale_tensors = 0
    all_grads_finite = True

    num_layers_guess = max(early_layer_cutoff + 1, 128)
    for name, param in student_model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        g_fp32 = param.grad.detach().to(dtype=torch.float32)
        if not bool(torch.isfinite(g_fp32).all()):
            all_grads_finite = False
        grad_abs_sum = float(g_fp32.abs().sum().item())

        if is_quant_scale_parameter_name(name):
            total_scale_tensors += 1
            if grad_abs_sum > 0.0:
                nonzero_scale_tensors += 1
            continue

        if "word_embeddings.weight" in name and grad_abs_sum > 0.0:
            has_word_emb_grad = True
            continue

        if name.endswith(".weight"):
            mod_path = name[: -len(".weight")]
            classified = classify_backbone_linear_path(mod_path, num_layers_guess)
            if classified is not None and grad_abs_sum > 0.0:
                layer_idx, _ = classified
                if layer_idx < early_layer_cutoff:
                    has_early_linear_grad = True
                else:
                    has_late_linear_grad = True

    return {
        "all_gradients_finite": all_grads_finite,
        "has_word_embeddings_grad": has_word_emb_grad,
        "has_early_linear_grad": has_early_linear_grad,
        "has_late_linear_grad": has_late_linear_grad,
        "total_quant_scale_tensors": total_scale_tensors,
        "nonzero_quant_scale_tensors": nonzero_scale_tensors,
    }


def serialize_dryrun_report(report: Phase1CDryRunReport) -> dict[str, Any]:
    return asdict(report)


def serialize_train_summary(summary: Phase1CTrainSummary) -> dict[str, Any]:
    payload = asdict(summary)
    payload["epoch_checkpoint_paths"] = list(summary.epoch_checkpoint_paths)
    return payload


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _release_cuda_cache(resolved_device: Any) -> None:
    """평가·학습 전환 경계에서 미참조 객체와 CUDA 캐시 블록을 회수해 L4 VRAM 단편화를 정리한다."""
    if getattr(resolved_device, "type", None) == "cuda":
        import torch

        gc.collect()
        torch.cuda.empty_cache()


def run_phase1c_dryrun(
    config: Phase1Config,
    *,
    lambda_ad_override: float | None = None,
    report_output_path: str | Path | None = None,
    backbone_factory: Callable[[], Any] | None = None,
    tokenizer_factory: Callable[[], Any] | None = None,
    device: Any = None,
    hf_token: str | None = None,
    max_step0_ndcg_drop: float = 0.15,
) -> Phase1CDryRunReport:
    """10스텝 `GradCache` 드라이런과 6대 합격 게이트를 실행하고 `phase1c_dryrun_report.json`을 원자적 저장한다."""
    import torch
    from dq_embedder.loss import compute_corpus_score_stats

    _seed_everything(config.training.seed)
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    lambda_ad = (
        config.loss.lambda_ad if lambda_ad_override is None else float(lambda_ad_override)
    )
    if lambda_ad < 0.0:
        raise ValueError(f"lambda_ad must be non-negative, got {lambda_ad}")

    if resolved_device.type == "cuda":
        if (
            config.runtime.amp_dtype == "bf16"
            and hasattr(torch.cuda, "is_bf16_supported")
            and not bool(torch.cuda.is_bf16_supported())
        ):
            raise RuntimeError(
                "amp_dtype='bf16' requested, but current CUDA GPU does not support native BF16"
            )
        torch.cuda.synchronize()
        _release_cuda_cache(resolved_device)
        torch.cuda.reset_peak_memory_stats()
        device_name = torch.cuda.get_device_name(resolved_device)
        total_vram_mb = float(
            torch.cuda.get_device_properties(resolved_device).total_memory
        ) / float(1024**2)
        bf16_hw_supported: bool | None = (
            bool(torch.cuda.is_bf16_supported())
            if hasattr(torch.cuda, "is_bf16_supported")
            else None
        )
    else:
        device_name = "cpu"
        total_vram_mb = 0.0
        bf16_hw_supported = None

    overlap_langs = sorted(
        set(config.data.languages) & set(config.data.heldout_eval_languages)
    )
    if overlap_langs:
        raise ValueError(
            f"Heldout evaluation-only languages {overlap_langs} must be disjoint from "
            f"training languages (Fail-Loud per D-011)"
        )

    # 0. 학습 언어 샤드 전역 (mu_Q, sigma_Q, mu_B, sigma_B) 스트리밍 계산 (봉인 언어 제외)
    corpus_stats = compute_corpus_score_stats(
        config.paths.shards_dir,
        extract_manifest_filename=config.teacher_extract.extract_manifest_filename,
        allowed_languages=config.data.languages,
        excluded_languages=config.data.heldout_eval_languages,
    )

    tokenizer = (
        tokenizer_factory()
        if tokenizer_factory is not None
        else load_gte_student_tokenizer(config.model.student_name, hf_token=hf_token)
    )

    def _make_backbone() -> Any:
        if backbone_factory is not None:
            return backbone_factory().to(device=resolved_device)
        return load_gte_student_backbone(
            config.model.student_name,
            torch_dtype=torch.float32,
            attn_implementation=config.runtime.student_attn_implementation,
            device=resolved_device,
            hf_token=hf_token,
        )

    student_model: Any = None
    frozen_teacher: FrozenSelfTeacher | None = None
    student_capture: LayerAttentionRelationCapture | None = None
    optimizer: Any = None
    scheduler: Any = None
    scaler: Any = None

    try:
        student_model = _make_backbone()

        # ---------------- Gate 1: 스텝 0 양자화 무결성 (100질의 미니 dev FP16 원본 vs 0-step QAT) ----------------
        orig_dev_report = evaluate_judged_pool_hps(
            student_model,
            tokenizer,
            prepared_dir=config.paths.prepared_dir,
            languages=config.data.languages,
            model_label="fp16_original_step0",
            eval_batch_size=config.training.eval_batch_size,
            max_seq_length=config.training.student_max_seq_length,
            amp_dtype=config.runtime.amp_dtype,
            device=resolved_device,
            max_total_queries=config.training.dryrun_eval_queries,
            bootstrap_resamples=config.training.bootstrap_resamples,
            bootstrap_seed=config.training.seed,
        )
        _release_cuda_cache(resolved_device)

        # ---------------- Gate 2: 혼합 K-Quant 주입 전수 감사 ----------------
        audit: QuantizationAudit = inject_mixed_kquant_qat(student_model, config)
        if config.training.use_gradient_checkpointing and hasattr(
            student_model, "gradient_checkpointing_enable"
        ):
            enable_qat_gradient_checkpointing(student_model)

        step0_qat_report = evaluate_judged_pool_hps(
            student_model,
            tokenizer,
            prepared_dir=config.paths.prepared_dir,
            languages=config.data.languages,
            model_label="qat_mse_init_step0",
            eval_batch_size=config.training.eval_batch_size,
            max_seq_length=config.training.student_max_seq_length,
            amp_dtype=config.runtime.amp_dtype,
            device=resolved_device,
            max_total_queries=config.training.dryrun_eval_queries,
            baseline_report=orig_dev_report,
            bootstrap_resamples=config.training.bootstrap_resamples,
            bootstrap_seed=config.training.seed,
        )
        _release_cuda_cache(resolved_device)
        step0_ndcg_drop = orig_dev_report.macro_ndcg_at_10 - step0_qat_report.macro_ndcg_at_10
        gate1_passed = math.isfinite(step0_ndcg_drop) and (step0_ndcg_drop <= max_step0_ndcg_drop)
        gate2_passed = (audit.unclassified_linear_count == 0) and (audit.norm_fp32_count > 0)

        frozen_teacher = maybe_create_frozen_self_teacher(
            config,
            lambda_ad_override=lambda_ad,
            backbone_factory=backbone_factory,
            device=resolved_device,
            amp_dtype=config.runtime.amp_dtype,
            attn_implementation=config.runtime.student_attn_implementation,
            hf_token=hf_token,
        )
        student_capture = (
            LayerAttentionRelationCapture(
                student_model,
                layer_index=config.loss.self_teacher_layer_index,
            )
            if frozen_teacher is not None
            else None
        )
        samples_by_lang = load_joined_qat_samples_by_language(config)
        total_corpus_queries = sum(len(v) for v in samples_by_lang.values())
        epoch0_batches = build_epoch_monolingual_batches(
            samples_by_lang,
            effective_batch_size=config.training.effective_batch_size,
            multinomial_alpha=config.data.multinomial_alpha,
            seed=config.training.seed,
            epoch=0,
            forbidden_languages=config.data.heldout_eval_languages,
        )
        if not epoch0_batches:
            raise ValueError("Zero monolingual training batches constructed for dry-run")

        steps_per_epoch = len(epoch0_batches)
        total_planned_cfg_steps = steps_per_epoch * config.training.epochs
        warmup_steps = compute_warmup_steps(total_planned_cfg_steps, config.training.warmup_ratio)

        optimizer = build_four_group_adamw_optimizer(
            student_model,
            lr_linear=config.training.lr_linear,
            lr_embedding=config.training.lr_embedding,
            lr_quant_scale=config.training.lr_quant_scale,
            lr_norm_bias=config.training.lr_norm_bias,
            wd_linear=config.training.wd_linear,
        )
        scheduler = build_cosine_warmup_scheduler(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_planned_cfg_steps,
        )
        scaler = create_grad_scaler(
            amp_dtype=config.runtime.amp_dtype,
            device_type=resolved_device.type,
            init_scale=config.training.grad_scaler_init_scale,
            growth_interval=config.training.grad_scaler_growth_interval,
        )

        # ---------------- Gate 3 사전 측정: 4항 그래디언트 노름 비율 및 권장 lambda_ad ----------------
        probe_slice = epoch0_batches[0].samples[: config.training.micro_batch_size]
        grad_ratio_info = _measure_four_term_gradient_norms(
            student_model=student_model,
            tokenizer=tokenizer,
            sample_slice=probe_slice,
            config=config,
            corpus_stats=corpus_stats,
            student_attn_capture=student_capture,
            frozen_self_teacher=frozen_teacher,
            lambda_ad=lambda_ad,
            device=resolved_device,
        )
        optimizer.zero_grad(set_to_none=True)
        _release_cuda_cache(resolved_device)

        # ---------------- Gate 3 & 4 & 5: 10스텝 본 드라이런 ----------------
        dry_steps = config.training.dry_run_steps
        step_records: list[QatStepMetrics] = []
        flow_checks_first3: list[dict[str, Any]] = []

        if resolved_device.type == "cuda":
            torch.cuda.synchronize()
        loop_started = time.perf_counter()

        for step_idx in range(dry_steps):
            batch = epoch0_batches[step_idx % len(epoch0_batches)]
            metrics = run_gradcache_qat_step(
                student_model=student_model,
                tokenizer=tokenizer,
                batch=batch,
                config=config,
                corpus_stats=corpus_stats,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=resolved_device,
                step_number=step_idx + 1,
                epoch_number=0,
                lambda_ad=lambda_ad,
                student_attn_capture=student_capture,
                frozen_self_teacher=frozen_teacher,
            )
            step_records.append(metrics)
            if step_idx < 3:
                flow_checks_first3.append(
                    _inspect_component_gradient_flow(
                        student_model,
                        config.quantization.early_layer_cutoff,
                    )
                )

        if resolved_device.type == "cuda":
            torch.cuda.synchronize()
        loop_elapsed = max(time.perf_counter() - loop_started, 1.0e-9)

        non_skipped_checks = [
            check
            for check, rec in zip(flow_checks_first3, step_records[: len(flow_checks_first3)])
            if not rec.was_step_skipped
        ]
        has_word_grad_any = any(c["has_word_embeddings_grad"] for c in non_skipped_checks)
        has_early_grad_any = any(c["has_early_linear_grad"] for c in non_skipped_checks)
        has_late_grad_any = any(c["has_late_linear_grad"] for c in non_skipped_checks)
        max_nonzero_scales = max(
            (int(c["nonzero_quant_scale_tensors"]) for c in non_skipped_checks),
            default=0,
        )
        all_non_skipped_finite = bool(non_skipped_checks) and all(
            bool(c["all_gradients_finite"]) for c in non_skipped_checks
        )
        gate3_passed = (
            all_non_skipped_finite
            and has_word_grad_any
            and has_early_grad_any
            and (has_late_grad_any or config.model.num_layers <= config.quantization.early_layer_cutoff)
            and max_nonzero_scales > 0
        )

        skipped_count = sum(1 for m in step_records if m.was_step_skipped)
        final_scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
        has_zero_non_finite = all(
            math.isfinite(m.loss_total)
            and math.isfinite(m.loss_sd_kl)
            and math.isfinite(m.loss_mp_nce)
            and math.isfinite(m.loss_quarto)
            and math.isfinite(m.loss_ad_kl)
            for m in step_records
        )
        scale_above_floor = (not scaler.is_enabled()) or (final_scale >= _GRAD_SCALER_MIN_SAFE_SCALE)
        gate4_passed = has_zero_non_finite and scale_above_floor

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(resolved_device)) / float(1024**2)
            if resolved_device.type == "cuda"
            else 0.0
        )
        vram_headroom_ratio = (
            max(0.0, (total_vram_mb - peak_vram_mb) / total_vram_mb)
            if total_vram_mb > 0.0
            else None
        )
        gate5_passed = (vram_headroom_ratio is None) or (
            vram_headroom_ratio >= _VRAM_HEADROOM_MIN_RATIO
        )

        processed_queries = sum(m.num_queries for m in step_records)
        steps_per_sec = float(dry_steps) / loop_elapsed
        queries_per_sec = float(processed_queries) / loop_elapsed
        est_1epoch_sec = float(steps_per_epoch) / max(steps_per_sec, 1.0e-9)
        est_cfg_epochs_sec = float(total_planned_cfg_steps) / max(steps_per_sec, 1.0e-9)
        est_2epoch_sec = est_1epoch_sec * 2.0
        est_3epoch_sec = est_1epoch_sec * 3.0

        # ---------------- Gate 6: HPS FP32 정합 및 체크포인트 저장->재개 다음 스텝 손실 일치 ----------------
        tmp_root = Path(config.paths.tmp_dir)
        tmp_existed_before = tmp_root.exists()
        probe_ckpt_dir = tmp_root / f"{config.training.checkpoint_prefix}_dryrun_resume_probe"
        probe_ckpt_dir.mkdir(parents=True, exist_ok=True)
        probe_ckpt_path = probe_ckpt_dir / "probe_resume.pt"

        try:
            probe_cursor = StreamCursor(
                step=dry_steps,
                epoch=0,
                shard_id=epoch0_batches[0].shard_numeric_id,
                record_offset=dry_steps % len(epoch0_batches),
            )
            _save_full_qat_checkpoint_atomic(
                checkpoint_path=probe_ckpt_path,
                student_model=student_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                cursor=probe_cursor,
                corpus_stats=corpus_stats,
                skipped_steps=skipped_count,
                lambda_ad=lambda_ad,
            )

            next_batch = epoch0_batches[dry_steps % len(epoch0_batches)]
            ref_next = run_gradcache_qat_step(
                student_model=student_model,
                tokenizer=tokenizer,
                batch=next_batch,
                config=config,
                corpus_stats=corpus_stats,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=resolved_device,
                step_number=dry_steps + 1,
                epoch_number=0,
                lambda_ad=lambda_ad,
                student_attn_capture=student_capture,
                frozen_self_teacher=frozen_teacher,
            )

            restored_cursor, _ = _restore_full_qat_checkpoint(
                checkpoint_path=probe_ckpt_path,
                student_model=student_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
            )
            resumed_next = run_gradcache_qat_step(
                student_model=student_model,
                tokenizer=tokenizer,
                batch=next_batch,
                config=config,
                corpus_stats=corpus_stats,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=resolved_device,
                step_number=dry_steps + 1,
                epoch_number=0,
                lambda_ad=lambda_ad,
                student_attn_capture=student_capture,
                frozen_self_teacher=frozen_teacher,
            )
            resume_loss_diff = abs(resumed_next.loss_total - ref_next.loss_total)
            cursor_matched = restored_cursor == probe_cursor
        finally:
            if probe_ckpt_dir.is_dir():
                shutil.rmtree(probe_ckpt_dir)
            if not tmp_existed_before and tmp_root.is_dir() and not any(tmp_root.iterdir()):
                tmp_root.rmdir()

        hps_is_fp32 = (
            orig_dev_report.scores_dtype == "torch.float32"
            and step0_qat_report.scores_dtype == "torch.float32"
        )
        gate6_passed = hps_is_fp32 and cursor_matched and (resume_loss_diff <= 1.0e-5)

        resolved_report_path = (
            Path(report_output_path)
            if report_output_path is not None
            else (Path(config.storage.logs_dir) / config.runtime.phase1c_dryrun_report_filename)
        )

        report = Phase1CDryRunReport(
            schema_version=PHASE1C_DRYRUN_SCHEMA_VERSION,
            all_gates_passed=bool(
                gate1_passed
                and gate2_passed
                and gate3_passed
                and gate4_passed
                and gate5_passed
                and gate6_passed
            ),
            device_name=device_name,
            amp_dtype=config.runtime.amp_dtype,
            corpus_score_stats={
                "mu_qwen": corpus_stats.mu_qwen,
                "sigma_qwen": corpus_stats.sigma_qwen,
                "mu_bge": corpus_stats.mu_bge,
                "sigma_bge": corpus_stats.sigma_bge,
            },
            gate1_step0_quant_integrity={
                "passed": gate1_passed,
                "fp16_original_macro_ndcg_at_10": orig_dev_report.macro_ndcg_at_10,
                "qat_step0_mse_init_macro_ndcg_at_10": step0_qat_report.macro_ndcg_at_10,
                "macro_ndcg_drop": step0_ndcg_drop,
                "max_allowed_ndcg_drop": max_step0_ndcg_drop,
                "original_eval": serialize_judged_pool_report(orig_dev_report),
                "step0_qat_eval": serialize_judged_pool_report(step0_qat_report),
            },
            gate2_module_mapping_audit={
                "passed": gate2_passed,
                "scheme_module_counts": audit.scheme_module_counts,
                "quantized_linear_count": audit.quantized_linear_count,
                "quantized_embedding_count": audit.quantized_embedding_count,
                "auxiliary_fp32_embedding_count": audit.auxiliary_fp32_embedding_count,
                "norm_fp32_count": audit.norm_fp32_count,
                "unclassified_linear_count": audit.unclassified_linear_count,
            },
            gate3_gradient_flow_and_ratios={
                "passed": gate3_passed,
                "has_word_embeddings_grad": has_word_grad_any,
                "has_early_linear_grad": has_early_grad_any,
                "has_late_linear_grad": has_late_grad_any,
                "max_nonzero_quant_scale_tensors": max_nonzero_scales,
                "total_quant_scale_tensors": (
                    flow_checks_first3[0]["total_quant_scale_tensors"] if flow_checks_first3 else 0
                ),
                "lambda_ad_tested": lambda_ad,
                **grad_ratio_info,
            },
            gate4_fp16_stability={
                "passed": gate4_passed,
                "amp_dtype": config.runtime.amp_dtype,
                "bf16_hardware_supported": bf16_hw_supported,
                "dry_run_steps": dry_steps,
                "has_zero_non_finite": has_zero_non_finite,
                "grad_scaler_enabled": bool(scaler.is_enabled()),
                "final_grad_scaler_scale": final_scale,
                "min_safe_scale": _GRAD_SCALER_MIN_SAFE_SCALE,
                "skipped_steps": skipped_count,
                "did_advance_scheduler_all_steps": all(
                    bool(m.did_advance_scheduler) for m in step_records
                ),
                "max_grad_norm_observed": max((m.grad_norm for m in step_records), default=0.0),
            },
            gate5_vram_and_throughput_budget={
                "passed": gate5_passed,
                "peak_vram_mb": peak_vram_mb,
                "total_vram_mb": total_vram_mb,
                "vram_headroom_ratio": vram_headroom_ratio,
                "min_required_headroom_ratio": _VRAM_HEADROOM_MIN_RATIO,
                "measured_elapsed_sec": loop_elapsed,
                "steps_per_sec": steps_per_sec,
                "queries_per_sec": queries_per_sec,
                "num_training_languages": len(samples_by_lang),
                "per_language_query_counts": {
                    lang: len(items) for lang, items in sorted(samples_by_lang.items())
                },
                "total_corpus_queries": total_corpus_queries,
                "effective_batch_size": config.training.effective_batch_size,
                "micro_batch_size": config.training.micro_batch_size,
                "configured_epochs": config.training.epochs,
                "steps_per_epoch": steps_per_epoch,
                "estimated_1epoch_minutes": est_1epoch_sec / 60.0,
                "estimated_1epoch_hours": est_1epoch_sec / 3600.0,
                "total_planned_configured_steps": total_planned_cfg_steps,
                "estimated_configured_epochs_minutes": est_cfg_epochs_sec / 60.0,
                "estimated_configured_epochs_hours": est_cfg_epochs_sec / 3600.0,
                "total_planned_2epoch_steps": steps_per_epoch * 2,
                "estimated_2epoch_minutes": est_2epoch_sec / 60.0,
                "estimated_2epoch_hours": est_2epoch_sec / 3600.0,
                "total_planned_3epoch_steps": steps_per_epoch * 3,
                "estimated_3epoch_minutes": est_3epoch_sec / 60.0,
                "estimated_3epoch_hours": est_3epoch_sec / 3600.0,
            },
            gate6_hps_and_resume_parity={
                "passed": gate6_passed,
                "eval_scores_dtype": step0_qat_report.scores_dtype,
                "cursor_restored_exact": cursor_matched,
                "reference_next_step_loss": ref_next.loss_total,
                "resumed_next_step_loss": resumed_next.loss_total,
                "abs_next_step_loss_diff": resume_loss_diff,
            },
            step_history=[asdict(m) for m in step_records],
            report_path=str(resolved_report_path),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        save_json_atomic(serialize_dryrun_report(report), resolved_report_path)
        return report
    finally:
        if student_capture is not None:
            student_capture.close()
        if frozen_teacher is not None:
            frozen_teacher.close()
        optimizer = None
        scheduler = None
        scaler = None
        student_capture = None
        frozen_teacher = None
        student_model = None
        gc.collect()
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()


def _merge_multiple_epoch_checkpoints(
    epoch_ckpt_paths: Sequence[Path],
    *,
    output_merged_path: Path,
    schemes: Mapping[str, str] | str,
    config: Phase1Config,
) -> Path:
    """후반 `k`개 에폭 `FP32MasterState`를 등가중(`1/k`) 평균 병합한 뒤 `G=32` MSE 스케일 재보정을 수행한다."""
    from dq_embedder.checkpoint import (
        load_checkpoint_for_resume,
        merge_and_recalibrate_master_states,
        merge_master_states,
        save_checkpoint_atomic,
    )

    if not epoch_ckpt_paths:
        raise ValueError("epoch_ckpt_paths must be non-empty for checkpoint merging")

    loaded_states = [load_checkpoint_for_resume(p) for p in epoch_ckpt_paths]
    if len(loaded_states) == 1:
        only = loaded_states[0]
        recal_single = merge_and_recalibrate_master_states(
            only,
            only,
            alpha=1.0,
            schemes=schemes,
            subblock_size=config.quantization.subblock_size,
            superblock_size=config.quantization.superblock_size,
            num_grid_points=config.quantization.mse_init_grid_points,
            min_ratio=config.quantization.mse_init_min_ratio,
            max_ratio=config.quantization.mse_init_max_ratio,
            min_scale=config.quantization.min_quant_scale,
        )
        return save_checkpoint_atomic(recal_single, output_merged_path)

    # 누적 평균: i번째(0-indexed, 총 count = i + 1) 결합 시 running_weight = i / (i + 1)
    running = loaded_states[0]
    for idx in range(1, len(loaded_states) - 1):
        alpha_running = float(idx) / float(idx + 1)
        running = merge_master_states(running, loaded_states[idx], alpha=alpha_running)

    final_alpha = float(len(loaded_states) - 1) / float(len(loaded_states))
    merged_recalibrated = merge_and_recalibrate_master_states(
        running,
        loaded_states[-1],
        alpha=final_alpha,
        schemes=schemes,
        subblock_size=config.quantization.subblock_size,
        superblock_size=config.quantization.superblock_size,
        num_grid_points=config.quantization.mse_init_grid_points,
        min_ratio=config.quantization.mse_init_min_ratio,
        max_ratio=config.quantization.mse_init_max_ratio,
        min_scale=config.quantization.min_quant_scale,
    )
    return save_checkpoint_atomic(merged_recalibrated, output_merged_path)


def _default_train_progress_log(message: str) -> None:
    print(message, flush=True)


def run_phase1c_qat_training(
    config: Phase1Config,
    *,
    lambda_ad_override: float | None = None,
    epochs_override: int | None = None,
    resume_checkpoint_path: str | Path | None = None,
    auto_resume_latest: bool = True,
    max_steps_override: int | None = None,
    backbone_factory: Callable[[], Any] | None = None,
    tokenizer_factory: Callable[[], Any] | None = None,
    device: Any = None,
    hf_token: str | None = None,
    progress_every_steps: int = 10,
    progress_fn: Callable[[str], None] | None = _default_train_progress_log,
) -> Phase1CTrainSummary:
    """`GradCache` QAT 본 학습, 원자적 체크포인트·재개(`checkpoint_prefix`), 후반 에폭 병합+MSE 재보정을 실행한다."""
    import torch
    from dq_embedder.loss import compute_corpus_score_stats

    started = time.perf_counter()
    _seed_everything(config.training.seed)
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if resolved_device.type == "cuda":
        if (
            config.runtime.amp_dtype == "bf16"
            and hasattr(torch.cuda, "is_bf16_supported")
            and not bool(torch.cuda.is_bf16_supported())
        ):
            raise RuntimeError(
                "amp_dtype='bf16' requested, but current CUDA GPU does not support native BF16"
            )
        torch.cuda.synchronize()
        _release_cuda_cache(resolved_device)

    lambda_ad = (
        config.loss.lambda_ad if lambda_ad_override is None else float(lambda_ad_override)
    )
    if lambda_ad < 0.0:
        raise ValueError(f"lambda_ad must be non-negative, got {lambda_ad}")

    target_epochs = config.training.epochs if epochs_override is None else epochs_override
    if isinstance(target_epochs, bool) or not isinstance(target_epochs, int) or target_epochs <= 0:
        raise ValueError(f"epochs must be a positive integer, got {target_epochs!r}")

    overlap_langs = sorted(
        set(config.data.languages) & set(config.data.heldout_eval_languages)
    )
    if overlap_langs:
        raise ValueError(
            f"Heldout evaluation-only languages {overlap_langs} must be disjoint from "
            f"training languages (Fail-Loud per D-011)"
        )

    checkpoints_dir = Path(config.paths.checkpoints_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ckpt_prefix = config.training.checkpoint_prefix
    latest_ckpt_path = checkpoints_dir / f"{ckpt_prefix}_latest.pt"

    corpus_stats = compute_corpus_score_stats(
        config.paths.shards_dir,
        extract_manifest_filename=config.teacher_extract.extract_manifest_filename,
        allowed_languages=config.data.languages,
        excluded_languages=config.data.heldout_eval_languages,
    )

    tokenizer = (
        tokenizer_factory()
        if tokenizer_factory is not None
        else load_gte_student_tokenizer(config.model.student_name, hf_token=hf_token)
    )
    student_model: Any = None
    frozen_teacher: FrozenSelfTeacher | None = None
    student_capture: LayerAttentionRelationCapture | None = None
    optimizer: Any = None
    scheduler: Any = None
    scaler: Any = None

    try:
        student_model = (
            backbone_factory().to(device=resolved_device)
            if backbone_factory is not None
            else load_gte_student_backbone(
                config.model.student_name,
                torch_dtype=torch.float32,
                attn_implementation=config.runtime.student_attn_implementation,
                device=resolved_device,
                hf_token=hf_token,
            )
        )
        audit = inject_mixed_kquant_qat(student_model, config)
        if config.training.use_gradient_checkpointing and hasattr(
            student_model, "gradient_checkpointing_enable"
        ):
            enable_qat_gradient_checkpointing(student_model)

        frozen_teacher = maybe_create_frozen_self_teacher(
            config,
            lambda_ad_override=lambda_ad,
            backbone_factory=backbone_factory,
            device=resolved_device,
            amp_dtype=config.runtime.amp_dtype,
            attn_implementation=config.runtime.student_attn_implementation,
            hf_token=hf_token,
        )
        student_capture = (
            LayerAttentionRelationCapture(
                student_model,
                layer_index=config.loss.self_teacher_layer_index,
            )
            if frozen_teacher is not None
            else None
        )
        samples_by_lang = load_joined_qat_samples_by_language(config)
        epoch_schedules = [
            build_epoch_monolingual_batches(
                samples_by_lang,
                effective_batch_size=config.training.effective_batch_size,
                multinomial_alpha=config.data.multinomial_alpha,
                seed=config.training.seed,
                epoch=ep,
                forbidden_languages=config.data.heldout_eval_languages,
            )
            for ep in range(target_epochs)
        ]
        total_planned_steps = sum(len(ep_batches) for ep_batches in epoch_schedules)
        if total_planned_steps <= 0:
            raise ValueError("Zero total QAT training steps planned")

        warmup_steps = compute_warmup_steps(total_planned_steps, config.training.warmup_ratio)
        optimizer = build_four_group_adamw_optimizer(
            student_model,
            lr_linear=config.training.lr_linear,
            lr_embedding=config.training.lr_embedding,
            lr_quant_scale=config.training.lr_quant_scale,
            lr_norm_bias=config.training.lr_norm_bias,
            wd_linear=config.training.wd_linear,
        )
        scheduler = build_cosine_warmup_scheduler(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_planned_steps,
        )
        scaler = create_grad_scaler(
            amp_dtype=config.runtime.amp_dtype,
            device_type=resolved_device.type,
            init_scale=config.training.grad_scaler_init_scale,
            growth_interval=config.training.grad_scaler_growth_interval,
        )

        start_epoch = 0
        start_batch_offset = 0
        global_step = 0
        skipped_steps = 0
        resumed_from_step = 0
        last_valid_ckpt: Path | None = None

        candidate_resume = (
            Path(resume_checkpoint_path)
            if resume_checkpoint_path is not None
            else (latest_ckpt_path if (auto_resume_latest and latest_ckpt_path.is_file()) else None)
        )
        if candidate_resume is not None:
            restored_cursor, bundle = _restore_full_qat_checkpoint(
                checkpoint_path=candidate_resume,
                student_model=student_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
            )
            global_step = restored_cursor.step
            resumed_from_step = restored_cursor.step
            start_epoch = restored_cursor.epoch
            start_batch_offset = restored_cursor.record_offset
            skipped_steps = int(bundle.get("skipped_steps", 0))
            last_valid_ckpt = candidate_resume

        epoch_ckpt_paths: list[Path] = []
        for prev_ep in range(start_epoch):
            existing_ep_ckpt = checkpoints_dir / f"{ckpt_prefix}_epoch_{prev_ep + 1}.pt"
            if existing_ep_ckpt.is_file():
                epoch_ckpt_paths.append(existing_ep_ckpt)

        completed_epochs = start_epoch
        reached_step_cap = False

        for ep_idx in range(start_epoch, target_epochs):
            ep_batches = epoch_schedules[ep_idx]
            begin_offset = start_batch_offset if ep_idx == start_epoch else 0

            for batch_idx in range(begin_offset, len(ep_batches)):
                if max_steps_override is not None and global_step >= max_steps_override:
                    reached_step_cap = True
                    break

                batch = ep_batches[batch_idx]
                next_step = global_step + 1
                metrics = run_gradcache_qat_step(
                    student_model=student_model,
                    tokenizer=tokenizer,
                    batch=batch,
                    config=config,
                    corpus_stats=corpus_stats,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    device=resolved_device,
                    step_number=next_step,
                    epoch_number=ep_idx,
                    lambda_ad=lambda_ad,
                    student_attn_capture=student_capture,
                    frozen_self_teacher=frozen_teacher,
                    last_checkpoint_path=last_valid_ckpt,
                )
                global_step = next_step
                if metrics.was_step_skipped:
                    skipped_steps += 1

                if (
                    progress_fn is not None
                    and progress_every_steps > 0
                    and (
                        global_step == 1
                        or (global_step % progress_every_steps) == 0
                        or global_step == total_planned_steps
                    )
                ):
                    elapsed_now = time.perf_counter() - started
                    progress_fn(
                        f"[QAT ep {ep_idx + 1}/{target_epochs} | step {global_step}/{total_planned_steps}] "
                        f"lang={metrics.lang} loss={metrics.loss_total:.4f} "
                        f"(sd={metrics.loss_sd_kl:.4f}, nce={metrics.loss_mp_nce:.4f}, "
                        f"quarto={metrics.loss_quarto:.4f}, ad={metrics.loss_ad_kl:.4f}) "
                        f"gnorm={metrics.grad_norm:.3f} lr={metrics.lr_linear:.2e} "
                        f"elapsed={elapsed_now:.1f}s"
                    )

                is_periodic_save = (global_step % config.training.save_every_steps) == 0
                if is_periodic_save:
                    next_offset = batch_idx + 1
                    next_ep = ep_idx + 1 if next_offset >= len(ep_batches) else ep_idx
                    cursor_now = StreamCursor(
                        step=global_step,
                        epoch=next_ep,
                        shard_id=batch.shard_numeric_id,
                        record_offset=0 if next_offset >= len(ep_batches) else next_offset,
                    )
                    last_valid_ckpt = _save_full_qat_checkpoint_atomic(
                        checkpoint_path=latest_ckpt_path,
                        student_model=student_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        cursor=cursor_now,
                        corpus_stats=corpus_stats,
                        skipped_steps=skipped_steps,
                        lambda_ad=lambda_ad,
                    )

            if reached_step_cap:
                cursor_cap = StreamCursor(
                    step=global_step,
                    epoch=ep_idx,
                    shard_id=ep_batches[min(batch_idx, len(ep_batches) - 1)].shard_numeric_id,
                    record_offset=batch_idx,
                )
                last_valid_ckpt = _save_full_qat_checkpoint_atomic(
                    checkpoint_path=latest_ckpt_path,
                    student_model=student_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    cursor=cursor_cap,
                    corpus_stats=corpus_stats,
                    skipped_steps=skipped_steps,
                    lambda_ad=lambda_ad,
                )
                optimizer.zero_grad(set_to_none=True)
                _release_cuda_cache(resolved_device)
                break

            completed_epochs = ep_idx + 1
            ep_cursor = StreamCursor(
                step=global_step,
                epoch=completed_epochs,
                shard_id=ep_batches[-1].shard_numeric_id,
                record_offset=0,
            )
            ep_ckpt_path = checkpoints_dir / f"{ckpt_prefix}_epoch_{completed_epochs}.pt"
            _save_full_qat_checkpoint_atomic(
                checkpoint_path=ep_ckpt_path,
                student_model=student_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                cursor=ep_cursor,
                corpus_stats=corpus_stats,
                skipped_steps=skipped_steps,
                lambda_ad=lambda_ad,
            )
            last_valid_ckpt = _save_full_qat_checkpoint_atomic(
                checkpoint_path=latest_ckpt_path,
                student_model=student_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                cursor=ep_cursor,
                corpus_stats=corpus_stats,
                skipped_steps=skipped_steps,
                lambda_ad=lambda_ad,
            )
            epoch_ckpt_paths.append(ep_ckpt_path)
            optimizer.zero_grad(set_to_none=True)
            _release_cuda_cache(resolved_device)

        final_scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
        if student_capture is not None:
            student_capture.close()
            student_capture = None
        if frozen_teacher is not None:
            frozen_teacher.close()
            frozen_teacher = None
        optimizer = None
        scheduler = None
        scaler = None
        student_model = None
        _release_cuda_cache(resolved_device)

        merged_path_str: str | None = None
        if epoch_ckpt_paths:
            merge_k = min(config.training.merge_last_k_epochs, len(epoch_ckpt_paths))
            selected_for_merge = epoch_ckpt_paths[-merge_k:]
            merged_dest = checkpoints_dir / f"{ckpt_prefix}_merged_recalibrated.pt"
            _merge_multiple_epoch_checkpoints(
                selected_for_merge,
                output_merged_path=merged_dest,
                schemes=audit.parameter_scheme_map,
                config=config,
            )
            merged_path_str = str(merged_dest)

        summary = Phase1CTrainSummary(
            schema_version=PHASE1C_TRAIN_SCHEMA_VERSION,
            completed_epochs=completed_epochs,
            total_steps=global_step,
            skipped_steps=skipped_steps,
            final_grad_scaler_scale=final_scale,
            lambda_ad_used=lambda_ad,
            corpus_score_stats={
                "mu_qwen": corpus_stats.mu_qwen,
                "sigma_qwen": corpus_stats.sigma_qwen,
                "mu_bge": corpus_stats.mu_bge,
                "sigma_bge": corpus_stats.sigma_bge,
            },
            latest_checkpoint_path=str(latest_ckpt_path),
            epoch_checkpoint_paths=tuple(str(p) for p in epoch_ckpt_paths),
            merged_recalibrated_checkpoint_path=merged_path_str,
            resumed_from_step=resumed_from_step,
            elapsed_sec=time.perf_counter() - started,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        save_json_atomic(
            serialize_train_summary(summary),
            Path(config.storage.logs_dir) / f"{ckpt_prefix}_train_summary.json",
        )
        return summary
    finally:
        if student_capture is not None:
            student_capture.close()
        if frozen_teacher is not None:
            frozen_teacher.close()
        optimizer = None
        scheduler = None
        scaler = None
        student_capture = None
        frozen_teacher = None
        student_model = None
        gc.collect()
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()


run_qat_dryrun = run_phase1c_dryrun
run_qat_training = run_phase1c_qat_training
