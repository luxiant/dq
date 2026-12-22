"""합성 텐서·더미 모듈 기반 Phase 1-B 교사 채점·풀링·2-Pass 순차 추출 CPU 단위 테스트 (네트워크 0회)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dq_embedder.config import Phase1Config, load_phase1_config
from dq_embedder.data import MiraclRecord
from dq_embedder.shard_io import iter_teacher_shard_records
from dq_embedder.teacher_extract import (
    BgeM3HybridScorer,
    Qwen3DenseEncoder,
    SelectedCandidates,
    last_token_pool,
    run_two_pass_extraction,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
PHASE1_CJK_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase1_cjk.toml"


class _WhitespaceIdTokenizer:
    """특수 토큰(`cls=0, pad=1, eos=2, unk=3`)을 갖춘 결정론적 공백 분리 토크나이저."""

    cls_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3
    eos_token: str = "<eos>"
    pad_token: str = "<pad>"

    def __init__(self, vocab: dict[str, int], *, padding_side: str = "right") -> None:
        self.vocab = vocab
        self.padding_side = padding_side

    def __call__(
        self,
        texts: Sequence[str],
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        raw_rows: list[list[int]] = []
        for text in texts:
            body_ids = [self.vocab.get(tok, self.unk_token_id) for tok in text.split()]
            seq = [self.cls_token_id, *body_ids, self.eos_token_id]
            if truncation:
                seq = seq[:max_length]
            raw_rows.append(seq)

        target_len = max(len(row) for row in raw_rows) if padding else len(raw_rows[0])
        padded_ids: list[list[int]] = []
        masks: list[list[int]] = []
        for row in raw_rows:
            pad_count = target_len - len(row)
            if self.padding_side == "left":
                padded_ids.append([self.pad_token_id] * pad_count + row)
                masks.append([0] * pad_count + [1] * len(row))
            else:
                padded_ids.append(row + [self.pad_token_id] * pad_count)
                masks.append([1] * len(row) + [0] * pad_count)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _SyntheticLookupBackbone(nn.Module):
    """토큰 ID와 위치 인덱스로 결정론적 FP16 은닉 상태를 방출하는 합성 백본(HPS 승격 검증용)."""

    def __init__(self, token_table: torch.Tensor, pos_scale: float = 0.05) -> None:
        super().__init__()
        self.register_buffer("token_table", token_table.to(dtype=torch.float32))
        self.pos_scale = pos_scale

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SimpleNamespace:
        _ = attention_mask
        base = self.token_table[input_ids]
        seq_len = input_ids.shape[1]
        pos_offsets = (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.float32)
            .view(1, seq_len, 1)
            * self.pos_scale
        )
        # 반정밀(FP16) 순전파 출력을 모사해 후속 FP32 HPS 승격이 정확히 일어나는지 검증한다.
        hidden_fp16 = (base + pos_offsets).to(dtype=torch.float16)
        return SimpleNamespace(last_hidden_state=hidden_fp16)


def test_last_token_pool_left_and_right_padding_equivalence() -> None:
    torch.manual_seed(7)
    seq_a = torch.randn(2, 8, dtype=torch.float32)
    seq_b = torch.randn(5, 8, dtype=torch.float32)
    seq_c = torch.randn(3, 8, dtype=torch.float32)

    left_hidden = torch.zeros(3, 5, 8, dtype=torch.float32)
    left_hidden[0, 3:, :] = seq_a
    left_hidden[1, :, :] = seq_b
    left_hidden[2, 2:, :] = seq_c
    left_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    right_hidden = torch.zeros(3, 5, 8, dtype=torch.float32)
    right_hidden[0, :2, :] = seq_a
    right_hidden[1, :, :] = seq_b
    right_hidden[2, :3, :] = seq_c
    right_mask = torch.tensor(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )

    pooled_left = last_token_pool(left_hidden, left_mask)
    pooled_right = last_token_pool(right_hidden, right_mask)
    expected = torch.stack([seq_a[-1], seq_b[-1], seq_c[-1]], dim=0)

    assert torch.equal(pooled_left, expected)
    assert torch.equal(pooled_right, expected)

    # 빈 마스크(유효 토큰 0개) 및 비유한 값(NaN) 즉시 차단 확인
    bad_mask = torch.tensor([[1, 1], [0, 0]], dtype=torch.long)
    with pytest.raises(ValueError, match="zero valid tokens"):
        last_token_pool(torch.ones(2, 2, 4), bad_mask)

    nan_hidden = torch.ones(1, 2, 4)
    nan_hidden[0, 1, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        last_token_pool(nan_hidden, torch.ones(1, 2, dtype=torch.long))


def test_bge_m3_hybrid_scorer_fp32_hps_numerical_exactness() -> None:
    vocab = {
        "seoul": 4,
        "capital": 5,
        "korea": 6,
        "busan": 7,
    }
    # 특수 토큰(0:CLS, 1:PAD, 2:EOS, 3:UNK)에 큰 값을 배정해 sparse 마스킹 누락 시 점수가 틀어지게 설계
    token_table = torch.tensor(
        [
            [0.60, -0.20, 0.40, 0.10],  # 0: CLS
            [9.00, 9.00, 9.00, 9.00],   # 1: PAD (제외 대상)
            [5.00, 5.00, 5.00, 5.00],   # 2: EOS (sparse 제외, colbert 포함)
            [8.00, 8.00, 8.00, 8.00],   # 3: UNK (sparse 제외)
            [1.20, 0.40, -0.30, 0.50],  # 4: seoul
            [0.30, 1.10, 0.70, -0.20],  # 5: capital
            [0.50, -0.40, 1.30, 0.60],  # 6: korea
            [-0.70, 0.20, 0.40, 1.00],  # 7: busan
        ],
        dtype=torch.float32,
    )
    tokenizer = _WhitespaceIdTokenizer(vocab, padding_side="right")
    backbone = _SyntheticLookupBackbone(token_table, pos_scale=0.10)

    sparse_linear = nn.Linear(4, 1, bias=True)
    with torch.no_grad():
        sparse_linear.weight.copy_(torch.tensor([[0.50, 0.25, 0.50, -0.25]], dtype=torch.float32))
        sparse_linear.bias.copy_(torch.tensor([-0.10], dtype=torch.float32))

    colbert_linear = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        colbert_linear.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.2, 0.0, 0.0],
                    [0.0, 1.0, 0.2, 0.0],
                    [0.0, 0.0, 1.0, 0.2],
                    [0.2, 0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
            )
        )

    # seoul 토큰을 중복 등장시켜 토큰별 최대(amax) 가중치 집계 규칙을 검증하고, unknown_tok으로 UNK 마스킹을 검증
    query_text = "seoul capital seoul unknown_tok"
    doc_0_text = "seoul korea seoul"
    doc_1_text = "busan unknown_tok capital korea"

    scorer_bs2 = BgeM3HybridScorer(
        backbone=backbone,
        tokenizer=tokenizer,
        sparse_linear=sparse_linear,
        colbert_linear=colbert_linear,
        device="cpu",
        amp_dtype="fp16",
        max_seq_length=32,
        batch_size=2,
        mode_weights=(0.4, 0.2, 0.4),
    )
    scorer_bs1 = BgeM3HybridScorer(
        backbone=backbone,
        tokenizer=tokenizer,
        sparse_linear=sparse_linear,
        colbert_linear=colbert_linear,
        device="cpu",
        amp_dtype="fp16",
        max_seq_length=32,
        batch_size=1,
        mode_weights=(0.4, 0.2, 0.4),
    )

    scores_single = scorer_bs2.score_candidates(query_text, [doc_0_text, doc_1_text])
    assert scores_single.dtype == torch.float32
    assert scores_single.shape == (2,)

    # 패딩 길이가 달라지는 batch_size=1과 batch_size=2의 하이브리드 점수가 완전 일치하는지 확인
    scores_unpadded = scorer_bs1.score_candidates(query_text, [doc_0_text, doc_1_text])
    assert torch.allclose(scores_single, scores_unpadded, atol=1.0e-6)

    # 독립 참조 수식(패딩 없는 단일 시퀀스 기준 직접 계산)과 대조
    def _reference_hybrid_score(q_str: str, d_str: str) -> float:
        q_tok = tokenizer([q_str], padding=False)
        d_tok = tokenizer([d_str], padding=False)
        q_ids = q_tok["input_ids"][0]
        d_ids = d_tok["input_ids"][0]
        q_h = backbone(q_tok["input_ids"], q_tok["attention_mask"]).last_hidden_state[0].float()
        d_h = backbone(d_tok["input_ids"], d_tok["attention_mask"]).last_hidden_state[0].float()

        # 1) Dense CLS
        q_dense = F.normalize(q_h[0], p=2.0, dim=-1)
        d_dense = F.normalize(d_h[0], p=2.0, dim=-1)
        s_dense = float(torch.dot(q_dense, d_dense).item())

        # 2) Sparse (CLS/PAD/EOS/UNK 제외, 토큰 ID별 최대 가중치 내적)
        excluded = {0, 1, 2, 3}
        q_w = torch.relu(sparse_linear(q_h).squeeze(-1))
        d_w = torch.relu(sparse_linear(d_h).squeeze(-1))
        q_lex: dict[int, float] = {}
        for tid, weight in zip(q_ids.tolist(), q_w.tolist()):
            if tid not in excluded and weight > 0.0:
                q_lex[tid] = max(q_lex.get(tid, 0.0), float(weight))
        d_lex: dict[int, float] = {}
        for tid, weight in zip(d_ids.tolist(), d_w.tolist()):
            if tid not in excluded and weight > 0.0:
                d_lex[tid] = max(d_lex.get(tid, 0.0), float(weight))
        s_sparse = sum(q_lex[tid] * d_lex.get(tid, 0.0) for tid in q_lex)

        # 3) ColBERT (CLS 제외 L2 정규화 후 MaxSim 평균)
        q_col = F.normalize(colbert_linear(q_h[1:]), p=2.0, dim=-1)
        d_col = F.normalize(colbert_linear(d_h[1:]), p=2.0, dim=-1)
        max_sims = (q_col @ d_col.transpose(0, 1)).amax(dim=-1)
        s_colbert = float(max_sims.mean().item())

        return 0.4 * s_dense + 0.2 * s_sparse + 0.4 * s_colbert

    ref_0 = _reference_hybrid_score(query_text, doc_0_text)
    ref_1 = _reference_hybrid_score(query_text, doc_1_text)
    expected_tensor = torch.tensor([ref_0, ref_1], dtype=torch.float32)
    assert torch.allclose(scores_single, expected_tensor, atol=1.0e-5)

    # score_candidates_batch 경로도 동일한 값을 반환하는지 확인
    cand_item = SelectedCandidates(
        query_id="q_ref",
        lang="ko",
        query_text=query_text,
        primary_positive_doc_id="d0",
        positive_doc_ids=("d0",),
        candidate_doc_ids=("d0", "d1"),
        candidate_texts=(doc_0_text, doc_1_text),
    )
    batch_scores = scorer_bs2.score_candidates_batch([cand_item])
    assert len(batch_scores) == 1
    assert torch.allclose(batch_scores[0], expected_tensor, atol=1.0e-5)


def test_qwen3_dense_encoder_left_padding_and_hps_output() -> None:
    vocab = {"Instruct:": 4, "seoul": 5, "korea": 6, "busan": 7}
    token_table = torch.randn(10, 16, dtype=torch.float32)
    tokenizer = _WhitespaceIdTokenizer(vocab, padding_side="right")
    backbone = _SyntheticLookupBackbone(token_table, pos_scale=0.02)

    encoder = Qwen3DenseEncoder(
        backbone=backbone,
        tokenizer=tokenizer,
        query_instruction="Given a web search query, retrieve relevant passages that answer the query",
        device="cpu",
        amp_dtype="fp16",
        max_seq_length=64,
        batch_size=2,
    )
    assert tokenizer.padding_side == "left"

    scores_fp32, doc_vecs_fp16 = encoder.extract_candidates(
        "seoul",
        ["seoul korea", "busan"],
    )
    assert scores_fp32.dtype == torch.float32
    assert scores_fp32.shape == (2,)
    assert doc_vecs_fp16.dtype == torch.float16
    assert doc_vecs_fp16.shape == (2, 16)
    norms = torch.linalg.vector_norm(doc_vecs_fp16.float(), ord=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1.0e-3)


def _make_local_phase1_config(tmp_path: Path) -> Phase1Config:
    base = load_phase1_config(PHASE1_CJK_CONFIG_PATH)
    return replace(
        base,
        data=replace(base.data, languages=("ko",), num_shards=2),
        paths=replace(
            base.paths,
            prepared_dir=str(tmp_path / "prep"),
            shards_dir=str(tmp_path / "shards"),
            checkpoints_dir=str(tmp_path / "ckpts"),
            tmp_dir=str(tmp_path / "tmp"),
        ),
        storage=replace(
            base.storage,
            drive_root=str(tmp_path),
            logs_dir=str(tmp_path / "logs"),
        ),
        teacher_extract=replace(base.teacher_extract, shard_size=2),
    )


def test_two_pass_extraction_sequential_lifecycle_roundtrip_and_resume(tmp_path: Path) -> None:
    cfg = _make_local_phase1_config(tmp_path)
    records = [
        MiraclRecord(
            query_id="ko_q1",
            lang="ko",
            query_text="질문 1",
            positive_doc_ids=("d1",),
            negative_doc_ids=("d2",),
            documents={"d1": "정답 1", "d2": "오답 1"},
        ),
        MiraclRecord(
            query_id="ko_q2",
            lang="ko",
            query_text="질문 2",
            positive_doc_ids=("d3",),
            negative_doc_ids=("d4", "d5", "d6"),
            documents={"d3": "정답 2", "d4": "오답 2", "d5": "오답 3", "d6": "오답 4"},
        ),
    ]

    lifecycle_events: list[str] = []
    active_models: set[str] = set()

    class _DummyBge:
        def __init__(self) -> None:
            assert not active_models, f"Concurrent model residency detected: {active_models}"
            active_models.add("bge")
            lifecycle_events.append("bge_loaded")

        def __del__(self) -> None:
            active_models.discard("bge")

        def score_candidates_batch(self, items: Sequence[SelectedCandidates]) -> list[torch.Tensor]:
            assert active_models == {"bge"}
            lifecycle_events.append("bge_scored")
            return [
                torch.linspace(0.9, 0.3, steps=len(item.candidate_doc_ids), dtype=torch.float32)
                for item in items
            ]

    class _DummyQwen:
        def __init__(self) -> None:
            assert not active_models, f"BGE was not unloaded before Qwen load: {active_models}"
            active_models.add("qwen")
            lifecycle_events.append("qwen_loaded")

        def __del__(self) -> None:
            active_models.discard("qwen")

        def extract_candidates_batch(
            self,
            items: Sequence[SelectedCandidates],
        ) -> list[tuple[torch.Tensor, torch.Tensor]]:
            assert active_models == {"qwen"}
            lifecycle_events.append("qwen_extracted")
            outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for item in items:
                k = len(item.candidate_doc_ids)
                q_scores = torch.linspace(0.8, 0.1, steps=k, dtype=torch.float32)
                vecs = F.normalize(torch.ones(k, 32, dtype=torch.float32), p=2.0, dim=-1).to(
                    dtype=torch.float16
                )
                outputs.append((q_scores, vecs))
            return outputs

    def _on_pass1_cleanup() -> None:
        assert "bge" not in active_models, "BGE model must be deleted before Pass 1 cleanup hook"
        lifecycle_events.append("pass1_vram_released")

    report_path = tmp_path / "logs" / "extract_report.json"
    report = run_two_pass_extraction(
        cfg,
        records=records,
        report_output_path=report_path,
        bge_scorer_factory=_DummyBge,
        qwen_encoder_factory=_DummyQwen,
        after_pass1_cleanup_hook=_on_pass1_cleanup,
    )

    assert report.newly_extracted_queries == 2
    assert report.newly_extracted_passages == 6
    assert report.has_zero_non_finite is True
    assert report_path.is_file()
    assert lifecycle_events.index("bge_loaded") < lifecycle_events.index("pass1_vram_released")
    assert lifecycle_events.index("pass1_vram_released") < lifecycle_events.index("qwen_loaded")

    shards_dir = Path(cfg.paths.shards_dir)
    manifest_files = sorted(shards_dir.glob("*.manifest.jsonl"))
    assert len(manifest_files) >= 1

    loaded_records = []
    for m_file in manifest_files:
        s_file = shards_dir / (m_file.name[: -len(".manifest.jsonl")] + ".safetensors")
        loaded_records.extend(iter_teacher_shard_records(m_file, s_file))

    assert len(loaded_records) == 2
    by_qid = {rec.query_id: rec for rec in loaded_records}
    assert len(by_qid["ko_q1"].top_k_doc_ids) == 2
    assert len(by_qid["ko_q2"].top_k_doc_ids) == 4
    assert by_qid["ko_q2"].embeddings_fp16.shape == (4, 32)

    # 재실행 시 완료 샤드가 자동 스킵되어 두 교사 모델이 전혀 로드되지 않는지 확인
    def _forbidden_factory() -> object:
        raise AssertionError("Teacher model should not be loaded when all shards are completed")

    resumed_report = run_two_pass_extraction(
        cfg,
        records=records,
        bge_scorer_factory=_forbidden_factory,  # type: ignore[arg-type]
        qwen_encoder_factory=_forbidden_factory,  # type: ignore[arg-type]
    )
    assert resumed_report.newly_extracted_queries == 0
    assert resumed_report.skipped_queries == 2


def test_two_pass_extraction_fail_loud_on_nan_or_inf(tmp_path: Path) -> None:
    cfg = _make_local_phase1_config(tmp_path)
    records = [
        MiraclRecord("ko_nan", "ko", "질문", ("d1",), ("d2",), {"d1": "문서 1", "d2": "문서 2"})
    ]

    class _NanBge:
        def score_candidates_batch(self, items: Sequence[SelectedCandidates]) -> list[torch.Tensor]:
            _ = items
            return [torch.tensor([0.5, float("nan")], dtype=torch.float32)]

    with pytest.raises(FloatingPointError):
        run_two_pass_extraction(
            cfg,
            records=records,
            bge_scorer_factory=_NanBge,
        )
    assert list(Path(cfg.paths.shards_dir).glob("*.safetensors")) == []

    class _ValidBge:
        def score_candidates_batch(self, items: Sequence[SelectedCandidates]) -> list[torch.Tensor]:
            return [torch.ones(len(item.candidate_doc_ids), dtype=torch.float32) for item in items]

    class _InfQwen:
        def extract_candidates_batch(
            self,
            items: Sequence[SelectedCandidates],
        ) -> list[tuple[torch.Tensor, torch.Tensor]]:
            _ = items
            return [
                (
                    torch.tensor([float("inf"), 0.1], dtype=torch.float32),
                    torch.ones(2, 16, dtype=torch.float16),
                )
            ]

    with pytest.raises(FloatingPointError):
        run_two_pass_extraction(
            cfg,
            records=records,
            bge_scorer_factory=_ValidBge,
            qwen_encoder_factory=_InfQwen,
        )
    assert list(Path(cfg.paths.shards_dir).glob("*.safetensors")) == []
