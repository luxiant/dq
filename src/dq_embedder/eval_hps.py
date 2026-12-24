"""FP32 고정밀 채점(HPS) 검색 평가기 및 표준 라이브러리 전용 순위·신뢰구간 지표 (`D-004`, `D-010`).

로컬 표준 라이브러리 환경에서도 `nDCG@10`, `MRR@10`, Top-K Churn/Retention, Paired Bootstrap CI를
즉시 검증할 수 있도록 최상위 임포트에서는 `torch`, `transformers`, `huggingface_hub`를 절대 로드하지 않는다.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import random
import shutil
import time
from typing import TYPE_CHECKING, Any, TextIO

from dq_embedder.config import Phase1Config, is_allowed_dataset
from dq_embedder.data import MiraclRecord, iter_miracl_records
from dq_embedder.teacher_extract import format_passage_text

if TYPE_CHECKING:
    import torch


# ---------------------------------------------------------------------------
# 1. 표준 라이브러리 전용 순위 지표 및 통계 함수 (외부 의존성 0개)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TopKChurnRetention:
    """기준선 대비 Top-K 집합 변동률(Churn) 및 관련 문서 보존율(Relevant Retention)."""

    k: int
    top_k_churn: float
    overlap_ratio: float
    exact_rank_agreement: float
    relevant_retention: float
    baseline_relevant_hits: int
    candidate_relevant_hits: int
    net_relevant_gain: int
    has_baseline_relevant_hits: bool


@dataclass(frozen=True)
class PairedBootstrapResult:
    """질의별 쌍대 부트스트랩(Paired Bootstrap) 95% 신뢰구간 및 개선 귀속 판정."""

    num_queries: int
    num_resamples: int
    seed: int
    confidence_level: float
    baseline_mean: float
    candidate_mean: float
    mean_diff: float
    ci_lower: float
    ci_upper: float
    is_statistically_improved: bool
    is_statistically_degraded: bool
    attribution: str


def _validate_positive_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"Cutoff k must be a positive integer, got {k!r}")
    return k


def compute_ndcg_at_k(
    relevances: Sequence[int | float],
    k: int = 10,
    *,
    total_relevant: int | None = None,
) -> float:
    """순위별 관련도 시퀀스에 대해 표준 TREC `nDCG@k` (`(2^rel - 1) / log2(rank + 1)`)를 계산한다."""
    _validate_positive_k(k)
    if total_relevant is not None and (
        isinstance(total_relevant, bool) or not isinstance(total_relevant, int) or total_relevant < 0
    ):
        raise ValueError(f"total_relevant must be a non-negative int or None, got {total_relevant!r}")

    parsed_rels: list[float] = []
    for rel in relevances:
        if isinstance(rel, bool) or not isinstance(rel, (int, float)):
            raise ValueError(f"Relevance score must be numeric, got {rel!r}")
        rel_f = float(rel)
        if not math.isfinite(rel_f) or rel_f < 0.0:
            raise ValueError(f"Relevance score must be non-negative finite float, got {rel!r}")
        parsed_rels.append(rel_f)

    if not parsed_rels and (total_relevant is None or total_relevant == 0):
        return 0.0

    dcg = 0.0
    for idx, rel_f in enumerate(parsed_rels[:k]):
        if rel_f > 0.0:
            dcg += (math.pow(2.0, rel_f) - 1.0) / math.log2(float(idx) + 2.0)

    ideal_pool = sorted(parsed_rels, reverse=True)
    if total_relevant is not None:
        positive_in_pool = sum(1 for r in ideal_pool if r > 0.0)
        if total_relevant > positive_in_pool:
            missing_positives = total_relevant - positive_in_pool
            ideal_pool = sorted(
                [r for r in ideal_pool if r > 0.0] + ([1.0] * missing_positives),
                reverse=True,
            )

    idcg = 0.0
    for idx, rel_f in enumerate(ideal_pool[:k]):
        if rel_f > 0.0:
            idcg += (math.pow(2.0, rel_f) - 1.0) / math.log2(float(idx) + 2.0)

    if idcg <= 0.0:
        return 0.0
    return min(1.0, max(0.0, dcg / idcg))


def compute_mrr_at_k(
    relevances: Sequence[int | float],
    k: int = 10,
) -> float:
    """순위 `1..k` 내 첫 관련 문서(`rel > 0`)의 역순위 `MRR@k`를 반환한다."""
    _validate_positive_k(k)
    for idx, rel in enumerate(relevances[:k]):
        if isinstance(rel, bool) or not isinstance(rel, (int, float)):
            raise ValueError(f"Relevance score must be numeric, got {rel!r}")
        rel_f = float(rel)
        if not math.isfinite(rel_f) or rel_f < 0.0:
            raise ValueError(f"Relevance score must be non-negative finite float, got {rel!r}")
        if rel_f > 0.0:
            return 1.0 / float(idx + 1)
    return 0.0


def compute_top_k_churn_and_retention(
    baseline_top_ids: Sequence[str],
    candidate_top_ids: Sequence[str],
    relevant_doc_ids: Iterable[str],
    k: int = 10,
) -> TopKChurnRetention:
    """기준선 상위 `k`개 문서 집합과 후보 모델 상위 `k`개 문서 집합의 변동률 및 정답 보존율을 산출한다."""
    _validate_positive_k(k)
    base_slice = tuple(str(doc_id) for doc_id in baseline_top_ids[:k])
    cand_slice = tuple(str(doc_id) for doc_id in candidate_top_ids[:k])
    if len(set(base_slice)) != len(base_slice) or len(set(cand_slice)) != len(cand_slice):
        raise ValueError("Ranked top-k document ID lists must not contain duplicate IDs")

    base_set = frozenset(base_slice)
    cand_set = frozenset(cand_slice)
    rel_set = frozenset(str(doc_id) for doc_id in relevant_doc_ids)

    if not base_set and not cand_set:
        overlap_ratio = 1.0
        exact_agreement = 1.0
    else:
        denom = float(max(len(base_set), len(cand_set)))
        overlap_ratio = float(len(base_set & cand_set)) / denom
        pair_denom = float(max(len(base_slice), len(cand_slice)))
        exact_matches = sum(1 for a, b in zip(base_slice, cand_slice) if a == b)
        exact_agreement = float(exact_matches) / pair_denom

    top_k_churn = max(0.0, min(1.0, 1.0 - overlap_ratio))
    base_rel_hits = base_set & rel_set
    cand_rel_hits = cand_set & rel_set
    has_base_hits = len(base_rel_hits) > 0
    if not has_base_hits:
        retention = 1.0
    else:
        retention = float(len(base_rel_hits & cand_set)) / float(len(base_rel_hits))

    return TopKChurnRetention(
        k=k,
        top_k_churn=top_k_churn,
        overlap_ratio=overlap_ratio,
        exact_rank_agreement=exact_agreement,
        relevant_retention=retention,
        baseline_relevant_hits=len(base_rel_hits),
        candidate_relevant_hits=len(cand_rel_hits),
        net_relevant_gain=len(cand_rel_hits) - len(base_rel_hits),
        has_baseline_relevant_hits=has_base_hits,
    )


def compute_paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    num_resamples: int = 1000,
    seed: int = 42,
    *,
    confidence_level: float = 0.95,
) -> PairedBootstrapResult:
    """결정론적 시드 기반 Paired Bootstrap으로 `candidate - baseline` 평균 차이의 신뢰구간을 추정한다."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError(
            f"Paired bootstrap score lengths must match: {len(baseline_scores)} vs {len(candidate_scores)}"
        )
    num_queries = len(baseline_scores)
    if num_queries == 0:
        raise ValueError("Paired bootstrap requires at least 1 query score")
    if isinstance(num_resamples, bool) or not isinstance(num_resamples, int) or num_resamples <= 0:
        raise ValueError(f"num_resamples must be a positive integer, got {num_resamples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if confidence_level <= 0.0 or confidence_level >= 1.0:
        raise ValueError(f"confidence_level must be in (0.0, 1.0), got {confidence_level}")

    base_f: list[float] = []
    cand_f: list[float] = []
    diffs: list[float] = []
    for b_val, c_val in zip(baseline_scores, candidate_scores):
        if isinstance(b_val, bool) or isinstance(c_val, bool):
            raise ValueError("Bootstrap scores must be float, not bool")
        bf = float(b_val)
        cf = float(c_val)
        if not math.isfinite(bf) or not math.isfinite(cf):
            raise ValueError("Bootstrap scores must be finite")
        base_f.append(bf)
        cand_f.append(cf)
        diffs.append(cf - bf)

    baseline_mean = sum(base_f) / float(num_queries)
    candidate_mean = sum(cand_f) / float(num_queries)
    mean_diff = sum(diffs) / float(num_queries)

    rng = random.Random(seed)
    resampled_means: list[float] = []
    inv_n = 1.0 / float(num_queries)
    for _ in range(num_resamples):
        sample_sum = 0.0
        for _ in range(num_queries):
            sample_sum += diffs[rng.randrange(num_queries)]
        resampled_means.append(sample_sum * inv_n)

    resampled_means.sort()
    alpha = 1.0 - confidence_level
    lower_idx = max(0, min(num_resamples - 1, int(math.floor((alpha * 0.5) * num_resamples))))
    upper_idx = max(
        0,
        min(num_resamples - 1, int(math.ceil((1.0 - alpha * 0.5) * num_resamples)) - 1),
    )
    ci_lower = resampled_means[lower_idx]
    ci_upper = resampled_means[upper_idx]

    is_improved = ci_lower > 0.0
    is_degraded = ci_upper < 0.0
    if is_improved:
        attribution = "statistically_significant_improvement"
    elif is_degraded:
        attribution = "statistically_significant_degradation"
    else:
        attribution = "statistically_indistinguishable"

    return PairedBootstrapResult(
        num_queries=num_queries,
        num_resamples=num_resamples,
        seed=seed,
        confidence_level=confidence_level,
        baseline_mean=baseline_mean,
        candidate_mean=candidate_mean,
        mean_diff=mean_diff,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        is_statistically_improved=is_improved,
        is_statistically_degraded=is_degraded,
        attribution=attribution,
    )


# ---------------------------------------------------------------------------
# 2. PyTorch FP32 HPS 평가기 (지연 임포트 — Judged-Pool 및 ko Full-Corpus)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LanguageJudgedEvalMetrics:
    """단일 언어 Judged-Pool FP32 HPS 평가 결과."""

    lang: str
    num_queries: int
    ndcg_at_10: float
    mrr_at_10: float
    per_query_ndcg: tuple[float, ...]
    per_query_mrr: tuple[float, ...]
    query_ids: tuple[str, ...]
    top_10_doc_ids_by_query: Mapping[str, tuple[str, ...]]
    mean_top_10_churn: float | None = None
    mean_relevant_retention: float | None = None
    ndcg_bootstrap_vs_baseline: PairedBootstrapResult | None = None


@dataclass(frozen=True)
class JudgedPoolEvalReport:
    """다국어(`seen_languages` + 봉인 `heldout_eval_languages`) Judged-Pool FP32 HPS 종합 평가 리포트."""

    model_label: str
    scores_dtype: str
    eval_batch_size: int
    total_queries: int
    macro_ndcg_at_10: float
    macro_mrr_at_10: float
    per_language: Mapping[str, LanguageJudgedEvalMetrics]
    overall_ndcg_bootstrap_vs_baseline: PairedBootstrapResult | None = None
    seen_languages: tuple[str, ...] = ()
    heldout_eval_languages: tuple[str, ...] = ()
    seen_total_queries: int = 0
    seen_macro_ndcg_at_10: float | None = None
    seen_macro_mrr_at_10: float | None = None
    seen_ndcg_bootstrap_vs_baseline: PairedBootstrapResult | None = None
    heldout_total_queries: int = 0
    heldout_macro_ndcg_at_10: float | None = None
    heldout_macro_mrr_at_10: float | None = None
    heldout_ndcg_bootstrap_vs_baseline: PairedBootstrapResult | None = None


@dataclass(frozen=True)
class FullCorpusEvalReport:
    """최종 Go/No-Go `ko` 전수 코퍼스 스트리밍 Top-100 FP32 HPS 평가 리포트."""

    model_label: str
    lang: str
    scores_dtype: str
    num_queries: int
    total_streamed_docs: int
    top_k_depth: int
    ndcg_at_10: float
    mrr_at_10: float
    per_query_ndcg: tuple[float, ...]
    per_query_mrr: tuple[float, ...]
    query_ids: tuple[str, ...]
    top_10_doc_ids_by_query: Mapping[str, tuple[str, ...]]
    ndcg_bootstrap_vs_baseline: PairedBootstrapResult | None = None


def serialize_judged_pool_report(report: JudgedPoolEvalReport) -> dict[str, Any]:
    """`JudgedPoolEvalReport`를 JSON 직렬화 가능한 딕셔너리(불필요한 대량 ID 목록 요약 포함)로 변환한다."""
    per_lang_summary: dict[str, Any] = {}
    for lang, metrics in report.per_language.items():
        per_lang_summary[lang] = {
            "lang": metrics.lang,
            "num_queries": metrics.num_queries,
            "ndcg_at_10": metrics.ndcg_at_10,
            "mrr_at_10": metrics.mrr_at_10,
            "mean_top_10_churn": metrics.mean_top_10_churn,
            "mean_relevant_retention": metrics.mean_relevant_retention,
            "ndcg_bootstrap_vs_baseline": (
                asdict(metrics.ndcg_bootstrap_vs_baseline)
                if metrics.ndcg_bootstrap_vs_baseline is not None
                else None
            ),
        }
    return {
        "model_label": report.model_label,
        "scores_dtype": report.scores_dtype,
        "eval_batch_size": report.eval_batch_size,
        "total_queries": report.total_queries,
        "macro_ndcg_at_10": report.macro_ndcg_at_10,
        "macro_mrr_at_10": report.macro_mrr_at_10,
        "seen_languages": list(report.seen_languages),
        "heldout_eval_languages": list(report.heldout_eval_languages),
        "seen_total_queries": report.seen_total_queries,
        "seen_macro_ndcg_at_10": report.seen_macro_ndcg_at_10,
        "seen_macro_mrr_at_10": report.seen_macro_mrr_at_10,
        "seen_ndcg_bootstrap_vs_baseline": (
            asdict(report.seen_ndcg_bootstrap_vs_baseline)
            if report.seen_ndcg_bootstrap_vs_baseline is not None
            else None
        ),
        "heldout_total_queries": report.heldout_total_queries,
        "heldout_macro_ndcg_at_10": report.heldout_macro_ndcg_at_10,
        "heldout_macro_mrr_at_10": report.heldout_macro_mrr_at_10,
        "heldout_ndcg_bootstrap_vs_baseline": (
            asdict(report.heldout_ndcg_bootstrap_vs_baseline)
            if report.heldout_ndcg_bootstrap_vs_baseline is not None
            else None
        ),
        "seen_summary": {
            "languages": list(report.seen_languages),
            "total_queries": report.seen_total_queries,
            "macro_ndcg_at_10": report.seen_macro_ndcg_at_10,
            "macro_mrr_at_10": report.seen_macro_mrr_at_10,
            "ndcg_bootstrap_vs_baseline": (
                asdict(report.seen_ndcg_bootstrap_vs_baseline)
                if report.seen_ndcg_bootstrap_vs_baseline is not None
                else None
            ),
        },
        "heldout_summary": {
            "languages": list(report.heldout_eval_languages),
            "total_queries": report.heldout_total_queries,
            "macro_ndcg_at_10": report.heldout_macro_ndcg_at_10,
            "macro_mrr_at_10": report.heldout_macro_mrr_at_10,
            "ndcg_bootstrap_vs_baseline": (
                asdict(report.heldout_ndcg_bootstrap_vs_baseline)
                if report.heldout_ndcg_bootstrap_vs_baseline is not None
                else None
            ),
        },
        "per_language": per_lang_summary,
        "overall_ndcg_bootstrap_vs_baseline": (
            asdict(report.overall_ndcg_bootstrap_vs_baseline)
            if report.overall_ndcg_bootstrap_vs_baseline is not None
            else None
        ),
    }


def serialize_full_corpus_report(report: FullCorpusEvalReport) -> dict[str, Any]:
    return {
        "model_label": report.model_label,
        "lang": report.lang,
        "scores_dtype": report.scores_dtype,
        "num_queries": report.num_queries,
        "total_streamed_docs": report.total_streamed_docs,
        "top_k_depth": report.top_k_depth,
        "ndcg_at_10": report.ndcg_at_10,
        "mrr_at_10": report.mrr_at_10,
        "ndcg_bootstrap_vs_baseline": (
            asdict(report.ndcg_bootstrap_vs_baseline)
            if report.ndcg_bootstrap_vs_baseline is not None
            else None
        ),
    }


def _serialize_full_corpus_checkpoint_entry(report: FullCorpusEvalReport) -> dict[str, Any]:
    return {
        "model_label": report.model_label,
        "lang": report.lang,
        "scores_dtype": report.scores_dtype,
        "num_queries": report.num_queries,
        "total_streamed_docs": report.total_streamed_docs,
        "top_k_depth": report.top_k_depth,
        "ndcg_at_10": report.ndcg_at_10,
        "mrr_at_10": report.mrr_at_10,
        "per_query_ndcg": list(report.per_query_ndcg),
        "per_query_mrr": list(report.per_query_mrr),
        "query_ids": list(report.query_ids),
        "top_10_doc_ids_by_query": {
            qid: list(doc_ids) for qid, doc_ids in report.top_10_doc_ids_by_query.items()
        },
        "ndcg_bootstrap_vs_baseline": (
            asdict(report.ndcg_bootstrap_vs_baseline)
            if report.ndcg_bootstrap_vs_baseline is not None
            else None
        ),
    }


def _deserialize_full_corpus_checkpoint_entry(payload: Mapping[str, Any]) -> FullCorpusEvalReport:
    raw_boot = payload.get("ndcg_bootstrap_vs_baseline")
    boot: PairedBootstrapResult | None = None
    if isinstance(raw_boot, Mapping):
        boot = PairedBootstrapResult(
            num_queries=int(raw_boot["num_queries"]),
            num_resamples=int(raw_boot["num_resamples"]),
            seed=int(raw_boot["seed"]),
            confidence_level=float(raw_boot["confidence_level"]),
            baseline_mean=float(raw_boot["baseline_mean"]),
            candidate_mean=float(raw_boot["candidate_mean"]),
            mean_diff=float(raw_boot["mean_diff"]),
            ci_lower=float(raw_boot["ci_lower"]),
            ci_upper=float(raw_boot["ci_upper"]),
            is_statistically_improved=bool(raw_boot["is_statistically_improved"]),
            is_statistically_degraded=bool(raw_boot["is_statistically_degraded"]),
            attribution=str(raw_boot["attribution"]),
        )
    raw_top10 = payload.get("top_10_doc_ids_by_query", {})
    top10_map: dict[str, tuple[str, ...]] = {}
    if isinstance(raw_top10, Mapping):
        for qid, doc_list in raw_top10.items():
            if isinstance(doc_list, Sequence) and not isinstance(doc_list, (str, bytes)):
                top10_map[str(qid)] = tuple(str(d) for d in doc_list)

    raw_qids = payload.get("query_ids", [])
    raw_ndcg = payload.get("per_query_ndcg", [])
    raw_mrr = payload.get("per_query_mrr", [])
    return FullCorpusEvalReport(
        model_label=str(payload["model_label"]),
        lang=str(payload["lang"]),
        scores_dtype=str(payload["scores_dtype"]),
        num_queries=int(payload["num_queries"]),
        total_streamed_docs=int(payload["total_streamed_docs"]),
        top_k_depth=int(payload["top_k_depth"]),
        ndcg_at_10=float(payload["ndcg_at_10"]),
        mrr_at_10=float(payload["mrr_at_10"]),
        per_query_ndcg=tuple(float(x) for x in raw_ndcg),
        per_query_mrr=tuple(float(x) for x in raw_mrr),
        query_ids=tuple(str(x) for x in raw_qids),
        top_10_doc_ids_by_query=top10_map,
        ndcg_bootstrap_vs_baseline=boot,
    )


def encode_texts_student_hps(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 32,
    max_seq_length: int = 512,
    amp_dtype: str = "fp16",
    sort_by_length: bool = False,
    keep_on_device: bool = False,
    device: Any = None,
) -> torch.Tensor:
    """고정 평가 배치 크기로 텍스트를 인코딩하고 위치 `0` `[CLS]` 표현을 FP32 HPS 정규화해 반환한다."""
    import torch
    from dq_embedder.quant import cached_eval_quantization
    from dq_embedder.student_qat import extract_student_cls_embeddings_hps

    if not texts:
        raise ValueError("texts must be non-empty for student HPS encoding")
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    if isinstance(max_seq_length, bool) or max_seq_length <= 1:
        raise ValueError(f"max_seq_length must be > 1, got {max_seq_length!r}")

    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError("Student evaluation requires tokenizer.padding_side == 'right' (D-010)")

    if device is not None:
        resolved_device = torch.device(device)
    else:
        first_param = next(model.parameters(), None)
        resolved_device = first_param.device if first_param is not None else torch.device("cpu")

    if sort_by_length and len(texts) > 1:
        sorted_order = sorted(range(len(texts)), key=lambda idx: (len(texts[idx]), idx))
        ordered_texts = [texts[idx] for idx in sorted_order]
        inverse_order = [0] * len(texts)
        for sorted_pos, orig_idx in enumerate(sorted_order):
            inverse_order[orig_idx] = sorted_pos
    else:
        ordered_texts = list(texts)
        inverse_order = None

    was_training = bool(getattr(model, "training", False))
    model.eval()
    use_cuda_amp = resolved_device.type == "cuda" and amp_dtype in {"fp16", "bf16"}
    ac_dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16
    target_out_device = resolved_device if keep_on_device else torch.device("cpu")

    chunks: list[torch.Tensor] = []
    try:
        with cached_eval_quantization(model), torch.inference_mode():
            for start in range(0, len(ordered_texts), batch_size):
                batch_texts = ordered_texts[start : start + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_seq_length,
                    return_tensors="pt",
                )
                model_inputs = {
                    k: (v.to(resolved_device) if isinstance(v, torch.Tensor) else v)
                    for k, v in encoded.items()
                }
                if use_cuda_amp:
                    with torch.autocast(device_type="cuda", dtype=ac_dtype):
                        outputs = model(**model_inputs)
                else:
                    outputs = model(**model_inputs)
                cls_fp32 = extract_student_cls_embeddings_hps(outputs)
                assert cls_fp32.dtype == torch.float32
                chunks.append(cls_fp32.detach().to(device=target_out_device, dtype=torch.float32))
    finally:
        if was_training:
            model.train()

    merged = torch.cat(chunks, dim=0)
    if inverse_order is not None:
        inv_idx_tensor = torch.tensor(inverse_order, dtype=torch.long, device=merged.device)
        merged = merged.index_select(0, inv_idx_tensor)
    assert merged.dtype == torch.float32
    return merged


def _load_dev_records_by_language(
    prepared_dir: str | Path,
    languages: Sequence[str],
    *,
    max_total_queries: int | None = None,
    max_corrupt_row_ratio: float = 0.01,
) -> dict[str, list[MiraclRecord]]:
    resolved_dir = Path(prepared_dir)
    if max_total_queries is not None and (isinstance(max_total_queries, bool) or max_total_queries <= 0):
        raise ValueError(f"max_total_queries must be positive or None, got {max_total_queries!r}")

    if max_total_queries is None:
        by_lang: dict[str, list[MiraclRecord]] = {}
        for lang in languages:
            dev_path = resolved_dir / f"dev_{lang}.jsonl"
            records = list(iter_miracl_records(dev_path, max_corrupt_row_ratio=max_corrupt_row_ratio))
            if not records:
                raise ValueError(f"Empty dev split at {dev_path}")
            by_lang[lang] = records
        return by_lang

    streams = deque(
        (
            lang,
            iter_miracl_records(
                resolved_dir / f"dev_{lang}.jsonl",
                max_corrupt_row_ratio=max_corrupt_row_ratio,
            ),
        )
        for lang in languages
    )
    sampled: dict[str, list[MiraclRecord]] = {lang: [] for lang in languages}
    count = 0
    while streams and count < max_total_queries:
        lang, stream = streams.popleft()
        try:
            rec = next(stream)
        except StopIteration:
            continue
        sampled[lang].append(rec)
        count += 1
        streams.append((lang, stream))

    return {lang: recs for lang, recs in sampled.items() if recs}


def evaluate_judged_pool_hps(
    model: Any,
    tokenizer: Any,
    *,
    prepared_dir: str | Path | None = None,
    languages: Sequence[str] = ("ko", "ja", "zh"),
    heldout_eval_languages: Sequence[str] = (),
    records_by_lang: Mapping[str, Sequence[MiraclRecord]] | None = None,
    model_label: str = "student",
    eval_batch_size: int = 32,
    max_seq_length: int = 512,
    amp_dtype: str = "fp16",
    device: Any = None,
    max_total_queries: int | None = None,
    baseline_report: JudgedPoolEvalReport | None = None,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> JudgedPoolEvalReport:
    """`dev` Judged-Pool(`seen_languages` + `heldout_eval_languages`)을 고정 배치 FP32 HPS에서 평가하고 분리 집계한다."""
    import torch
    from dq_embedder.quant import cached_eval_quantization

    overlap_langs = sorted(set(languages) & set(heldout_eval_languages))
    if overlap_langs:
        raise ValueError(
            f"languages and heldout_eval_languages must be disjoint in Judged-Pool evaluation "
            f"(Fail-Loud per D-011), overlap: {overlap_langs}"
        )

    combined_eval_languages = tuple(languages) + tuple(heldout_eval_languages)
    if records_by_lang is not None:
        resolved_records: Mapping[str, Sequence[MiraclRecord]] = records_by_lang
    else:
        if prepared_dir is None:
            raise ValueError("Either prepared_dir or records_by_lang must be provided")
        resolved_records = _load_dev_records_by_language(
            prepared_dir,
            combined_eval_languages,
            max_total_queries=max_total_queries,
        )

    if not resolved_records:
        raise ValueError("No dev records available for Judged-Pool HPS evaluation")

    seen_set = frozenset(languages)
    heldout_set = frozenset(heldout_eval_languages)

    per_lang_metrics: dict[str, LanguageJudgedEvalMetrics] = {}
    all_base_ndcgs: list[float] = []
    all_cand_ndcgs: list[float] = []
    seen_base_ndcgs: list[float] = []
    seen_cand_ndcgs: list[float] = []
    heldout_base_ndcgs: list[float] = []
    heldout_cand_ndcgs: list[float] = []
    observed_dtype_str = "torch.float32"

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with cached_eval_quantization(model):
            for lang in combined_eval_languages:
                if lang not in resolved_records or not resolved_records[lang]:
                    continue
                lang_records = list(resolved_records[lang])
                for rec in lang_records:
                    if not is_allowed_dataset(rec.dataset):
                        raise ValueError(f"Disallowed dataset in dev evaluation: {rec.dataset!r}")

                flat_texts: list[str] = []
                query_meta: list[tuple[str, int, tuple[str, ...], frozenset[str]]] = []

                for rec in lang_records:
                    pos_ids = [doc_id for doc_id in rec.positive_doc_ids if doc_id in rec.documents]
                    if not pos_ids:
                        raise ValueError(
                            f"Dev query {rec.query_id!r} has zero resolved positive documents"
                        )
                    pos_set = frozenset(pos_ids)
                    neg_ids = [
                        doc_id
                        for doc_id in rec.negative_doc_ids
                        if doc_id in rec.documents and doc_id not in pos_set
                    ]
                    cand_ids = tuple(dict.fromkeys(pos_ids + neg_ids))
                    q_idx = len(flat_texts)
                    flat_texts.append(rec.query_text.strip())
                    for doc_id in cand_ids:
                        flat_texts.append(rec.documents[doc_id].strip())
                    query_meta.append((rec.query_id, q_idx, cand_ids, pos_set))

                all_vecs_fp32 = encode_texts_student_hps(
                    model,
                    tokenizer,
                    flat_texts,
                    batch_size=eval_batch_size,
                    max_seq_length=max_seq_length,
                    amp_dtype=amp_dtype,
                    device=device,
                )
                assert all_vecs_fp32.dtype == torch.float32

                ndcgs: list[float] = []
                mrrs: list[float] = []
                qids: list[str] = []
                top10_map: dict[str, tuple[str, ...]] = {}

                for query_id, q_idx, cand_ids, pos_set in query_meta:
                    num_cands = len(cand_ids)
                    q_vec = all_vecs_fp32[q_idx]
                    d_vecs = all_vecs_fp32[q_idx + 1 : q_idx + 1 + num_cands]
                    scores = d_vecs @ q_vec
                    assert scores.dtype == torch.float32
                    if not bool(torch.isfinite(scores).all()):
                        raise FloatingPointError(
                            f"Non-finite HPS similarity score on query {query_id!r}"
                        )
                    observed_dtype_str = str(scores.dtype)

                    # 결정론적 동점 처리를 위해 (-score, original_idx) 순으로 정렬한다.
                    score_list = scores.tolist()
                    ranked_indices = sorted(
                        range(num_cands),
                        key=lambda idx: (-float(score_list[idx]), idx),
                    )
                    ranked_doc_ids = [cand_ids[idx] for idx in ranked_indices]
                    ranked_rels = [1 if doc_id in pos_set else 0 for doc_id in ranked_doc_ids]

                    ndcgs.append(
                        compute_ndcg_at_k(ranked_rels, k=10, total_relevant=len(pos_set))
                    )
                    mrrs.append(compute_mrr_at_k(ranked_rels, k=10))
                    qids.append(query_id)
                    top10_map[query_id] = tuple(ranked_doc_ids[:10])

                mean_churn: float | None = None
                mean_retention: float | None = None
                lang_bootstrap: PairedBootstrapResult | None = None

                if baseline_report is not None and lang in baseline_report.per_language:
                    base_lang = baseline_report.per_language[lang]
                    if base_lang.query_ids != tuple(qids):
                        raise ValueError(
                            f"Baseline query_ids mismatch for language {lang!r} during paired comparison"
                        )
                    churn_vals: list[float] = []
                    ret_vals: list[float] = []
                    for (query_id, _, _, pos_set) in query_meta:
                        cr = compute_top_k_churn_and_retention(
                            base_lang.top_10_doc_ids_by_query[query_id],
                            top10_map[query_id],
                            pos_set,
                            k=10,
                        )
                        churn_vals.append(cr.top_k_churn)
                        ret_vals.append(cr.relevant_retention)
                    mean_churn = sum(churn_vals) / float(len(churn_vals))
                    mean_retention = sum(ret_vals) / float(len(ret_vals))
                    lang_bootstrap = compute_paired_bootstrap_ci(
                        base_lang.per_query_ndcg,
                        ndcgs,
                        num_resamples=bootstrap_resamples,
                        seed=bootstrap_seed,
                    )
                    all_base_ndcgs.extend(base_lang.per_query_ndcg)
                    all_cand_ndcgs.extend(ndcgs)
                    if lang in seen_set:
                        seen_base_ndcgs.extend(base_lang.per_query_ndcg)
                        seen_cand_ndcgs.extend(ndcgs)
                    elif lang in heldout_set:
                        heldout_base_ndcgs.extend(base_lang.per_query_ndcg)
                        heldout_cand_ndcgs.extend(ndcgs)

                per_lang_metrics[lang] = LanguageJudgedEvalMetrics(
                    lang=lang,
                    num_queries=len(qids),
                    ndcg_at_10=sum(ndcgs) / float(len(ndcgs)),
                    mrr_at_10=sum(mrrs) / float(len(mrrs)),
                    per_query_ndcg=tuple(ndcgs),
                    per_query_mrr=tuple(mrrs),
                    query_ids=tuple(qids),
                    top_10_doc_ids_by_query=top10_map,
                    mean_top_10_churn=mean_churn,
                    mean_relevant_retention=mean_retention,
                    ndcg_bootstrap_vs_baseline=lang_bootstrap,
                )
    finally:
        if was_training:
            model.train()

    if not per_lang_metrics:
        raise ValueError("Zero languages evaluated in Judged-Pool HPS evaluation")

    macro_ndcg = sum(m.ndcg_at_10 for m in per_lang_metrics.values()) / float(len(per_lang_metrics))
    macro_mrr = sum(m.mrr_at_10 for m in per_lang_metrics.values()) / float(len(per_lang_metrics))
    total_q = sum(m.num_queries for m in per_lang_metrics.values())
    overall_boot = (
        compute_paired_bootstrap_ci(
            all_base_ndcgs,
            all_cand_ndcgs,
            num_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        if all_base_ndcgs and len(all_base_ndcgs) == len(all_cand_ndcgs)
        else None
    )

    evaluated_seen = tuple(lang for lang in languages if lang in per_lang_metrics)
    evaluated_heldout = tuple(lang for lang in heldout_eval_languages if lang in per_lang_metrics)

    seen_total_q = sum(per_lang_metrics[lang_code].num_queries for lang_code in evaluated_seen)
    seen_macro_ndcg = (
        sum(per_lang_metrics[lang_code].ndcg_at_10 for lang_code in evaluated_seen)
        / float(len(evaluated_seen))
        if evaluated_seen
        else None
    )
    seen_macro_mrr = (
        sum(per_lang_metrics[lang_code].mrr_at_10 for lang_code in evaluated_seen)
        / float(len(evaluated_seen))
        if evaluated_seen
        else None
    )
    seen_boot = (
        compute_paired_bootstrap_ci(
            seen_base_ndcgs,
            seen_cand_ndcgs,
            num_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        if seen_base_ndcgs and len(seen_base_ndcgs) == len(seen_cand_ndcgs)
        else None
    )

    heldout_total_q = sum(
        per_lang_metrics[lang_code].num_queries for lang_code in evaluated_heldout
    )
    heldout_macro_ndcg = (
        sum(per_lang_metrics[lang_code].ndcg_at_10 for lang_code in evaluated_heldout)
        / float(len(evaluated_heldout))
        if evaluated_heldout
        else None
    )
    heldout_macro_mrr = (
        sum(per_lang_metrics[lang_code].mrr_at_10 for lang_code in evaluated_heldout)
        / float(len(evaluated_heldout))
        if evaluated_heldout
        else None
    )
    heldout_boot = (
        compute_paired_bootstrap_ci(
            heldout_base_ndcgs,
            heldout_cand_ndcgs,
            num_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        if heldout_base_ndcgs and len(heldout_base_ndcgs) == len(heldout_cand_ndcgs)
        else None
    )

    return JudgedPoolEvalReport(
        model_label=model_label,
        scores_dtype=observed_dtype_str,
        eval_batch_size=eval_batch_size,
        total_queries=total_q,
        macro_ndcg_at_10=macro_ndcg,
        macro_mrr_at_10=macro_mrr,
        per_language=per_lang_metrics,
        overall_ndcg_bootstrap_vs_baseline=overall_boot,
        seen_languages=evaluated_seen,
        heldout_eval_languages=evaluated_heldout,
        seen_total_queries=seen_total_q,
        seen_macro_ndcg_at_10=seen_macro_ndcg,
        seen_macro_mrr_at_10=seen_macro_mrr,
        seen_ndcg_bootstrap_vs_baseline=seen_boot,
        heldout_total_queries=heldout_total_q,
        heldout_macro_ndcg_at_10=heldout_macro_ndcg,
        heldout_macro_mrr_at_10=heldout_macro_mrr,
        heldout_ndcg_bootstrap_vs_baseline=heldout_boot,
    )


def _open_corpus_stream(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8")
    return path.open(mode="r", encoding="utf-8")


def _iter_corpus_passage_chunks(
    shard_path: Path,
    *,
    chunk_size: int = 256,
    max_corrupt_row_ratio: float = 0.01,
) -> Iterator[tuple[list[str], list[str]]]:
    """단일 코퍼스 분할(`.jsonl`/`.jsonl.gz`)을 전체 RAM 적재 없이 `chunk_size` 단위로 방출한다."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    doc_ids: list[str] = []
    doc_texts: list[str] = []
    total_rows = 0
    skipped_rows = 0

    with _open_corpus_stream(shard_path) as stream:
        for raw_line in stream:
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_rows += 1
            try:
                payload = json.loads(stripped)
                if not isinstance(payload, Mapping):
                    raise ValueError("Row must be an object")
                raw_id = payload.get("docid")
                raw_text = payload.get("text", "")
                raw_title = payload.get("title", "")
                if not isinstance(raw_id, str) or not raw_id.strip():
                    raise ValueError("Missing docid")
                if not isinstance(raw_text, str) or not isinstance(raw_title, str):
                    raise ValueError("Invalid title/text")
                formatted = format_passage_text(raw_title, raw_text)
            except (json.JSONDecodeError, ValueError):
                skipped_rows += 1
                continue

            doc_ids.append(raw_id.strip())
            doc_texts.append(formatted)
            if len(doc_ids) >= chunk_size:
                yield doc_ids, doc_texts
                doc_ids = []
                doc_texts = []

    if total_rows > 0 and (float(skipped_rows) / float(total_rows)) > max_corrupt_row_ratio:
        raise ValueError(
            f"Corrupt corpus row ratio {skipped_rows}/{total_rows} exceeded {max_corrupt_row_ratio} in {shard_path}"
        )
    if doc_ids:
        yield doc_ids, doc_texts


def _default_eval_progress_log(message: str) -> None:
    print(message, flush=True)


def evaluate_full_corpus_hps(
    models: Mapping[str, Any] | Any,
    tokenizer: Any,
    *,
    config: Phase1Config | None = None,
    languages: Sequence[str] | None = None,
    prepared_dir: str | Path | None = None,
    dev_jsonl_paths_by_lang: Mapping[str, str | Path] | None = None,
    local_corpus_shards_by_lang: Mapping[str, Sequence[str | Path]] | None = None,
    model_label: str = "student_full_corpus",
    baseline_model_label: str | None = "1_fp16_original",
    baseline_reports_by_lang: Mapping[str, FullCorpusEvalReport] | None = None,
    eval_batch_size: int | None = None,
    corpus_chunk_size: int = 4096,
    max_seq_length: int = 512,
    top_k_depth: int = 100,
    amp_dtype: str = "fp16",
    sort_by_length: bool = True,
    device: Any = None,
    should_cleanup_downloaded_shards: bool = True,
    intermediate_report_path: str | Path | None = None,
    resume_completed_languages: bool = True,
    progress_every_docs: int = 100_000,
    progress_fn: Callable[[str], None] | None = _default_eval_progress_log,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
    hf_token: str | None = None,
    list_repo_files_fn: Callable[[str], Sequence[str]] | None = None,
    download_file_fn: Callable[[str, str, Path], Path] | None = None,
) -> dict[str, dict[str, FullCorpusEvalReport]]:
    """다수 언어(`full_corpus_eval_languages`)에 대해 원시 `docs-*.jsonl.gz` 분할을 1회만 다운로드·해제·토크나이징하여
    평가 대상 모델들(`1_fp16_original`, `4_qat_merged_recalibrated` 등)이 공유 평가하고 언어 완료마다 원자적 중간 저장한다 (`D-011`).
    """
    import torch
    from dq_embedder.miracl_fetch import (
        _create_default_repo_file_downloader,
        _create_default_repo_file_lister,
        discover_miracl_corpus_files,
        download_file_with_retry,
    )
    from dq_embedder.quant import cached_eval_quantization
    from dq_embedder.student_qat import extract_student_cls_embeddings_hps
    from dq_embedder.teacher_extract import save_json_atomic

    if isinstance(top_k_depth, bool) or top_k_depth < 10:
        raise ValueError(f"top_k_depth must be >= 10, got {top_k_depth!r}")
    if isinstance(corpus_chunk_size, bool) or corpus_chunk_size <= 0:
        raise ValueError(f"corpus_chunk_size must be positive, got {corpus_chunk_size!r}")
    if isinstance(progress_every_docs, bool) or progress_every_docs <= 0:
        raise ValueError(f"progress_every_docs must be positive, got {progress_every_docs!r}")

    if isinstance(models, Mapping):
        if not models:
            raise ValueError("models mapping must be non-empty")
        model_map: dict[str, Any] = {str(label): mod for label, mod in models.items()}
    else:
        model_map = {model_label: models}

    resolved_batch_size = (
        eval_batch_size
        if eval_batch_size is not None
        else (
            config.runtime.full_corpus_eval_batch_size
            if config is not None
            else 256
        )
    )
    if isinstance(resolved_batch_size, bool) or resolved_batch_size <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {resolved_batch_size!r}")

    if languages is not None:
        target_languages = tuple(languages)
    elif config is not None:
        target_languages = config.runtime.full_corpus_eval_languages
    else:
        target_languages = ("ko",)
    if not target_languages:
        raise ValueError("languages must be non-empty for full-corpus HPS evaluation")

    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError("Student evaluation requires tokenizer.padding_side == 'right' (D-010)")

    first_model = next(iter(model_map.values()))
    if device is not None:
        resolved_device = torch.device(device)
    else:
        first_param = next(first_model.parameters(), None)
        resolved_device = first_param.device if first_param is not None else torch.device("cpu")

    max_corrupt = config.data.max_corrupt_row_ratio if config is not None else 0.01
    resolved_checkpoint_path = (
        Path(intermediate_report_path) if intermediate_report_path is not None else None
    )

    checkpoint_payload: dict[str, Any] = {
        "schema_version": "0.1.0-phase2-full-corpus-progress",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "languages": {},
    }
    if (
        resolved_checkpoint_path is not None
        and resume_completed_languages
        and resolved_checkpoint_path.is_file()
    ):
        with resolved_checkpoint_path.open("r", encoding="utf-8") as stream:
            loaded_ckpt = json.load(stream)
        if isinstance(loaded_ckpt, dict) and isinstance(loaded_ckpt.get("languages"), dict):
            checkpoint_payload = loaded_ckpt

    ckpt_langs_map = checkpoint_payload.setdefault("languages", {})
    assert isinstance(ckpt_langs_map, dict)

    results_by_lang: dict[str, dict[str, FullCorpusEvalReport]] = {}
    repo_files_cache: Sequence[str] | None = None

    was_training_by_label = {
        label: bool(getattr(mod, "training", False)) for label, mod in model_map.items()
    }
    for mod in model_map.values():
        mod.eval()

    use_cuda_amp = resolved_device.type == "cuda" and amp_dtype in {"fp16", "bf16"}
    ac_dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16

    try:
        with contextlib.ExitStack() as stack:
            for mod in model_map.values():
                stack.enter_context(cached_eval_quantization(mod))

            for lang in target_languages:
                existing_lang_entry = ckpt_langs_map.get(lang)
                if (
                    resume_completed_languages
                    and resolved_checkpoint_path is not None
                    and isinstance(existing_lang_entry, Mapping)
                    and all(
                        isinstance(existing_lang_entry.get(lbl), Mapping)
                        and int(existing_lang_entry[lbl].get("total_streamed_docs", 0)) > 0
                        for lbl in model_map
                    )
                ):
                    restored_for_lang = {
                        lbl: _deserialize_full_corpus_checkpoint_entry(existing_lang_entry[lbl])
                        for lbl in model_map
                    }
                    results_by_lang[lang] = restored_for_lang
                    if progress_fn is not None:
                        progress_fn(
                            f"[FullCorpus:{lang}] SKIPPED (restored completed models "
                            f"{list(model_map.keys())} from {resolved_checkpoint_path})"
                        )
                    continue

                if dev_jsonl_paths_by_lang is not None and lang in dev_jsonl_paths_by_lang:
                    dev_jsonl_path = Path(dev_jsonl_paths_by_lang[lang])
                elif prepared_dir is not None:
                    dev_jsonl_path = Path(prepared_dir) / f"dev_{lang}.jsonl"
                elif config is not None:
                    dev_jsonl_path = Path(config.paths.prepared_dir) / f"dev_{lang}.jsonl"
                else:
                    raise ValueError(
                        f"Cannot resolve dev_{lang}.jsonl path: provide dev_jsonl_paths_by_lang, prepared_dir, or config"
                    )

                dev_records = list(
                    iter_miracl_records(dev_jsonl_path, max_corrupt_row_ratio=max_corrupt)
                )
                if not dev_records:
                    raise ValueError(f"No dev_{lang} records found in {dev_jsonl_path}")

                query_ids = tuple(rec.query_id for rec in dev_records)
                query_texts = [rec.query_text.strip() for rec in dev_records]
                relevant_sets = [frozenset(rec.positive_doc_ids) for rec in dev_records]
                num_queries = len(dev_records)

                query_vecs_by_model: dict[str, torch.Tensor] = {}
                for label, mod in model_map.items():
                    q_vecs = encode_texts_student_hps(
                        mod,
                        tokenizer,
                        query_texts,
                        batch_size=resolved_batch_size,
                        max_seq_length=max_seq_length,
                        amp_dtype=amp_dtype,
                        sort_by_length=sort_by_length,
                        keep_on_device=True,
                        device=resolved_device,
                    )
                    assert q_vecs.dtype == torch.float32
                    query_vecs_by_model[label] = q_vecs

                running_scores_by_model: dict[str, torch.Tensor] = {
                    label: torch.empty((num_queries, 0), dtype=torch.float32)
                    for label in model_map
                }
                running_doc_ids_by_model: dict[str, list[list[str]]] = {
                    label: [[] for _ in range(num_queries)]
                    for label in model_map
                }
                total_streamed_docs = 0
                last_logged_milestone = 0
                observed_scores_dtype = "torch.float32"
                lang_started = time.perf_counter()

                def _consume_shared_shard_file(
                    shard_file: Path,
                    *,
                    shard_idx: int,
                    total_shards: int,
                ) -> None:
                    nonlocal total_streamed_docs, last_logged_milestone, observed_scores_dtype
                    with torch.inference_mode():
                        for chunk_ids, chunk_texts in _iter_corpus_passage_chunks(
                            shard_file,
                            chunk_size=corpus_chunk_size,
                            max_corrupt_row_ratio=max_corrupt,
                        ):
                            chunk_len = len(chunk_ids)
                            if sort_by_length and chunk_len > 1:
                                sorted_order = sorted(
                                    range(chunk_len),
                                    key=lambda idx: (len(chunk_texts[idx]), idx),
                                )
                                ordered_texts = [chunk_texts[idx] for idx in sorted_order]
                                inverse_order = [0] * chunk_len
                                for sorted_pos, orig_idx in enumerate(sorted_order):
                                    inverse_order[orig_idx] = sorted_pos
                                inv_idx_dev = torch.tensor(
                                    inverse_order, dtype=torch.long, device=resolved_device
                                )
                            else:
                                ordered_texts = chunk_texts
                                inv_idx_dev = None

                            batch_Chunks_by_model: dict[str, list[torch.Tensor]] = {
                                label: [] for label in model_map
                            }
                            for b_start in range(0, chunk_len, resolved_batch_size):
                                batch_texts = ordered_texts[
                                    b_start : b_start + resolved_batch_size
                                ]
                                encoded = tokenizer(
                                    batch_texts,
                                    padding=True,
                                    truncation=True,
                                    max_length=max_seq_length,
                                    return_tensors="pt",
                                )
                                model_inputs = {
                                    k: (v.to(resolved_device) if isinstance(v, torch.Tensor) else v)
                                    for k, v in encoded.items()
                                }
                                for label, mod in model_map.items():
                                    if use_cuda_amp:
                                        with torch.autocast(device_type="cuda", dtype=ac_dtype):
                                            outputs = mod(**model_inputs)
                                    else:
                                        outputs = mod(**model_inputs)
                                    cls_fp32 = extract_student_cls_embeddings_hps(outputs)
                                    assert cls_fp32.dtype == torch.float32
                                    batch_Chunks_by_model[label].append(cls_fp32.detach())

                            for label in model_map:
                                chunk_vecs_fp32 = torch.cat(batch_Chunks_by_model[label], dim=0)
                                if inv_idx_dev is not None:
                                    chunk_vecs_fp32 = chunk_vecs_fp32.index_select(0, inv_idx_dev)
                                assert chunk_vecs_fp32.dtype == torch.float32

                                chunk_scores = (
                                    query_vecs_by_model[label] @ chunk_vecs_fp32.transpose(0, 1)
                                ).to(device="cpu", dtype=torch.float32)
                                assert chunk_scores.dtype == torch.float32
                                if not bool(torch.isfinite(chunk_scores).all()):
                                    raise FloatingPointError(
                                        f"Non-finite similarity score during {lang} full-corpus streaming ({label})"
                                    )
                                observed_scores_dtype = str(chunk_scores.dtype)

                                prev_scores = running_scores_by_model[label]
                                prev_ids_rows = running_doc_ids_by_model[label]
                                combined_scores = torch.cat([prev_scores, chunk_scores], dim=1)
                                keep_k = min(top_k_depth, int(combined_scores.shape[1]))
                                top_vals, top_indices = torch.topk(
                                    combined_scores,
                                    k=keep_k,
                                    dim=1,
                                    largest=True,
                                    sorted=True,
                                )
                                prev_width = int(prev_scores.shape[1])
                                top_idx_rows = top_indices.tolist()
                                new_doc_ids: list[list[str]] = []
                                for q_row in range(num_queries):
                                    prev_ids = prev_ids_rows[q_row]
                                    selected_ids = [
                                        prev_ids[col]
                                        if col < len(prev_ids) and col < prev_width
                                        else chunk_ids[col - prev_width]
                                        for col in top_idx_rows[q_row]
                                    ]
                                    new_doc_ids.append(selected_ids)
                                running_scores_by_model[label] = top_vals
                                running_doc_ids_by_model[label] = new_doc_ids

                            total_streamed_docs += chunk_len
                            current_milestone = total_streamed_docs // progress_every_docs
                            if progress_fn is not None and current_milestone > last_logged_milestone:
                                last_logged_milestone = current_milestone
                                elapsed = max(time.perf_counter() - lang_started, 1.0e-9)
                                throughput = float(total_streamed_docs) / elapsed
                                progress_fn(
                                    f"[FullCorpus:{lang}] shard {shard_idx}/{total_shards} | "
                                    f"docs={total_streamed_docs:,} | "
                                    f"throughput={throughput:,.1f} passages/sec | "
                                    f"elapsed={elapsed:.1f}s"
                                )

                    if progress_fn is not None:
                        elapsed = max(time.perf_counter() - lang_started, 1.0e-9)
                        throughput = float(total_streamed_docs) / elapsed
                        progress_fn(
                            f"[FullCorpus:{lang}] finished shard {shard_idx}/{total_shards} "
                            f"({shard_file.name}) | docs={total_streamed_docs:,} | "
                            f"throughput={throughput:,.1f} passages/sec | elapsed={elapsed:.1f}s"
                        )

                if local_corpus_shards_by_lang is not None and lang in local_corpus_shards_by_lang:
                    local_shards = list(local_corpus_shards_by_lang[lang])
                    if not local_shards:
                        raise ValueError(
                            f"local_corpus_shards_by_lang[{lang!r}] cannot be empty when provided"
                        )
                    for s_idx, raw_shard in enumerate(local_shards, 1):
                        shard_path = Path(raw_shard)
                        if not shard_path.is_file():
                            raise FileNotFoundError(
                                f"Local {lang} corpus shard not found: {shard_path}"
                            )
                        _consume_shared_shard_file(
                            shard_path,
                            shard_idx=s_idx,
                            total_shards=len(local_shards),
                        )
                else:
                    if config is None:
                        raise ValueError(
                            f"config is required when downloading remote {lang} corpus shards"
                        )
                    corpus_repo_id = config.miracl_prep.corpus_repo_id
                    if (
                        not is_allowed_dataset(config.data.dataset_name)
                        or "miracl" not in corpus_repo_id.lower()
                    ):
                        raise ValueError(f"Disallowed corpus repository: {corpus_repo_id!r}")

                    lister = list_repo_files_fn or _create_default_repo_file_lister(hf_token)
                    downloader = download_file_fn or _create_default_repo_file_downloader(hf_token)
                    if repo_files_cache is None:
                        repo_files_cache = lister(corpus_repo_id)
                    remote_shards = discover_miracl_corpus_files(repo_files_cache, lang=lang)

                    tmp_root = Path(config.paths.tmp_dir)
                    tmp_existed_before = tmp_root.exists()
                    staging_dir = tmp_root / f"full_corpus_eval_{lang}"
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        for s_idx, remote_rel_path in enumerate(remote_shards, 1):
                            downloaded = download_file_with_retry(
                                downloader,
                                repo_id=corpus_repo_id,
                                remote_filename=remote_rel_path,
                                target_dir=staging_dir,
                                max_retries=config.miracl_prep.download_max_retries,
                                initial_backoff_sec=config.miracl_prep.retry_initial_backoff_sec,
                            )
                            try:
                                _consume_shared_shard_file(
                                    downloaded,
                                    shard_idx=s_idx,
                                    total_shards=len(remote_shards),
                                )
                            finally:
                                if should_cleanup_downloaded_shards and downloaded.is_file():
                                    downloaded.unlink()
                    finally:
                        if should_cleanup_downloaded_shards and staging_dir.is_dir():
                            shutil.rmtree(staging_dir)
                        if (
                            should_cleanup_downloaded_shards
                            and not tmp_existed_before
                            and tmp_root.is_dir()
                            and not any(tmp_root.iterdir())
                        ):
                            tmp_root.rmdir()

                if total_streamed_docs <= 0:
                    raise ValueError(
                        f"Zero documents were streamed during {lang} full-corpus evaluation"
                    )

                raw_metrics_by_model: dict[
                    str, tuple[list[float], list[float], dict[str, tuple[str, ...]]]
                ] = {}
                for label in model_map:
                    per_query_ndcg: list[float] = []
                    per_query_mrr: list[float] = []
                    top10_by_query: dict[str, tuple[str, ...]] = {}
                    retrieved_rows = running_doc_ids_by_model[label]

                    for q_row, qid in enumerate(query_ids):
                        rel_set = relevant_sets[q_row]
                        retrieved_ids = retrieved_rows[q_row]
                        rels = [1 if doc_id in rel_set else 0 for doc_id in retrieved_ids]
                        per_query_ndcg.append(
                            compute_ndcg_at_k(rels, k=10, total_relevant=len(rel_set))
                        )
                        per_query_mrr.append(compute_mrr_at_k(rels, k=10))
                        top10_by_query[qid] = tuple(retrieved_ids[:10])
                    raw_metrics_by_model[label] = (per_query_ndcg, per_query_mrr, top10_by_query)

                explicit_base_report = (
                    baseline_reports_by_lang.get(lang)
                    if baseline_reports_by_lang is not None
                    else None
                )
                in_batch_base_ndcg: Sequence[float] | None = None
                if (
                    explicit_base_report is None
                    and baseline_model_label is not None
                    and baseline_model_label in raw_metrics_by_model
                ):
                    in_batch_base_ndcg = raw_metrics_by_model[baseline_model_label][0]

                lang_reports: dict[str, FullCorpusEvalReport] = {}
                for label in model_map:
                    per_query_ndcg, per_query_mrr, top10_by_query = raw_metrics_by_model[label]
                    boot_vs_base: PairedBootstrapResult | None = None
                    if explicit_base_report is not None and label != explicit_base_report.model_label:
                        if explicit_base_report.query_ids != query_ids:
                            raise ValueError(
                                f"Baseline query_ids mismatch in {lang} full-corpus paired bootstrap"
                            )
                        boot_vs_base = compute_paired_bootstrap_ci(
                            explicit_base_report.per_query_ndcg,
                            per_query_ndcg,
                            num_resamples=bootstrap_resamples,
                            seed=bootstrap_seed,
                        )
                    elif (
                        in_batch_base_ndcg is not None
                        and baseline_model_label is not None
                        and label != baseline_model_label
                    ):
                        boot_vs_base = compute_paired_bootstrap_ci(
                            in_batch_base_ndcg,
                            per_query_ndcg,
                            num_resamples=bootstrap_resamples,
                            seed=bootstrap_seed,
                        )

                    lang_reports[label] = FullCorpusEvalReport(
                        model_label=label,
                        lang=lang,
                        scores_dtype=observed_scores_dtype,
                        num_queries=num_queries,
                        total_streamed_docs=total_streamed_docs,
                        top_k_depth=top_k_depth,
                        ndcg_at_10=sum(per_query_ndcg) / float(num_queries),
                        mrr_at_10=sum(per_query_mrr) / float(num_queries),
                        per_query_ndcg=tuple(per_query_ndcg),
                        per_query_mrr=tuple(per_query_mrr),
                        query_ids=query_ids,
                        top_10_doc_ids_by_query=top10_by_query,
                        ndcg_bootstrap_vs_baseline=boot_vs_base,
                    )

                results_by_lang[lang] = lang_reports

                if resolved_checkpoint_path is not None:
                    ckpt_langs_map[lang] = {
                        lbl: _serialize_full_corpus_checkpoint_entry(rep)
                        for lbl, rep in lang_reports.items()
                    }
                    checkpoint_payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
                    save_json_atomic(checkpoint_payload, resolved_checkpoint_path)

                if progress_fn is not None:
                    elapsed = max(time.perf_counter() - lang_started, 1.0e-9)
                    throughput = float(total_streamed_docs) / elapsed
                    scores_desc = ", ".join(
                        f"{lbl}: nDCG@10={rep.ndcg_at_10:.4f}"
                        for lbl, rep in lang_reports.items()
                    )
                    progress_fn(
                        f"[FullCorpus:{lang}] COMPLETED {total_streamed_docs:,} docs in "
                        f"{elapsed:.1f}s ({throughput:,.1f} passages/sec) | {scores_desc}"
                    )
    finally:
        for label, mod in model_map.items():
            if was_training_by_label[label]:
                mod.train()

    return results_by_lang


def evaluate_ko_full_corpus_hps(
    model: Any,
    tokenizer: Any,
    *,
    config: Phase1Config | None = None,
    dev_ko_jsonl_path: str | Path | None = None,
    local_corpus_shard_paths: Sequence[str | Path] | None = None,
    model_label: str = "student_ko_full",
    eval_batch_size: int = 32,
    corpus_chunk_size: int = 256,
    max_seq_length: int = 512,
    top_k_depth: int = 100,
    amp_dtype: str = "fp16",
    device: Any = None,
    should_cleanup_downloaded_shards: bool = True,
    baseline_report: FullCorpusEvalReport | None = None,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
    hf_token: str | None = None,
    list_repo_files_fn: Callable[[str], Sequence[str]] | None = None,
    download_file_fn: Callable[[str, str, Path], Path] | None = None,
) -> FullCorpusEvalReport:
    """`dev_ko.jsonl` 쿼리를 FP32로 고정한 뒤 `ko` 전체 코퍼스를 스트리밍 평가하는 하위 호환 래퍼 (`D-010`, `D-011`)."""
    if local_corpus_shard_paths is not None and len(local_corpus_shard_paths) == 0:
        raise ValueError("local_corpus_shard_paths cannot be empty when provided")
    if dev_ko_jsonl_path is None and config is None:
        raise ValueError("Either dev_ko_jsonl_path or config must be provided")

    dev_map = {"ko": dev_ko_jsonl_path} if dev_ko_jsonl_path is not None else None
    local_map = (
        {"ko": local_corpus_shard_paths} if local_corpus_shard_paths is not None else None
    )
    base_map = {"ko": baseline_report} if baseline_report is not None else None

    multi = evaluate_full_corpus_hps(
        {model_label: model},
        tokenizer,
        config=config,
        languages=("ko",),
        dev_jsonl_paths_by_lang=dev_map,
        local_corpus_shards_by_lang=local_map,
        baseline_model_label=None,
        baseline_reports_by_lang=base_map,
        eval_batch_size=eval_batch_size,
        corpus_chunk_size=corpus_chunk_size,
        max_seq_length=max_seq_length,
        top_k_depth=top_k_depth,
        amp_dtype=amp_dtype,
        sort_by_length=True,
        device=device,
        should_cleanup_downloaded_shards=should_cleanup_downloaded_shards,
        intermediate_report_path=None,
        resume_completed_languages=False,
        progress_fn=None,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        hf_token=hf_token,
        list_repo_files_fn=list_repo_files_fn,
        download_file_fn=download_file_fn,
    )
    return multi["ko"][model_label]


def load_checkpoint_weights_into_qat_model(
    qat_model: Any,
    checkpoint_path: str | Path,
) -> None:
    """저장된 `FP32MasterState` 체크포인트의 마스터 가중치와 양자화 스케일을 QAT 모델에 복원한다."""
    from dq_embedder.checkpoint import load_checkpoint_for_resume

    state = load_checkpoint_for_resume(checkpoint_path)
    combined: dict[str, Any] = {}
    combined.update(state.master_weights)
    combined.update(state.quant_scales)
    qat_model.load_state_dict(combined, strict=True)


def _format_bootstrap_ci_cell(boot: object) -> str:
    if isinstance(boot, Mapping):
        return (
            f"{float(boot['mean_diff']):+.4f} "
            f"[{float(boot['ci_lower']):+.4f}, {float(boot['ci_upper']):+.4f}]"
        )
    return "baseline"


def format_multilingual_comparison_table(eval_summary: Mapping[str, Any]) -> str:
    """다국어(`seen` 16개 언어 vs `heldout` `de`/`yo`) Judged-Pool 및 다언어 Full-Corpus 비교 표를 포맷한다 (`D-011`)."""
    judged_map = eval_summary.get("judged_pool", {})
    if not isinstance(judged_map, Mapping) or not judged_map:
        return ""

    lines: list[str] = ["[Judged-Pool Summary: Seen Languages vs. Held-out Sealed Languages (FP32 HPS)]"]
    header = (
        f"{'Model':<28} | {'Seen nDCG':>9} | {'Seen MRR':>8} | {'Seen 95% Bootstrap CI':<26} | "
        f"{'Heldout nDCG':>12} | {'Heldout MRR':>11} | {'Heldout 95% Bootstrap CI':<26}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    seen_langs: list[str] = []
    heldout_langs: list[str] = []
    for label, entry in judged_map.items():
        if not isinstance(entry, Mapping):
            continue
        if not seen_langs and isinstance(entry.get("seen_languages"), list):
            seen_langs = [str(x) for x in entry["seen_languages"]]
        if not heldout_langs and isinstance(entry.get("heldout_eval_languages"), list):
            heldout_langs = [str(x) for x in entry["heldout_eval_languages"]]

        seen_n = entry.get("seen_macro_ndcg_at_10", entry.get("macro_ndcg_at_10"))
        seen_m = entry.get("seen_macro_mrr_at_10", entry.get("macro_mrr_at_10"))
        seen_ci = _format_bootstrap_ci_cell(
            entry.get("seen_ndcg_bootstrap_vs_baseline")
            or entry.get("overall_ndcg_bootstrap_vs_baseline")
        )

        held_n = entry.get("heldout_macro_ndcg_at_10")
        held_m = entry.get("heldout_macro_mrr_at_10")
        held_ci = (
            _format_bootstrap_ci_cell(entry.get("heldout_ndcg_bootstrap_vs_baseline"))
            if held_n is not None
            else "n/a"
        )
        seen_n_str = f"{float(seen_n):.4f}" if seen_n is not None else "n/a"
        seen_m_str = f"{float(seen_m):.4f}" if seen_m is not None else "n/a"
        held_n_str = f"{float(held_n):.4f}" if held_n is not None else "n/a"
        held_m_str = f"{float(held_m):.4f}" if held_m is not None else "n/a"

        lines.append(
            f"{str(label):<28} | {seen_n_str:>9} | {seen_m_str:>8} | {seen_ci:<26} | "
            f"{held_n_str:>12} | {held_m_str:>11} | {held_ci:<26}"
        )

    all_ordered_langs = seen_langs + [
        lang_code for lang_code in heldout_langs if lang_code not in seen_langs
    ]
    if all_ordered_langs:
        model_labels = [str(lbl) for lbl, ent in judged_map.items() if isinstance(ent, Mapping)]
        lines.append("")
        lines.append("[Per-Language Judged-Pool nDCG@10 Breakdown]")
        lang_header = f"{'Lang':<6} | {'Group':<8} | " + " | ".join(
            f"{lbl:>26}" for lbl in model_labels
        )
        lines.append(lang_header)
        lines.append("-" * len(lang_header))
        heldout_set = frozenset(heldout_langs)
        for lang in all_ordered_langs:
            grp = "HELDOUT" if lang in heldout_set else "SEEN"
            cells: list[str] = []
            for lbl in model_labels:
                ent = judged_map.get(lbl, {})
                per_lang = ent.get("per_language", {}) if isinstance(ent, Mapping) else {}
                lang_obj = per_lang.get(lang, {}) if isinstance(per_lang, Mapping) else {}
                val = lang_obj.get("ndcg_at_10") if isinstance(lang_obj, Mapping) else None
                cells.append(f"{float(val):>26.4f}" if val is not None else f"{'n/a':>26}")
            lines.append(f"{lang:<6} | {grp:<8} | " + " | ".join(cells))

    full_corpus_map = eval_summary.get("full_corpus")
    if isinstance(full_corpus_map, Mapping) and full_corpus_map:
        lines.append("")
        lines.append("[Multi-Language Full-Corpus Retrieval (Top-100 Streaming FP32 HPS)]")
        for lang, lang_models in full_corpus_map.items():
            if not isinstance(lang_models, Mapping):
                continue
            lines.append(f"  Language: {lang}")
            for label, entry in lang_models.items():
                if not isinstance(entry, Mapping):
                    continue
                ndcg_v = float(entry.get("ndcg_at_10", float("nan")))
                mrr_v = float(entry.get("mrr_at_10", float("nan")))
                docs_v = int(entry.get("total_streamed_docs", 0))
                ci_str = _format_bootstrap_ci_cell(entry.get("ndcg_bootstrap_vs_baseline"))
                lines.append(
                    f"    - {label:<26}: nDCG@10={ndcg_v:.4f}, MRR@10={mrr_v:.4f}, "
                    f"95% CI={ci_str} (docs={docs_v:,})"
                )

    return "\n".join(lines)


def format_four_way_comparison_table(eval_summary: Mapping[str, Any]) -> str:
    """원본 FP16 · 0-step PTQ · QAT 최종 에폭 · 병합+MSE 재보정 4종 비교 결과를 마크다운/텍스트 표로 포맷한다."""
    judged_map = eval_summary.get("judged_pool", {})
    if not isinstance(judged_map, Mapping):
        return ""

    first_entry = next((e for e in judged_map.values() if isinstance(e, Mapping)), None)
    if isinstance(first_entry, Mapping) and (
        first_entry.get("heldout_eval_languages")
        or len(first_entry.get("per_language", {})) > 3
    ):
        return format_multilingual_comparison_table(eval_summary)

    header = (
        f"{'Model':<28} | {'ko nDCG@10':>10} | {'ja nDCG@10':>10} | {'zh nDCG@10':>10} | "
        f"{'Macro nDCG':>10} | {'Macro MRR':>9} | {'95% Bootstrap CI (vs FP16)':<28}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    for label, entry in judged_map.items():
        if not isinstance(entry, Mapping):
            continue
        per_lang = entry.get("per_language", {})
        ko_n = per_lang.get("ko", {}).get("ndcg_at_10", float("nan")) if isinstance(per_lang, Mapping) else float("nan")
        ja_n = per_lang.get("ja", {}).get("ndcg_at_10", float("nan")) if isinstance(per_lang, Mapping) else float("nan")
        zh_n = per_lang.get("zh", {}).get("ndcg_at_10", float("nan")) if isinstance(per_lang, Mapping) else float("nan")
        macro_n = float(entry.get("macro_ndcg_at_10", float("nan")))
        macro_m = float(entry.get("macro_mrr_at_10", float("nan")))
        ci_str = _format_bootstrap_ci_cell(entry.get("overall_ndcg_bootstrap_vs_baseline"))
        lines.append(
            f"{str(label):<28} | {ko_n:>10.4f} | {ja_n:>10.4f} | {zh_n:>10.4f} | "
            f"{macro_n:>10.4f} | {macro_m:>9.4f} | {ci_str:<28}"
        )

    ko_full_map = eval_summary.get("ko_full_corpus")
    if isinstance(ko_full_map, Mapping) and ko_full_map:
        lines.append("")
        lines.append("[ko Full-Corpus Go/No-Go Retrieval (Top-100 Streaming FP32 HPS)]")
        for label, entry in ko_full_map.items():
            if not isinstance(entry, Mapping):
                continue
            ndcg_v = float(entry.get("ndcg_at_10", float("nan")))
            mrr_v = float(entry.get("mrr_at_10", float("nan")))
            docs_v = int(entry.get("total_streamed_docs", 0))
            lines.append(
                f"  - {label:<26}: nDCG@10={ndcg_v:.4f}, MRR@10={mrr_v:.4f} (docs={docs_v})"
            )

    return "\n".join(lines)


def run_qat_evaluation(
    config: Phase1Config,
    *,
    final_epoch_checkpoint_path: str | Path | None = None,
    merged_checkpoint_path: str | Path | None = None,
    run_full_corpus: bool = False,
    full_corpus_languages: Sequence[str] | None = None,
    full_corpus_models: Sequence[str] | None = None,
    local_corpus_shards_by_lang: Mapping[str, Sequence[str | Path]] | None = None,
    intermediate_full_corpus_report_path: str | Path | None = None,
    report_output_path: str | Path | None = None,
    backbone_factory: Callable[[], Any] | None = None,
    tokenizer_factory: Callable[[], Any] | None = None,
    device: Any = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """`seen_languages` + `heldout_eval_languages` Judged-Pool 4종 비교 및 원시 코퍼스 1회 공유 다운로드 기반 다언어 Full-Corpus 평가를 수행한다 (`D-011`)."""
    import gc
    import torch
    from dq_embedder.student_qat import (
        inject_mixed_kquant_qat,
        load_gte_student_backbone,
        load_gte_student_tokenizer,
    )
    from dq_embedder.teacher_extract import save_json_atomic

    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoints_dir = Path(config.paths.checkpoints_dir)
    ckpt_prefix = config.training.checkpoint_prefix

    resolved_final_ckpt = (
        Path(final_epoch_checkpoint_path)
        if final_epoch_checkpoint_path is not None
        else (checkpoints_dir / f"{ckpt_prefix}_epoch_{config.training.epochs}.pt")
    )
    if not resolved_final_ckpt.is_file():
        ep_candidates = sorted(checkpoints_dir.glob(f"{ckpt_prefix}_epoch_*.pt"))
        if ep_candidates:
            resolved_final_ckpt = ep_candidates[-1]
        else:
            fallback_latest = checkpoints_dir / f"{ckpt_prefix}_latest.pt"
            if fallback_latest.is_file():
                resolved_final_ckpt = fallback_latest

    resolved_merged_ckpt = (
        Path(merged_checkpoint_path)
        if merged_checkpoint_path is not None
        else (checkpoints_dir / f"{ckpt_prefix}_merged_recalibrated.pt")
    )

    def _make_fresh_backbone() -> Any:
        if backbone_factory is not None:
            return backbone_factory().to(device=resolved_device)
        return load_gte_student_backbone(
            config.model.student_name,
            torch_dtype=torch.float32,
            attn_implementation=config.runtime.student_attn_implementation,
            device=resolved_device,
            hf_token=hf_token,
        )

    tokenizer = (
        tokenizer_factory()
        if tokenizer_factory is not None
        else load_gte_student_tokenizer(config.model.student_name, hf_token=hf_token)
    )
    model: Any = _make_fresh_backbone()

    judged_results: dict[str, dict[str, Any]] = {}
    full_corpus_results: dict[str, dict[str, Any]] = {}

    try:
        # 1. 원본 FP16/BF16 학생 모델 (기준선)
        orig_judged = evaluate_judged_pool_hps(
            model,
            tokenizer,
            prepared_dir=config.paths.prepared_dir,
            languages=config.data.languages,
            heldout_eval_languages=config.data.heldout_eval_languages,
            model_label="1_fp16_original",
            eval_batch_size=config.training.eval_batch_size,
            max_seq_length=config.training.student_max_seq_length,
            amp_dtype=config.runtime.amp_dtype,
            device=resolved_device,
            bootstrap_resamples=config.training.bootstrap_resamples,
            bootstrap_seed=config.training.seed,
        )
        judged_results["1_fp16_original"] = serialize_judged_pool_report(orig_judged)

        # 2. 0-step MSE-Optimal 초기화 QAT(PTQ)
        inject_mixed_kquant_qat(model, config)
        ptq_judged = evaluate_judged_pool_hps(
            model,
            tokenizer,
            prepared_dir=config.paths.prepared_dir,
            languages=config.data.languages,
            heldout_eval_languages=config.data.heldout_eval_languages,
            model_label="2_ptq_step0_mse",
            eval_batch_size=config.training.eval_batch_size,
            max_seq_length=config.training.student_max_seq_length,
            amp_dtype=config.runtime.amp_dtype,
            device=resolved_device,
            baseline_report=orig_judged,
            bootstrap_resamples=config.training.bootstrap_resamples,
            bootstrap_seed=config.training.seed,
        )
        judged_results["2_ptq_step0_mse"] = serialize_judged_pool_report(ptq_judged)

        # 3. QAT 최종 에폭 모델
        if resolved_final_ckpt.is_file():
            load_checkpoint_weights_into_qat_model(model, resolved_final_ckpt)
            final_judged = evaluate_judged_pool_hps(
                model,
                tokenizer,
                prepared_dir=config.paths.prepared_dir,
                languages=config.data.languages,
                heldout_eval_languages=config.data.heldout_eval_languages,
                model_label="3_qat_final_epoch",
                eval_batch_size=config.training.eval_batch_size,
                max_seq_length=config.training.student_max_seq_length,
                amp_dtype=config.runtime.amp_dtype,
                device=resolved_device,
                baseline_report=orig_judged,
                bootstrap_resamples=config.training.bootstrap_resamples,
                bootstrap_seed=config.training.seed,
            )
            judged_results["3_qat_final_epoch"] = serialize_judged_pool_report(final_judged)

        # 4. FP32 마스터 평균 병합 + G=32 MSE 스케일 재보정 모델
        if resolved_merged_ckpt.is_file():
            load_checkpoint_weights_into_qat_model(model, resolved_merged_ckpt)
            merged_judged = evaluate_judged_pool_hps(
                model,
                tokenizer,
                prepared_dir=config.paths.prepared_dir,
                languages=config.data.languages,
                heldout_eval_languages=config.data.heldout_eval_languages,
                model_label="4_qat_merged_recalibrated",
                eval_batch_size=config.training.eval_batch_size,
                max_seq_length=config.training.student_max_seq_length,
                amp_dtype=config.runtime.amp_dtype,
                device=resolved_device,
                baseline_report=orig_judged,
                bootstrap_resamples=config.training.bootstrap_resamples,
                bootstrap_seed=config.training.seed,
            )
            judged_results["4_qat_merged_recalibrated"] = serialize_judged_pool_report(merged_judged)
    finally:
        del model
        gc.collect()
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()

    if run_full_corpus:
        target_fc_langs = tuple(
            full_corpus_languages
            if full_corpus_languages is not None
            else config.runtime.full_corpus_eval_languages
        )
        target_fc_models = tuple(
            full_corpus_models
            if full_corpus_models is not None
            else config.runtime.full_corpus_eval_models
        )
        resolved_partial_path = (
            Path(intermediate_full_corpus_report_path)
            if intermediate_full_corpus_report_path is not None
            else (Path(config.storage.logs_dir) / f"{ckpt_prefix}_full_corpus_partial.json")
        )

        active_fc_models: dict[str, Any] = {}
        try:
            for lbl in target_fc_models:
                if lbl == "1_fp16_original":
                    active_fc_models[lbl] = _make_fresh_backbone()
                elif lbl == "2_ptq_step0_mse":
                    m_ptq = _make_fresh_backbone()
                    inject_mixed_kquant_qat(m_ptq, config)
                    active_fc_models[lbl] = m_ptq
                elif lbl == "3_qat_final_epoch":
                    if resolved_final_ckpt.is_file():
                        m_fin = _make_fresh_backbone()
                        inject_mixed_kquant_qat(m_fin, config)
                        load_checkpoint_weights_into_qat_model(m_fin, resolved_final_ckpt)
                        active_fc_models[lbl] = m_fin
                elif lbl == "4_qat_merged_recalibrated":
                    if resolved_merged_ckpt.is_file():
                        m_mrg = _make_fresh_backbone()
                        inject_mixed_kquant_qat(m_mrg, config)
                        load_checkpoint_weights_into_qat_model(m_mrg, resolved_merged_ckpt)
                        active_fc_models[lbl] = m_mrg
                else:
                    raise ValueError(f"Unsupported full_corpus model label: {lbl!r}")

            if active_fc_models:
                multi_reports = evaluate_full_corpus_hps(
                    active_fc_models,
                    tokenizer,
                    config=config,
                    languages=target_fc_langs,
                    local_corpus_shards_by_lang=local_corpus_shards_by_lang,
                    baseline_model_label="1_fp16_original",
                    eval_batch_size=config.runtime.full_corpus_eval_batch_size,
                    max_seq_length=config.training.student_max_seq_length,
                    top_k_depth=config.runtime.full_corpus_top_k,
                    amp_dtype=config.runtime.amp_dtype,
                    sort_by_length=True,
                    device=resolved_device,
                    intermediate_report_path=resolved_partial_path,
                    resume_completed_languages=True,
                    bootstrap_resamples=config.training.bootstrap_resamples,
                    bootstrap_seed=config.training.seed,
                    hf_token=hf_token,
                )
                for lang, lang_rep_map in multi_reports.items():
                    full_corpus_results[lang] = {
                        lbl: serialize_full_corpus_report(rep)
                        for lbl, rep in lang_rep_map.items()
                    }
        finally:
            active_fc_models.clear()
            gc.collect()
            if resolved_device.type == "cuda":
                torch.cuda.empty_cache()

    ko_compat = full_corpus_results.get("ko", {})
    output_bundle: dict[str, Any] = {
        "judged_pool": judged_results,
        "full_corpus": full_corpus_results,
        "ko_full_corpus": ko_compat,
    }
    resolved_report_out = (
        Path(report_output_path)
        if report_output_path is not None
        else (Path(config.storage.logs_dir) / config.runtime.final_eval_report_filename)
    )
    save_json_atomic(output_bundle, resolved_report_out)
    output_bundle["report_path"] = str(resolved_report_out)
    return output_bundle


def run_phase1c_four_way_evaluation(
    config: Phase1Config,
    *,
    final_epoch_checkpoint_path: str | Path | None = None,
    merged_checkpoint_path: str | Path | None = None,
    run_ko_full_corpus: bool = False,
    local_ko_corpus_shard_paths: Sequence[str | Path] | None = None,
    report_output_path: str | Path | None = None,
    backbone_factory: Callable[[], Any] | None = None,
    tokenizer_factory: Callable[[], Any] | None = None,
    device: Any = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Phase 1-C 하위 호환 4종 평가 진입점 (4개 모델 전체 `ko` Full-Corpus 지원)."""
    local_map = (
        {"ko": local_ko_corpus_shard_paths}
        if local_ko_corpus_shard_paths is not None
        else None
    )
    return run_qat_evaluation(
        config,
        final_epoch_checkpoint_path=final_epoch_checkpoint_path,
        merged_checkpoint_path=merged_checkpoint_path,
        run_full_corpus=run_ko_full_corpus,
        full_corpus_languages=("ko",),
        full_corpus_models=(
            "1_fp16_original",
            "2_ptq_step0_mse",
            "3_qat_final_epoch",
            "4_qat_merged_recalibrated",
        ),
        local_corpus_shards_by_lang=local_map,
        intermediate_full_corpus_report_path=None,
        report_output_path=report_output_path,
        backbone_factory=backbone_factory,
        tokenizer_factory=tokenizer_factory,
        device=device,
        hf_token=hf_token,
    )
