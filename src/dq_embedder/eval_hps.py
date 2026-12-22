"""FP32 고정밀 채점(HPS) 검색 평가기 및 표준 라이브러리 전용 순위·신뢰구간 지표 (`D-004`, `D-010`).

로컬 표준 라이브러리 환경에서도 `nDCG@10`, `MRR@10`, Top-K Churn/Retention, Paired Bootstrap CI를
즉시 검증할 수 있도록 최상위 임포트에서는 `torch`, `transformers`, `huggingface_hub`를 절대 로드하지 않는다.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
import gzip
import json
import math
from pathlib import Path
import random
import shutil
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
    """다국어(`ko`/`ja`/`zh`) Judged-Pool FP32 HPS 종합 평가 리포트."""

    model_label: str
    scores_dtype: str
    eval_batch_size: int
    total_queries: int
    macro_ndcg_at_10: float
    macro_mrr_at_10: float
    per_language: Mapping[str, LanguageJudgedEvalMetrics]
    overall_ndcg_bootstrap_vs_baseline: PairedBootstrapResult | None = None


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


def encode_texts_student_hps(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 32,
    max_seq_length: int = 512,
    amp_dtype: str = "fp16",
    device: Any = None,
) -> torch.Tensor:
    """고정 평가 배치 크기로 텍스트를 인코딩하고 위치 `0` `[CLS]` 표현을 FP32 HPS 정규화해 반환한다."""
    import torch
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

    was_training = bool(getattr(model, "training", False))
    model.eval()
    use_cuda_amp = resolved_device.type == "cuda" and amp_dtype in {"fp16", "bf16"}
    ac_dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16

    chunks: list[torch.Tensor] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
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
                chunks.append(cls_fp32.detach().to(device="cpu", dtype=torch.float32))
    finally:
        if was_training:
            model.train()

    merged = torch.cat(chunks, dim=0)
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
    """`dev_{ko,ja,zh}` Judged-Pool을 고정 배치로 인코딩하고 FP32 HPS(`scores.dtype == torch.float32`)에서 평가한다."""
    import torch

    if records_by_lang is not None:
        resolved_records: Mapping[str, Sequence[MiraclRecord]] = records_by_lang
    else:
        if prepared_dir is None:
            raise ValueError("Either prepared_dir or records_by_lang must be provided")
        resolved_records = _load_dev_records_by_language(
            prepared_dir,
            languages,
            max_total_queries=max_total_queries,
        )

    if not resolved_records:
        raise ValueError("No dev records available for Judged-Pool HPS evaluation")

    per_lang_metrics: dict[str, LanguageJudgedEvalMetrics] = {}
    all_base_ndcgs: list[float] = []
    all_cand_ndcgs: list[float] = []
    observed_dtype_str = "torch.float32"

    for lang in languages:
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
                raise ValueError(f"Dev query {rec.query_id!r} has zero resolved positive documents")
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
                raise FloatingPointError(f"Non-finite HPS similarity score on query {query_id!r}")
            observed_dtype_str = str(scores.dtype)

            # 결정론적 동점 처리를 위해 (-score, original_idx) 순으로 정렬한다.
            score_list = scores.tolist()
            ranked_indices = sorted(
                range(num_cands),
                key=lambda idx: (-float(score_list[idx]), idx),
            )
            ranked_doc_ids = [cand_ids[idx] for idx in ranked_indices]
            ranked_rels = [1 if doc_id in pos_set else 0 for doc_id in ranked_doc_ids]

            ndcgs.append(compute_ndcg_at_k(ranked_rels, k=10, total_relevant=len(pos_set)))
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

    return JudgedPoolEvalReport(
        model_label=model_label,
        scores_dtype=observed_dtype_str,
        eval_batch_size=eval_batch_size,
        total_queries=total_q,
        macro_ndcg_at_10=macro_ndcg,
        macro_mrr_at_10=macro_mrr,
        per_language=per_lang_metrics,
        overall_ndcg_bootstrap_vs_baseline=overall_boot,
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
    """`dev_ko.jsonl`(213질의) 쿼리를 FP32로 고정한 뒤 `miracl-corpus-v1.0-ko/docs-*.jsonl.gz`를
    제너레이터 청크로 순회하며 실행 중 Top-100 후보만 FP32 HPS로 갱신한다 (`D-010`).
    """
    import torch
    from dq_embedder.miracl_fetch import (
        _create_default_repo_file_downloader,
        _create_default_repo_file_lister,
        discover_miracl_corpus_files,
        download_file_with_retry,
    )

    if isinstance(top_k_depth, bool) or top_k_depth < 10:
        raise ValueError(f"top_k_depth must be >= 10, got {top_k_depth!r}")

    if dev_ko_jsonl_path is not None:
        resolved_dev_ko = Path(dev_ko_jsonl_path)
    elif config is not None:
        resolved_dev_ko = Path(config.paths.prepared_dir) / "dev_ko.jsonl"
    else:
        raise ValueError("Either dev_ko_jsonl_path or config must be provided")

    max_corrupt = config.data.max_corrupt_row_ratio if config is not None else 0.01
    dev_records = list(iter_miracl_records(resolved_dev_ko, max_corrupt_row_ratio=max_corrupt))
    if not dev_records:
        raise ValueError(f"No dev_ko records found in {resolved_dev_ko}")

    query_ids = tuple(rec.query_id for rec in dev_records)
    query_texts = [rec.query_text.strip() for rec in dev_records]
    relevant_sets = [frozenset(rec.positive_doc_ids) for rec in dev_records]
    num_queries = len(dev_records)

    if device is not None:
        resolved_device = torch.device(device)
    else:
        first_param = next(model.parameters(), None)
        resolved_device = first_param.device if first_param is not None else torch.device("cpu")

    query_vecs_fp32 = encode_texts_student_hps(
        model,
        tokenizer,
        query_texts,
        batch_size=eval_batch_size,
        max_seq_length=max_seq_length,
        amp_dtype=amp_dtype,
        device=resolved_device,
    ).to(device=resolved_device, dtype=torch.float32)
    assert query_vecs_fp32.dtype == torch.float32

    running_scores = torch.empty((num_queries, 0), dtype=torch.float32)
    running_doc_ids: list[list[str]] = [[] for _ in range(num_queries)]
    total_streamed_docs = 0
    observed_scores_dtype = "torch.float32"

    def _consume_shard_file(shard_file: Path) -> None:
        nonlocal running_scores, running_doc_ids, total_streamed_docs, observed_scores_dtype
        for chunk_ids, chunk_texts in _iter_corpus_passage_chunks(
            shard_file,
            chunk_size=corpus_chunk_size,
            max_corrupt_row_ratio=max_corrupt,
        ):
            total_streamed_docs += len(chunk_ids)
            chunk_vecs_fp32 = encode_texts_student_hps(
                model,
                tokenizer,
                chunk_texts,
                batch_size=eval_batch_size,
                max_seq_length=max_seq_length,
                amp_dtype=amp_dtype,
                device=resolved_device,
            ).to(device=resolved_device, dtype=torch.float32)
            assert chunk_vecs_fp32.dtype == torch.float32

            chunk_scores = (query_vecs_fp32 @ chunk_vecs_fp32.transpose(0, 1)).to(
                device="cpu", dtype=torch.float32
            )
            assert chunk_scores.dtype == torch.float32
            if not bool(torch.isfinite(chunk_scores).all()):
                raise FloatingPointError("Non-finite similarity score during ko full-corpus streaming")
            observed_scores_dtype = str(chunk_scores.dtype)

            combined_scores = torch.cat([running_scores, chunk_scores], dim=1)
            keep_k = min(top_k_depth, int(combined_scores.shape[1]))
            top_vals, top_indices = torch.topk(
                combined_scores,
                k=keep_k,
                dim=1,
                largest=True,
                sorted=True,
            )
            prev_width = int(running_scores.shape[1])
            top_idx_rows = top_indices.tolist()
            new_doc_ids: list[list[str]] = []
            for q_row in range(num_queries):
                prev_ids = running_doc_ids[q_row]
                selected_ids = [
                    prev_ids[col] if col < prev_ids.__len__() and col < prev_width else chunk_ids[col - prev_width]
                    for col in top_idx_rows[q_row]
                ]
                new_doc_ids.append(selected_ids)
            running_scores = top_vals
            running_doc_ids = new_doc_ids

    if local_corpus_shard_paths is not None:
        if not local_corpus_shard_paths:
            raise ValueError("local_corpus_shard_paths cannot be empty when provided")
        for raw_shard in local_corpus_shard_paths:
            shard_path = Path(raw_shard)
            if not shard_path.is_file():
                raise FileNotFoundError(f"Local ko corpus shard not found: {shard_path}")
            _consume_shard_file(shard_path)
    else:
        if config is None:
            raise ValueError("config is required when downloading remote ko corpus shards")
        corpus_repo_id = config.miracl_prep.corpus_repo_id
        if not is_allowed_dataset(config.data.dataset_name) or "miracl" not in corpus_repo_id.lower():
            raise ValueError(f"Disallowed corpus repository: {corpus_repo_id!r}")

        lister = list_repo_files_fn or _create_default_repo_file_lister(hf_token)
        downloader = download_file_fn or _create_default_repo_file_downloader(hf_token)
        remote_shards = discover_miracl_corpus_files(lister(corpus_repo_id), lang="ko")

        tmp_root = Path(config.paths.tmp_dir)
        tmp_existed_before = tmp_root.exists()
        staging_dir = tmp_root / "phase1c_ko_full_corpus"
        staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            for remote_rel_path in remote_shards:
                downloaded = download_file_with_retry(
                    downloader,
                    repo_id=corpus_repo_id,
                    remote_filename=remote_rel_path,
                    target_dir=staging_dir,
                    max_retries=config.miracl_prep.download_max_retries,
                    initial_backoff_sec=config.miracl_prep.retry_initial_backoff_sec,
                )
                try:
                    _consume_shard_file(downloaded)
                finally:
                    if should_cleanup_downloaded_shards and downloaded.is_file():
                        downloaded.unlink()
        finally:
            if should_cleanup_downloaded_shards and staging_dir.is_dir():
                shutil.rmtree(staging_dir)
            if should_cleanup_downloaded_shards and not tmp_existed_before and tmp_root.is_dir():
                if not any(tmp_root.iterdir()):
                    tmp_root.rmdir()

    if total_streamed_docs <= 0:
        raise ValueError("Zero documents were streamed during ko full-corpus evaluation")

    per_query_ndcg: list[float] = []
    per_query_mrr: list[float] = []
    top10_by_query: dict[str, tuple[str, ...]] = {}

    for q_row, qid in enumerate(query_ids):
        rel_set = relevant_sets[q_row]
        retrieved_ids = running_doc_ids[q_row]
        rels = [1 if doc_id in rel_set else 0 for doc_id in retrieved_ids]
        per_query_ndcg.append(compute_ndcg_at_k(rels, k=10, total_relevant=len(rel_set)))
        per_query_mrr.append(compute_mrr_at_k(rels, k=10))
        top10_by_query[qid] = tuple(retrieved_ids[:10])

    boot_vs_base: PairedBootstrapResult | None = None
    if baseline_report is not None:
        if baseline_report.query_ids != query_ids:
            raise ValueError("Baseline query_ids mismatch in ko full-corpus paired bootstrap")
        boot_vs_base = compute_paired_bootstrap_ci(
            baseline_report.per_query_ndcg,
            per_query_ndcg,
            num_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )

    return FullCorpusEvalReport(
        model_label=model_label,
        lang="ko",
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


def format_four_way_comparison_table(eval_summary: Mapping[str, Any]) -> str:
    """원본 FP16 · 0-step PTQ · QAT 최종 에폭 · 병합+MSE 재보정 4종 비교 결과를 마크다운/텍스트 표로 포맷한다."""
    judged_map = eval_summary.get("judged_pool", {})
    if not isinstance(judged_map, Mapping):
        return ""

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
        boot = entry.get("overall_ndcg_bootstrap_vs_baseline")
        if isinstance(boot, Mapping):
            ci_str = f"{float(boot['mean_diff']):+.4f} [{float(boot['ci_lower']):+.4f}, {float(boot['ci_upper']):+.4f}]"
        else:
            ci_str = "baseline"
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
    """원본 FP16 vs 0-step PTQ vs QAT 최종 에폭 vs 마스터 병합+MSE 재보정 4종 모델을 순차 FP32 HPS 평가한다."""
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
    resolved_final_ckpt = (
        Path(final_epoch_checkpoint_path)
        if final_epoch_checkpoint_path is not None
        else (checkpoints_dir / f"phase1c_epoch_{config.training.epochs}.pt")
    )
    if not resolved_final_ckpt.is_file():
        fallback_latest = checkpoints_dir / "phase1c_latest.pt"
        if fallback_latest.is_file():
            resolved_final_ckpt = fallback_latest

    resolved_merged_ckpt = (
        Path(merged_checkpoint_path)
        if merged_checkpoint_path is not None
        else (checkpoints_dir / "phase1c_merged_recalibrated.pt")
    )

    tokenizer = (
        tokenizer_factory()
        if tokenizer_factory is not None
        else load_gte_student_tokenizer(config.model.student_name, hf_token=hf_token)
    )
    model = (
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

    judged_results: dict[str, dict[str, Any]] = {}
    ko_full_results: dict[str, dict[str, Any]] = {}

    try:
        # 1. 원본 FP16/FP32 학생 모델 (기준선)
        orig_judged = evaluate_judged_pool_hps(
            model,
            tokenizer,
            prepared_dir=config.paths.prepared_dir,
            languages=config.data.languages,
            model_label="1_fp16_original",
            eval_batch_size=config.training.eval_batch_size,
            max_seq_length=config.training.student_max_seq_length,
            amp_dtype=config.runtime.amp_dtype,
            device=resolved_device,
            bootstrap_resamples=config.training.bootstrap_resamples,
            bootstrap_seed=config.training.seed,
        )
        judged_results["1_fp16_original"] = serialize_judged_pool_report(orig_judged)

        orig_ko_full: FullCorpusEvalReport | None = None
        if run_ko_full_corpus:
            orig_ko_full = evaluate_ko_full_corpus_hps(
                model,
                tokenizer,
                config=config,
                local_corpus_shard_paths=local_ko_corpus_shard_paths,
                model_label="1_fp16_original",
                eval_batch_size=config.training.eval_batch_size,
                max_seq_length=config.training.student_max_seq_length,
                top_k_depth=config.runtime.full_corpus_top_k,
                amp_dtype=config.runtime.amp_dtype,
                device=resolved_device,
                bootstrap_resamples=config.training.bootstrap_resamples,
                bootstrap_seed=config.training.seed,
                hf_token=hf_token,
            )
            ko_full_results["1_fp16_original"] = serialize_full_corpus_report(orig_ko_full)

        # 2. 0-step MSE-Optimal 초기화 QAT(PTQ)
        inject_mixed_kquant_qat(model, config)
        ptq_judged = evaluate_judged_pool_hps(
            model,
            tokenizer,
            prepared_dir=config.paths.prepared_dir,
            languages=config.data.languages,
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

        if run_ko_full_corpus:
            ptq_ko = evaluate_ko_full_corpus_hps(
                model,
                tokenizer,
                config=config,
                local_corpus_shard_paths=local_ko_corpus_shard_paths,
                model_label="2_ptq_step0_mse",
                eval_batch_size=config.training.eval_batch_size,
                max_seq_length=config.training.student_max_seq_length,
                top_k_depth=config.runtime.full_corpus_top_k,
                amp_dtype=config.runtime.amp_dtype,
                device=resolved_device,
                baseline_report=orig_ko_full,
                bootstrap_resamples=config.training.bootstrap_resamples,
                bootstrap_seed=config.training.seed,
                hf_token=hf_token,
            )
            ko_full_results["2_ptq_step0_mse"] = serialize_full_corpus_report(ptq_ko)

        # 3. QAT 최종 에폭 모델
        if resolved_final_ckpt.is_file():
            load_checkpoint_weights_into_qat_model(model, resolved_final_ckpt)
            final_judged = evaluate_judged_pool_hps(
                model,
                tokenizer,
                prepared_dir=config.paths.prepared_dir,
                languages=config.data.languages,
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

            if run_ko_full_corpus:
                final_ko = evaluate_ko_full_corpus_hps(
                    model,
                    tokenizer,
                    config=config,
                    local_corpus_shard_paths=local_ko_corpus_shard_paths,
                    model_label="3_qat_final_epoch",
                    eval_batch_size=config.training.eval_batch_size,
                    max_seq_length=config.training.student_max_seq_length,
                    top_k_depth=config.runtime.full_corpus_top_k,
                    amp_dtype=config.runtime.amp_dtype,
                    device=resolved_device,
                    baseline_report=orig_ko_full,
                    bootstrap_resamples=config.training.bootstrap_resamples,
                    bootstrap_seed=config.training.seed,
                    hf_token=hf_token,
                )
                ko_full_results["3_qat_final_epoch"] = serialize_full_corpus_report(final_ko)

        # 4. FP32 마스터 평균 병합 + G=32 MSE 스케일 재보정 모델
        if resolved_merged_ckpt.is_file():
            load_checkpoint_weights_into_qat_model(model, resolved_merged_ckpt)
            merged_judged = evaluate_judged_pool_hps(
                model,
                tokenizer,
                prepared_dir=config.paths.prepared_dir,
                languages=config.data.languages,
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

            if run_ko_full_corpus:
                merged_ko = evaluate_ko_full_corpus_hps(
                    model,
                    tokenizer,
                    config=config,
                    local_corpus_shard_paths=local_ko_corpus_shard_paths,
                    model_label="4_qat_merged_recalibrated",
                    eval_batch_size=config.training.eval_batch_size,
                    max_seq_length=config.training.student_max_seq_length,
                    top_k_depth=config.runtime.full_corpus_top_k,
                    amp_dtype=config.runtime.amp_dtype,
                    device=resolved_device,
                    baseline_report=orig_ko_full,
                    bootstrap_resamples=config.training.bootstrap_resamples,
                    bootstrap_seed=config.training.seed,
                    hf_token=hf_token,
                )
                ko_full_results["4_qat_merged_recalibrated"] = serialize_full_corpus_report(merged_ko)
    finally:
        del model
        gc.collect()
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()

    output_bundle: dict[str, Any] = {
        "judged_pool": judged_results,
        "ko_full_corpus": ko_full_results,
    }
    resolved_report_out = (
        Path(report_output_path)
        if report_output_path is not None
        else (Path(config.storage.logs_dir) / "phase1c_final_eval_report.json")
    )
    save_json_atomic(output_bundle, resolved_report_out)
    output_bundle["report_path"] = str(resolved_report_out)
    return output_bundle
