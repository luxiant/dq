"""FP32 고정밀 채점(HPS) 경계, 코퍼스 Z-정렬 및 4항 증류 손실 (`D-004`, `D-010`).

반정밀(FP16/BF16)로 계산된 유사도와 작은 증류 온도(`tau = 0.05`)가 만나면 지수 함수
언더플로우·오버플로우가 발생하므로, 모든 풀링 정규화·코퍼스 Z-점수 정렬·4항 손실 함수는
진입 즉시 `torch.float32`로 업캐스팅하고 `NaN`/`Inf` 검출 시 `FloatingPointError`를
즉시 발생시킨다 (Fail-Loud).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F


class CorpusScoreStats(NamedTuple):
    """48개 교사 샤드 전역 스트리밍 통계 `(mu_qwen, sigma_qwen, mu_bge, sigma_bge)` (`D-010`)."""

    mu_qwen: float
    sigma_qwen: float
    mu_bge: float
    sigma_bge: float


def _ensure_finite_fp32(tensor: torch.Tensor, tensor_label: str) -> torch.Tensor:
    """입출력을 `torch.float32`로 승격(HPS 경계)하고 비유한 값을 즉시 차단한다."""
    promoted = tensor.to(dtype=torch.float32)
    if not bool(torch.isfinite(promoted).all()):
        raise FloatingPointError(f"Non-finite value (NaN or Inf) detected in {tensor_label}")
    return promoted


def _update_chan_welford_batch(
    count_a: int,
    mean_a: float,
    m2_a: float,
    values_1d: torch.Tensor,
) -> tuple[int, float, float]:
    """단일 1D 점수 텐서에 대해 FP64 Chan 병렬 Welford 업데이트를 수행한다 (전체 리스트 적재 금지)."""
    vals_fp64 = values_1d.reshape(-1).to(dtype=torch.float64)
    count_b = int(vals_fp64.numel())
    if count_b == 0:
        return count_a, mean_a, m2_a

    mean_b = float(vals_fp64.mean().item())
    centered_b = vals_fp64 - mean_b
    m2_b = float(torch.sum(centered_b * centered_b).item())

    if count_a == 0:
        return count_b, mean_b, m2_b

    total_count = count_a + count_b
    delta = mean_b - mean_a
    combined_mean = mean_a + delta * (float(count_b) / float(total_count))
    combined_m2 = (
        m2_a
        + m2_b
        + (delta * delta) * (float(count_a) * float(count_b) / float(total_count))
    )
    return total_count, combined_mean, combined_m2


def _iter_score_pairs_from_path(
    shards_path: Path,
    *,
    extract_manifest_filename: str,
    allowed_languages: frozenset[str] | None = None,
    excluded_languages: frozenset[str] = frozenset(),
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """`extract_manifest.json` 또는 샤드 디렉토리를 스트리밍으로 순회해 `(qwen, bge)` 점수 쌍을 방출한다."""
    from dq_embedder.shard_io import iter_teacher_shard_records

    shard_file_pairs: list[tuple[Path, Path]] = []
    manifest_file: Path | None = None
    if shards_path.is_file():
        manifest_file = shards_path
        base_dir = shards_path.parent
    elif shards_path.is_dir():
        candidate_manifest = shards_path / extract_manifest_filename
        base_dir = shards_path
        if candidate_manifest.is_file():
            manifest_file = candidate_manifest
    else:
        raise FileNotFoundError(f"Teacher shards source not found: {shards_path}")

    if manifest_file is not None:
        with manifest_file.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("shards"), Mapping):
            raise ValueError(f"Invalid extract manifest schema in {manifest_file}")
        raw_shards = payload["shards"]
        assert isinstance(raw_shards, Mapping)
        for shard_key in sorted(raw_shards.keys()):
            entry = raw_shards[shard_key]
            if not isinstance(entry, Mapping):
                raise ValueError(f"Invalid shard entry {shard_key!r} in {manifest_file}")
            shard_lang = str(entry.get("lang") or str(shard_key).split("_", 1)[0])
            if shard_lang in excluded_languages:
                continue
            if allowed_languages is not None and shard_lang not in allowed_languages:
                continue
            raw_jsonl = (
                entry.get("manifest_filename")
                or entry.get("manifest_path")
                or entry.get("manifest_jsonl")
                or (
                    f"{shard_key}.manifest.jsonl"
                    if (base_dir / f"{shard_key}.manifest.jsonl").is_file()
                    else f"{shard_key}.jsonl"
                )
            )
            raw_tensors = (
                entry.get("safetensors_filename")
                or entry.get("safetensors_path")
                or entry.get("tensors_path")
                or f"{shard_key}.safetensors"
            )
            jsonl_path = Path(str(raw_jsonl))
            tensors_path = Path(str(raw_tensors))
            if not jsonl_path.is_absolute():
                jsonl_path = (
                    (base_dir / jsonl_path)
                    if (base_dir / jsonl_path).is_file()
                    else (base_dir / jsonl_path.name)
                )
            if not tensors_path.is_absolute():
                tensors_path = (
                    (base_dir / tensors_path)
                    if (base_dir / tensors_path).is_file()
                    else (base_dir / tensors_path.name)
                )
            shard_file_pairs.append((jsonl_path, tensors_path))
    else:
        seen_tensors: set[Path] = set()
        for jsonl_path in sorted(shards_path.glob("*.manifest.jsonl")):
            stem_prefix = jsonl_path.name[: -len(".manifest.jsonl")]
            shard_lang = stem_prefix.split("_", 1)[0]
            if shard_lang in excluded_languages:
                continue
            if allowed_languages is not None and shard_lang not in allowed_languages:
                continue
            tensors_path = shards_path / f"{stem_prefix}.safetensors"
            if tensors_path.is_file():
                shard_file_pairs.append((jsonl_path, tensors_path))
                seen_tensors.add(tensors_path)
        for jsonl_path in sorted(shards_path.glob("*.jsonl")):
            if jsonl_path.name.endswith(".manifest.jsonl"):
                continue
            shard_lang = jsonl_path.stem.split("_", 1)[0]
            if shard_lang in excluded_languages:
                continue
            if allowed_languages is not None and shard_lang not in allowed_languages:
                continue
            tensors_path = jsonl_path.with_suffix(".safetensors")
            if tensors_path.is_file() and tensors_path not in seen_tensors:
                shard_file_pairs.append((jsonl_path, tensors_path))

    if not shard_file_pairs:
        raise ValueError(f"No teacher shards discovered in {shards_path}")

    for jsonl_path, tensors_path in shard_file_pairs:
        for record in iter_teacher_shard_records(jsonl_path, tensors_path):
            if record.lang in excluded_languages:
                continue
            if allowed_languages is not None and record.lang not in allowed_languages:
                continue
            yield record.qwen_scores_fp32, record.bge_scores_fp32


def compute_corpus_score_stats(
    shards_source: str | Path | Iterable[Any],
    *,
    extract_manifest_filename: str = "extract_manifest.json",
    allowed_languages: Sequence[str] | None = None,
    excluded_languages: Sequence[str] = (),
) -> CorpusScoreStats:
    """교사 추출 샤드 전체를 스트리밍으로 1-pass 순회해 전역 `(mu_Q, sigma_Q, mu_B, sigma_B)`를 계산한다 (`D-010`, `D-011`).

    전체 코퍼스 점수를 리스트로 메모리에 적재하지 않고 FP64 Chan-Welford 온라인 누산기를 사용하며,
    `excluded_languages`(예: 봉인 평가 언어 `de`, `yo`)는 전역 Z-점수 통계에서 완전히 배제한다.
    """
    allowed_set = frozenset(allowed_languages) if allowed_languages is not None else None
    excluded_set = frozenset(excluded_languages)
    if allowed_set is not None and (allowed_set & excluded_set):
        overlap = sorted(allowed_set & excluded_set)
        raise ValueError(
            f"allowed_languages and excluded_languages must be disjoint in compute_corpus_score_stats, "
            f"overlap: {overlap}"
        )

    if isinstance(shards_source, (str, Path)):
        score_pair_stream: Iterable[Any] = _iter_score_pairs_from_path(
            Path(shards_source),
            extract_manifest_filename=extract_manifest_filename,
            allowed_languages=allowed_set,
            excluded_languages=excluded_set,
        )
    else:
        score_pair_stream = shards_source

    total_count = 0
    mean_qwen = 0.0
    m2_qwen = 0.0
    mean_bge = 0.0
    m2_bge = 0.0

    for item in score_pair_stream:
        if hasattr(item, "qwen_scores_fp32") and hasattr(item, "bge_scores_fp32"):
            rec_lang = getattr(item, "lang", None)
            if isinstance(rec_lang, str):
                if rec_lang in excluded_set:
                    continue
                if allowed_set is not None and rec_lang not in allowed_set:
                    continue
            qwen_tensor = item.qwen_scores_fp32
            bge_tensor = item.bge_scores_fp32
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], (str, Path))
            and isinstance(item[1], (str, Path))
        ):
            from dq_embedder.shard_io import iter_teacher_shard_records

            for sub_record in iter_teacher_shard_records(item[0], item[1]):
                if sub_record.lang in excluded_set:
                    continue
                if allowed_set is not None and sub_record.lang not in allowed_set:
                    continue
                q_sub = _ensure_finite_fp32(sub_record.qwen_scores_fp32, "corpus_qwen_scores")
                b_sub = _ensure_finite_fp32(sub_record.bge_scores_fp32, "corpus_bge_scores")
                if q_sub.numel() != b_sub.numel():
                    raise ValueError("Mismatched Qwen/BGE candidate count in teacher shard record")
                prev_count = total_count
                total_count, mean_qwen, m2_qwen = _update_chan_welford_batch(
                    prev_count, mean_qwen, m2_qwen, q_sub
                )
                _, mean_bge, m2_bge = _update_chan_welford_batch(
                    prev_count, mean_bge, m2_bge, b_sub
                )
            continue
        elif (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], torch.Tensor)
            and isinstance(item[1], torch.Tensor)
        ):
            qwen_tensor, bge_tensor = item
        else:
            raise TypeError(
                "compute_corpus_score_stats expects a path, TeacherShardRecord iterable, "
                "(manifest_path, safetensors_path) pairs, or (qwen_tensor, bge_tensor) pairs"
            )

        qwen_fp32 = _ensure_finite_fp32(qwen_tensor, "corpus_qwen_scores")
        bge_fp32 = _ensure_finite_fp32(bge_tensor, "corpus_bge_scores")
        if qwen_fp32.numel() != bge_fp32.numel():
            raise ValueError(
                f"Mismatched Qwen/BGE score counts: {qwen_fp32.numel()} vs {bge_fp32.numel()}"
            )
        prev_count = total_count
        total_count, mean_qwen, m2_qwen = _update_chan_welford_batch(
            prev_count, mean_qwen, m2_qwen, qwen_fp32
        )
        _, mean_bge, m2_bge = _update_chan_welford_batch(
            prev_count, mean_bge, m2_bge, bge_fp32
        )

    if total_count <= 0:
        raise ValueError("Cannot compute corpus score statistics from zero passage scores")

    sigma_qwen = math.sqrt(max(0.0, m2_qwen / float(total_count)))
    sigma_bge = math.sqrt(max(0.0, m2_bge / float(total_count)))
    return CorpusScoreStats(
        mu_qwen=float(mean_qwen),
        sigma_qwen=float(sigma_qwen),
        mu_bge=float(mean_bge),
        sigma_bge=float(sigma_bge),
    )


def normalize_cls_embeddings_hps(
    hidden_states: torch.Tensor,
    *,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """`CLS` 표현(또는 풀링된 2D 텐서)을 FP32로 먼저 승격한 뒤 L2 정규화한다 (`D-001`, `D-004`)."""
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    if hidden_states.ndim == 3:
        cls_slice = hidden_states[:, 0, :]
    elif hidden_states.ndim == 2:
        cls_slice = hidden_states
    else:
        raise ValueError(
            f"hidden_states must be 2D (batch, dim) or 3D (batch, seq, dim), got shape {tuple(hidden_states.shape)}"
        )
    cls_fp32 = _ensure_finite_fp32(cls_slice, "hidden_states_cls")
    normalized = F.normalize(cls_fp32, p=2.0, dim=-1, eps=eps)
    return _ensure_finite_fp32(normalized, "normalized_cls_embeddings")


def compute_cosine_similarity_matrix_hps(
    left_embeddings: torch.Tensor,
    right_embeddings: torch.Tensor,
) -> torch.Tensor:
    """L2 정규화 임베딩 쌍 사이의 코사인 유사도 행렬을 FP32 HPS 경계에서 계산한다."""
    left_norm = normalize_cls_embeddings_hps(left_embeddings)
    right_norm = normalize_cls_embeddings_hps(right_embeddings)
    similarity = left_norm @ right_norm.transpose(0, 1)
    return _ensure_finite_fp32(similarity, "cosine_similarity_matrix")


def minmax_normalize_scores(
    scores: torch.Tensor,
    *,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """`Loss.lean`의 `minMaxNormalizeScores`와 동일하게 후보군 축(`dim=-1`)을 `[0, 1]`로 정규화한다 (호환 보존)."""
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    scores_fp32 = _ensure_finite_fp32(scores, "candidate_scores")
    if scores_fp32.ndim not in {1, 2} or scores_fp32.shape[-1] == 0:
        raise ValueError(f"scores must be non-empty 1D or 2D tensor, got shape {tuple(scores_fp32.shape)}")

    min_vals = scores_fp32.amin(dim=-1, keepdim=True)
    max_vals = scores_fp32.amax(dim=-1, keepdim=True)
    span = max_vals - min_vals
    is_degenerate = span <= eps
    safe_span = torch.where(is_degenerate, torch.ones_like(span), span)
    normalized = torch.where(
        is_degenerate,
        torch.zeros_like(scores_fp32),
        (scores_fp32 - min_vals) / safe_span,
    )
    return _ensure_finite_fp32(normalized, "minmax_normalized_scores")


def combine_teacher_scores(
    qwen_scores: torch.Tensor,
    bge_scores: torch.Tensor,
    *,
    qwen_weight: float = 0.5,
    bge_weight: float = 0.5,
    minmax_eps: float = 1.0e-12,
) -> torch.Tensor:
    """Phase 0 호환용 후보군 내 Min-Max 결합 (`D-010` 본 학습에서는 `align_teacher_scores_zscore`를 사용한다)."""
    if qwen_scores.shape != bge_scores.shape:
        raise ValueError(
            f"Teacher score shapes must match: {tuple(qwen_scores.shape)} vs {tuple(bge_scores.shape)}"
        )
    if qwen_weight < 0.0 or bge_weight < 0.0 or (qwen_weight + bge_weight) <= 0.0:
        raise ValueError("Teacher weights must be non-negative with positive sum")

    norm_qwen = minmax_normalize_scores(qwen_scores, eps=minmax_eps)
    norm_bge = minmax_normalize_scores(bge_scores, eps=minmax_eps)
    combined = float(qwen_weight) * norm_qwen + float(bge_weight) * norm_bge
    return _ensure_finite_fp32(combined, "combined_teacher_scores")


def align_teacher_scores_zscore(
    qwen_scores: torch.Tensor,
    bge_scores: torch.Tensor,
    *,
    mu_qwen: float,
    sigma_qwen: float,
    mu_bge: float,
    sigma_bge: float,
    qwen_weight: float = 0.5,
    bge_weight: float = 0.5,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """`Loss.lean`의 `alignTeacherScoresZScore`와 1:1 일치하는 코퍼스 단위 Z-점수 정렬 결합 (`D-010`)."""
    if qwen_scores.shape != bge_scores.shape:
        raise ValueError(
            f"Teacher score shapes must match: {tuple(qwen_scores.shape)} vs {tuple(bge_scores.shape)}"
        )
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    for stat_label, stat_val in (
        ("mu_qwen", mu_qwen),
        ("sigma_qwen", sigma_qwen),
        ("mu_bge", mu_bge),
        ("sigma_bge", sigma_bge),
    ):
        if isinstance(stat_val, bool) or not math.isfinite(float(stat_val)):
            raise FloatingPointError(f"Non-finite corpus statistic {stat_label}={stat_val!r}")
    if sigma_qwen < 0.0 or sigma_bge < 0.0:
        raise ValueError("Corpus standard deviations sigma_qwen and sigma_bge must be non-negative")
    if qwen_weight < 0.0 or bge_weight < 0.0 or (qwen_weight + bge_weight) <= 0.0:
        raise ValueError("Teacher weights must be non-negative with positive sum")

    qwen_fp32 = _ensure_finite_fp32(qwen_scores, "qwen_scores")
    bge_fp32 = _ensure_finite_fp32(bge_scores, "bge_scores")
    if qwen_fp32.ndim not in {1, 2} or qwen_fp32.shape[-1] == 0:
        raise ValueError(f"Teacher scores must be non-empty 1D or 2D, got {tuple(qwen_fp32.shape)}")

    z_scale = 0.0 if float(sigma_bge) <= float(eps) else float(sigma_qwen) / float(sigma_bge)
    bge_aligned = float(mu_qwen) + z_scale * (bge_fp32 - float(mu_bge))
    aligned = float(qwen_weight) * qwen_fp32 + float(bge_weight) * bge_aligned
    return _ensure_finite_fp32(aligned, "aligned_teacher_scores")


def _resolve_positive_indices(
    positive_indices: int | torch.Tensor,
    scores_shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    num_candidates = scores_shape[-1]
    if len(scores_shape) == 1:
        if isinstance(positive_indices, int) and not isinstance(positive_indices, bool):
            idx_val = positive_indices
        elif isinstance(positive_indices, torch.Tensor) and positive_indices.ndim == 0:
            idx_val = int(positive_indices.item())
        else:
            raise ValueError("For 1D scores, positive_indices must be an int or 0D tensor")
        if idx_val < 0 or idx_val >= num_candidates:
            raise ValueError(f"positive_index {idx_val} out of range for {num_candidates} candidates")
        return torch.tensor(idx_val, dtype=torch.long, device=device)

    batch_size = scores_shape[0]
    if isinstance(positive_indices, int) and not isinstance(positive_indices, bool):
        if positive_indices < 0 or positive_indices >= num_candidates:
            raise ValueError(f"positive_index {positive_indices} out of range for {num_candidates} candidates")
        return torch.full((batch_size,), positive_indices, dtype=torch.long, device=device)
    if isinstance(positive_indices, torch.Tensor) and positive_indices.ndim == 1:
        if positive_indices.shape[0] != batch_size:
            raise ValueError(
                f"positive_indices length {positive_indices.shape[0]} != batch_size {batch_size}"
            )
        idx_tensor = positive_indices.to(dtype=torch.long, device=device)
        if bool(((idx_tensor < 0) | (idx_tensor >= num_candidates)).any()):
            raise ValueError("positive_indices contains out-of-range candidate index")
        return idx_tensor
    raise ValueError("For 2D scores, positive_indices must be an int or 1D tensor of shape (batch_size,)")


def _resolve_multi_positive_mask(
    positives: torch.Tensor | Sequence[int] | Sequence[Sequence[int]],
    scores_shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    """불리언 정답 마스크 또는 정답 인덱스 목록을 `scores_shape`와 정렬된 `torch.bool` 마스크로 변환한다."""
    num_candidates = scores_shape[-1]
    if isinstance(positives, torch.Tensor) and positives.dtype == torch.bool:
        if positives.shape != scores_shape:
            raise ValueError(
                f"Boolean positives mask shape {tuple(positives.shape)} != scores shape {tuple(scores_shape)}"
            )
        mask = positives.to(device=device)
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("Each query must have at least one positive candidate in P+")
        return mask

    if len(scores_shape) == 1:
        if isinstance(positives, torch.Tensor):
            if positives.ndim != 1 or positives.dtype == torch.bool:
                raise ValueError("1D scores expect 1D integer tensor or sequence of positive indices")
            raw_indices = [int(v) for v in positives.tolist()]
        elif isinstance(positives, Sequence) and not isinstance(positives, (str, bytes)):
            raw_indices = []
            for item in positives:
                if isinstance(item, bool) or not isinstance(item, int):
                    raise ValueError(f"Positive index must be an int, got {item!r}")
                raw_indices.append(item)
        else:
            raise ValueError("Unsupported positives specification for 1D scores")

        if not raw_indices:
            raise ValueError("Positive index set P+ must be non-empty")
        mask = torch.zeros(scores_shape, dtype=torch.bool, device=device)
        for idx in raw_indices:
            if idx < 0 or idx >= num_candidates:
                raise ValueError(f"Positive index {idx} out of range for {num_candidates} candidates")
            mask[idx] = True
        return mask

    batch_size = scores_shape[0]
    if not isinstance(positives, Sequence) or isinstance(positives, (str, bytes)):
        raise ValueError(
            "2D scores expect a (batch, candidates) boolean mask or sequence of positive index lists"
        )
    if len(positives) != batch_size:
        raise ValueError(f"positives batch length {len(positives)} != batch_size {batch_size}")

    mask = torch.zeros(scores_shape, dtype=torch.bool, device=device)
    for row_idx, row_positives in enumerate(positives):
        if not isinstance(row_positives, Sequence) or isinstance(row_positives, (str, bytes)):
            raise ValueError(f"positives[{row_idx}] must be a sequence of positive candidate indices")
        if len(row_positives) == 0:
            raise ValueError(f"positives[{row_idx}] must contain at least one positive index")
        for idx in row_positives:
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= num_candidates:
                raise ValueError(
                    f"Positive index {idx!r} at row {row_idx} out of range 0..{num_candidates - 1}"
                )
            mask[row_idx, idx] = True
    return mask


def build_false_negative_mask(
    combined_teacher_scores: torch.Tensor,
    positive_indices: int | torch.Tensor,
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    """단일 정답 호환용 거짓 음성 마스크 (`Loss.lean` `falseNegativeMask`)."""
    if margin < 0.0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    scores_fp32 = _ensure_finite_fp32(combined_teacher_scores, "combined_teacher_scores")
    if scores_fp32.ndim not in {1, 2} or scores_fp32.shape[-1] == 0:
        raise ValueError(f"combined_teacher_scores must be 1D or 2D, got shape {tuple(scores_fp32.shape)}")

    pos_idx_tensor = _resolve_positive_indices(positive_indices, scores_fp32.shape, scores_fp32.device)
    if scores_fp32.ndim == 1:
        pos_score = scores_fp32[pos_idx_tensor]
        mask = (scores_fp32 >= (pos_score + float(margin))).clone()
        mask[pos_idx_tensor] = False
        return mask

    pos_scores = scores_fp32.gather(dim=-1, index=pos_idx_tensor.unsqueeze(-1))
    mask = (scores_fp32 >= (pos_scores + float(margin))).clone()
    mask.scatter_(-1, pos_idx_tensor.unsqueeze(-1), False)
    return mask


def build_multi_positive_false_negative_mask(
    aligned_teacher_scores: torch.Tensor,
    positives: torch.Tensor | Sequence[int] | Sequence[Sequence[int]],
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    """`Loss.lean`의 `falseNegativeMaskMultiPos`와 일치하는 다중 정답 거짓 음성 마스크 (`positives_never_masked`)."""
    if margin < 0.0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    scores_fp32 = _ensure_finite_fp32(aligned_teacher_scores, "aligned_teacher_scores")
    if scores_fp32.ndim not in {1, 2} or scores_fp32.shape[-1] == 0:
        raise ValueError(f"aligned_teacher_scores must be non-empty 1D or 2D, got {tuple(scores_fp32.shape)}")

    pos_mask = _resolve_multi_positive_mask(positives, scores_fp32.shape, scores_fp32.device)
    pos_only_scores = torch.where(
        pos_mask,
        scores_fp32,
        torch.full_like(scores_fp32, -torch.inf),
    )
    max_pos_scores = pos_only_scores.amax(dim=-1, keepdim=True)
    return (~pos_mask) & (scores_fp32 > (max_pos_scores + float(margin)))


def compute_sd_kl_loss(
    combined_teacher_scores: torch.Tensor,
    student_scores: torch.Tensor,
    *,
    tau_kd: float = 0.05,
) -> torch.Tensor:
    """1항(`SD-KL`): 통합 교사와 학생의 유사도 분포 간 KL 발산을 FP32 HPS에서 계산한다."""
    if tau_kd <= 0.0:
        raise ValueError(f"tau_kd must be positive, got {tau_kd}")
    if combined_teacher_scores.shape != student_scores.shape:
        raise ValueError(
            f"Teacher and student score shapes must match: "
            f"{tuple(combined_teacher_scores.shape)} vs {tuple(student_scores.shape)}"
        )
    teacher_fp32 = _ensure_finite_fp32(combined_teacher_scores, "combined_teacher_scores")
    student_fp32 = _ensure_finite_fp32(student_scores, "student_scores")
    if teacher_fp32.ndim not in {1, 2} or teacher_fp32.shape[-1] == 0:
        raise ValueError("Score tensors must be non-empty 1D or 2D")

    teacher_log_probs = F.log_softmax(teacher_fp32 / float(tau_kd), dim=-1)
    student_log_probs = F.log_softmax(student_fp32 / float(tau_kd), dim=-1)
    teacher_probs = torch.exp(teacher_log_probs)
    kl_per_query = torch.sum(teacher_probs * (teacher_log_probs - student_log_probs), dim=-1)
    loss = kl_per_query.mean()
    return _ensure_finite_fp32(loss, "sd_kl_loss")


def compute_masked_infonce_loss(
    student_scores: torch.Tensor,
    false_negative_mask: torch.Tensor,
    positive_indices: int | torch.Tensor,
    *,
    tau_student: float = 0.05,
) -> torch.Tensor:
    """단일 정답 호환용 `Masked InfoNCE` (`D-010` 본 학습에서는 `compute_multi_positive_infonce_loss` 사용)."""
    if tau_student <= 0.0:
        raise ValueError(f"tau_student must be positive, got {tau_student}")
    student_fp32 = _ensure_finite_fp32(student_scores, "student_scores")
    if student_fp32.ndim not in {1, 2} or student_fp32.shape[-1] == 0:
        raise ValueError("student_scores must be non-empty 1D or 2D")
    if false_negative_mask.shape != student_fp32.shape or false_negative_mask.dtype != torch.bool:
        raise ValueError("false_negative_mask must be a boolean tensor matching student_scores.shape")

    pos_idx_tensor = _resolve_positive_indices(positive_indices, student_fp32.shape, student_fp32.device)
    scaled_logits = student_fp32 / float(tau_student)

    if student_fp32.ndim == 1:
        if bool(false_negative_mask[pos_idx_tensor]):
            raise ValueError("Positive candidate index must never be masked in Masked InfoNCE")
        pos_logit = scaled_logits[pos_idx_tensor]
    else:
        pos_masked = false_negative_mask.gather(dim=-1, index=pos_idx_tensor.unsqueeze(-1))
        if bool(pos_masked.any()):
            raise ValueError("Positive candidate index must never be masked in Masked InfoNCE")
        pos_logit = scaled_logits.gather(dim=-1, index=pos_idx_tensor.unsqueeze(-1)).squeeze(-1)

    masked_logits = torch.where(
        false_negative_mask.to(device=student_fp32.device),
        torch.full_like(scaled_logits, -torch.inf),
        scaled_logits,
    )
    denom_lse = torch.logsumexp(masked_logits, dim=-1)
    loss = -(pos_logit - denom_lse).mean()
    return _ensure_finite_fp32(loss, "masked_infonce_loss")


def compute_multi_positive_infonce_loss(
    student_scores: torch.Tensor,
    false_negative_mask: torch.Tensor,
    positives: torch.Tensor | Sequence[int] | Sequence[Sequence[int]],
    *,
    tau_nce: float = 0.05,
) -> torch.Tensor:
    """2항(`MP-NCE`): `Loss.lean`의 `maskedMultiPositiveInfoNceLoss`와 1:1 일치하는 다중 정답 대조 손실 (`D-010`)."""
    if tau_nce <= 0.0:
        raise ValueError(f"tau_nce must be positive, got {tau_nce}")
    student_fp32 = _ensure_finite_fp32(student_scores, "student_scores")
    if student_fp32.ndim not in {1, 2} or student_fp32.shape[-1] == 0:
        raise ValueError("student_scores must be non-empty 1D or 2D")
    if false_negative_mask.shape != student_fp32.shape or false_negative_mask.dtype != torch.bool:
        raise ValueError("false_negative_mask must be a boolean tensor matching student_scores.shape")

    pos_mask = _resolve_multi_positive_mask(positives, student_fp32.shape, student_fp32.device)
    fn_mask_dev = false_negative_mask.to(device=student_fp32.device)
    if bool((fn_mask_dev & pos_mask).any()):
        raise ValueError("Positive candidate indices in P+ must never be masked in MP-NCE")

    scaled_logits = student_fp32 / float(tau_nce)
    neg_inf = torch.full_like(scaled_logits, -torch.inf)

    pos_logits = torch.where(pos_mask, scaled_logits, neg_inf)
    numerator_lse = torch.logsumexp(pos_logits, dim=-1)

    active_denom_mask = pos_mask | (~fn_mask_dev)
    denom_logits = torch.where(active_denom_mask, scaled_logits, neg_inf)
    denom_lse = torch.logsumexp(denom_logits, dim=-1)

    loss = -(numerator_lse - denom_lse).mean()
    return _ensure_finite_fp32(loss, "mp_nce_loss")


def compute_gor_loss(similarity_matrix: torch.Tensor) -> torch.Tensor:
    """`Loss.lean`의 `gorLoss`와 동일하게 대각 성분을 제외한 비대각 제곱 유사도 평균을 계산한다."""
    sim_fp32 = _ensure_finite_fp32(similarity_matrix, "similarity_matrix")
    if sim_fp32.ndim != 2 or sim_fp32.shape[0] != sim_fp32.shape[1]:
        raise ValueError(
            f"similarity_matrix must be a square 2D tensor (N, N), got shape {tuple(sim_fp32.shape)}"
        )
    num_items = sim_fp32.shape[0]
    if num_items <= 1:
        return torch.zeros((), dtype=torch.float32, device=sim_fp32.device)

    off_diagonal_mask = ~torch.eye(num_items, dtype=torch.bool, device=sim_fp32.device)
    off_diagonal_values = sim_fp32[off_diagonal_mask]
    loss = torch.mean(off_diagonal_values * off_diagonal_values)
    return _ensure_finite_fp32(loss, "gor_loss")


def compute_gor_loss_from_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    """배치 임베딩을 FP32 L2 정규화한 뒤 자기 내적(대각)을 제외한 GOR 손실을 계산한다."""
    sim_matrix = compute_cosine_similarity_matrix_hps(embeddings, embeddings)
    return compute_gor_loss(sim_matrix)


def compute_quarto_query_weights(
    query_lengths: torch.Tensor | Sequence[int],
    *,
    ref_length: float = 64.0,
    min_weight: float = 0.25,
    max_weight: float = 4.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """`Loss.lean`의 `quartoQueryWeight`와 1:1 일치하는 쿼리 길이 적응 가중치 벡터 (`D-010`)."""
    if ref_length <= 1.0:
        raise ValueError(f"ref_length must be > 1.0, got {ref_length}")
    if min_weight <= 0.0 or max_weight < min_weight:
        raise ValueError("Expected 0.0 < min_weight <= max_weight")

    if isinstance(query_lengths, torch.Tensor):
        if query_lengths.dtype == torch.bool or query_lengths.ndim != 1 or query_lengths.numel() == 0:
            raise ValueError("query_lengths tensor must be a non-empty 1D numeric tensor")
        lengths_fp32 = _ensure_finite_fp32(query_lengths, "query_lengths")
        if device is not None:
            lengths_fp32 = lengths_fp32.to(device=device)
    else:
        raw_list = list(query_lengths)
        if not raw_list:
            raise ValueError("query_lengths sequence must be non-empty")
        for entry in raw_list:
            if isinstance(entry, bool) or not isinstance(entry, (int, float)):
                raise ValueError(f"Invalid query length entry: {entry!r}")
        lengths_fp32 = torch.tensor(raw_list, dtype=torch.float32, device=device)
        lengths_fp32 = _ensure_finite_fp32(lengths_fp32, "query_lengths")

    if bool((lengths_fp32 < 0.0).any()):
        raise ValueError("query_lengths must be non-negative")

    safe_lengths = torch.clamp(lengths_fp32, min=2.0)
    raw_weights = math.log10(float(ref_length)) / torch.log10(safe_lengths)
    clamped = torch.clamp(raw_weights, min=float(min_weight), max=float(max_weight))
    return _ensure_finite_fp32(clamped, "quarto_query_weights")


def compute_quarto_loss(
    query_similarity_matrix: torch.Tensor,
    doc_similarity_matrix: torch.Tensor,
    query_lengths: torch.Tensor | Sequence[int],
    *,
    ref_length: float = 64.0,
    min_weight: float = 0.25,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """3항(`QUARTO`): `Loss.lean`의 `quartoSpreadOutLoss`와 일치하는 양측 확산 정규화 손실 (`D-010`)."""
    q_gor = compute_gor_loss(query_similarity_matrix)
    d_gor = compute_gor_loss(doc_similarity_matrix)
    weights = compute_quarto_query_weights(
        query_lengths,
        ref_length=ref_length,
        min_weight=min_weight,
        max_weight=max_weight,
        device=q_gor.device,
    )
    w_bar = weights.mean()
    loss = w_bar * 0.5 * (q_gor + d_gor.to(device=q_gor.device))
    return _ensure_finite_fp32(loss, "quarto_loss")


def compute_quarto_loss_from_embeddings(
    query_embeddings: torch.Tensor,
    doc_embeddings: torch.Tensor,
    query_lengths: torch.Tensor | Sequence[int],
    *,
    ref_length: float = 64.0,
    min_weight: float = 0.25,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """배치 내 쿼리 임베딩과 대표 정답 문서 임베딩으로부터 FP32 HPS 양측 QUARTO 손실을 계산한다."""
    q_sim = compute_cosine_similarity_matrix_hps(query_embeddings, query_embeddings)
    d_sim = compute_cosine_similarity_matrix_hps(doc_embeddings, doc_embeddings)
    return compute_quarto_loss(
        q_sim,
        d_sim,
        query_lengths,
        ref_length=ref_length,
        min_weight=min_weight,
        max_weight=max_weight,
    )


def compute_attention_relation_kl_loss(
    teacher_attn_probs: torch.Tensor,
    student_attn_probs: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """4항(`L_AD`): 동결 FP16 자기 교사 단일 후반 레이어(`layer 9`, `detach()` 강제) 어텐션 분포 KL (`D-010`)."""
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    if teacher_attn_probs.shape != student_attn_probs.shape:
        raise ValueError(
            f"Teacher and student attention shapes must match: "
            f"{tuple(teacher_attn_probs.shape)} vs {tuple(student_attn_probs.shape)}"
        )
    if teacher_attn_probs.ndim < 1 or teacher_attn_probs.shape[-1] == 0:
        raise ValueError("Attention distribution tensors must be non-empty")

    # 동결 자기 교사 쪽으로 역전파 그래프가 연결되는 것을 원천 차단한다 (D-010).
    teacher_fp32 = _ensure_finite_fp32(teacher_attn_probs.detach(), "teacher_attn_probs")
    student_fp32 = _ensure_finite_fp32(student_attn_probs, "student_attn_probs")

    if bool((teacher_fp32 < -1.0e-6).any()) or bool((student_fp32 < -1.0e-6).any()):
        raise ValueError(
            "Attention inputs must be non-negative probability distributions, not raw negative logits"
        )

    t_clamped = torch.clamp(teacher_fp32, min=0.0)
    s_clamped = torch.clamp(student_fp32, min=0.0)

    active_query_mask: torch.Tensor | None = None
    if attention_mask is not None:
        if teacher_fp32.ndim not in {3, 4}:
            raise ValueError("attention_mask is only supported for 3D (B, L, L) or 4D (B, H, L, L) tensors")
        batch_size = teacher_fp32.shape[0]
        seq_len = teacher_fp32.shape[-1]
        if attention_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} must match ({batch_size}, {seq_len})"
            )
        token_valid = (attention_mask.to(device=teacher_fp32.device) > 0)
        if teacher_fp32.ndim == 4:
            pair_mask = token_valid[:, None, :, None] & token_valid[:, None, None, :]
            active_query_mask = token_valid[:, None, :].expand(
                batch_size, teacher_fp32.shape[1], seq_len
            )
        else:
            pair_mask = token_valid[:, :, None] & token_valid[:, None, :]
            active_query_mask = token_valid
        t_clamped = torch.where(pair_mask, t_clamped, torch.zeros_like(t_clamped))
        s_clamped = torch.where(pair_mask, s_clamped, torch.zeros_like(s_clamped))

    t_sum = t_clamped.sum(dim=-1, keepdim=True)
    s_sum = s_clamped.sum(dim=-1, keepdim=True)
    valid_row = (t_sum.squeeze(-1) > float(eps)) & (s_sum.squeeze(-1) > float(eps))

    safe_t_sum = torch.where(t_sum > float(eps), t_sum, torch.ones_like(t_sum))
    safe_s_sum = torch.where(s_sum > float(eps), s_sum, torch.ones_like(s_sum))

    p_t = t_clamped / safe_t_sum
    p_s = torch.clamp(s_clamped / safe_s_sum, min=float(eps))
    safe_p_t = torch.clamp(p_t, min=float(eps))

    kl_terms = torch.where(
        p_t > float(eps),
        p_t * (torch.log(safe_p_t) - torch.log(p_s)),
        torch.zeros_like(p_t),
    )
    row_kl = torch.where(valid_row, kl_terms.sum(dim=-1), torch.zeros_like(kl_terms.sum(dim=-1)))

    if active_query_mask is not None:
        effective_rows = valid_row & active_query_mask
        denom = effective_rows.sum().to(dtype=torch.float32)
        loss = torch.where(
            denom > 0.0,
            row_kl[effective_rows].sum() / torch.clamp(denom, min=1.0),
            torch.zeros((), dtype=torch.float32, device=teacher_fp32.device),
        )
    else:
        loss = row_kl.mean()

    return _ensure_finite_fp32(loss, "attention_relation_kl_loss")


def compute_total_distill_loss(
    sd_kl_loss: torch.Tensor,
    mp_nce_loss: torch.Tensor,
    quarto_loss: torch.Tensor,
    attention_kl_loss: torch.Tensor | None = None,
    *,
    weight_sd_kl: float = 0.6,
    weight_mp_nce: float = 0.4,
    weight_quarto: float = 1.0,
    weight_attention_kl: float = 0.0,
) -> torch.Tensor:
    """`Loss.lean`의 4항 `totalDistillLoss`(`0.6 / 0.4 / 1.0 / w_ad`)를 FP32 HPS에서 합산한다 (`D-010`)."""
    if (
        weight_sd_kl < 0.0
        or weight_mp_nce < 0.0
        or weight_quarto < 0.0
        or weight_attention_kl < 0.0
    ):
        raise ValueError("Distillation loss term weights must be non-negative")

    sd_kl_fp32 = _ensure_finite_fp32(sd_kl_loss, "sd_kl_loss")
    mp_nce_fp32 = _ensure_finite_fp32(mp_nce_loss, "mp_nce_loss")
    quarto_fp32 = _ensure_finite_fp32(quarto_loss, "quarto_loss")

    total = (
        float(weight_sd_kl) * sd_kl_fp32
        + float(weight_mp_nce) * mp_nce_fp32
        + float(weight_quarto) * quarto_fp32
    )
    if attention_kl_loss is not None:
        attn_fp32 = _ensure_finite_fp32(attention_kl_loss, "attention_kl_loss")
        total = total + float(weight_attention_kl) * attn_fp32
    elif weight_attention_kl > 0.0:
        raise ValueError(
            "attention_kl_loss must be provided when weight_attention_kl > 0.0"
        )

    return _ensure_finite_fp32(total, "total_distill_loss")
