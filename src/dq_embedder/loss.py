"""FP32 고정밀 채점(HPS) 경계 및 외부 2교사 전용 3항 증류 손실 (`D-004`).

반정밀(FP16/BF16)로 계산된 코사인 유사도와 작은 증류 온도(`tau = 0.05`)가 만나면
지수 함수 언더플로우·오버플로우가 쉽게 발생하므로, 모든 풀링 정규화·교사 결합·손실 함수는
진입 즉시 `torch.float32`로 업캐스팅하고 `NaN`/`Inf` 검출 시 `FloatingPointError`를
즉시 발생시킨다 (Fail-Loud).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _ensure_finite_fp32(tensor: torch.Tensor, tensor_label: str) -> torch.Tensor:
    """입출력을 `torch.float32`로 승격(HPS 경계)하고 비유한 값을 즉시 차단한다."""
    promoted = tensor.to(dtype=torch.float32)
    if not bool(torch.isfinite(promoted).all()):
        raise FloatingPointError(f"Non-finite value (NaN or Inf) detected in {tensor_label}")
    return promoted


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
    """`Loss.lean`의 `minMaxNormalizeScores`와 동일하게 후보군 축(`dim=-1`)을 `[0, 1]`로 정규화한다."""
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
    """`Loss.lean`의 `combineTeacherScores`와 1:1 일치하는 후보군 정규화 후 가중 결합 (`0.5:0.5`)."""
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


def build_false_negative_mask(
    combined_teacher_scores: torch.Tensor,
    positive_indices: int | torch.Tensor,
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    """`Loss.lean`의 `falseNegativeMask`와 일치하는 거짓 음성 마스크 생성 (`positive_never_masked` 보장)."""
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
    """2항(`Masked InfoNCE`): 거짓 음성 후보를 분모에서 제외한 대조 손실을 FP32 HPS에서 계산한다."""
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


def compute_gor_loss(similarity_matrix: torch.Tensor) -> torch.Tensor:
    """3항(`GOR`): `Loss.lean`의 `gorLoss`와 동일하게 대각 성분을 제외한 제곱 유사도 평균을 계산한다."""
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


def compute_total_distill_loss(
    sd_kl_loss: torch.Tensor,
    masked_infonce_loss: torch.Tensor,
    gor_loss: torch.Tensor,
    *,
    weight_sd_kl: float = 1.0,
    weight_masked_infonce: float = 1.0,
    weight_gor: float = 0.1,
) -> torch.Tensor:
    """Phase 0 외부 2교사 전용 3항 결합 손실을 FP32 HPS에서 합산한다 (`Loss.lean` `totalDistillLoss`)."""
    if weight_sd_kl < 0.0 or weight_masked_infonce < 0.0 or weight_gor < 0.0:
        raise ValueError("Distillation loss term weights must be non-negative")
    sd_kl_fp32 = _ensure_finite_fp32(sd_kl_loss, "sd_kl_loss")
    infonce_fp32 = _ensure_finite_fp32(masked_infonce_loss, "masked_infonce_loss")
    gor_fp32 = _ensure_finite_fp32(gor_loss, "gor_loss")
    total = (
        float(weight_sd_kl) * sd_kl_fp32
        + float(weight_masked_infonce) * infonce_fp32
        + float(weight_gor) * gor_fp32
    )
    return _ensure_finite_fp32(total, "total_distill_loss")
