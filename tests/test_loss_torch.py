"""FP32 HPS 경계, 정답 비마스킹, GOR 대각 제외, NaN/Inf Fail-Loud 검증 테스트."""

from __future__ import annotations

import pytest
import torch

from dq_embedder.loss import (
    build_false_negative_mask,
    combine_teacher_scores,
    compute_gor_loss,
    compute_gor_loss_from_embeddings,
    compute_masked_infonce_loss,
    compute_sd_kl_loss,
    compute_total_distill_loss,
    normalize_cls_embeddings_hps,
)


@pytest.mark.parametrize("low_prec_dtype", [torch.float16, torch.bfloat16])
def test_enforce_fp32_hps_output_dtype(low_prec_dtype: torch.dtype) -> None:
    hidden = torch.randn(3, 4, 256, dtype=low_prec_dtype)
    cls_norm = normalize_cls_embeddings_hps(hidden)
    assert cls_norm.dtype == torch.float32

    qwen_raw = torch.tensor([[0.8, 0.9, 0.4, 0.1], [0.7, 0.5, 0.6, 0.2]], dtype=low_prec_dtype)
    bge_raw = torch.tensor([[15.0, 19.0, 7.0, 3.0], [14.0, 9.0, 11.0, 4.0]], dtype=low_prec_dtype)
    student_raw = torch.tensor([[0.75, 0.82, 0.3, 0.1], [0.68, 0.4, 0.55, 0.15]], dtype=low_prec_dtype)
    pos_indices = torch.tensor([0, 0], dtype=torch.long)

    combined = combine_teacher_scores(qwen_raw, bge_raw)
    assert combined.dtype == torch.float32

    fn_mask = build_false_negative_mask(combined, pos_indices, margin=0.1)
    sd_kl = compute_sd_kl_loss(combined, student_raw, tau_kd=0.05)
    masked_nce = compute_masked_infonce_loss(student_raw, fn_mask, pos_indices, tau_student=0.05)
    gor = compute_gor_loss_from_embeddings(cls_norm.to(dtype=low_prec_dtype))
    total = compute_total_distill_loss(sd_kl, masked_nce, gor)

    assert sd_kl.dtype == torch.float32
    assert masked_nce.dtype == torch.float32
    assert gor.dtype == torch.float32
    assert total.dtype == torch.float32


def test_prevent_positive_candidate_self_masking() -> None:
    scores_1d = torch.tensor([0.5, 0.5, 0.9, 0.2], dtype=torch.float32)
    for pos_idx in range(4):
        mask_1d = build_false_negative_mask(scores_1d, pos_idx, margin=0.0)
        assert not bool(mask_1d[pos_idx].item())

    scores_2d = torch.tensor(
        [
            [0.6, 0.95, 0.6, 0.1],
            [0.3, 0.80, 0.99, 0.8],
        ],
        dtype=torch.float32,
    )
    pos_indices = torch.tensor([0, 2], dtype=torch.long)
    mask_2d = build_false_negative_mask(scores_2d, pos_indices, margin=0.0)
    assert not bool(mask_2d[0, 0].item())
    assert not bool(mask_2d[1, 2].item())


def test_exclude_diagonal_entries_in_gor_loss() -> None:
    sim_base = torch.tensor(
        [
            [1.0, 0.25, -0.10],
            [0.25, 1.0, 0.15],
            [-0.10, 0.15, 1.0],
        ],
        dtype=torch.float32,
    )
    sim_perturbed_diag = sim_base.clone()
    sim_perturbed_diag[0, 0] = 9999.0
    sim_perturbed_diag[1, 1] = -5432.0
    sim_perturbed_diag[2, 2] = 0.0

    gor_a = compute_gor_loss(sim_base)
    gor_b = compute_gor_loss(sim_perturbed_diag)
    assert torch.equal(gor_a, gor_b)


def test_raise_floating_point_error_on_nan_or_inf() -> None:
    valid_scores = torch.tensor([0.8, 0.5, 0.2], dtype=torch.float32)
    nan_scores = torch.tensor([0.8, float("nan"), 0.2], dtype=torch.float32)
    inf_scores = torch.tensor([0.8, float("inf"), 0.2], dtype=torch.float32)

    with pytest.raises(FloatingPointError):
        combine_teacher_scores(nan_scores, valid_scores)
    with pytest.raises(FloatingPointError):
        compute_sd_kl_loss(valid_scores, inf_scores)
    with pytest.raises(FloatingPointError):
        compute_gor_loss(torch.tensor([[1.0, float("nan")], [0.2, 1.0]], dtype=torch.float32))
