"""FP32 HPS 경계, 코퍼스 Z-정렬, 다중 정답 형제 보호, QUARTO, L_AD detach 및 Fail-Loud 테스트."""

from __future__ import annotations

import math

import pytest
import torch

from dq_embedder.loss import (
    align_teacher_scores_zscore,
    build_multi_positive_false_negative_mask,
    combine_teacher_scores,
    compute_attention_relation_kl_loss,
    compute_corpus_score_stats,
    compute_gor_loss,
    compute_multi_positive_infonce_loss,
    compute_quarto_loss,
    compute_quarto_loss_from_embeddings,
    compute_quarto_query_weights,
    compute_sd_kl_loss,
    compute_total_distill_loss,
    normalize_cls_embeddings_hps,
)


@pytest.mark.parametrize("low_prec_dtype", [torch.float16, torch.bfloat16])
def test_enforce_fp32_hps_output_dtype_on_four_term_recipe(low_prec_dtype: torch.dtype) -> None:
    hidden_q = torch.randn(3, 4, 256, dtype=low_prec_dtype)
    hidden_d = torch.randn(3, 4, 256, dtype=low_prec_dtype)
    q_cls = normalize_cls_embeddings_hps(hidden_q)
    d_cls = normalize_cls_embeddings_hps(hidden_d)
    assert q_cls.dtype == torch.float32
    assert d_cls.dtype == torch.float32

    qwen_raw = torch.tensor(
        [[0.80, 0.85, 0.99, 0.40, 0.15], [0.72, 0.50, 0.61, 0.25, 0.10]],
        dtype=low_prec_dtype,
    )
    bge_raw = torch.tensor(
        [[16.0, 18.0, 23.0, 7.0, 3.0], [14.5, 9.0, 11.5, 4.5, 2.0]],
        dtype=low_prec_dtype,
    )
    student_raw = torch.tensor(
        [[0.75, 0.79, 0.83, 0.30, 0.12], [0.68, 0.42, 0.55, 0.18, 0.08]],
        dtype=low_prec_dtype,
    )
    positives = [[0, 1], [0]]

    aligned = align_teacher_scores_zscore(
        qwen_raw,
        bge_raw,
        mu_qwen=0.55,
        sigma_qwen=0.20,
        mu_bge=11.0,
        sigma_bge=5.0,
    )
    assert aligned.dtype == torch.float32

    fn_mask = build_multi_positive_false_negative_mask(aligned, positives, margin=0.1)
    sd_kl = compute_sd_kl_loss(aligned, student_raw, tau_kd=0.05)
    mp_nce = compute_multi_positive_infonce_loss(student_raw, fn_mask, positives, tau_nce=0.05)
    quarto = compute_quarto_loss_from_embeddings(
        q_cls.to(dtype=low_prec_dtype),
        d_cls.to(dtype=low_prec_dtype),
        query_lengths=[12, 64, 180],
        ref_length=64.0,
    )

    teacher_attn = torch.softmax(torch.randn(3, 4, 8, 8, dtype=torch.float32), dim=-1).to(
        dtype=low_prec_dtype
    )
    student_attn = torch.softmax(torch.randn(3, 4, 8, 8, dtype=torch.float32), dim=-1).to(
        dtype=low_prec_dtype
    )
    attn_kl = compute_attention_relation_kl_loss(teacher_attn, student_attn)
    total = compute_total_distill_loss(
        sd_kl,
        mp_nce,
        quarto,
        attn_kl,
        weight_sd_kl=0.6,
        weight_mp_nce=0.4,
        weight_quarto=1.0,
        weight_attention_kl=0.15,
    )

    assert sd_kl.dtype == torch.float32
    assert mp_nce.dtype == torch.float32
    assert quarto.dtype == torch.float32
    assert attn_kl.dtype == torch.float32
    assert total.dtype == torch.float32


def test_preserve_flat_query_structure_under_corpus_zscore_alignment() -> None:
    stream_batches = [
        (
            torch.tensor([0.20, 0.45, 0.70, 0.90], dtype=torch.float32),
            torch.tensor([4.0, 10.0, 16.0, 22.0], dtype=torch.float32),
        ),
        (
            torch.tensor([0.30, 0.55, 0.80], dtype=torch.float32),
            torch.tensor([6.5, 12.5, 19.0], dtype=torch.float32),
        ),
    ]
    stats = compute_corpus_score_stats(item for item in stream_batches)
    all_q = torch.cat([pair[0] for pair in stream_batches])
    all_b = torch.cat([pair[1] for pair in stream_batches])
    assert abs(stats.mu_qwen - float(all_q.mean().item())) < 1.0e-6
    assert abs(stats.sigma_qwen - float(all_q.std(unbiased=False).item())) < 1.0e-6
    assert abs(stats.mu_bge - float(all_b.mean().item())) < 1.0e-6
    assert abs(stats.sigma_bge - float(all_b.std(unbiased=False).item())) < 1.0e-6

    # 미세 잡음만 존재하는 평탄 쿼리: 쿼리별 Min-Max는 스팬을 1.0으로 폭주시키지만 코퍼스 Z-정렬은 평탄성을 보존함
    flat_low_q = torch.tensor([0.2500, 0.2502, 0.2499, 0.2501], dtype=torch.float32)
    flat_low_b = torch.tensor([5.000, 5.004, 4.998, 5.002], dtype=torch.float32)
    flat_high_q = torch.tensor([0.8500, 0.8501, 0.8499, 0.8500], dtype=torch.float32)
    flat_high_b = torch.tensor([20.000, 20.003, 19.997, 20.001], dtype=torch.float32)

    minmax_blown = combine_teacher_scores(flat_low_q, flat_low_b)
    assert float((minmax_blown.max() - minmax_blown.min()).item()) > 0.95

    z_low = align_teacher_scores_zscore(
        flat_low_q,
        flat_low_b,
        mu_qwen=stats.mu_qwen,
        sigma_qwen=stats.sigma_qwen,
        mu_bge=stats.mu_bge,
        sigma_bge=stats.sigma_bge,
    )
    z_high = align_teacher_scores_zscore(
        flat_high_q,
        flat_high_b,
        mu_qwen=stats.mu_qwen,
        sigma_qwen=stats.sigma_qwen,
        mu_bge=stats.mu_bge,
        sigma_bge=stats.sigma_bge,
    )
    assert float((z_low.max() - z_low.min()).item()) < 1.0e-3
    assert float((z_high.max() - z_high.min()).item()) < 1.0e-3
    assert float(z_high.mean().item()) > float(z_low.mean().item()) + 0.4

    # sigma_bge <= 1e-12 퇴화 조건에서도 NaN 없이 유한 FP32 출력 보장
    z_degen = align_teacher_scores_zscore(
        flat_high_q,
        torch.full_like(flat_high_b, 10.0),
        mu_qwen=0.55,
        sigma_qwen=0.20,
        mu_bge=10.0,
        sigma_bge=0.0,
    )
    assert bool(torch.isfinite(z_degen).all())


def test_protect_all_multi_positive_siblings_and_mp_nce_bounds() -> None:
    # P+ = [0, 2]: 정답 2(0.92)가 형제 정답 0(0.70)보다 0.22 높더라도 절대 마스킹되지 않아야 하며,
    # 비정답 3(0.85)은 0.70 + 0.1보다 크지만 max(P+)=0.92 + 0.1 이하이므로 보존되고,
    # 비정답 1(1.05 > 0.92 + 0.1)만 거짓 음성으로 마스킹되어야 한다.
    aligned_1d = torch.tensor([0.70, 1.05, 0.92, 0.85, 0.30], dtype=torch.float32)
    fn_mask = build_multi_positive_false_negative_mask(aligned_1d, [0, 2], margin=0.1)
    assert fn_mask.tolist() == [False, True, False, False, False]

    student_1d = torch.tensor([0.68, 0.90, 0.84, 0.72, 0.20], dtype=torch.float32)
    mp_loss = compute_multi_positive_infonce_loss(student_1d, fn_mask, [0, 2], tau_nce=0.05)
    assert float(mp_loss.item()) >= 0.0

    # 정답 인덱스가 잘못 마스킹된 마스크가 유입되면 즉시 ValueError 발생
    illegal_mask = fn_mask.clone()
    illegal_mask[2] = True
    with pytest.raises(ValueError, match="never be masked"):
        compute_multi_positive_infonce_loss(student_1d, illegal_mask, [0, 2], tau_nce=0.05)


def test_quarto_two_sided_off_diagonal_and_length_adaptation() -> None:
    weights = compute_quarto_query_weights(
        [1, 8, 64, 512, 1_000_000, 100_000_000],
        ref_length=64.0,
    )
    # l=1 -> safe l=2 -> log10(64)/log10(2)=6.0 -> clamped to 4.0
    assert abs(float(weights[0].item()) - 4.0) < 1.0e-6
    assert abs(float(weights[1].item()) - 2.0) < 1.0e-6
    assert abs(float(weights[2].item()) - 1.0) < 1.0e-6
    assert float(weights[3].item()) < 1.0
    # l=1_000_000 (< 64**4 = 16_777_216) -> log10(64)/6 = log10(2) (클램핑 미발동)
    assert abs(float(weights[4].item()) - math.log10(2.0)) < 1.0e-6
    # l=100_000_000 (>= 64**4 = 16_777_216) -> 0.25 하한 클램핑 발동
    assert abs(float(weights[5].item()) - 0.25) < 1.0e-6

    q_sim = torch.tensor(
        [[1.0, 0.25, -0.10], [0.25, 1.0, 0.15], [-0.10, 0.15, 1.0]],
        dtype=torch.float32,
    )
    d_sim = torch.tensor(
        [[1.0, 0.20, 0.05], [0.20, 1.0, -0.15], [0.05, -0.15, 1.0]],
        dtype=torch.float32,
    )
    q_sim_diag_perturbed = q_sim.clone()
    d_sim_diag_perturbed = d_sim.clone()
    q_sim_diag_perturbed.fill_diagonal_(7777.0)
    d_sim_diag_perturbed.fill_diagonal_(-3333.0)

    loss_a = compute_quarto_loss(q_sim, d_sim, [8, 64, 256], ref_length=64.0)
    loss_b = compute_quarto_loss(
        q_sim_diag_perturbed,
        d_sim_diag_perturbed,
        [8, 64, 256],
        ref_length=64.0,
    )
    assert torch.equal(loss_a, loss_b)


def test_enforce_teacher_detach_in_attention_relation_kl_and_zero_fallback() -> None:
    teacher_logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.8, -0.4]], requires_grad=True)
    student_logits = torch.tensor([[1.2, 0.7, -0.5], [0.3, 1.1, -0.1]], requires_grad=True)

    teacher_probs = torch.softmax(teacher_logits, dim=-1)
    student_probs = torch.softmax(student_logits, dim=-1)

    ad_loss = compute_attention_relation_kl_loss(teacher_probs, student_probs)
    ad_loss.backward()

    assert teacher_logits.grad is None
    assert student_logits.grad is not None
    assert float(student_logits.grad.abs().sum().item()) > 0.0

    # T4 VRAM 폴백(weight_attention_kl = 0.0, attention_kl_loss = None) 검증
    fallback_total = compute_total_distill_loss(
        torch.tensor(0.5),
        torch.tensor(0.25),
        torch.tensor(0.1),
        None,
        weight_sd_kl=0.6,
        weight_mp_nce=0.4,
        weight_quarto=1.0,
        weight_attention_kl=0.0,
    )
    assert abs(float(fallback_total.item()) - (0.6 * 0.5 + 0.4 * 0.25 + 1.0 * 0.1)) < 1.0e-6

    with pytest.raises(ValueError, match="attention_kl_loss"):
        compute_total_distill_loss(
            torch.tensor(0.5),
            torch.tensor(0.25),
            torch.tensor(0.1),
            None,
            weight_attention_kl=0.1,
        )


def test_raise_floating_point_error_on_nan_or_inf() -> None:
    valid_scores = torch.tensor([0.8, 0.5, 0.2], dtype=torch.float32)
    nan_scores = torch.tensor([0.8, float("nan"), 0.2], dtype=torch.float32)
    inf_scores = torch.tensor([0.8, float("inf"), 0.2], dtype=torch.float32)

    with pytest.raises(FloatingPointError):
        align_teacher_scores_zscore(
            nan_scores,
            valid_scores,
            mu_qwen=0.5,
            sigma_qwen=0.2,
            mu_bge=10.0,
            sigma_bge=4.0,
        )
    with pytest.raises(FloatingPointError):
        compute_sd_kl_loss(valid_scores, inf_scores)
    with pytest.raises(FloatingPointError):
        compute_gor_loss(torch.tensor([[1.0, float("nan")], [0.2, 1.0]], dtype=torch.float32))
    with pytest.raises(FloatingPointError):
        compute_attention_relation_kl_loss(
            torch.tensor([[0.5, 0.5]]),
            torch.tensor([[float("nan"), 0.5]]),
        )
