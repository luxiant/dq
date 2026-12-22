"""순수 Lean 4 Reference Oracle(`tests/fixtures/oracle_snapshot.json`) 대 Python 차분 검증 (`D-001`~`D-010`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from dq_embedder.checkpoint import (
    FP32MasterState,
    merge_and_recalibrate_master_states,
    merge_master_states,
)
from dq_embedder.config import is_allowed_dataset
from dq_embedder.cursor import (
    StreamCursor,
    load_stream_cursor,
    save_stream_cursor_atomic,
    serialize_cursor_to_dict,
)
from dq_embedder.data import compute_deterministic_shard_from_digest
from dq_embedder.loss import (
    align_teacher_scores_zscore,
    build_multi_positive_false_negative_mask,
    compute_attention_relation_kl_loss,
    compute_multi_positive_infonce_loss,
    compute_quarto_loss,
    compute_quarto_query_weights,
    compute_sd_kl_loss,
    compute_total_distill_loss,
)
from dq_embedder.quant import (
    clamp_quant_scale_updates,
    compute_mse_optimal_block_scales,
    compute_ste_mask_lsq,
    compute_ste_mask_seq,
    fake_quantize_kquant_groups,
    fake_quantize_lsq,
    fake_quantize_seq,
    get_lsq_bounds,
    select_layer_quant_scheme,
)
from dq_embedder.schedule import (
    compute_cosine_warmup_lr_multiplier,
    get_default_param_group_policy,
    should_advance_scheduler,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
ORACLE_SNAPSHOT_PATH: Path = REPO_ROOT / "tests" / "fixtures" / "oracle_snapshot.json"
ATOL: float = 1.0e-5


def _load_oracle_snapshot() -> dict[str, object]:
    with ORACLE_SNAPSHOT_PATH.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    assert isinstance(data, dict)
    return data


def test_match_lean_oracle_dataset_whitelist_and_layer_policy() -> None:
    oracle = _load_oracle_snapshot()
    cfg = oracle["config"]
    assert isinstance(cfg, dict)

    assert is_allowed_dataset("miracl") is cfg["miracl_allowed"]
    assert is_allowed_dataset("mmarco") is cfg["mmarco_allowed"]

    policy = cfg["layer_policy_examples"]
    assert isinstance(policy, dict)
    assert select_layer_quant_scheme("embedding", 0) == policy["embedding"]
    assert select_layer_quant_scheme("attention", 0) == policy["attention_layer_0"]
    assert select_layer_quant_scheme("attention", 9) == policy["attention_layer_9"]
    assert select_layer_quant_scheme("ffn", 1) == policy["ffn_layer_1"]
    assert select_layer_quant_scheme("ffn", 7) == policy["ffn_layer_7"]
    assert select_layer_quant_scheme("norm", 4) == policy["norm_layer_4"]


def test_match_lean_oracle_quantization_mse_init_and_scale_clamping() -> None:
    oracle = _load_oracle_snapshot()
    quant = oracle["quantization"]
    assert isinstance(quant, dict)

    inputs = torch.tensor(quant["inputs"], dtype=torch.float32)
    lsq_step = float(quant["lsq_step"])
    seq_alpha = float(quant["seq_alpha"])

    q4_oracle = quant["q4_k"]
    assert isinstance(q4_oracle, dict)
    assert list(get_lsq_bounds("Q4_K")) == q4_oracle["bounds"]
    q4_out = fake_quantize_lsq(inputs, lsq_step, "Q4_K")
    q4_mask = compute_ste_mask_lsq(inputs, lsq_step, "Q4_K")
    assert torch.allclose(q4_out, torch.tensor(q4_oracle["outputs"], dtype=torch.float32), atol=ATOL)
    assert q4_mask.tolist() == q4_oracle["ste_mask"]

    q3_oracle = quant["q3_k"]
    assert isinstance(q3_oracle, dict)
    assert list(get_lsq_bounds("Q3_K")) == q3_oracle["bounds"]
    q3_out = fake_quantize_lsq(inputs, lsq_step, "Q3_K")
    q3_mask = compute_ste_mask_lsq(inputs, lsq_step, "Q3_K")
    assert torch.allclose(q3_out, torch.tensor(q3_oracle["outputs"], dtype=torch.float32), atol=ATOL)
    assert q3_mask.tolist() == q3_oracle["ste_mask"]

    q2_oracle = quant["q2_k"]
    assert isinstance(q2_oracle, dict)
    q2_out = fake_quantize_seq(inputs, seq_alpha)
    q2_mask = compute_ste_mask_seq(inputs, seq_alpha)
    assert torch.allclose(q2_out, torch.tensor(q2_oracle["outputs"], dtype=torch.float32), atol=ATOL)
    assert q2_mask.tolist() == q2_oracle["ste_mask"]

    mse_oracle = quant["mse_optimal_scale"]
    assert isinstance(mse_oracle, dict)
    block_32 = torch.tensor(mse_oracle["block_32"], dtype=torch.float32)
    block_256 = block_32.repeat(8)

    for scheme, scale_key, mse_key in (
        ("Q4_K", "q4_k_scale", "q4_k_mse"),
        ("Q3_K", "q3_k_scale", "q3_k_mse"),
        ("Q2_K", "q2_k_scale", "q2_k_mse"),
    ):
        scales = compute_mse_optimal_block_scales(block_256, scheme)
        chosen_scale = float(scales[0].item())
        assert abs(chosen_scale - float(mse_oracle[scale_key])) <= ATOL
        quant_256 = fake_quantize_kquant_groups(block_256, scales, scheme)
        actual_mse = float((quant_256[:32] - block_32).pow(2).mean().item())
        assert abs(actual_mse - float(mse_oracle[mse_key])) <= ATOL

    zero_scale = compute_mse_optimal_block_scales(torch.zeros(256, dtype=torch.float32), "Q4_K")
    assert abs(float(zero_scale[0].item()) - float(mse_oracle["zero_block_q4_k_scale"])) <= 1.0e-12

    clamp_cases = quant["relative_scale_clamp"]
    assert isinstance(clamp_cases, list)
    prev_t = torch.tensor([float(c["prev_scale"]) for c in clamp_cases], dtype=torch.float32)
    upd_t = torch.tensor([float(c["updated_scale"]) for c in clamp_cases], dtype=torch.float32)
    exp_t = torch.tensor([float(c["clamped_scale"]) for c in clamp_cases], dtype=torch.float32)
    actual_clamped = clamp_quant_scale_updates(prev_t, upd_t)
    assert torch.allclose(actual_clamped, exp_t, atol=1.0e-9)


def test_match_lean_oracle_four_term_distillation_loss() -> None:
    oracle = _load_oracle_snapshot()
    distill = oracle["distillation_loss"]
    assert isinstance(distill, dict)

    pos_indices = [int(i) for i in distill["pos_indices"]]
    tau_kd = float(distill["tau_kd"])
    tau_nce = float(distill["tau_nce"])
    fn_margin = float(distill["false_negative_margin"])
    stats = distill["corpus_stats"]
    assert isinstance(stats, dict)

    qwen_raw = torch.tensor(distill["qwen3_raw_scores"], dtype=torch.float32)
    bge_raw = torch.tensor(distill["bgem3_raw_scores"], dtype=torch.float32)
    student = torch.tensor(distill["student_scores"], dtype=torch.float32)

    aligned = align_teacher_scores_zscore(
        qwen_raw,
        bge_raw,
        mu_qwen=float(stats["mu_qwen"]),
        sigma_qwen=float(stats["sigma_qwen"]),
        mu_bge=float(stats["mu_bge"]),
        sigma_bge=float(stats["sigma_bge"]),
        qwen_weight=float(stats["w_qwen"]),
        bge_weight=float(stats["w_bge"]),
    )
    assert torch.allclose(
        aligned,
        torch.tensor(distill["aligned_teacher_scores"], dtype=torch.float32),
        atol=ATOL,
    )

    degen = align_teacher_scores_zscore(
        qwen_raw,
        bge_raw,
        mu_qwen=float(stats["mu_qwen"]),
        sigma_qwen=float(stats["sigma_qwen"]),
        mu_bge=float(stats["mu_bge"]),
        sigma_bge=0.0,
        qwen_weight=float(stats["w_qwen"]),
        bge_weight=float(stats["w_bge"]),
    )
    assert torch.allclose(
        degen,
        torch.tensor(distill["degenerate_sigma_b_aligned_scores"], dtype=torch.float32),
        atol=ATOL,
    )

    fn_mask = build_multi_positive_false_negative_mask(aligned, pos_indices, margin=fn_margin)
    assert fn_mask.tolist() == distill["false_negative_mask"]

    sd_kl = compute_sd_kl_loss(aligned, student, tau_kd=tau_kd)
    mp_nce = compute_multi_positive_infonce_loss(student, fn_mask, pos_indices, tau_nce=tau_nce)

    quarto_info = distill["quarto"]
    assert isinstance(quarto_info, dict)
    q_lengths = [int(v) for v in quarto_info["query_lengths"]]
    ref_len = float(quarto_info["ref_length"])
    q_weights = compute_quarto_query_weights(q_lengths, ref_length=ref_len)
    assert torch.allclose(
        q_weights,
        torch.tensor(quarto_info["query_weights"], dtype=torch.float32),
        atol=ATOL,
    )
    q_sim = torch.tensor(quarto_info["query_sim_matrix"], dtype=torch.float32)
    d_sim = torch.tensor(quarto_info["doc_sim_matrix"], dtype=torch.float32)
    quarto = compute_quarto_loss(q_sim, d_sim, q_lengths, ref_length=ref_len)

    attn_info = distill["attention_relation_kl"]
    assert isinstance(attn_info, dict)
    t_attn = torch.tensor(attn_info["teacher_attn_rows"], dtype=torch.float32)
    s_attn = torch.tensor(attn_info["student_attn_rows"], dtype=torch.float32)
    attn_kl = compute_attention_relation_kl_loss(t_attn, s_attn)

    weights = distill["weights"]
    assert isinstance(weights, dict)
    total = compute_total_distill_loss(
        sd_kl,
        mp_nce,
        quarto,
        attn_kl,
        weight_sd_kl=float(weights["w_sd"]),
        weight_mp_nce=float(weights["w_nce"]),
        weight_quarto=float(weights["w_quarto"]),
        weight_attention_kl=float(weights["w_ad"]),
    )

    assert abs(float(sd_kl.item()) - float(distill["sd_kl_loss"])) <= ATOL
    assert abs(float(mp_nce.item()) - float(distill["mp_nce_loss"])) <= ATOL
    assert abs(float(quarto.item()) - float(distill["quarto_loss"])) <= ATOL
    assert abs(float(attn_kl.item()) - float(distill["attention_kl_loss"])) <= ATOL
    assert abs(float(total.item()) - float(distill["total_distill_loss"])) <= ATOL


def test_match_lean_oracle_schedule_and_sharding() -> None:
    oracle = _load_oracle_snapshot()
    sched = oracle["schedule"]
    assert isinstance(sched, dict)

    for entry in sched["param_groups"]:
        policy = get_default_param_group_policy(str(entry["group"]))
        assert abs(policy.lr - float(entry["lr"])) <= 1.0e-10
        assert policy.wd_bps == int(entry["wd_bps"])
        assert abs(policy.weight_decay - float(entry["weight_decay"])) <= ATOL

    for case in sched["scheduler_advance_cases"]:
        actual = should_advance_scheduler(int(case["scale_before"]), int(case["scale_after"]))
        assert actual is bool(case["should_advance"])

    cos_cfg = sched["cosine_warmup"]
    assert isinstance(cos_cfg, dict)
    for sample in cos_cfg["samples"]:
        mult = compute_cosine_warmup_lr_multiplier(
            int(sample["step"]),
            int(cos_cfg["warmup_steps"]),
            int(cos_cfg["total_steps"]),
        )
        assert abs(mult - float(sample["lr_multiplier"])) <= ATOL

    sharding = oracle["sharding"]
    assert isinstance(sharding, dict)
    shard_id = compute_deterministic_shard_from_digest(
        int(sharding["sample_sha256_prefix_nat"]),
        int(sharding["num_shards"]),
    )
    assert shard_id == int(sharding["assigned_shard_id"])


def test_match_lean_oracle_checkpoint_and_recalibration(tmp_path: Path) -> None:
    oracle = _load_oracle_snapshot()
    ckpt_oracle = oracle["checkpoint"]
    assert isinstance(ckpt_oracle, dict)

    cursor_path = tmp_path / "cursor.json"
    cursor_100 = StreamCursor(step=100, epoch=0, shard_id=2, record_offset=480)
    cursor_101 = StreamCursor(step=101, epoch=0, shard_id=2, record_offset=512)
    cursor_150 = StreamCursor(step=150, epoch=0, shard_id=3, record_offset=128)

    save_stream_cursor_atomic(cursor_100, cursor_path)
    with pytest.raises(RuntimeError):
        save_stream_cursor_atomic(
            cursor_101,
            cursor_path,
            before_replace_hook=lambda _p: (_ for _ in ()).throw(RuntimeError("abort")),
        )
    assert serialize_cursor_to_dict(load_stream_cursor(cursor_path)) == ckpt_oracle[
        "resumed_cursor_after_failed_save"
    ]

    save_stream_cursor_atomic(cursor_150, cursor_path)
    assert serialize_cursor_to_dict(load_stream_cursor(cursor_path)) == ckpt_oracle[
        "resumed_cursor_after_atomic_commit"
    ]

    state_100 = FP32MasterState(
        master_weights={"w": torch.tensor([0.20, -0.40, 0.80], dtype=torch.float32)},
        quant_scales={"s": torch.tensor([0.15, 0.10], dtype=torch.float32)},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=cursor_100,
    )
    state_150 = FP32MasterState(
        master_weights={"w": torch.tensor([0.30, -0.20, 0.60], dtype=torch.float32)},
        quant_scales={"s": torch.tensor([0.13, 0.09], dtype=torch.float32)},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=cursor_150,
    )
    merged = merge_master_states(state_100, state_150, alpha=0.5)

    assert torch.allclose(
        merged.master_weights["w"],
        torch.tensor(ckpt_oracle["merged_master_weights_alpha_0_5"], dtype=torch.float32),
        atol=ATOL,
    )
    assert torch.allclose(
        merged.quant_scales["s"],
        torch.tensor(ckpt_oracle["merged_quant_scales_alpha_0_5"], dtype=torch.float32),
        atol=ATOL,
    )
    assert serialize_cursor_to_dict(merged.cursor) == ckpt_oracle["merged_cursor"]

    recal = ckpt_oracle["recalibration_256"]
    assert isinstance(recal, dict)
    state_256_a = FP32MasterState(
        master_weights={"weight": torch.tensor(recal["weights_a"], dtype=torch.float32)},
        quant_scales={"group_scales": torch.tensor(recal["scales_a"], dtype=torch.float32)},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=StreamCursor(step=200, epoch=1, shard_id=4, record_offset=64),
    )
    state_256_b = FP32MasterState(
        master_weights={"weight": torch.tensor(recal["weights_b"], dtype=torch.float32)},
        quant_scales={"group_scales": torch.tensor(recal["scales_b"], dtype=torch.float32)},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=StreamCursor(step=300, epoch=2, shard_id=7, record_offset=192),
    )
    recal_merged = merge_and_recalibrate_master_states(
        state_256_a,
        state_256_b,
        alpha=float(recal["alpha"]),
        schemes=str(recal["scheme"]),
    )
    assert torch.allclose(
        recal_merged.master_weights["weight"],
        torch.tensor(recal["merged_weights"], dtype=torch.float32),
        atol=ATOL,
    )
    assert torch.allclose(
        recal_merged.quant_scales["group_scales"],
        torch.tensor(recal["recalibrated_scales"], dtype=torch.float32),
        atol=ATOL,
    )
    assert serialize_cursor_to_dict(recal_merged.cursor) == recal["merged_cursor"]

    merged_w = recal_merged.master_weights["weight"]
    avg_scales = torch.tensor(recal["averaged_scales"], dtype=torch.float32)
    mse_before = float(
        (fake_quantize_kquant_groups(merged_w, avg_scales, "Q4_K") - merged_w).pow(2).mean().item()
    )
    mse_after = float(
        (
            fake_quantize_kquant_groups(
                merged_w, recal_merged.quant_scales["group_scales"], "Q4_K"
            )
            - merged_w
        )
        .pow(2)
        .mean()
        .item()
    )
    assert abs(mse_before - float(recal["mse_before_recalibration"])) <= ATOL
    assert abs(mse_after - float(recal["mse_after_recalibration"])) <= ATOL
    assert mse_after < mse_before
