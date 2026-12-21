"""순수 Lean 4 Reference Oracle(`tests/fixtures/oracle_snapshot.json`) 대 Python 차분 검증."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from dq_embedder.checkpoint import FP32MasterState, merge_master_states
from dq_embedder.config import is_allowed_dataset
from dq_embedder.cursor import (
    StreamCursor,
    load_stream_cursor,
    save_stream_cursor_atomic,
    serialize_cursor_to_dict,
)
from dq_embedder.data import compute_deterministic_shard_from_digest
from dq_embedder.loss import (
    build_false_negative_mask,
    combine_teacher_scores,
    compute_gor_loss,
    compute_masked_infonce_loss,
    compute_sd_kl_loss,
    compute_total_distill_loss,
)
from dq_embedder.quant import (
    compute_ste_mask_lsq,
    compute_ste_mask_seq,
    fake_quantize_lsq,
    fake_quantize_seq,
    get_lsq_bounds,
    select_layer_quant_scheme,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
ORACLE_SNAPSHOT_PATH: Path = REPO_ROOT / "tests" / "fixtures" / "oracle_snapshot.json"
ATOL: float = 1.0e-5


def _load_oracle_snapshot() -> dict[str, object]:
    with ORACLE_SNAPSHOT_PATH.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    assert isinstance(data, dict)
    return data


def test_match_lean_oracle_dataset_whitelist() -> None:
    oracle = _load_oracle_snapshot()
    cfg = oracle["config"]
    assert isinstance(cfg, dict)

    assert is_allowed_dataset("miracl") is cfg["miracl_allowed"]
    assert is_allowed_dataset("mmarco") is cfg["mmarco_allowed"]


def test_match_lean_oracle_layer_policy() -> None:
    oracle = _load_oracle_snapshot()
    cfg = oracle["config"]
    assert isinstance(cfg, dict)

    policy = cfg["layer_policy_examples"]
    assert isinstance(policy, dict)
    assert select_layer_quant_scheme("embedding", 0) == policy["embedding"]
    assert select_layer_quant_scheme("attention", 0) == policy["attention_layer_0"]
    assert select_layer_quant_scheme("attention", 9) == policy["attention_layer_9"]
    assert select_layer_quant_scheme("ffn", 1) == policy["ffn_layer_1"]
    assert select_layer_quant_scheme("ffn", 7) == policy["ffn_layer_7"]
    assert select_layer_quant_scheme("norm", 4) == policy["norm_layer_4"]


def test_match_lean_oracle_quantization() -> None:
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


def test_match_lean_oracle_distillation_loss() -> None:
    oracle = _load_oracle_snapshot()
    distill = oracle["distillation_loss"]
    assert isinstance(distill, dict)

    pos_idx = int(distill["pos_idx"])
    tau_kd = float(distill["tau_kd"])
    fn_margin = float(distill["false_negative_margin"])

    qwen_raw = torch.tensor(distill["qwen3_raw_scores"], dtype=torch.float32)
    bge_raw = torch.tensor(distill["bgem3_raw_scores"], dtype=torch.float32)
    student = torch.tensor(distill["student_scores"], dtype=torch.float32)

    combined = combine_teacher_scores(qwen_raw, bge_raw, qwen_weight=0.5, bge_weight=0.5)
    expected_combined = torch.tensor(distill["combined_teacher_scores"], dtype=torch.float32)
    assert torch.allclose(combined, expected_combined, atol=ATOL)

    fn_mask = build_false_negative_mask(combined, pos_idx, margin=fn_margin)
    assert fn_mask.tolist() == distill["false_negative_mask"]

    sd_kl = compute_sd_kl_loss(combined, student, tau_kd=tau_kd)
    masked_nce = compute_masked_infonce_loss(student, fn_mask, pos_idx, tau_student=tau_kd)

    sim_matrix = torch.tensor(
        [
            [1.00, 0.25, -0.10],
            [0.25, 1.00, 0.15],
            [-0.10, 0.15, 1.00],
        ],
        dtype=torch.float32,
    )
    gor = compute_gor_loss(sim_matrix)
    total = compute_total_distill_loss(
        sd_kl,
        masked_nce,
        gor,
        weight_sd_kl=1.0,
        weight_masked_infonce=1.0,
        weight_gor=0.1,
    )

    assert abs(float(sd_kl.item()) - float(distill["sd_kl_loss"])) <= ATOL
    assert abs(float(masked_nce.item()) - float(distill["masked_infonce_loss"])) <= ATOL
    assert abs(float(gor.item()) - float(distill["gor_loss"])) <= ATOL
    assert abs(float(total.item()) - float(distill["total_distill_loss"])) <= ATOL


def test_match_lean_oracle_sharding() -> None:
    oracle = _load_oracle_snapshot()
    sharding = oracle["sharding"]
    assert isinstance(sharding, dict)
    shard_id = compute_deterministic_shard_from_digest(
        int(sharding["sample_sha256_prefix_nat"]),
        int(sharding["num_shards"]),
    )
    assert shard_id == int(sharding["assigned_shard_id"])


def test_match_lean_oracle_checkpoint(tmp_path: Path) -> None:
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
