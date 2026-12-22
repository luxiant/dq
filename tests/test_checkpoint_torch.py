"""원자적 체크포인트 저장·재개 정합성, `FP32MasterState` 병합 가드 및 MSE 스케일 재보정 테스트."""

from __future__ import annotations

from pathlib import Path
import random

import pytest
import torch

from dq_embedder.checkpoint import (
    FP32MasterState,
    QuantizedExportState,
    apply_master_state_to_training,
    build_master_state_from_training,
    load_checkpoint_for_resume,
    merge_and_recalibrate_master_states,
    merge_master_states,
    save_checkpoint_atomic,
)
from dq_embedder.cursor import StreamCursor
from dq_embedder.quant import QuantizedLinear, fake_quantize_kquant_groups


def _build_toy_training_stack(
    seed: int,
) -> tuple[QuantizedLinear, torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    torch.manual_seed(seed)
    model = QuantizedLinear(in_features=256, out_features=32, scheme="Q4_K", initial_scale=0.08)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-2, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step_idx: max(0.1, 1.0 - 0.1 * float(step_idx)),
    )
    return model, optimizer, scheduler


def _run_one_toy_step(
    model: QuantizedLinear,
    optimizer: torch.optim.AdamW,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
) -> float:
    batch_inputs = torch.randn(4, 256, dtype=torch.float32)
    jitter = float(random.random()) * 0.05
    targets = torch.full((4, 32), jitter, dtype=torch.float32)

    optimizer.zero_grad()
    predictions = model(batch_inputs)
    loss = (predictions - targets).pow(2).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    return float(loss.item())


def test_reproduce_next_step_after_atomic_checkpoint_resume(tmp_path: Path) -> None:
    random.seed(2026)
    model_ref, opt_ref, sched_ref = _build_toy_training_stack(seed=2026)

    _run_one_toy_step(model_ref, opt_ref, sched_ref)
    _run_one_toy_step(model_ref, opt_ref, sched_ref)

    cursor_step2 = StreamCursor(step=2, epoch=0, shard_id=1, record_offset=64)
    state_step2 = build_master_state_from_training(model_ref, opt_ref, sched_ref, cursor_step2)
    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint_atomic(state_step2, ckpt_path)

    corrupted_candidate = FP32MasterState(
        master_weights={k: torch.zeros_like(v) for k, v in state_step2.master_weights.items()},
        quant_scales={k: torch.ones_like(v) for k, v in state_step2.quant_scales.items()},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=StreamCursor(step=999, epoch=9, shard_id=9, record_offset=999),
    )
    with pytest.raises(RuntimeError, match="disk full"):
        save_checkpoint_atomic(
            corrupted_candidate,
            ckpt_path,
            before_replace_hook=lambda _p: (_ for _ in ()).throw(RuntimeError("disk full")),
        )

    expected_step3_loss = _run_one_toy_step(model_ref, opt_ref, sched_ref)
    expected_weight_after_step3 = model_ref.weight.detach().clone()
    assert model_ref.group_scales is not None
    expected_scales_after_step3 = model_ref.group_scales.detach().clone()

    model_resumed, opt_resumed, sched_resumed = _build_toy_training_stack(seed=77)
    loaded_state = load_checkpoint_for_resume(ckpt_path)
    restored_cursor = apply_master_state_to_training(
        loaded_state,
        model_resumed,
        opt_resumed,
        sched_resumed,
    )
    assert restored_cursor == cursor_step2

    resumed_step3_loss = _run_one_toy_step(model_resumed, opt_resumed, sched_resumed)
    assert abs(resumed_step3_loss - expected_step3_loss) < 1.0e-6
    assert torch.allclose(model_resumed.weight, expected_weight_after_step3, atol=1.0e-6)
    assert model_resumed.group_scales is not None
    assert torch.allclose(model_resumed.group_scales, expected_scales_after_step3, atol=1.0e-6)


def test_recalibrate_merged_master_scales_reduces_quantization_mse() -> None:
    torch.manual_seed(99)
    base_w = torch.randn(8, 256, dtype=torch.float32) * 0.45
    state_a = FP32MasterState(
        master_weights={"proj.weight": base_w},
        quant_scales={"proj.group_scales": torch.full((8, 8), 0.25, dtype=torch.float32)},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=StreamCursor(step=100, epoch=1, shard_id=2, record_offset=32),
    )
    state_b = FP32MasterState(
        master_weights={"proj.weight": -0.6 * base_w},
        quant_scales={"proj.group_scales": torch.full((8, 8), 0.21, dtype=torch.float32)},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=StreamCursor(step=200, epoch=2, shard_id=5, record_offset=96),
    )

    raw_merged = merge_master_states(state_a, state_b, alpha=0.5)
    recal_merged = merge_and_recalibrate_master_states(
        state_a,
        state_b,
        alpha=0.5,
        schemes={"proj.weight": "Q4_K"},
    )
    assert torch.equal(raw_merged.master_weights["proj.weight"], recal_merged.master_weights["proj.weight"])
    assert recal_merged.cursor == StreamCursor(step=200, epoch=2, shard_id=5, record_offset=96)

    merged_w = recal_merged.master_weights["proj.weight"]
    mse_before = (
        fake_quantize_kquant_groups(merged_w, raw_merged.quant_scales["proj.group_scales"], "Q4_K")
        - merged_w
    ).pow(2).mean()
    mse_after = (
        fake_quantize_kquant_groups(merged_w, recal_merged.quant_scales["proj.group_scales"], "Q4_K")
        - merged_w
    ).pow(2).mean()
    assert float(mse_after.item()) < float(mse_before.item())


def test_reject_quantized_export_state_in_merge_and_recalibration() -> None:
    valid_master = FP32MasterState(
        master_weights={"linear.weight": torch.ones(4, 256, dtype=torch.float32)},
        quant_scales={"linear.group_scales": torch.full((4, 8), 0.05, dtype=torch.float32)},
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=StreamCursor(step=10, epoch=0, shard_id=0, record_offset=160),
    )
    quantized_export = QuantizedExportState(
        scheme="Q4_K",
        packed_quants={"linear.weight": torch.zeros(4, 128, dtype=torch.int8)},
        subblock_scales={"linear.group_scales": torch.ones(4, 8, dtype=torch.float16)},
        exported_from_step=10,
    )

    with pytest.raises(TypeError, match="FP32MasterState"):
        merge_master_states(valid_master, quantized_export)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="FP32MasterState"):
        merge_master_states(quantized_export, valid_master)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="FP32MasterState"):
        merge_and_recalibrate_master_states(valid_master, quantized_export)  # type: ignore[arg-type]


def test_reject_quantized_export_state_in_save(tmp_path: Path) -> None:
    quantized_export = QuantizedExportState(
        scheme="Q4_K",
        packed_quants={"linear.weight": torch.zeros(4, 128, dtype=torch.int8)},
        subblock_scales={"linear.group_scales": torch.ones(4, 8, dtype=torch.float16)},
        exported_from_step=10,
    )
    with pytest.raises(TypeError, match="FP32MasterState"):
        save_checkpoint_atomic(quantized_export, tmp_path / "illegal.pt")  # type: ignore[arg-type]
