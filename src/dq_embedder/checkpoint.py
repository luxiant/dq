"""원자적 체크포인트 저장·복구 및 `FP32MasterState` 전용 병합 (`D-006`).

저비트 양자화 내보내기 상태(`QuantizedExportState`)를 병합하면 비선형 격자 오차가 누적되어
표현 공간이 무너지므로, 학습·재개·병합 경로는 `FP32MasterState` 타입만 허용하고
양자화 상태가 유입되면 즉시 `TypeError`를 발생시킨다.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from dataclasses import dataclass
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import torch
from torch import nn

from dq_embedder.config import (
    SUBBLOCK_SIZE_DEFAULT,
    SUPERBLOCK_SIZE_DEFAULT,
    VALID_QUANT_SCHEMES,
)
from dq_embedder.cursor import (
    StreamCursor,
    parse_cursor_from_dict,
    serialize_cursor_to_dict,
)
from dq_embedder.quant import (
    MSE_GRID_POINTS_DEFAULT,
    MSE_MAX_RATIO_DEFAULT,
    MSE_MIN_RATIO_DEFAULT,
    QUANT_SCALE_MIN,
    compute_mse_optimal_block_scales,
)


def _validate_fp32_tensor_map(
    tensor_map: Mapping[str, torch.Tensor],
    map_label: str,
) -> dict[str, torch.Tensor]:
    validated: dict[str, torch.Tensor] = {}
    for name, tensor in tensor_map.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{map_label}[{name!r}] must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dtype != torch.float32:
            raise TypeError(
                f"{map_label}[{name!r}] must have dtype torch.float32, got {tensor.dtype}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError(f"Non-finite values in {map_label}[{name!r}]")
        validated[name] = tensor.detach().cpu().clone()
    return validated


@dataclass(frozen=True)
class FP32MasterState:
    """`formal/DqEmbedder/Checkpoint.lean`의 `FP32MasterState`에 대응하는 학습 마스터 상태."""

    master_weights: Mapping[str, torch.Tensor]
    quant_scales: Mapping[str, torch.Tensor]
    optimizer_state: Mapping[str, Any]
    scheduler_state: Mapping[str, Any]
    rng_state: Mapping[str, Any]
    cursor: StreamCursor

    def __post_init__(self) -> None:
        if not isinstance(self.cursor, StreamCursor):
            raise TypeError(f"cursor must be StreamCursor, got {type(self.cursor).__name__}")
        checked_weights = _validate_fp32_tensor_map(self.master_weights, "master_weights")
        checked_scales = _validate_fp32_tensor_map(self.quant_scales, "quant_scales")
        object.__setattr__(self, "master_weights", checked_weights)
        object.__setattr__(self, "quant_scales", checked_scales)


@dataclass(frozen=True)
class QuantizedExportState:
    """추론 배포용 저비트 양자화 상태 (`FP32MasterState`와 엄격히 타입 분리)."""

    scheme: str
    packed_quants: Mapping[str, torch.Tensor]
    subblock_scales: Mapping[str, torch.Tensor]
    exported_from_step: int

    def __post_init__(self) -> None:
        if self.scheme not in VALID_QUANT_SCHEMES or self.scheme == "FP32":
            raise ValueError(f"QuantizedExportState requires a low-bit scheme, got {self.scheme!r}")
        if isinstance(self.exported_from_step, bool) or self.exported_from_step < 0:
            raise ValueError("exported_from_step must be a non-negative integer")


def _is_quant_scale_key(param_name: str) -> bool:
    return param_name.endswith("group_scales") or param_name.endswith("quant_scale")


def capture_rng_state() -> dict[str, Any]:
    """재현 가능한 학습 재개를 위해 Python 및 PyTorch(CPU/CUDA) RNG 시드 상태를 스냅샷한다."""
    snapshot: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.random.get_rng_state().clone(),
        "has_cuda": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        snapshot["torch_cuda_all"] = [
            state.clone() for state in torch.cuda.get_rng_state_all()
        ]
    return snapshot


def restore_rng_state(rng_state: Mapping[str, Any]) -> None:
    """체크포인트에 기록된 Python 및 PyTorch RNG 상태를 현재 프로세스에 복원한다."""
    if "python" not in rng_state or "torch_cpu" not in rng_state:
        raise ValueError("Missing required 'python' or 'torch_cpu' entries in rng_state")
    random.setstate(rng_state["python"])
    cpu_state = rng_state["torch_cpu"]
    if not isinstance(cpu_state, torch.Tensor):
        raise TypeError("rng_state['torch_cpu'] must be a ByteTensor")
    torch.random.set_rng_state(cpu_state.to(device="cpu", dtype=torch.uint8))

    if torch.cuda.is_available() and "torch_cuda_all" in rng_state:
        cuda_states = [
            state.to(device="cpu", dtype=torch.uint8)
            for state in rng_state["torch_cuda_all"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def build_master_state_from_training(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    cursor: StreamCursor,
) -> FP32MasterState:
    """현재 모델·옵티마이저·스케줄러·RNG·커서로부터 `FP32MasterState`를 구성한다."""
    master_weights: dict[str, torch.Tensor] = {}
    quant_scales: dict[str, torch.Tensor] = {}

    for key, tensor in model.state_dict().items():
        fp32_copy = tensor.detach().to(device="cpu", dtype=torch.float32).clone()
        if _is_quant_scale_key(key):
            quant_scales[key] = fp32_copy
        else:
            master_weights[key] = fp32_copy

    scheduler_dict = copy.deepcopy(scheduler.state_dict()) if scheduler is not None else {}
    return FP32MasterState(
        master_weights=master_weights,
        quant_scales=quant_scales,
        optimizer_state=copy.deepcopy(optimizer.state_dict()),
        scheduler_state=scheduler_dict,
        rng_state=capture_rng_state(),
        cursor=cursor,
    )


def apply_master_state_to_training(
    state: FP32MasterState,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    *,
    should_restore_rng: bool = True,
) -> StreamCursor:
    """`FP32MasterState`를 모델·옵티마이저·스케줄러·RNG에 복원하고 재개 커서를 반환한다."""
    if not isinstance(state, FP32MasterState):
        raise TypeError(f"Expected FP32MasterState for resume, got {type(state).__name__}")

    combined_state_dict: dict[str, torch.Tensor] = {}
    combined_state_dict.update(state.master_weights)
    combined_state_dict.update(state.quant_scales)
    model.load_state_dict(combined_state_dict, strict=True)

    optimizer.load_state_dict(copy.deepcopy(dict(state.optimizer_state)))
    if scheduler is not None and state.scheduler_state:
        scheduler.load_state_dict(copy.deepcopy(dict(state.scheduler_state)))
    if should_restore_rng and state.rng_state:
        restore_rng_state(state.rng_state)

    return state.cursor


def save_checkpoint_atomic(
    state: FP32MasterState,
    checkpoint_path: str | Path,
    *,
    before_replace_hook: Callable[[Path], None] | None = None,
) -> Path:
    """체크포인트를 임시 파일에 완전히 기록·동기화한 뒤 `os.replace`로 원자적 커밋한다."""
    if not isinstance(state, FP32MasterState):
        raise TypeError(
            f"Only FP32MasterState can be saved as a resumable checkpoint, got {type(state).__name__}"
        )

    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": "dq_ckpt_v1",
        "master_weights": dict(state.master_weights),
        "quant_scales": dict(state.quant_scales),
        "optimizer_state": dict(state.optimizer_state),
        "scheduler_state": dict(state.scheduler_state),
        "rng_state": dict(state.rng_state),
        "cursor": serialize_cursor_to_dict(state.cursor),
    }

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.tmp_",
            suffix=".pt",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            torch.save(payload, temp_file)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        if before_replace_hook is not None:
            before_replace_hook(temp_path)

        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise

    return destination


def load_checkpoint_for_resume(checkpoint_path: str | Path) -> FP32MasterState:
    """원자적으로 저장된 체크포인트를 읽어 검증된 `FP32MasterState`로 복원한다."""
    resolved = Path(checkpoint_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {resolved}")

    raw_payload = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(raw_payload, Mapping) or raw_payload.get("format_version") != "dq_ckpt_v1":
        raise ValueError(f"Invalid or unsupported checkpoint format in {resolved}")

    required_keys = {
        "format_version",
        "master_weights",
        "quant_scales",
        "optimizer_state",
        "scheduler_state",
        "rng_state",
        "cursor",
    }
    if set(raw_payload.keys()) != required_keys:
        raise ValueError(f"Corrupted checkpoint keys in {resolved}: {sorted(raw_payload.keys())}")

    cursor = parse_cursor_from_dict(raw_payload["cursor"])
    return FP32MasterState(
        master_weights=raw_payload["master_weights"],
        quant_scales=raw_payload["quant_scales"],
        optimizer_state=raw_payload["optimizer_state"],
        scheduler_state=raw_payload["scheduler_state"],
        rng_state=raw_payload["rng_state"],
        cursor=cursor,
    )


def merge_master_states(
    state_a: FP32MasterState,
    state_b: FP32MasterState,
    *,
    alpha: float = 0.5,
) -> FP32MasterState:
    """`Checkpoint.lean`의 `mergeMasterStates`와 동일하게 `FP32MasterState` 공간에서만 선형 병합한다."""
    if not isinstance(state_a, FP32MasterState) or not isinstance(state_b, FP32MasterState):
        raise TypeError(
            "Checkpoint merging is strictly restricted to FP32MasterState instances (D-006)"
        )
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"Merge interpolation alpha must be in [0.0, 1.0], got {alpha}")
    if set(state_a.master_weights.keys()) != set(state_b.master_weights.keys()):
        raise ValueError("Cannot merge FP32MasterState instances with mismatched master_weights keys")
    if set(state_a.quant_scales.keys()) != set(state_b.quant_scales.keys()):
        raise ValueError("Cannot merge FP32MasterState instances with mismatched quant_scales keys")

    weight_a = float(alpha)
    weight_b = 1.0 - weight_a

    merged_weights: dict[str, torch.Tensor] = {}
    for key, tensor_a in state_a.master_weights.items():
        tensor_b = state_b.master_weights[key]
        if tensor_a.shape != tensor_b.shape:
            raise ValueError(f"Shape mismatch while merging master_weights[{key!r}]")
        merged_weights[key] = weight_a * tensor_a + weight_b * tensor_b

    merged_scales: dict[str, torch.Tensor] = {}
    for key, scale_a in state_a.quant_scales.items():
        scale_b = state_b.quant_scales[key]
        if scale_a.shape != scale_b.shape:
            raise ValueError(f"Shape mismatch while merging quant_scales[{key!r}]")
        merged_scales[key] = weight_a * scale_a + weight_b * scale_b

    selected_cursor = (
        state_a.cursor if state_b.cursor.step <= state_a.cursor.step else state_b.cursor
    )
    return FP32MasterState(
        master_weights=merged_weights,
        quant_scales=merged_scales,
        optimizer_state={},
        scheduler_state={},
        rng_state=copy.deepcopy(dict(state_a.rng_state)),
        cursor=selected_cursor,
    )


def _infer_weight_key_for_scale_key(scale_key: str) -> str:
    if scale_key in {"group_scales", "quant_scale"}:
        return "weight"
    if scale_key.endswith(".group_scales"):
        return f"{scale_key[:-len('.group_scales')]}.weight"
    if scale_key.endswith(".quant_scale"):
        return f"{scale_key[:-len('.quant_scale')]}.weight"
    raise KeyError(
        f"Cannot infer master weight key for quantization scale parameter {scale_key!r}"
    )


def merge_and_recalibrate_master_states(
    state_a: FP32MasterState,
    state_b: FP32MasterState,
    *,
    alpha: float = 0.5,
    schemes: Mapping[str, str] | str = "Q4_K",
    subblock_size: int = SUBBLOCK_SIZE_DEFAULT,
    superblock_size: int = SUPERBLOCK_SIZE_DEFAULT,
    num_grid_points: int = MSE_GRID_POINTS_DEFAULT,
    min_ratio: float = MSE_MIN_RATIO_DEFAULT,
    max_ratio: float = MSE_MAX_RATIO_DEFAULT,
    min_scale: float = QUANT_SCALE_MIN,
) -> FP32MasterState:
    """`Checkpoint.lean`의 `mergeAndRecalibrateMasterStates`와 동일하게 `FP32MasterState` 병합 후
    `G=32` MSE-Optimal 스케일 재보정을 수행한다 (`D-006`, `D-010`).
    """
    merged = merge_master_states(state_a, state_b, alpha=alpha)

    recalibrated_scales: dict[str, torch.Tensor] = {}
    for scale_key, old_scale in merged.quant_scales.items():
        weight_key = _infer_weight_key_for_scale_key(scale_key)
        if weight_key not in merged.master_weights:
            raise KeyError(
                f"Missing paired master weight {weight_key!r} for scale {scale_key!r} during recalibration"
            )

        if isinstance(schemes, str):
            resolved_scheme = schemes
        elif isinstance(schemes, Mapping):
            if scale_key in schemes:
                resolved_scheme = schemes[scale_key]
            elif weight_key in schemes:
                resolved_scheme = schemes[weight_key]
            else:
                raise KeyError(
                    f"Missing quantization scheme mapping for {scale_key!r} / {weight_key!r}"
                )
        else:
            raise TypeError(
                f"schemes must be a scheme string or Mapping[str, str], got {type(schemes).__name__}"
            )

        if resolved_scheme not in VALID_QUANT_SCHEMES or resolved_scheme == "FP32":
            raise ValueError(
                f"Recalibration requires a low-bit scheme ('Q4_K', 'Q3_K', 'Q2_K'), got {resolved_scheme!r}"
            )

        recalibrated = compute_mse_optimal_block_scales(
            merged.master_weights[weight_key],
            resolved_scheme,
            subblock_size=subblock_size,
            superblock_size=superblock_size,
            num_grid_points=num_grid_points,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            min_scale=min_scale,
        )
        if recalibrated.shape != old_scale.shape:
            raise ValueError(
                f"Recalibrated scale shape {tuple(recalibrated.shape)} != expected {tuple(old_scale.shape)} "
                f"for {scale_key!r}"
            )
        recalibrated_scales[scale_key] = recalibrated

    return FP32MasterState(
        master_weights=merged.master_weights,
        quant_scales=recalibrated_scales,
        optimizer_state=merged.optimizer_state,
        scheduler_state=merged.scheduler_state,
        rng_state=merged.rng_state,
        cursor=merged.cursor,
    )
