"""혼합 K-Quant (`Q4_K`/`Q3_K` LSQ, `Q2_K` SEQ, `FP32`) 가짜 양자화, MSE 초기화 및 QAT 레이어 (`D-003`, `D-010`).

순전파는 32원소 서브블록 그룹 스케일(`G=32`)과 256원소 슈퍼블록 정렬 격자 위에서 가짜 양자화를
수행하며, 초기 스케일은 고전 LSQ Absmean 대신 `[0.45, 1.15] × s_minmax` 61점 격자 탐색 기반
MSE-Optimal 스케일로 결정하고 스텝마다 `±10%` 상대 변화율 클램핑 및 `>= 1e-7` 하한을 강제한다.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import math
import torch
from torch import nn
import torch.nn.functional as F

from dq_embedder.config import (
    SUBBLOCK_SIZE_DEFAULT,
    SUPERBLOCK_SIZE_DEFAULT,
    VALID_QUANT_SCHEMES,
    validate_superblock_dim,
)

VALID_LAYER_ROLES: frozenset[str] = frozenset({"embedding", "attention", "ffn", "norm"})
QUANT_SCALE_MIN: float = 1.0e-7
MSE_GRID_POINTS_DEFAULT: int = 61
MSE_MIN_RATIO_DEFAULT: float = 0.45
MSE_MAX_RATIO_DEFAULT: float = 1.15
MAX_REL_SCALE_STEP_DEFAULT: float = 0.10


def select_layer_quant_scheme(
    role: str,
    layer_index: int,
    *,
    early_layer_cutoff: int = 3,
    embedding_scheme: str = "Q4_K",
    late_ffn_scheme: str = "Q3_K",
) -> str:
    """`formal/DqEmbedder/Quant.lean`의 `layerSchemePolicy`를 1:1 반영해 레이어 스킴을 결정한다.

    정규화 레이어는 표현 붕괴 방지를 위해 어떤 인덱스에서도 항상 `FP32`를 반환한다.
    """
    if role not in VALID_LAYER_ROLES:
        raise ValueError(f"Unknown layer role {role!r}; expected one of {sorted(VALID_LAYER_ROLES)}")
    if isinstance(layer_index, bool) or layer_index < 0:
        raise ValueError(f"layer_index must be a non-negative integer, got {layer_index!r}")
    if isinstance(early_layer_cutoff, bool) or early_layer_cutoff < 0:
        raise ValueError(f"early_layer_cutoff must be non-negative, got {early_layer_cutoff!r}")
    if embedding_scheme not in {"Q4_K", "Q3_K"}:
        raise ValueError(f"embedding_scheme must be 'Q4_K' or 'Q3_K', got {embedding_scheme!r}")
    if late_ffn_scheme not in {"Q3_K", "Q2_K"}:
        raise ValueError(f"late_ffn_scheme must be 'Q3_K' or 'Q2_K', got {late_ffn_scheme!r}")

    if role == "norm":
        return "FP32"
    if role == "embedding":
        return embedding_scheme
    if role == "attention":
        return "Q4_K"
    return "Q4_K" if layer_index < early_layer_cutoff else late_ffn_scheme


def get_lsq_bounds(scheme: str) -> tuple[int, int]:
    """`Quant.lean`의 `lsqBounds`와 동일한 부호 있는 정수 격자 경계 `[q_min, q_max]`를 반환한다."""
    if scheme == "Q4_K":
        return (-8, 7)
    if scheme == "Q3_K":
        return (-4, 3)
    if scheme == "Q2_K":
        return (-2, 1)
    if scheme == "FP32":
        return (0, 0)
    raise ValueError(f"Unsupported quantization scheme: {scheme!r}")


def _to_fp32_scale_tensor(scale: torch.Tensor | float, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(scale, (int, float)) and not isinstance(scale, bool):
        return torch.tensor(float(scale), dtype=torch.float32, device=reference.device)
    if isinstance(scale, torch.Tensor):
        return scale.to(dtype=torch.float32, device=reference.device)
    raise TypeError(f"Scale must be a float or torch.Tensor, got {type(scale).__name__}")


def _reduce_gradient_to_shape(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """브로드캐스트된 스케일 텐서의 원래 형상으로 역전파 기울기를 합산 축소한다."""
    reduced = grad
    while reduced.ndim > len(target_shape):
        reduced = reduced.sum(dim=0)
    for axis, target_dim in enumerate(target_shape):
        if target_dim == 1 and reduced.shape[axis] != 1:
            reduced = reduced.sum(dim=axis, keepdim=True)
    return reduced


def compute_ste_mask_lsq(
    weights: torch.Tensor,
    step: torch.Tensor | float,
    scheme: str,
) -> torch.Tensor:
    """`Quant.lean`의 `steMaskLSQ`와 동일하게 `[q_min * step, q_max * step]` 포함 여부를 반환한다."""
    if scheme not in VALID_QUANT_SCHEMES:
        raise ValueError(f"Unsupported quantization scheme: {scheme!r}")
    weights_fp32 = weights.to(dtype=torch.float32)
    if scheme == "FP32":
        return torch.ones_like(weights_fp32, dtype=torch.bool)
    step_fp32 = _to_fp32_scale_tensor(step, weights_fp32)
    q_min, q_max = get_lsq_bounds(scheme)
    lower = float(q_min) * step_fp32
    upper = float(q_max) * step_fp32
    return (step_fp32 > 0.0) & (weights_fp32 >= lower) & (weights_fp32 <= upper)


def compute_ste_mask_seq(
    weights: torch.Tensor,
    alpha: torch.Tensor | float,
) -> torch.Tensor:
    """`Quant.lean`의 `steMaskSEQ`와 동일하게 `[-alpha, +alpha]` 클리핑 구간 마스크를 반환한다."""
    weights_fp32 = weights.to(dtype=torch.float32)
    alpha_fp32 = _to_fp32_scale_tensor(alpha, weights_fp32)
    return (alpha_fp32 > 0.0) & (weights_fp32 >= -alpha_fp32) & (weights_fp32 <= alpha_fp32)


class _LsqSteFunction(torch.autograd.Function):
    """Esser et al. (2020) 표준 LSQ 순전파(round-half-to-even) 및 STE 역전파."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        weights_fp32: torch.Tensor,
        step_fp32: torch.Tensor,
        q_min: int,
        q_max: int,
    ) -> torch.Tensor:
        scaled = weights_fp32 / step_fp32
        in_bounds_mask = (weights_fp32 >= float(q_min) * step_fp32) & (
            weights_fp32 <= float(q_max) * step_fp32
        )
        quantized_codes = torch.clamp(torch.round(scaled), float(q_min), float(q_max))
        ctx.save_for_backward(scaled, quantized_codes, in_bounds_mask)
        ctx.step_shape = step_fp32.shape
        return quantized_codes * step_fp32

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        scaled, quantized_codes, in_bounds_mask = ctx.saved_tensors
        grad_weights = torch.where(in_bounds_mask, grad_output, torch.zeros_like(grad_output))
        step_grad_factor = torch.where(in_bounds_mask, quantized_codes - scaled, quantized_codes)
        grad_step = _reduce_gradient_to_shape(grad_output * step_grad_factor, ctx.step_shape)
        return grad_weights, grad_step, None, None


class _SeqSteFunction(torch.autograd.Function):
    """2비트 영점 제외 대칭 4준위(`{-1, -1/3, +1/3, +1} * alpha`) SEQ 순전파 및 STE 역전파."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        weights_fp32: torch.Tensor,
        alpha_fp32: torch.Tensor,
    ) -> torch.Tensor:
        in_bounds_mask = (weights_fp32 >= -alpha_fp32) & (weights_fp32 <= alpha_fp32)
        clipped = torch.minimum(torch.maximum(weights_fp32, -alpha_fp32), alpha_fp32)
        norm01 = (clipped / alpha_fp32 + 1.0) * 0.5
        indices = torch.clamp(torch.round(3.0 * norm01), 0.0, 3.0)
        levels = (2.0 * indices) / 3.0 - 1.0
        ctx.save_for_backward(weights_fp32, alpha_fp32, levels, in_bounds_mask)
        ctx.alpha_shape = alpha_fp32.shape
        return alpha_fp32 * levels

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights_fp32, alpha_fp32, levels, in_bounds_mask = ctx.saved_tensors
        grad_weights = torch.where(in_bounds_mask, grad_output, torch.zeros_like(grad_output))
        alpha_grad_factor = torch.where(
            in_bounds_mask,
            levels - (weights_fp32 / alpha_fp32),
            levels,
        )
        grad_alpha = _reduce_gradient_to_shape(grad_output * alpha_grad_factor, ctx.alpha_shape)
        return grad_weights, grad_alpha


def fake_quantize_lsq(
    weights: torch.Tensor,
    step: torch.Tensor | float,
    scheme: str,
) -> torch.Tensor:
    """`Quant.lean`의 `fakeQuantLSQ`와 1:1 일치하는 `Q4_K`/`Q3_K` LSQ 가짜 양자화."""
    if scheme not in VALID_QUANT_SCHEMES:
        raise ValueError(f"Unsupported quantization scheme: {scheme!r}")
    weights_fp32 = weights.to(dtype=torch.float32)
    if scheme == "FP32":
        return weights_fp32
    step_fp32 = _to_fp32_scale_tensor(step, weights_fp32)
    if bool((step_fp32 <= 0.0).any()):
        raise ValueError("LSQ step size must be strictly positive")
    q_min, q_max = get_lsq_bounds(scheme)
    return _LsqSteFunction.apply(weights_fp32, step_fp32, q_min, q_max)


def fake_quantize_seq(
    weights: torch.Tensor,
    alpha: torch.Tensor | float,
) -> torch.Tensor:
    """`Quant.lean`의 `fakeQuantSEQ`와 1:1 일치하는 `Q2_K` 2비트 SEQ 가짜 양자화."""
    weights_fp32 = weights.to(dtype=torch.float32)
    alpha_fp32 = _to_fp32_scale_tensor(alpha, weights_fp32)
    if bool((alpha_fp32 <= 0.0).any()):
        raise ValueError("SEQ alpha scale must be strictly positive")
    return _SeqSteFunction.apply(weights_fp32, alpha_fp32)


def compute_mse_optimal_block_scales(
    weights: torch.Tensor,
    scheme: str,
    *,
    subblock_size: int = SUBBLOCK_SIZE_DEFAULT,
    superblock_size: int = SUPERBLOCK_SIZE_DEFAULT,
    num_grid_points: int = MSE_GRID_POINTS_DEFAULT,
    min_ratio: float = MSE_MIN_RATIO_DEFAULT,
    max_ratio: float = MSE_MAX_RATIO_DEFAULT,
    min_scale: float = QUANT_SCALE_MIN,
    require_superblock_alignment: bool = True,
    max_blocks_per_chunk: int = 4096,
) -> torch.Tensor:
    """`Quant.lean`의 `selectMseOptimalScale`과 1:1 일치하는 `G=32` 블록별 61점 MSE-Optimal 스케일 탐색.

    250k급 다국어 어휘 임베딩 테이블에서도 RAM OOM이 발생하지 않도록 고정 상한 블록 청크 단위로
    벡터화 탐색을 수행한다 (`D-010`).
    """
    if scheme not in VALID_QUANT_SCHEMES or scheme == "FP32":
        raise ValueError(
            f"compute_mse_optimal_block_scales requires a low-bit scheme ('Q4_K', 'Q3_K', 'Q2_K'), "
            f"got {scheme!r}"
        )
    if weights.ndim < 1:
        raise ValueError("weights tensor must have at least 1 dimension")
    if isinstance(num_grid_points, bool) or num_grid_points < 2:
        raise ValueError(f"num_grid_points must be >= 2, got {num_grid_points!r}")
    if min_ratio <= 0.0 or max_ratio <= min_ratio:
        raise ValueError("Expected 0.0 < min_ratio < max_ratio for MSE grid search")
    if min_scale <= 0.0:
        raise ValueError(f"min_scale must be strictly positive, got {min_scale}")
    if isinstance(max_blocks_per_chunk, bool) or max_blocks_per_chunk <= 0:
        raise ValueError(f"max_blocks_per_chunk must be positive, got {max_blocks_per_chunk!r}")

    last_dim = weights.shape[-1]
    if require_superblock_alignment:
        validate_superblock_dim(
            last_dim,
            "weights.shape[-1]",
            superblock_size=superblock_size,
            subblock_size=subblock_size,
        )
    elif isinstance(subblock_size, bool) or subblock_size <= 0 or (last_dim % subblock_size != 0):
        raise ValueError(
            f"weights.shape[-1] ({last_dim}) must be divisible by subblock_size ({subblock_size})"
        )

    with torch.no_grad():
        weights_fp32 = weights.detach().to(dtype=torch.float32)
        if not bool(torch.isfinite(weights_fp32).all()):
            raise FloatingPointError("Non-finite weights encountered during MSE scale initialization")

        num_groups = last_dim // subblock_size
        flat_blocks = weights_fp32.reshape(-1, subblock_size)
        total_blocks = flat_blocks.shape[0]

        grid_indices = torch.arange(
            num_grid_points, dtype=torch.float32, device=weights_fp32.device
        )
        ratios = float(min_ratio) + (
            (float(max_ratio) - float(min_ratio)) * grid_indices
        ) / float(num_grid_points - 1)

        if scheme == "Q4_K":
            denom = 7.0
        elif scheme == "Q3_K":
            denom = 3.0
        else:
            denom = 1.0

        selected_chunks: list[torch.Tensor] = []
        for start in range(0, total_blocks, max_blocks_per_chunk):
            chunk = flat_blocks[start : start + max_blocks_per_chunk]
            max_abs = chunk.abs().amax(dim=-1)
            s_minmax = torch.clamp(max_abs / denom, min=float(min_scale))
            candidate_scales = torch.clamp(
                s_minmax.unsqueeze(-1) * ratios.unsqueeze(0),
                min=float(min_scale),
            )
            scales_3d = candidate_scales.unsqueeze(-1)
            chunk_3d = chunk.unsqueeze(1)

            if scheme in {"Q4_K", "Q3_K"}:
                q_min, q_max = get_lsq_bounds(scheme)
                codes = torch.clamp(torch.round(chunk_3d / scales_3d), float(q_min), float(q_max))
                quantized = codes * scales_3d
            else:
                clipped = torch.minimum(torch.maximum(chunk_3d, -scales_3d), scales_3d)
                norm01 = (clipped / scales_3d + 1.0) * 0.5
                indices = torch.clamp(torch.round(3.0 * norm01), 0.0, 3.0)
                levels = (2.0 * indices) / 3.0 - 1.0
                quantized = scales_3d * levels

            mse = (quantized - chunk_3d).pow(2).mean(dim=-1)
            best_indices = torch.argmin(mse, dim=-1, keepdim=True)
            best_scales = candidate_scales.gather(dim=-1, index=best_indices).squeeze(-1)
            selected_chunks.append(best_scales)

        merged_scales = torch.cat(selected_chunks, dim=0)
        return merged_scales.reshape(*weights.shape[:-1], num_groups)


def clamp_quant_scale_updates(
    previous_scales: torch.Tensor,
    updated_scales: torch.Tensor,
    *,
    max_rel_delta: float = MAX_REL_SCALE_STEP_DEFAULT,
    min_scale: float = QUANT_SCALE_MIN,
) -> torch.Tensor:
    """`Quant.lean`의 `clampRelativeScaleUpdate`와 동일하게 스텝당 `±10%` 상대 클램핑 및 `>= 1e-7`을 강제한다."""
    if previous_scales.shape != updated_scales.shape:
        raise ValueError(
            f"Scale shapes must match: {tuple(previous_scales.shape)} vs {tuple(updated_scales.shape)}"
        )
    if max_rel_delta <= 0.0 or max_rel_delta >= 1.0:
        raise ValueError(f"max_rel_delta must be in (0.0, 1.0), got {max_rel_delta}")
    if min_scale <= 0.0:
        raise ValueError(f"min_scale must be strictly positive, got {min_scale}")

    prev_fp32 = previous_scales.to(dtype=torch.float32)
    updated_fp32 = updated_scales.to(dtype=torch.float32)
    if not bool(torch.isfinite(prev_fp32).all()) or not bool(torch.isfinite(updated_fp32).all()):
        raise FloatingPointError("Non-finite values detected in quantization scale update clamping")

    safe_prev = torch.clamp(prev_fp32, min=float(min_scale))
    lower = torch.clamp((1.0 - float(max_rel_delta)) * safe_prev, min=float(min_scale))
    upper = torch.maximum(lower, (1.0 + float(max_rel_delta)) * safe_prev)
    return torch.minimum(torch.maximum(updated_fp32, lower), upper)


def fake_quantize_kquant_groups(
    weights: torch.Tensor,
    group_scales: torch.Tensor,
    scheme: str,
    *,
    subblock_size: int = SUBBLOCK_SIZE_DEFAULT,
    superblock_size: int = SUPERBLOCK_SIZE_DEFAULT,
) -> torch.Tensor:
    """마지막 차원을 256원소 슈퍼블록 정렬 검증 후 32원소 서브블록 그룹 단위로 양자화한다."""
    if scheme not in VALID_QUANT_SCHEMES:
        raise ValueError(f"Unsupported quantization scheme: {scheme!r}")
    if weights.ndim < 1:
        raise ValueError("weights tensor must have at least 1 dimension")

    last_dim = weights.shape[-1]
    validate_superblock_dim(
        last_dim,
        "weights.shape[-1]",
        superblock_size=superblock_size,
        subblock_size=subblock_size,
    )
    if scheme == "FP32":
        return weights.to(dtype=torch.float32)

    num_groups = last_dim // subblock_size
    expected_scale_shape = (*weights.shape[:-1], num_groups)
    if tuple(group_scales.shape) != expected_scale_shape:
        raise ValueError(
            f"group_scales shape {tuple(group_scales.shape)} does not match expected {expected_scale_shape}"
        )

    grouped_weights = weights.to(dtype=torch.float32).reshape(*weights.shape[:-1], num_groups, subblock_size)
    # 스케일 파라미터가 최적화 도중 1e-7 미만으로 내려가 나눗셈이 붕괴하는 것을 막는다 (D-010).
    positive_scales = torch.clamp(group_scales.to(dtype=torch.float32), min=QUANT_SCALE_MIN).unsqueeze(-1)

    if scheme in {"Q4_K", "Q3_K"}:
        quantized_groups = fake_quantize_lsq(grouped_weights, positive_scales, scheme)
    elif scheme == "Q2_K":
        quantized_groups = fake_quantize_seq(grouped_weights, positive_scales)
    else:
        raise ValueError(f"Unhandled quantization scheme: {scheme!r}")

    return quantized_groups.reshape_as(weights)


class QuantizedLinear(nn.Module):
    """FP32 마스터 가중치와 `G=32` MSE-Optimal 그룹 스케일을 보유한 혼합 K-Quant QAT 선형 레이어."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scheme: str = "Q4_K",
        *,
        has_bias: bool = True,
        initial_scale: float | None = None,
        mse_grid_points: int = MSE_GRID_POINTS_DEFAULT,
        mse_min_ratio: float = MSE_MIN_RATIO_DEFAULT,
        mse_max_ratio: float = MSE_MAX_RATIO_DEFAULT,
    ) -> None:
        super().__init__()
        validate_superblock_dim(in_features, "in_features")
        if isinstance(out_features, bool) or out_features <= 0:
            raise ValueError(f"out_features must be a positive integer, got {out_features!r}")
        if scheme not in VALID_QUANT_SCHEMES:
            raise ValueError(f"Unsupported quantization scheme: {scheme!r}")
        if initial_scale is not None and initial_scale <= 0.0:
            raise ValueError(f"initial_scale must be positive, got {initial_scale}")

        self.in_features: int = in_features
        self.out_features: int = out_features
        self.scheme: str = scheme

        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if has_bias:
            bound = 1.0 / math.sqrt(in_features)
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.empty((out_features,), dtype=torch.float32).uniform_(-bound, bound)
            )
        else:
            self.register_parameter("bias", None)

        if scheme != "FP32":
            num_groups = in_features // SUBBLOCK_SIZE_DEFAULT
            if initial_scale is None:
                init_scales = compute_mse_optimal_block_scales(
                    self.weight.detach(),
                    scheme,
                    num_grid_points=mse_grid_points,
                    min_ratio=mse_min_ratio,
                    max_ratio=mse_max_ratio,
                )
            else:
                init_scales = torch.full(
                    (out_features, num_groups),
                    max(float(initial_scale), QUANT_SCALE_MIN),
                    dtype=torch.float32,
                )
            self.group_scales: nn.Parameter | None = nn.Parameter(init_scales)
        else:
            self.register_parameter("group_scales", None)

        self._eval_quantized_weight_cache: torch.Tensor | None = None

    @property
    def has_eval_quantization_cache(self) -> bool:
        return self._eval_quantized_weight_cache is not None

    def clear_eval_quantization_cache(self) -> None:
        """추론 전용 가짜 양자화 가중치 캐시를 즉시 해제해 메모리를 반환하고 학습 오염을 차단한다."""
        self._eval_quantized_weight_cache = None

    @torch.no_grad()
    def populate_eval_quantization_cache(self) -> None:
        """`eval()` 모드에서 이산화 가중치를 1회 사전 계산해 캐시 슬롯에 보관한다 (`D-011`)."""
        if self.training:
            raise RuntimeError(
                "Cannot populate eval quantization cache while QuantizedLinear is in training mode"
            )
        if self.scheme == "FP32" or self.group_scales is None:
            self._eval_quantized_weight_cache = None
            return
        self._eval_quantized_weight_cache = fake_quantize_kquant_groups(
            self.weight.detach(),
            self.group_scales.detach(),
            self.scheme,
        ).detach()

    def train(self, mode: bool = True) -> QuantizedLinear:
        if mode:
            self.clear_eval_quantization_cache()
        super().train(mode)
        return self

    @torch.no_grad()
    def reset_mse_optimal_scales(
        self,
        *,
        num_grid_points: int = MSE_GRID_POINTS_DEFAULT,
        min_ratio: float = MSE_MIN_RATIO_DEFAULT,
        max_ratio: float = MSE_MAX_RATIO_DEFAULT,
    ) -> None:
        """사전학습 가중치 주입 후 현재 `self.weight`에 대해 `G=32` MSE-Optimal 스케일을 재초기화한다."""
        self.clear_eval_quantization_cache()
        if self.scheme == "FP32" or self.group_scales is None:
            return
        optimal = compute_mse_optimal_block_scales(
            self.weight.detach(),
            self.scheme,
            num_grid_points=num_grid_points,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
        )
        self.group_scales.copy_(optimal)

    def quantize_master_weight(self) -> torch.Tensor:
        """마스터 가중치를 현재 스킴의 FP32 가짜 양자화 텐서로 변환한다."""
        if self.scheme == "FP32" or self.group_scales is None:
            return self.weight
        return fake_quantize_kquant_groups(self.weight, self.group_scales, self.scheme)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.training and self._eval_quantized_weight_cache is not None:
            base_weight = self._eval_quantized_weight_cache
        else:
            base_weight = self.quantize_master_weight()
        quantized_weight = base_weight.to(dtype=inputs.dtype)
        bias_cast = self.bias.to(dtype=inputs.dtype) if self.bias is not None else None
        return F.linear(inputs, quantized_weight, bias_cast)


class QuantizedEmbedding(nn.Module):
    """250k급 다국어 어휘 테이블에서 조회된 행만 즉시 가짜 양자화하는 K-Quant 임베딩 레이어 (`D-010`)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        scheme: str = "Q4_K",
        *,
        initial_scale: float | None = None,
        mse_grid_points: int = MSE_GRID_POINTS_DEFAULT,
        mse_min_ratio: float = MSE_MIN_RATIO_DEFAULT,
        mse_max_ratio: float = MSE_MAX_RATIO_DEFAULT,
    ) -> None:
        super().__init__()
        if isinstance(num_embeddings, bool) or num_embeddings <= 0:
            raise ValueError(f"num_embeddings must be positive, got {num_embeddings!r}")
        validate_superblock_dim(embedding_dim, "embedding_dim")
        if scheme not in {"Q4_K", "Q3_K", "FP32"}:
            raise ValueError(f"Embedding scheme must be 'Q4_K', 'Q3_K', or 'FP32', got {scheme!r}")
        if initial_scale is not None and initial_scale <= 0.0:
            raise ValueError(f"initial_scale must be positive, got {initial_scale}")

        self.num_embeddings: int = num_embeddings
        self.embedding_dim: int = embedding_dim
        self.scheme: str = scheme

        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), dtype=torch.float32)
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if scheme != "FP32":
            num_groups = embedding_dim // SUBBLOCK_SIZE_DEFAULT
            if initial_scale is None:
                init_scales = compute_mse_optimal_block_scales(
                    self.weight.detach(),
                    scheme,
                    num_grid_points=mse_grid_points,
                    min_ratio=mse_min_ratio,
                    max_ratio=mse_max_ratio,
                )
            else:
                init_scales = torch.full(
                    (num_embeddings, num_groups),
                    max(float(initial_scale), QUANT_SCALE_MIN),
                    dtype=torch.float32,
                )
            self.group_scales: nn.Parameter | None = nn.Parameter(init_scales)
        else:
            self.register_parameter("group_scales", None)

        self._eval_quantized_weight_cache: torch.Tensor | None = None

    @property
    def has_eval_quantization_cache(self) -> bool:
        return self._eval_quantized_weight_cache is not None

    def clear_eval_quantization_cache(self) -> None:
        """추론 전용 가짜 양자화 어휘 임베딩 캐시를 즉시 해제한다."""
        self._eval_quantized_weight_cache = None

    @torch.no_grad()
    def populate_eval_quantization_cache(self, *, row_chunk_size: int = 16384) -> None:
        """`eval()` 모드에서 어휘 임베딩 테이블을 행 청크 단위로 1회 가짜 양자화해 캐싱한다 (`D-011`)."""
        if self.training:
            raise RuntimeError(
                "Cannot populate eval quantization cache while QuantizedEmbedding is in training mode"
            )
        if isinstance(row_chunk_size, bool) or row_chunk_size <= 0:
            raise ValueError(f"row_chunk_size must be positive, got {row_chunk_size!r}")
        if self.scheme == "FP32" or self.group_scales is None:
            self._eval_quantized_weight_cache = None
            return
        chunks: list[torch.Tensor] = []
        total_rows = int(self.weight.shape[0])
        for start in range(0, total_rows, row_chunk_size):
            end = min(start + row_chunk_size, total_rows)
            quantized_rows = fake_quantize_kquant_groups(
                self.weight[start:end].detach(),
                self.group_scales[start:end].detach(),
                self.scheme,
            )
            chunks.append(quantized_rows.detach())
        self._eval_quantized_weight_cache = torch.cat(chunks, dim=0)

    def train(self, mode: bool = True) -> QuantizedEmbedding:
        if mode:
            self.clear_eval_quantization_cache()
        super().train(mode)
        return self

    @torch.no_grad()
    def reset_mse_optimal_scales(
        self,
        *,
        num_grid_points: int = MSE_GRID_POINTS_DEFAULT,
        min_ratio: float = MSE_MIN_RATIO_DEFAULT,
        max_ratio: float = MSE_MAX_RATIO_DEFAULT,
    ) -> None:
        """사전학습 어휘 임베딩 주입 후 `G=32` MSE-Optimal 스케일을 청크 단위로 재초기화한다."""
        self.clear_eval_quantization_cache()
        if self.scheme == "FP32" or self.group_scales is None:
            return
        optimal = compute_mse_optimal_block_scales(
            self.weight.detach(),
            self.scheme,
            num_grid_points=num_grid_points,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
        )
        self.group_scales.copy_(optimal)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.training and self._eval_quantized_weight_cache is not None:
            return F.embedding(input_ids, self._eval_quantized_weight_cache)
        gathered_weights = F.embedding(input_ids, self.weight)
        if self.scheme == "FP32" or self.group_scales is None:
            return gathered_weights
        gathered_scales = F.embedding(input_ids, self.group_scales)
        return fake_quantize_kquant_groups(gathered_weights, gathered_scales, self.scheme)


@contextlib.contextmanager
def cached_eval_quantization(model: nn.Module) -> Iterator[nn.Module]:
    """`eval()` 추론 시 모든 양자화 모듈의 이산화 가중치를 1회 캐싱하고 종료 시 `finally`에서 반드시 해제한다 (`D-011`)."""
    if bool(getattr(model, "training", False)):
        raise RuntimeError(
            "cached_eval_quantization(model) requires model.training is False; call model.eval() first"
        )

    quantized_modules: list[QuantizedLinear | QuantizedEmbedding] = []
    for module in model.modules():
        if isinstance(module, (QuantizedLinear, QuantizedEmbedding)):
            if module.training:
                raise RuntimeError(
                    "cached_eval_quantization(model) detected a quantized submodule in training mode"
                )
            quantized_modules.append(module)

    newly_populated: list[QuantizedLinear | QuantizedEmbedding] = []
    try:
        with torch.no_grad():
            for module in quantized_modules:
                if not module.has_eval_quantization_cache:
                    newly_populated.append(module)
                    module.populate_eval_quantization_cache()
        yield model
    finally:
        for module in newly_populated:
            module.clear_eval_quantization_cache()
