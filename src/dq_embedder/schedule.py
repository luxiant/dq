"""4그룹 FP32 AdamW 정책, Cosine + Warmup 스케줄, GradScaler 동결 가드 (`D-010`, 표준 라이브러리 경계 준수).

표준 라이브러리만 존재하는 로컬 환경에서도 정책 검증과 단위 테스트가 실행될 수 있도록
최상위 임포트에서는 `torch`를 절대 로드하지 않고, 실제 PyTorch 옵티마이저·스케줄러 생성 함수
내부에서만 지연 임포트한다.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dq_embedder.config import TrainingConfig

PARAM_GROUP_TRANSFORMER_LINEAR: str = "transformer_linear"
PARAM_GROUP_WORD_EMBEDDING: str = "word_embedding"
PARAM_GROUP_QUANT_SCALE: str = "quant_scale"
PARAM_GROUP_NORM_AND_BIAS: str = "norm_and_bias"

PARAM_GROUP_ORDER: tuple[str, ...] = (
    PARAM_GROUP_TRANSFORMER_LINEAR,
    PARAM_GROUP_WORD_EMBEDDING,
    PARAM_GROUP_QUANT_SCALE,
    PARAM_GROUP_NORM_AND_BIAS,
)
VALID_PARAM_GROUPS: frozenset[str] = frozenset(PARAM_GROUP_ORDER)
ZERO_WEIGHT_DECAY_GROUPS: frozenset[str] = frozenset({
    PARAM_GROUP_WORD_EMBEDDING,
    PARAM_GROUP_QUANT_SCALE,
    PARAM_GROUP_NORM_AND_BIAS,
})

_SCALE_NAME_SUFFIXES: tuple[str, ...] = (
    ".group_scales",
    ".quant_scale",
    ".lsq_step",
    ".seq_alpha",
)
_EXACT_SCALE_NAMES: frozenset[str] = frozenset({
    "group_scales",
    "quant_scale",
    "lsq_step",
    "seq_alpha",
})
_NORM_SEGMENTS: frozenset[str] = frozenset({
    "norm",
    "layernorm",
    "layer_norm",
    "rmsnorm",
    "rms_norm",
})
_EMBEDDING_SEGMENTS: frozenset[str] = frozenset({
    "embeddings",
    "embedding",
    "word_embeddings",
    "position_embeddings",
    "token_type_embeddings",
    "wte",
    "wpe",
})


@dataclass(frozen=True)
class ParamGroupPolicy:
    """`formal/DqEmbedder/Schedule.lean`의 `ParamGroupPolicy`와 1:1 대응하는 파라미터 그룹 정책."""

    group_name: str
    lr: float
    wd_bps: int

    def __post_init__(self) -> None:
        if self.group_name not in VALID_PARAM_GROUPS:
            raise ValueError(f"Unknown parameter group {self.group_name!r}")
        if isinstance(self.lr, bool) or not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr for {self.group_name!r} must be a positive finite float, got {self.lr!r}")
        if isinstance(self.wd_bps, bool) or not isinstance(self.wd_bps, int) or self.wd_bps < 0:
            raise ValueError(f"wd_bps for {self.group_name!r} must be a non-negative int, got {self.wd_bps!r}")
        if self.group_name in ZERO_WEIGHT_DECAY_GROUPS and self.wd_bps != 0:
            raise ValueError(
                f"Weight decay for {self.group_name!r} is strictly locked to 0 bps per D-010, "
                f"got {self.wd_bps} bps"
            )

    @property
    def weight_decay(self) -> float:
        return float(self.wd_bps) / 10000.0


def get_default_param_group_policy(group_name: str) -> ParamGroupPolicy:
    """`Schedule.lean`의 `paramGroupPolicy` 정본 기본값을 반환한다."""
    if group_name == PARAM_GROUP_TRANSFORMER_LINEAR:
        return ParamGroupPolicy(group_name=group_name, lr=1.5e-5, wd_bps=100)
    if group_name == PARAM_GROUP_WORD_EMBEDDING:
        return ParamGroupPolicy(group_name=group_name, lr=1.0e-5, wd_bps=0)
    if group_name == PARAM_GROUP_QUANT_SCALE:
        return ParamGroupPolicy(group_name=group_name, lr=1.5e-5, wd_bps=0)
    if group_name == PARAM_GROUP_NORM_AND_BIAS:
        return ParamGroupPolicy(group_name=group_name, lr=1.5e-5, wd_bps=0)
    raise ValueError(f"Unknown parameter group {group_name!r}")


def build_param_group_policies_from_config(
    training_config: TrainingConfig,
) -> dict[str, ParamGroupPolicy]:
    """검증된 `TrainingConfig`로부터 4그룹 `ParamGroupPolicy` 사전을 생성한다."""
    if (
        training_config.wd_embedding != 0.0
        or training_config.wd_quant_scale != 0.0
        or training_config.wd_norm_bias != 0.0
    ):
        raise ValueError("wd_embedding, wd_quant_scale, and wd_norm_bias must all equal 0.0 (D-010)")
    linear_wd_bps = int(round(training_config.wd_linear * 10000.0))
    if abs((float(linear_wd_bps) / 10000.0) - training_config.wd_linear) > 1.0e-9:
        raise ValueError(
            f"wd_linear ({training_config.wd_linear}) must be representable in integer basis points"
        )
    return {
        PARAM_GROUP_TRANSFORMER_LINEAR: ParamGroupPolicy(
            group_name=PARAM_GROUP_TRANSFORMER_LINEAR,
            lr=training_config.lr_linear,
            wd_bps=linear_wd_bps,
        ),
        PARAM_GROUP_WORD_EMBEDDING: ParamGroupPolicy(
            group_name=PARAM_GROUP_WORD_EMBEDDING,
            lr=training_config.lr_embedding,
            wd_bps=0,
        ),
        PARAM_GROUP_QUANT_SCALE: ParamGroupPolicy(
            group_name=PARAM_GROUP_QUANT_SCALE,
            lr=training_config.lr_quant_scale,
            wd_bps=0,
        ),
        PARAM_GROUP_NORM_AND_BIAS: ParamGroupPolicy(
            group_name=PARAM_GROUP_NORM_AND_BIAS,
            lr=training_config.lr_norm_bias,
            wd_bps=0,
        ),
    }


def is_quant_scale_parameter_name(param_name: str) -> bool:
    """파라미터 이름이 학습 가능한 K-Quant 그룹 스케일인지 판정한다."""
    stripped = param_name.strip()
    return stripped in _EXACT_SCALE_NAMES or stripped.endswith(_SCALE_NAME_SUFFIXES)


def classify_parameter_group(
    param_name: str,
    *,
    is_embedding_module: bool = False,
    is_norm_module: bool = False,
    param_ndim: int | None = None,
) -> str:
    """파라미터 이름과 소속 모듈 특성을 기반으로 4그룹 중 하나로 결정론적 분류한다 (`D-010`).

    임베딩 레이어 내부의 `group_scales`나 `LayerNorm`이 `word_embedding`으로 오분류되지 않도록
    `quant_scale` -> `norm_and_bias` -> `word_embedding` -> `transformer_linear` 우선순위를 엄수한다.
    """
    if not isinstance(param_name, str) or not param_name.strip():
        raise ValueError(f"param_name must be a non-empty string, got {param_name!r}")
    if param_ndim is not None and (isinstance(param_ndim, bool) or param_ndim <= 0):
        raise ValueError(f"param_ndim must be a positive integer when provided, got {param_ndim!r}")

    normalized = param_name.strip()
    lowered = normalized.lower()
    segments = tuple(lowered.split("."))

    if is_quant_scale_parameter_name(normalized):
        return PARAM_GROUP_QUANT_SCALE

    has_bias_name = lowered == "bias" or lowered.endswith(".bias")
    has_norm_segment = (
        is_norm_module
        or any(seg in _NORM_SEGMENTS for seg in segments)
        or "layernorm" in lowered
        or "rmsnorm" in lowered
    )
    if has_bias_name or has_norm_segment or param_ndim == 1:
        return PARAM_GROUP_NORM_AND_BIAS

    if is_embedding_module or any(seg in _EMBEDDING_SEGMENTS for seg in segments):
        return PARAM_GROUP_WORD_EMBEDDING

    return PARAM_GROUP_TRANSFORMER_LINEAR


def should_advance_scheduler(
    scale_before: int | float,
    scale_after: int | float,
) -> bool:
    """`Schedule.lean`의 `shouldAdvanceScheduler`와 동일하게 스텝 스킵 시 스케줄러를 동결한다 (`D-010`)."""
    if isinstance(scale_before, bool) or isinstance(scale_after, bool):
        raise TypeError("GradScaler scales must be numeric (int or float), not bool")
    if not isinstance(scale_before, (int, float)) or not isinstance(scale_after, (int, float)):
        raise TypeError("GradScaler scales must be int or float")
    before_f = float(scale_before)
    after_f = float(scale_after)
    if not math.isfinite(before_f) or not math.isfinite(after_f):
        raise FloatingPointError("Non-finite GradScaler scale encountered")
    if before_f < 0.0 or after_f < 0.0:
        raise ValueError("GradScaler scales must be non-negative")
    return bool(before_f <= after_f)


def compute_warmup_steps(total_steps: int, warmup_ratio: float = 0.10) -> int:
    """전체 학습 스텝과 웜업 비율(`5~10%` 대역)로부터 정수 웜업 스텝 수를 계산한다."""
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError(f"total_steps must be a positive integer, got {total_steps!r}")
    if (
        isinstance(warmup_ratio, bool)
        or not isinstance(warmup_ratio, (int, float))
        or not math.isfinite(float(warmup_ratio))
        or float(warmup_ratio) <= 0.0
        or float(warmup_ratio) >= 1.0
    ):
        raise ValueError(f"warmup_ratio must be in (0.0, 1.0), got {warmup_ratio!r}")
    return max(1, int(round(float(total_steps) * float(warmup_ratio))))


def compute_cosine_warmup_lr_multiplier(
    step: int,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """`Schedule.lean`의 `cosineWarmupLrMultiplier`와 1:1 일치하는 선형 웜업 + 코사인 감쇠 배율."""
    for label, val in (
        ("step", step),
        ("warmup_steps", warmup_steps),
        ("total_steps", total_steps),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{label} must be a non-negative integer, got {val!r}")
    if total_steps == 0:
        return 0.0
    if 0 < warmup_steps and step < warmup_steps:
        return float(step) / float(warmup_steps)
    if total_steps <= step:
        return 0.0
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
    raw = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min(1.0, max(0.0, raw))


def build_four_group_adamw_param_groups(
    model: Any,
    *,
    lr_linear: float = 1.5e-5,
    lr_embedding: float = 1.0e-5,
    lr_quant_scale: float = 1.5e-5,
    lr_norm_bias: float = 1.5e-5,
    wd_linear: float = 0.01,
) -> list[dict[str, Any]]:
    """PyTorch 모델의 학습 가능한 파라미터를 `D-010` 4그룹 `AdamW` 사양으로 묶는다 (`torch` 지연 임포트)."""
    from torch import nn

    linear_wd_bps = int(round(float(wd_linear) * 10000.0))
    policies: dict[str, ParamGroupPolicy] = {
        PARAM_GROUP_TRANSFORMER_LINEAR: ParamGroupPolicy(
            PARAM_GROUP_TRANSFORMER_LINEAR, float(lr_linear), linear_wd_bps
        ),
        PARAM_GROUP_WORD_EMBEDDING: ParamGroupPolicy(
            PARAM_GROUP_WORD_EMBEDDING, float(lr_embedding), 0
        ),
        PARAM_GROUP_QUANT_SCALE: ParamGroupPolicy(
            PARAM_GROUP_QUANT_SCALE, float(lr_quant_scale), 0
        ),
        PARAM_GROUP_NORM_AND_BIAS: ParamGroupPolicy(
            PARAM_GROUP_NORM_AND_BIAS, float(lr_norm_bias), 0
        ),
    }

    embedding_module_prefixes: set[str] = set()
    norm_module_prefixes: set[str] = set()
    norm_types = (nn.LayerNorm, getattr(nn, "RMSNorm", nn.LayerNorm))
    for module_name, module in model.named_modules():
        cls_name = type(module).__name__
        if isinstance(module, nn.Embedding) or cls_name == "QuantizedEmbedding":
            embedding_module_prefixes.add(module_name)
        if isinstance(module, norm_types) or "norm" in cls_name.lower():
            norm_module_prefixes.add(module_name)

    grouped_params: dict[str, list[Any]] = {name: [] for name in PARAM_GROUP_ORDER}
    grouped_names: dict[str, list[str]] = {name: [] for name in PARAM_GROUP_ORDER}

    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        parent_prefix = param_name.rsplit(".", 1)[0] if "." in param_name else ""
        group_name = classify_parameter_group(
            param_name,
            is_embedding_module=(parent_prefix in embedding_module_prefixes),
            is_norm_module=(parent_prefix in norm_module_prefixes),
            param_ndim=int(param.ndim),
        )
        grouped_params[group_name].append(param)
        grouped_names[group_name].append(param_name)

    param_groups: list[dict[str, Any]] = []
    for group_name in PARAM_GROUP_ORDER:
        params = grouped_params[group_name]
        if not params:
            continue
        policy = policies[group_name]
        param_groups.append({
            "group_name": group_name,
            "param_names": tuple(grouped_names[group_name]),
            "params": params,
            "lr": policy.lr,
            "weight_decay": policy.weight_decay,
        })
    if not param_groups:
        raise ValueError("Model contains no trainable parameters for AdamW initialization")
    return param_groups


def build_four_group_adamw_optimizer(
    model: Any,
    *,
    lr_linear: float = 1.5e-5,
    lr_embedding: float = 1.0e-5,
    lr_quant_scale: float = 1.5e-5,
    lr_norm_bias: float = 1.5e-5,
    wd_linear: float = 0.01,
) -> Any:
    """`D-010` 4그룹 `FP32 AdamW` 옵티마이저를 생성한다 (`torch` 지연 임포트)."""
    import torch

    groups = build_four_group_adamw_param_groups(
        model,
        lr_linear=lr_linear,
        lr_embedding=lr_embedding,
        lr_quant_scale=lr_quant_scale,
        lr_norm_bias=lr_norm_bias,
        wd_linear=wd_linear,
    )
    return torch.optim.AdamW(groups)


def build_cosine_warmup_scheduler(
    optimizer: Any,
    *,
    warmup_steps: int,
    total_steps: int,
) -> Any:
    """`compute_cosine_warmup_lr_multiplier`를 감싼 PyTorch `LambdaLR` 스케줄러를 반환한다."""
    import torch

    if isinstance(total_steps, bool) or total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps!r}")
    if isinstance(warmup_steps, bool) or warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps!r}")
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda current_step: compute_cosine_warmup_lr_multiplier(
            int(current_step),
            warmup_steps,
            total_steps,
        ),
    )
