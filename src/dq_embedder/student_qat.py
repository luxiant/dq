"""`Alibaba-NLP/gte-multilingual-base` 혼합 K-Quant QAT 래퍼 및 동결 자기 교사 어텐션 훅 (`D-001`, `D-003`, `D-010`).

로컬 표준 라이브러리 전용 환경에서도 모듈 임포트와 경로 분류 검증이 가능하도록
`torch`와 `transformers`는 실제 모델 로드·주입·순전파 시점에만 지연 임포트한다 (`D-007`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from dq_embedder.config import Phase0Config, validate_superblock_dim

if TYPE_CHECKING:
    import torch

GTE_NATIVE_MIN_TRANSFORMERS_VERSION: tuple[int, int, int] = (5, 18, 0)

_LAYER_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:[\w]+\.)*layers\.(\d+)\.(.+)$"),
    re.compile(r"^(?:[\w]+\.)*encoder\.layer\.(\d+)\.(.+)$"),
)
_ATTENTION_SUBPATHS: frozenset[str] = frozenset({
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.qkv_proj",
    "self_attn.out_proj",
    "attention.qkv_proj",
    "attention.o_proj",
    "attention.q_proj",
    "attention.k_proj",
    "attention.v_proj",
    "attention.out_proj",
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
})
_FFN_SUBPATHS: frozenset[str] = frozenset({
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "mlp.up_gate_proj",
    "mlp.gate_up_proj",
    "mlp.fc1",
    "mlp.fc2",
    "intermediate.dense",
    "output.dense",
})


@dataclass(frozen=True)
class QuantizationAudit:
    """학생 백본 혼합 K-Quant 주입 전수 감사 요약 (`D-003`, `D-010`)."""

    scheme_module_counts: dict[str, int]
    quantized_linear_count: int
    quantized_embedding_count: int
    auxiliary_fp32_embedding_count: int
    norm_fp32_count: int
    unclassified_linear_count: int
    parameter_scheme_map: dict[str, str]


def parse_semver_prefix(version_string: str) -> tuple[int, int, int]:
    """외부 `packaging` 의존성 없이 버전 문자열에서 `(major, minor, patch)` 정수 튜플을 추출한다."""
    if not isinstance(version_string, str) or not version_string.strip():
        raise ValueError(f"version_string must be a non-empty string, got {version_string!r}")
    numbers = [int(tok) for tok in re.findall(r"\d+", version_string)[:3]]
    if not numbers:
        raise ValueError(f"Cannot parse numeric version prefix from {version_string!r}")
    while len(numbers) < 3:
        numbers.append(0)
    return (numbers[0], numbers[1], numbers[2])


def resolve_gte_trust_remote_code(
    transformers_version: str,
    *,
    trust_remote_code_override: bool | None = None,
    allow_legacy_remote_code: bool = True,
) -> bool:
    """`transformers >= 5.18.0`에서는 네이티브 `GteModel`(`trust_remote_code=False`)을 기본 사용한다."""
    if trust_remote_code_override is not None:
        if not isinstance(trust_remote_code_override, bool):
            raise TypeError("trust_remote_code_override must be bool or None")
        return trust_remote_code_override

    parsed = parse_semver_prefix(transformers_version)
    if parsed >= GTE_NATIVE_MIN_TRANSFORMERS_VERSION:
        return False
    if allow_legacy_remote_code:
        return True
    raise RuntimeError(
        f"transformers=={transformers_version} (< 5.18.0) lacks native GteModel support and "
        "allow_legacy_remote_code is False"
    )


def classify_backbone_linear_path(
    module_path: str,
    num_layers: int,
) -> tuple[int, str] | None:
    """네이티브 `GteModel` 및 구버전 `NewModel`의 `nn.Linear` 경로를 `(layer_idx, role)`로 분류한다.

    인식되지 않는 경로 또는 `num_layers` 범위를 벗어난 레이어 인덱스는 `None`을 반환해
    주입기가 즉시 `ValueError`(Fail-Loud)로 차단할 수 있게 한다.
    """
    if isinstance(num_layers, bool) or num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers!r}")
    if not isinstance(module_path, str) or not module_path.strip():
        return None

    stripped = module_path.strip()
    for pattern in _LAYER_PREFIX_PATTERNS:
        match = pattern.match(stripped)
        if match is None:
            continue
        layer_idx = int(match.group(1))
        subpath = match.group(2)
        if layer_idx < 0 or layer_idx >= num_layers:
            return None
        if subpath in _ATTENTION_SUBPATHS:
            return (layer_idx, "attention")
        if subpath in _FFN_SUBPATHS:
            return (layer_idx, "ffn")
        return None
    return None


def _resolve_parent_and_attr(root_module: Any, dotted_path: str) -> tuple[Any, str]:
    if "." not in dotted_path:
        return root_module, dotted_path
    parent_path, attr_name = dotted_path.rsplit(".", 1)
    parent = root_module.get_submodule(parent_path)
    return parent, attr_name


def _is_norm_leaf_module(module_path: str, module: Any) -> bool:
    from torch import nn

    norm_types: tuple[type, ...] = (nn.LayerNorm,)
    rms_cls = getattr(nn, "RMSNorm", None)
    if isinstance(rms_cls, type):
        norm_types = (nn.LayerNorm, rms_cls)
    if isinstance(module, norm_types):
        return True
    cls_lower = type(module).__name__.lower()
    if "norm" in cls_lower and len(list(module.children())) == 0:
        return True
    last_seg = module_path.rsplit(".", 1)[-1].lower()
    if last_seg in {"layernorm", "rmsnorm", "attn_ln", "mlp_ln", "norm"} and len(list(module.children())) == 0:
        return True
    return False


def load_gte_student_tokenizer(
    model_id: str = "Alibaba-NLP/gte-multilingual-base",
    *,
    trust_remote_code_override: bool | None = None,
    allow_legacy_remote_code: bool = True,
    hf_token: str | None = None,
) -> Any:
    """`padding_side='right'`를 강제한 학생 토크나이저를 로드한다 (`D-001`, `D-010`)."""
    import transformers  # type: ignore[import-not-found]
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    trust_remote = resolve_gte_trust_remote_code(
        transformers.__version__,
        trust_remote_code_override=trust_remote_code_override,
        allow_legacy_remote_code=allow_legacy_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        padding_side="right",
        trust_remote_code=trust_remote,
        token=hf_token,
    )
    tokenizer.padding_side = "right"
    if getattr(tokenizer, "padding_side", None) != "right":
        raise ValueError("Failed to enforce padding_side='right' on student tokenizer")
    return tokenizer


def load_gte_student_backbone(
    model_id: str = "Alibaba-NLP/gte-multilingual-base",
    *,
    torch_dtype: Any = None,
    attn_implementation: str = "sdpa",
    trust_remote_code_override: bool | None = None,
    allow_legacy_remote_code: bool = True,
    should_strip_unused_pooler: bool = True,
    device: Any = None,
    hf_token: str | None = None,
) -> Any:
    """`Alibaba-NLP/gte-multilingual-base` 백본을 로드하고 미사용 `pooler` 헤드를 제거한다."""
    import torch
    import transformers  # type: ignore[import-not-found]
    from transformers import AutoModel  # type: ignore[import-not-found]

    trust_remote = resolve_gte_trust_remote_code(
        transformers.__version__,
        trust_remote_code_override=trust_remote_code_override,
        allow_legacy_remote_code=allow_legacy_remote_code,
    )
    resolved_dtype = torch.float32 if torch_dtype is None else torch_dtype

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote,
        "token": hf_token,
    }
    try:
        backbone = AutoModel.from_pretrained(
            model_id,
            torch_dtype=resolved_dtype,
            attn_implementation=attn_implementation,
            **load_kwargs,
        )
    except TypeError:
        backbone = AutoModel.from_pretrained(
            model_id,
            torch_dtype=resolved_dtype,
            **load_kwargs,
        )

    if should_strip_unused_pooler and getattr(backbone, "pooler", None) is not None:
        backbone.pooler = None

    if device is not None:
        backbone = backbone.to(device=torch.device(device))
    return backbone


def extract_student_cls_embeddings_hps(model_outputs_or_hidden: Any) -> torch.Tensor:
    """모델 출력의 위치 `0` `[CLS]` 은닉 상태를 FP32 HPS 경계에서 L2 정규화해 반환한다 (`D-001`, `D-004`)."""
    from collections.abc import Mapping
    import torch
    from dq_embedder.loss import normalize_cls_embeddings_hps

    if isinstance(model_outputs_or_hidden, torch.Tensor):
        hidden = model_outputs_or_hidden
    elif hasattr(model_outputs_or_hidden, "last_hidden_state"):
        hidden = model_outputs_or_hidden.last_hidden_state
    elif isinstance(model_outputs_or_hidden, Mapping) and "last_hidden_state" in model_outputs_or_hidden:
        hidden = model_outputs_or_hidden["last_hidden_state"]
    elif isinstance(model_outputs_or_hidden, tuple) and len(model_outputs_or_hidden) > 0:
        hidden = model_outputs_or_hidden[0]
    else:
        raise TypeError(
            f"Cannot extract last_hidden_state from {type(model_outputs_or_hidden).__name__}"
        )

    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[1] == 0:
        raise ValueError("Expected non-empty 3D last_hidden_state (batch, seq_len, hidden_dim)")

    pooled_fp32 = normalize_cls_embeddings_hps(hidden)
    if pooled_fp32.dtype != torch.float32:
        raise TypeError(f"HPS violation: pooled embeddings dtype is {pooled_fp32.dtype}, expected float32")
    return pooled_fp32


def inject_mixed_kquant_qat(
    model: Any,
    config: Phase0Config,
) -> QuantizationAudit:
    """백본 내 `word_embeddings`와 모든 `nn.Linear`를 `D-003`/`D-010` 혼합 K-Quant 모듈로 교체한다.

    미분류 `nn.Linear`가 1개라도 존재하거나 `in_features % 256 != 0` 위반 시 모델 변형 전에
    즉시 `ValueError`를 발생시킨다 (Fail-Loud).
    """
    import torch
    from torch import nn
    from dq_embedder.quant import (
        QuantizedEmbedding,
        QuantizedLinear,
        select_layer_quant_scheme,
    )

    q_cfg = config.quantization
    num_layers = config.model.num_layers

    linear_plan: list[tuple[str, nn.Linear, str]] = []
    unclassified_linears: list[str] = []
    word_embedding_candidates: list[tuple[str, nn.Embedding]] = []
    auxiliary_embeddings: list[tuple[str, nn.Embedding]] = []

    for module_path, module in list(model.named_modules()):
        if not module_path:
            continue
        if isinstance(module, QuantizedLinear) or isinstance(module, QuantizedEmbedding):
            raise ValueError(
                f"Model already contains injected QAT module at {module_path!r}; double injection forbidden"
            )
        if isinstance(module, nn.Linear):
            classified = classify_backbone_linear_path(module_path, num_layers)
            if classified is None:
                unclassified_linears.append(module_path)
                continue
            layer_idx, role = classified
            validate_superblock_dim(
                module.in_features,
                f"{module_path}.in_features",
                superblock_size=q_cfg.superblock_size,
                subblock_size=q_cfg.subblock_size,
            )
            if role == "attention":
                scheme = q_cfg.attention_scheme
            elif layer_idx < q_cfg.early_layer_cutoff:
                scheme = q_cfg.early_linear_scheme
            else:
                scheme = select_layer_quant_scheme(
                    role,
                    layer_idx,
                    early_layer_cutoff=q_cfg.early_layer_cutoff,
                    embedding_scheme=q_cfg.embedding_scheme,
                    late_ffn_scheme=q_cfg.late_ffn_scheme,
                )
            linear_plan.append((module_path, module, scheme))
        elif isinstance(module, nn.Embedding):
            leaf_name = module_path.rsplit(".", 1)[-1]
            if leaf_name == "word_embeddings":
                validate_superblock_dim(
                    module.embedding_dim,
                    f"{module_path}.embedding_dim",
                    superblock_size=q_cfg.superblock_size,
                    subblock_size=q_cfg.subblock_size,
                )
                word_embedding_candidates.append((module_path, module))
            else:
                auxiliary_embeddings.append((module_path, module))

    if unclassified_linears:
        raise ValueError(
            f"Unclassified nn.Linear module(s) detected in student backbone (Fail-Loud): "
            f"{unclassified_linears}"
        )
    if not linear_plan:
        raise ValueError("No Transformer nn.Linear projections discovered in student backbone")
    if len(word_embedding_candidates) != 1:
        raise ValueError(
            f"Expected exactly 1 'word_embeddings' module in student backbone, found "
            f"{[name for name, _ in word_embedding_candidates]}"
        )

    scheme_counts: dict[str, int] = {"Q4_K": 0, "Q3_K": 0, "Q2_K": 0, "FP32": 0}
    param_scheme_map: dict[str, str] = {}

    # 1. word_embeddings -> QuantizedEmbedding (G=32 MSE-Optimal 초기화)
    word_emb_path, word_emb_mod = word_embedding_candidates[0]
    emb_device = word_emb_mod.weight.device
    q_emb = QuantizedEmbedding(
        num_embeddings=word_emb_mod.num_embeddings,
        embedding_dim=word_emb_mod.embedding_dim,
        scheme=q_cfg.embedding_scheme,
        initial_scale=q_cfg.min_quant_scale,
    ).to(device=emb_device)
    with torch.no_grad():
        q_emb.weight.copy_(word_emb_mod.weight.detach().to(device=emb_device, dtype=torch.float32))
    q_emb.reset_mse_optimal_scales(
        num_grid_points=q_cfg.mse_init_grid_points,
        min_ratio=q_cfg.mse_init_min_ratio,
        max_ratio=q_cfg.mse_init_max_ratio,
    )
    emb_parent, emb_attr = _resolve_parent_and_attr(model, word_emb_path)
    setattr(emb_parent, emb_attr, q_emb)
    scheme_counts[q_cfg.embedding_scheme] = scheme_counts.get(q_cfg.embedding_scheme, 0) + 1
    if q_cfg.embedding_scheme != "FP32":
        param_scheme_map[f"{word_emb_path}.weight"] = q_cfg.embedding_scheme
        param_scheme_map[f"{word_emb_path}.group_scales"] = q_cfg.embedding_scheme

    # 2. 소형 보조 임베딩(token_type_embeddings 등) -> 비양자화 FP32 고정
    for _, aux_emb in auxiliary_embeddings:
        aux_emb.to(dtype=torch.float32)
        scheme_counts["FP32"] += 1

    # 3. 모든 백본 nn.Linear -> QuantizedLinear (G=32 MSE-Optimal 초기화)
    for lin_path, lin_mod, scheme in linear_plan:
        lin_device = lin_mod.weight.device
        q_lin = QuantizedLinear(
            in_features=lin_mod.in_features,
            out_features=lin_mod.out_features,
            scheme=scheme,
            has_bias=(lin_mod.bias is not None),
            initial_scale=q_cfg.min_quant_scale,
        ).to(device=lin_device)
        with torch.no_grad():
            q_lin.weight.copy_(lin_mod.weight.detach().to(device=lin_device, dtype=torch.float32))
            if lin_mod.bias is not None and q_lin.bias is not None:
                q_lin.bias.copy_(lin_mod.bias.detach().to(device=lin_device, dtype=torch.float32))
        q_lin.reset_mse_optimal_scales(
            num_grid_points=q_cfg.mse_init_grid_points,
            min_ratio=q_cfg.mse_init_min_ratio,
            max_ratio=q_cfg.mse_init_max_ratio,
        )
        parent_mod, attr_name = _resolve_parent_and_attr(model, lin_path)
        setattr(parent_mod, attr_name, q_lin)
        scheme_counts[scheme] = scheme_counts.get(scheme, 0) + 1
        if scheme != "FP32":
            param_scheme_map[f"{lin_path}.weight"] = scheme
            param_scheme_map[f"{lin_path}.group_scales"] = scheme

    # 4. 모든 LayerNorm / RMSNorm -> 비양자화 FP32 강제
    norm_fp32_count = 0
    for mod_path, mod in model.named_modules():
        if not mod_path:
            continue
        if _is_norm_leaf_module(mod_path, mod):
            mod.to(dtype=torch.float32)
            for norm_param in mod.parameters(recurse=False):
                if norm_param.dtype != torch.float32:
                    raise TypeError(f"Norm parameter in {mod_path!r} failed FP32 cast")
            norm_fp32_count += 1
            scheme_counts["FP32"] += 1

    remaining_raw_linears = [
        name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
    ]
    if remaining_raw_linears:
        raise RuntimeError(
            f"Raw nn.Linear modules remained after QAT injection: {remaining_raw_linears}"
        )

    return QuantizationAudit(
        scheme_module_counts=scheme_counts,
        quantized_linear_count=len(linear_plan),
        quantized_embedding_count=1,
        auxiliary_fp32_embedding_count=len(auxiliary_embeddings),
        norm_fp32_count=norm_fp32_count,
        unclassified_linear_count=0,
        parameter_scheme_map=param_scheme_map,
    )


def enable_qat_gradient_checkpointing(model: Any) -> bool:
    """`use_reentrant=False` 규약으로 학생 모델의 그래디언트 체크포인팅을 활성화한다 (`D-010`)."""
    enable_fn = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(enable_fn):
        raise AttributeError(
            f"Model {type(model).__name__} does not implement gradient_checkpointing_enable"
        )
    enable_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return True


def _locate_layer_qk_modules(
    model: Any,
    layer_index: int,
) -> tuple[str, tuple[Any, ...]]:
    """대상 단일 레이어(`layer_index`) 내부에서 융합형 `qkv_proj` 또는 분리형 `(q_proj, k_proj)` 모듈을 탐색한다."""
    if isinstance(layer_index, bool) or layer_index < 0:
        raise ValueError(f"layer_index must be non-negative, got {layer_index!r}")

    layer_module: Any | None = None
    for candidate_prefix in (f"layers.{layer_index}", f"encoder.layer.{layer_index}"):
        try:
            layer_module = model.get_submodule(candidate_prefix)
            break
        except AttributeError:
            continue

    if layer_module is None:
        for mod_path, mod in model.named_modules():
            if mod_path.endswith((f".layers.{layer_index}", f".encoder.layer.{layer_index}")):
                layer_module = mod
                break

    if layer_module is None:
        raise ValueError(f"Target Transformer layer {layer_index} not found in {type(model).__name__}")

    for fused_rel in ("self_attn.qkv_proj", "attention.qkv_proj"):
        try:
            fused_mod = layer_module.get_submodule(fused_rel)
            return ("fused_qkv", (fused_mod,))
        except AttributeError:
            continue

    for q_rel, k_rel in (
        ("self_attn.q_proj", "self_attn.k_proj"),
        ("attention.q_proj", "attention.k_proj"),
        ("attention.self.query", "attention.self.key"),
    ):
        try:
            q_mod = layer_module.get_submodule(q_rel)
            k_mod = layer_module.get_submodule(k_rel)
            return ("split_qk", (q_mod, k_mod))
        except AttributeError:
            continue

    raise ValueError(
        f"Could not locate Q/K or fused QKV projections inside layer {layer_index}"
    )


def _infer_num_attention_heads(model: Any, q_hidden_dim: int, explicit_heads: int | None) -> int:
    if explicit_heads is not None:
        if isinstance(explicit_heads, bool) or explicit_heads <= 0 or (q_hidden_dim % explicit_heads != 0):
            raise ValueError(
                f"num_heads ({explicit_heads}) must positively divide q_hidden_dim ({q_hidden_dim})"
            )
        return explicit_heads

    cfg = getattr(model, "config", None)
    cfg_heads = getattr(cfg, "num_attention_heads", None)
    if isinstance(cfg_heads, int) and not isinstance(cfg_heads, bool) and cfg_heads > 0:
        if q_hidden_dim % cfg_heads == 0:
            return cfg_heads

    if q_hidden_dim % 64 == 0:
        return max(1, q_hidden_dim // 64)
    return 1


class LayerAttentionRelationCapture:
    """SDPA를 유지한 채 단일 후반 레이어(`layer 9`)의 Q/K 투영으로 어텐션 확률 분포를 추출하는 훅 (`D-010`).

    그래디언트 체크포인팅(`use_reentrant=False`) 역전파 재계산 중 훅이 중복 적재되지 않도록
    `arm()`으로 무장된 첫 순전파 1회만 캡처하고 `pop_attention_probs()` 호출 즉시 해제한다.
    """

    def __init__(
        self,
        model: Any,
        layer_index: int = 9,
        *,
        num_heads: int | None = None,
    ) -> None:
        self._model = model
        self.layer_index = layer_index
        self._explicit_num_heads = num_heads
        self._mode, target_modules = _locate_layer_qk_modules(model, layer_index)
        self._is_armed: bool = False
        self._captured_q: torch.Tensor | None = None
        self._captured_k: torch.Tensor | None = None
        self._handles: list[Any] = []

        if self._mode == "fused_qkv":
            self._handles.append(target_modules[0].register_forward_hook(self._on_fused_qkv))
        else:
            self._handles.append(target_modules[0].register_forward_hook(self._on_q))
            self._handles.append(target_modules[1].register_forward_hook(self._on_k))

    def _on_fused_qkv(self, _module: Any, _inputs: Any, output: Any) -> None:
        if not self._is_armed or self._captured_q is not None:
            return
        qkv = output[0] if isinstance(output, tuple) else output
        if qkv.ndim != 3 or (qkv.shape[-1] % 3 != 0):
            raise ValueError(
                f"Expected 3D fused QKV output divisible by 3, got shape {tuple(qkv.shape)}"
            )
        q_part, k_part, _ = qkv.chunk(3, dim=-1)
        self._captured_q = q_part
        self._captured_k = k_part
        self._is_armed = False

    def _on_q(self, _module: Any, _inputs: Any, output: Any) -> None:
        if not self._is_armed or self._captured_q is not None:
            return
        self._captured_q = output[0] if isinstance(output, tuple) else output
        if self._captured_k is not None:
            self._is_armed = False

    def _on_k(self, _module: Any, _inputs: Any, output: Any) -> None:
        if not self._is_armed or self._captured_k is not None:
            return
        self._captured_k = output[0] if isinstance(output, tuple) else output
        if self._captured_q is not None:
            self._is_armed = False

    def arm(self) -> None:
        """다음 순전파 1회에 대해 대상 레이어 Q/K 캡처를 활성화한다."""
        self._captured_q = None
        self._captured_k = None
        self._is_armed = True

    def clear(self) -> None:
        """캡처된 활성화 참조를 즉시 비워 VRAM 누수를 차단한다."""
        self._is_armed = False
        self._captured_q = None
        self._captured_k = None

    def close(self) -> None:
        """등록된 모든 PyTorch forward hook 핸들을 제거한다."""
        self.clear()
        while self._handles:
            handle = self._handles.pop()
            handle.remove()

    def pop_attention_probs(
        self,
        attention_mask: torch.Tensor | None = None,
        *,
        should_detach: bool = False,
    ) -> torch.Tensor:
        """캡처된 Q/K로부터 `compute_attention_relation_kl_loss` 규격의 FP32 어텐션 확률 `(B, H, L, L)`을 산출한다."""
        import torch

        q_raw = self._captured_q
        k_raw = self._captured_k
        self.clear()

        if q_raw is None or k_raw is None:
            raise RuntimeError(
                f"Layer {self.layer_index} Q/K activations were not captured; ensure arm() was called before forward"
            )
        if q_raw.ndim != 3 or k_raw.ndim != 3 or q_raw.shape != k_raw.shape:
            raise ValueError(
                f"Captured Q/K shapes invalid or mismatched: {tuple(q_raw.shape)} vs {tuple(k_raw.shape)}"
            )

        if should_detach:
            q_raw = q_raw.detach()
            k_raw = k_raw.detach()

        q_fp32 = q_raw.to(dtype=torch.float32)
        k_fp32 = k_raw.to(dtype=torch.float32)
        if not bool(torch.isfinite(q_fp32).all()) or not bool(torch.isfinite(k_fp32).all()):
            raise FloatingPointError(
                f"Non-finite Q/K activations captured at layer {self.layer_index}"
            )

        batch_size, seq_len, hidden_dim = q_fp32.shape
        num_heads = _infer_num_attention_heads(self._model, hidden_dim, self._explicit_num_heads)
        head_dim = hidden_dim // num_heads

        q_heads = q_fp32.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k_heads = k_fp32.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

        attn_logits = (q_heads @ k_heads.transpose(-1, -2)) / math.sqrt(float(head_dim))

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} != ({batch_size}, {seq_len})"
                )
            valid_tokens = attention_mask.to(device=attn_logits.device) > 0
            has_any_valid = valid_tokens.any(dim=-1, keepdim=True)[:, None, None, :]
            key_mask = valid_tokens[:, None, None, :]
            query_mask = valid_tokens[:, None, :, None]
            safe_logits = torch.where(
                key_mask | (~has_any_valid),
                attn_logits,
                torch.full_like(attn_logits, -1.0e9),
            )
            probs = torch.softmax(safe_logits, dim=-1)
            probs = torch.where(query_mask & key_mask, probs, torch.zeros_like(probs))
        else:
            probs = torch.softmax(attn_logits, dim=-1)

        if should_detach:
            probs = probs.detach()
        if not bool(torch.isfinite(probs).all()):
            raise FloatingPointError("Non-finite attention relation probabilities computed")
        return probs


class FrozenSelfTeacher:
    """`lambda_ad > 0.0`일 때만 상주하는 동결 자기 교사 단일 후반 레이어(`layer 9`) 어텐션 추출기 (`D-010`)."""

    def __init__(
        self,
        backbone: Any,
        *,
        layer_index: int = 9,
        device: Any = "cpu",
        amp_dtype: str = "fp16",
        num_heads: int | None = None,
    ) -> None:
        import torch

        self.device = torch.device(device)
        self.layer_index = layer_index
        self.amp_dtype = amp_dtype

        if self.device.type == "cuda" and amp_dtype == "fp16":
            target_dtype = torch.float16
        elif self.device.type == "cuda" and amp_dtype == "bf16":
            target_dtype = torch.bfloat16
        else:
            target_dtype = torch.float32

        self.backbone = backbone.eval().to(device=self.device, dtype=target_dtype)
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        self._capture = LayerAttentionRelationCapture(
            self.backbone,
            layer_index=layer_index,
            num_heads=num_heads,
        )

    def extract_attention_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **extra_inputs: Any,
    ) -> torch.Tensor:
        """`torch.no_grad()` 하에서 대상 레이어(`layer 9`) 어텐션 분포를 추출하고 `.detach()`된 FP32 텐서를 반환한다."""
        import torch

        self.backbone.eval()
        self._capture.arm()
        try:
            with torch.no_grad():
                forward_kwargs: dict[str, Any] = {"input_ids": input_ids.to(self.device)}
                if attention_mask is not None:
                    forward_kwargs["attention_mask"] = attention_mask.to(self.device)
                for key, val in extra_inputs.items():
                    forward_kwargs[key] = val.to(self.device) if isinstance(val, torch.Tensor) else val

                if self.device.type == "cuda" and self.amp_dtype in {"fp16", "bf16"}:
                    ac_dtype = torch.float16 if self.amp_dtype == "fp16" else torch.bfloat16
                    with torch.autocast(device_type="cuda", dtype=ac_dtype):
                        self.backbone(**forward_kwargs)
                else:
                    self.backbone(**forward_kwargs)

                probs = self._capture.pop_attention_probs(
                    attention_mask=forward_kwargs.get("attention_mask"),
                    should_detach=True,
                )
        finally:
            self._capture.clear()

        detached_fp32 = probs.detach().to(dtype=torch.float32)
        if detached_fp32.requires_grad:
            raise RuntimeError("FrozenSelfTeacher output must never require gradients")
        return detached_fp32

    def close(self) -> None:
        self._capture.close()


def maybe_create_frozen_self_teacher(
    config: Phase0Config,
    *,
    lambda_ad_override: float | None = None,
    backbone_factory: Callable[[], Any] | None = None,
    device: Any = "cpu",
    amp_dtype: str = "fp16",
    attn_implementation: str = "sdpa",
    num_heads: int | None = None,
    hf_token: str | None = None,
) -> FrozenSelfTeacher | None:
    """`lambda_ad == 0.0`일 때는 `None`을 반환해 자기 교사 로드를 생략하고 VRAM을 절약한다 (`D-010`)."""
    import torch

    effective_lambda = (
        config.loss.lambda_ad if lambda_ad_override is None else float(lambda_ad_override)
    )
    if effective_lambda < 0.0:
        raise ValueError(f"lambda_ad must be non-negative, got {effective_lambda}")
    if effective_lambda == 0.0:
        return None

    resolved_device = torch.device(device)
    teacher_dtype = (
        torch.float16
        if (resolved_device.type == "cuda" and amp_dtype == "fp16")
        else (
            torch.bfloat16
            if (resolved_device.type == "cuda" and amp_dtype == "bf16")
            else torch.float32
        )
    )
    backbone = (
        backbone_factory()
        if backbone_factory is not None
        else load_gte_student_backbone(
            config.model.student_name,
            torch_dtype=teacher_dtype,
            attn_implementation=attn_implementation,
            device=resolved_device,
            hf_token=hf_token,
        )
    )
    return FrozenSelfTeacher(
        backbone,
        layer_index=config.loss.self_teacher_layer_index,
        device=resolved_device,
        amp_dtype=amp_dtype,
        num_heads=num_heads,
    )
