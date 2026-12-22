"""학생 백본 혼합 K-Quant 주입(GteModel/NewModel), Fail-Loud 검증 및 동결 자기 교사 훅 테스트."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from dq_embedder.config import Phase0Config, load_phase0_config
from dq_embedder.loss import compute_attention_relation_kl_loss
from dq_embedder.quant import QuantizedEmbedding, QuantizedLinear
from dq_embedder.student_qat import (
    LayerAttentionRelationCapture,
    extract_student_cls_embeddings_hps,
    inject_mixed_kquant_qat,
    maybe_create_frozen_self_teacher,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase0_default.toml"


def _make_small_test_config(*, lambda_ad: float = 0.1) -> Phase0Config:
    base = load_phase0_config(DEFAULT_CONFIG_PATH)
    small_model = replace(base.model, num_layers=4, hidden_dim=256, ffn_dim=512)
    small_quant = replace(base.quantization, early_layer_cutoff=1)
    small_loss = replace(base.loss, self_teacher_layer_index=2, lambda_ad=lambda_ad)
    return replace(base, model=small_model, quantization=small_quant, loss=small_loss)


class _NativeGteSelfAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.softmax((q @ k.transpose(-1, -2)) / (x.shape[-1] ** 0.5), dim=-1)
        return self.o_proj(scores @ v)


class _NativeGteMlp(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _NativeGteLayer(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.self_attn = _NativeGteSelfAttn(dim)
        self.mlp = _NativeGteMlp(dim, ffn_dim)
        self.input_layernorm = nn.LayerNorm(dim)
        self.post_attention_layernorm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _DummyNativeGteModel(nn.Module):
    def __init__(self, vocab_size: int = 64, dim: int = 256, ffn_dim: int = 512, num_layers: int = 4) -> None:
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(vocab_size, dim)
        self.embeddings.token_type_embeddings = nn.Embedding(2, dim)
        self.embeddings.LayerNorm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([_NativeGteLayer(dim, ffn_dim) for _ in range(num_layers)])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        tok_types = torch.zeros_like(input_ids)
        hidden = self.embeddings.word_embeddings(input_ids) + self.embeddings.token_type_embeddings(
            tok_types
        )
        hidden = self.embeddings.LayerNorm(hidden)
        for layer in self.layers:
            hidden = layer(hidden)
        if attention_mask is not None:
            hidden = hidden * attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        return {"last_hidden_state": hidden}


class _FusedNewAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        scores = torch.softmax((q @ k.transpose(-1, -2)) / (x.shape[-1] ** 0.5), dim=-1)
        return self.o_proj(scores @ v)


class _FusedNewMlp(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.up_gate_proj = nn.Linear(dim, ffn_dim * 2, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, gate = self.up_gate_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _FusedNewLayer(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.attention = _FusedNewAttention(dim)
        self.mlp = _FusedNewMlp(dim, ffn_dim)
        self.attn_ln = nn.LayerNorm(dim)
        self.mlp_ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn_ln(x + self.attention(x))
        x = self.mlp_ln(x + self.mlp(x))
        return x


class _DummyLegacyNewModel(nn.Module):
    def __init__(self, vocab_size: int = 64, dim: int = 256, ffn_dim: int = 512, num_layers: int = 4) -> None:
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(vocab_size, dim)
        self.embeddings.LayerNorm = nn.LayerNorm(dim)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([_FusedNewLayer(dim, ffn_dim) for _ in range(num_layers)])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.embeddings.LayerNorm(self.embeddings.word_embeddings(input_ids))
        for layer in self.encoder.layer:
            hidden = layer(hidden)
        if attention_mask is not None:
            hidden = hidden * attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        return {"last_hidden_state": hidden}


def test_inject_mixed_kquant_into_native_gtemodel_and_legacy_newmodel() -> None:
    cfg = _make_small_test_config()

    native = _DummyNativeGteModel()
    native_audit = inject_mixed_kquant_qat(native, cfg)
    assert native_audit.unclassified_linear_count == 0
    assert native_audit.quantized_embedding_count == 1
    assert native_audit.auxiliary_fp32_embedding_count == 1
    assert native_audit.quantized_linear_count == 4 * 7
    assert native_audit.norm_fp32_count == 1 + 4 * 2
    assert isinstance(native.embeddings.word_embeddings, QuantizedEmbedding)
    assert isinstance(native.embeddings.token_type_embeddings, nn.Embedding)
    assert native.embeddings.token_type_embeddings.weight.dtype == torch.float32
    assert isinstance(native.layers[0].mlp.down_proj, QuantizedLinear)
    assert native.layers[0].mlp.down_proj.scheme == "Q4_K"
    assert native.layers[2].mlp.down_proj.scheme == "Q3_K"
    assert native.layers[2].self_attn.q_proj.scheme == "Q4_K"
    assert native.layers[2].input_layernorm.weight.dtype == torch.float32

    legacy = _DummyLegacyNewModel()
    legacy_audit = inject_mixed_kquant_qat(legacy, cfg)
    assert legacy_audit.unclassified_linear_count == 0
    assert legacy_audit.quantized_linear_count == 4 * 4
    assert isinstance(legacy.encoder.layer[0].mlp.up_gate_proj, QuantizedLinear)
    assert legacy.encoder.layer[0].mlp.up_gate_proj.scheme == "Q4_K"
    assert legacy.encoder.layer[3].mlp.up_gate_proj.scheme == "Q3_K"
    assert legacy.encoder.layer[3].attention.qkv_proj.scheme == "Q4_K"


def test_fail_loud_on_unclassified_linear_or_unaligned_superblock_dim() -> None:
    cfg = _make_small_test_config()

    with_rogue = _DummyNativeGteModel()
    with_rogue.rogue_classifier = nn.Linear(256, 256)
    with pytest.raises(ValueError, match="Unclassified nn.Linear"):
        inject_mixed_kquant_qat(with_rogue, cfg)

    unaligned = _DummyNativeGteModel(dim=128, ffn_dim=256)
    with pytest.raises(ValueError, match="superblock_size"):
        inject_mixed_kquant_qat(unaligned, cfg)


@pytest.mark.parametrize("use_fused_newmodel", [False, True])
def test_frozen_self_teacher_detaches_gradients_and_propagates_student_ste_grads(
    use_fused_newmodel: bool,
) -> None:
    cfg_zero = _make_small_test_config(lambda_ad=0.0)
    factory_called = False

    def _should_not_run() -> nn.Module:
        nonlocal factory_called
        factory_called = True
        return _DummyNativeGteModel()

    assert maybe_create_frozen_self_teacher(cfg_zero, backbone_factory=_should_not_run) is None
    assert not factory_called

    cfg = _make_small_test_config(lambda_ad=0.15)
    model_cls = _DummyLegacyNewModel if use_fused_newmodel else _DummyNativeGteModel

    torch.manual_seed(77)
    teacher = maybe_create_frozen_self_teacher(
        cfg,
        backbone_factory=lambda: model_cls(),
        device="cpu",
        amp_dtype="fp32",
    )
    assert teacher is not None

    torch.manual_seed(88)
    student = model_cls()
    inject_mixed_kquant_qat(student, cfg)
    student_hook = LayerAttentionRelationCapture(student, layer_index=cfg.loss.self_teacher_layer_index)

    try:
        input_ids = torch.tensor([[1, 7, 12, 0], [3, 9, 15, 21]], dtype=torch.long)
        attn_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)

        t_probs = teacher.extract_attention_probs(input_ids, attn_mask)
        assert t_probs.dtype == torch.float32
        assert not t_probs.requires_grad

        student_hook.arm()
        out = student(input_ids=input_ids, attention_mask=attn_mask)
        cls_fp32 = extract_student_cls_embeddings_hps(out)
        assert cls_fp32.dtype == torch.float32

        s_probs = student_hook.pop_attention_probs(attn_mask, should_detach=False)
        assert s_probs.requires_grad

        ad_loss = compute_attention_relation_kl_loss(t_probs, s_probs, attention_mask=attn_mask)
        total = cls_fp32.pow(2).mean() + ad_loss
        total.backward()

        for t_param in teacher.backbone.parameters():
            assert not t_param.requires_grad
            assert t_param.grad is None

        word_emb = student.embeddings.word_embeddings
        assert isinstance(word_emb, QuantizedEmbedding)
        assert word_emb.weight.grad is not None
        assert word_emb.group_scales is not None and word_emb.group_scales.grad is not None
        assert float(word_emb.weight.grad.abs().sum().item()) > 0.0
        assert float(word_emb.group_scales.grad.abs().sum().item()) > 0.0
    finally:
        student_hook.close()
        teacher.close()
