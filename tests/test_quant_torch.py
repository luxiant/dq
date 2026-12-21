"""혼합 K-Quant (`Q4_K`/`Q3_K` LSQ, `Q2_K` SEQ, `FP32`) 이산화·정렬·STE 기울기 테스트."""

from __future__ import annotations

import pytest
import torch

from dq_embedder.quant import (
    QuantizedEmbedding,
    QuantizedLinear,
    fake_quantize_lsq,
    fake_quantize_seq,
    select_layer_quant_scheme,
)


def test_match_layer_quant_scheme_policy() -> None:
    for layer_idx in range(12):
        assert select_layer_quant_scheme("norm", layer_idx) == "FP32"
        assert select_layer_quant_scheme("attention", layer_idx) == "Q4_K"

    assert select_layer_quant_scheme("embedding", 0) == "Q4_K"
    assert select_layer_quant_scheme("embedding", 0, embedding_scheme="Q3_K") == "Q3_K"

    for early_idx in (0, 1, 2):
        assert select_layer_quant_scheme("ffn", early_idx) == "Q4_K"
    for late_idx in range(3, 12):
        assert select_layer_quant_scheme("ffn", late_idx) == "Q3_K"
        assert select_layer_quant_scheme("ffn", late_idx, late_ffn_scheme="Q2_K") == "Q2_K"


def test_discretize_q4k_q3k_q2k_forward_grids() -> None:
    grid_inputs = torch.linspace(-2.0, 2.0, steps=201, dtype=torch.float32)

    step = 0.2
    q4_out = fake_quantize_lsq(grid_inputs, step, "Q4_K")
    q4_codes = torch.round(q4_out / step)
    assert float(q4_codes.min().item()) >= -8.0
    assert float(q4_codes.max().item()) <= 7.0
    assert torch.allclose(q4_out, q4_codes * step, atol=1.0e-6)

    q3_out = fake_quantize_lsq(grid_inputs, step, "Q3_K")
    q3_codes = torch.round(q3_out / step)
    assert float(q3_codes.min().item()) >= -4.0
    assert float(q3_codes.max().item()) <= 3.0
    assert torch.allclose(q3_out, q3_codes * step, atol=1.0e-6)

    alpha = 0.9
    q2_out = fake_quantize_seq(grid_inputs, alpha)
    expected_levels = torch.tensor([-0.9, -0.3, 0.3, 0.9], dtype=torch.float32)
    distances = torch.abs(q2_out.unsqueeze(-1) - expected_levels.unsqueeze(0))
    assert float(distances.amin(dim=-1).max().item()) < 1.0e-6

    fp32_out = fake_quantize_lsq(grid_inputs, step, "FP32")
    assert torch.equal(fp32_out, grid_inputs)


def test_reject_non_superblock_aligned_modules() -> None:
    with pytest.raises(ValueError, match="superblock_size"):
        QuantizedLinear(in_features=128, out_features=32, scheme="Q4_K")
    with pytest.raises(ValueError, match="superblock_size"):
        QuantizedEmbedding(num_embeddings=64, embedding_dim=384, scheme="Q4_K")


@pytest.mark.parametrize("scheme", ["Q4_K", "Q3_K", "Q2_K"])
def test_propagate_nonzero_ste_gradients_on_linear(scheme: str) -> None:
    torch.manual_seed(123)
    layer = QuantizedLinear(in_features=256, out_features=16, scheme=scheme, initial_scale=0.1)
    inputs = torch.randn(4, 256, dtype=torch.float32)
    loss = layer(inputs).pow(2).mean()
    loss.backward()

    assert layer.weight.grad is not None
    assert layer.group_scales is not None
    assert layer.group_scales.grad is not None
    assert bool(torch.isfinite(layer.weight.grad).all())
    assert bool(torch.isfinite(layer.group_scales.grad).all())
    assert float(layer.weight.grad.abs().sum().item()) > 0.0
    assert float(layer.group_scales.grad.abs().sum().item()) > 0.0


def test_propagate_nonzero_ste_gradients_on_embedding() -> None:
    torch.manual_seed(456)
    embedding = QuantizedEmbedding(num_embeddings=32, embedding_dim=256, scheme="Q4_K", initial_scale=0.05)
    token_ids = torch.tensor([[1, 5, 9], [2, 5, 12]], dtype=torch.long)
    output = embedding(token_ids)
    loss = output.pow(2).mean()
    loss.backward()

    assert embedding.weight.grad is not None
    assert embedding.group_scales is not None
    assert embedding.group_scales.grad is not None
    assert float(embedding.weight.grad.abs().sum().item()) > 0.0
    assert float(embedding.group_scales.grad.abs().sum().item()) > 0.0
