"""혼합 K-Quant 이산화·정렬·MSE-Optimal 초기화·±10% 스케일 클램핑·4그룹 AdamW 및 STE 기울기 테스트."""

from __future__ import annotations

import math
import pytest
import torch
from torch import nn

from dq_embedder.quant import (
    QUANT_SCALE_MIN,
    QuantizedEmbedding,
    QuantizedLinear,
    cached_eval_quantization,
    clamp_quant_scale_updates,
    compute_mse_optimal_block_scales,
    fake_quantize_kquant_groups,
    fake_quantize_lsq,
    fake_quantize_seq,
    get_lsq_bounds,
    select_layer_quant_scheme,
)
from dq_embedder.schedule import (
    PARAM_GROUP_NORM_AND_BIAS,
    PARAM_GROUP_QUANT_SCALE,
    PARAM_GROUP_TRANSFORMER_LINEAR,
    PARAM_GROUP_WORD_EMBEDDING,
    build_four_group_adamw_param_groups,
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
def test_mse_optimal_init_beats_classic_lsq_absmean_and_respects_floor(scheme: str) -> None:
    torch.manual_seed(2026)
    # 무거운 꼬리(outlier)가 섞인 실제 Transformer 가중치 분포 모사 (16 x 256 = 128개 G=32 블록)
    core = torch.randn(16, 256, dtype=torch.float32) * 0.08
    outliers = (torch.rand(16, 256, dtype=torch.float32) < 0.05).to(torch.float32) * (
        torch.randn(16, 256, dtype=torch.float32) * 0.65
    )
    weights = core + outliers

    mse_scales = compute_mse_optimal_block_scales(weights, scheme)
    assert mse_scales.shape == (16, 8)
    assert bool((mse_scales >= QUANT_SCALE_MIN).all())

    grouped = weights.reshape(16, 8, 32)
    abs_mean = grouped.abs().mean(dim=-1)
    if scheme in {"Q4_K", "Q3_K"}:
        _, q_max = get_lsq_bounds(scheme)
        absmean_scales = torch.clamp(2.0 * abs_mean / math.sqrt(float(q_max)), min=QUANT_SCALE_MIN)
    else:
        absmean_scales = torch.clamp(2.0 * abs_mean, min=QUANT_SCALE_MIN)

    recon_mse_opt = (fake_quantize_kquant_groups(weights, mse_scales, scheme) - weights).pow(2).mean()
    recon_absmean = (
        fake_quantize_kquant_groups(weights, absmean_scales, scheme) - weights
    ).pow(2).mean()
    assert float(recon_mse_opt.item()) < float(recon_absmean.item())

    # 영행렬 블록에서도 최소 1e-7 하한 보장
    zero_scales = compute_mse_optimal_block_scales(torch.zeros(2, 256, dtype=torch.float32), scheme)
    assert torch.allclose(zero_scales, torch.full((2, 8), QUANT_SCALE_MIN))


def test_clamp_quant_scale_updates_within_ten_percent_and_floor() -> None:
    prev = torch.tensor([0.10, 0.10, 0.10, 1.0e-7], dtype=torch.float32)
    updated = torch.tensor([0.25, 0.02, 0.106, 1.0e-9], dtype=torch.float32)

    clamped = clamp_quant_scale_updates(prev, updated, max_rel_delta=0.10, min_scale=1.0e-7)
    expected = torch.tensor([0.11, 0.09, 0.106, 1.0e-7], dtype=torch.float32)
    assert torch.allclose(clamped, expected, atol=1.0e-9)
    assert bool((clamped >= QUANT_SCALE_MIN).all())


def test_build_four_group_adamw_enforces_zero_wd_on_non_linear_groups() -> None:
    class _ToyQatStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = QuantizedEmbedding(32, 256, scheme="Q4_K")
            self.embed_norm = nn.LayerNorm(256)
            self.proj = QuantizedLinear(256, 256, scheme="Q4_K", has_bias=True)

    toy = _ToyQatStudent()
    groups = build_four_group_adamw_param_groups(toy)
    by_name = {g["group_name"]: g for g in groups}

    assert set(by_name.keys()) == {
        PARAM_GROUP_TRANSFORMER_LINEAR,
        PARAM_GROUP_WORD_EMBEDDING,
        PARAM_GROUP_QUANT_SCALE,
        PARAM_GROUP_NORM_AND_BIAS,
    }
    assert by_name[PARAM_GROUP_TRANSFORMER_LINEAR]["weight_decay"] == pytest.approx(0.01)
    assert by_name[PARAM_GROUP_WORD_EMBEDDING]["weight_decay"] == 0.0
    assert by_name[PARAM_GROUP_QUANT_SCALE]["weight_decay"] == 0.0
    assert by_name[PARAM_GROUP_NORM_AND_BIAS]["weight_decay"] == 0.0


@pytest.mark.parametrize("scheme", ["Q4_K", "Q3_K", "Q2_K"])
def test_propagate_nonzero_ste_gradients_on_default_mse_initialized_linear(scheme: str) -> None:
    torch.manual_seed(123)
    layer = QuantizedLinear(in_features=256, out_features=16, scheme=scheme)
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


def test_propagate_nonzero_ste_gradients_on_default_mse_initialized_embedding() -> None:
    torch.manual_seed(456)
    embedding = QuantizedEmbedding(num_embeddings=32, embedding_dim=256, scheme="Q4_K")
    token_ids = torch.tensor([[1, 5, 9], [2, 5, 12]], dtype=torch.long)
    output = embedding(token_ids)
    loss = output.pow(2).mean()
    loss.backward()

    assert embedding.weight.grad is not None
    assert embedding.group_scales is not None
    assert embedding.group_scales.grad is not None
    assert float(embedding.weight.grad.abs().sum().item()) > 0.0
    assert float(embedding.group_scales.grad.abs().sum().item()) > 0.0


def test_cached_eval_quantization_exact_output_parity_and_finally_cleanup() -> None:
    class _CompositeQuantModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = QuantizedEmbedding(48, 256, scheme="Q4_K")
            self.norm = nn.LayerNorm(256)
            self.q4_proj = QuantizedLinear(256, 256, scheme="Q4_K")
            self.q3_proj = QuantizedLinear(256, 256, scheme="Q3_K")
            self.q2_proj = QuantizedLinear(256, 64, scheme="Q2_K")

        def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
            x = self.norm(self.emb(token_ids))
            x = torch.relu(self.q4_proj(x))
            x = torch.relu(self.q3_proj(x))
            return self.q2_proj(x)

    torch.manual_seed(202612)
    model = _CompositeQuantModel()
    token_ids_a = torch.tensor([[1, 7, 19, 33], [2, 11, 25, 47]], dtype=torch.long)
    token_ids_b = torch.tensor([[0, 5, 14, 28], [3, 9, 31, 44]], dtype=torch.long)

    # 1. train() 상태에서 cached_eval_quantization 진입 시 즉시 RuntimeError 차단
    model.train()
    with pytest.raises(RuntimeError, match="training"):
        with cached_eval_quantization(model):
            pass

    # 2. eval() 모드에서 캐시 미사용 출력과 캐시 사용 출력 텐서가 수치적으로 완전 일치(torch.equal)해야 한다.
    model.eval()
    with torch.no_grad():
        uncached_a = model(token_ids_a)
        uncached_b = model(token_ids_b)

    quant_mods = [m for m in model.modules() if isinstance(m, (QuantizedLinear, QuantizedEmbedding))]
    assert all(not m.has_eval_quantization_cache for m in quant_mods)

    with cached_eval_quantization(model):
        assert all(m.has_eval_quantization_cache for m in quant_mods)
        with torch.no_grad():
            cached_a = model(token_ids_a)
            # 중첩 진입(re-entrant) 시에도 내부 컨텍스트 종료가 외부 캐시를 조기 해제하지 않아야 한다.
            with cached_eval_quantization(model):
                cached_b = model(token_ids_b)
            assert all(m.has_eval_quantization_cache for m in quant_mods)

    assert torch.equal(cached_a, uncached_a)
    assert torch.equal(cached_b, uncached_b)
    assert all(not m.has_eval_quantization_cache for m in quant_mods)

    # 3. 컨텍스트 내부 예외 발생 시에도 finally에서 캐시가 100% 해제되고 이후 학습 STE가 정상 동작해야 한다.
    with pytest.raises(ValueError, match="boom"):
        with cached_eval_quantization(model):
            assert all(m.has_eval_quantization_cache for m in quant_mods)
            raise ValueError("boom")

    assert all(not m.has_eval_quantization_cache for m in quant_mods)

    model.train()
    loss = model(token_ids_a).pow(2).mean()
    loss.backward()
    assert model.q3_proj.group_scales is not None
    assert model.q3_proj.group_scales.grad is not None
    assert float(model.q3_proj.group_scales.grad.abs().sum().item()) > 0.0
