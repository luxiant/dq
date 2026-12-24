"""미니 2층 GTE 호환 `Q4_K`/`Q3_K` 모델 GGUF v3 익스포트·복원 패리티(`>= 0.999`) 및 벡터화 비트 일치 테스트."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from dq_embedder.checkpoint import FP32MasterState
from dq_embedder.config import Phase0Config, load_phase0_config
from dq_embedder.cursor import StreamCursor
from dq_embedder.gguf_export import (
    GGML_TYPE_F32,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GoldenSampleSpec,
    dequantize_q3_k_bytes_torch,
    dequantize_q4_k_bytes_torch,
    export_phase2_checkpoint_to_gguf,
    generate_golden_parity_bundle,
    pack_kquant_flat_stdlib,
    pack_q3_k_tensor_torch,
    pack_q4_k_tensor_torch,
    read_gguf_v3_header,
    run_reference_gte_forward_stdlib,
)
from dq_embedder.quant import compute_mse_optimal_block_scales
from dq_embedder.student_qat import (
    extract_student_cls_embeddings_hps,
    inject_mixed_kquant_qat,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase0_default.toml"


def _make_mini_2layer_config() -> Phase0Config:
    base = load_phase0_config(DEFAULT_CONFIG_PATH)
    mini_model = replace(base.model, num_layers=2, hidden_dim=256, ffn_dim=512)
    mini_quant = replace(base.quantization, early_layer_cutoff=1)
    mini_loss = replace(base.loss, self_teacher_layer_index=1, lambda_ad=0.0)
    return replace(base, model=mini_model, quantization=mini_quant, loss=mini_loss)


def _apply_neox_rope(x: torch.Tensor, rope_theta: float = 160000.0) -> torch.Tensor:
    # x: (B, H, L, D)
    _b, _h, seq_len, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=x.device) / float(head_dim))
    )
    positions = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(-1)
    angles = positions * inv_freq.unsqueeze(0)  # (L, half)
    cos = angles.cos().unsqueeze(0).unsqueeze(0)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _MiniGteSplitAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, rope_theta: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_neox_rope(q, self.rope_theta)
        k = _apply_neox_rope(k, self.rope_theta)
        scores = (q @ k.transpose(-1, -2)) / (float(self.head_dim) ** 0.5)
        if attention_mask is not None:
            key_mask = (attention_mask > 0)[:, None, None, :]
            scores = torch.where(key_mask, scores, torch.full_like(scores, float("-inf")))
        probs = torch.softmax(scores, dim=-1)
        ctx = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(ctx)


class _MiniGteSplitGegluMlp(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.up_proj(x) * F.gelu(self.gate_proj(x)))


class _MiniGtePostLnLayer(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, num_heads: int, rope_theta: float, ln_eps: float) -> None:
        super().__init__()
        self.self_attn = _MiniGteSplitAttention(dim, num_heads, rope_theta)
        self.attn_ln = nn.LayerNorm(dim, eps=ln_eps)
        self.mlp = _MiniGteSplitGegluMlp(dim, ffn_dim)
        self.mlp_ln = nn.LayerNorm(dim, eps=ln_eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden_states = self.attn_ln(hidden_states + self.self_attn(hidden_states, attention_mask))
        hidden_states = self.mlp_ln(hidden_states + self.mlp(hidden_states))
        return hidden_states


class _MiniGteConfigObj:
    def __init__(self) -> None:
        self.vocab_size = 64
        self.hidden_size = 256
        self.num_hidden_layers = 2
        self.num_attention_heads = 4
        self.intermediate_size = 512
        self.max_position_embeddings = 512
        self.type_vocab_size = 1
        self.layer_norm_eps = 1.0e-12
        self.rope_theta = 160000.0
        self.hidden_act = "gelu"
        self.unpad_inputs = True


class _MiniGteEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, dim: int, type_vocab_size: int, ln_eps: float) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, dim)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, dim)
        self.LayerNorm = nn.LayerNorm(dim, eps=ln_eps)

    def forward(self, input_ids: torch.Tensor, token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
        tt = torch.zeros_like(input_ids) if token_type_ids is None else token_type_ids
        return self.LayerNorm(self.word_embeddings(input_ids) + self.token_type_embeddings(tt))


class _MiniGteModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _MiniGteConfigObj()
        self.embeddings = _MiniGteEmbeddings(
            self.config.vocab_size,
            self.config.hidden_size,
            self.config.type_vocab_size,
            self.config.layer_norm_eps,
        )
        self.layers = nn.ModuleList([
            _MiniGtePostLnLayer(
                self.config.hidden_size,
                self.config.intermediate_size,
                self.config.num_attention_heads,
                self.config.rope_theta,
                self.config.layer_norm_eps,
            )
            for _ in range(self.config.num_hidden_layers)
        ])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.embeddings(input_ids, token_type_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
        return {"last_hidden_state": hidden}


class _DeterministicToyTokenizer:
    def __init__(self, vocab_size: int = 64) -> None:
        self.padding_side = "right"
        self.vocab_size = vocab_size

    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool = False,
        truncation: bool = True,
        max_length: int = 64,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        rows: list[list[int]] = []
        for txt in texts:
            toks = [1] + [2 + (ord(ch) % (self.vocab_size - 3)) for ch in txt] + [2]
            if truncation:
                toks = toks[:max_length]
            rows.append(toks)
        max_l = max(len(r) for r in rows) if padding else len(rows[0])
        ids = [r + [0] * (max_l - len(r)) for r in rows]
        masks = [[1] * len(r) + [0] * (max_l - len(r)) for r in rows]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "token_type_ids": torch.zeros((len(rows), max_l), dtype=torch.long),
        }


@pytest.mark.parametrize("scheme", ["Q4_K", "Q3_K"])
def test_torch_vectorized_packer_matches_stdlib_struct_bit_for_bit(scheme: str) -> None:
    torch.manual_seed(20261224)
    weights = torch.randn(6, 512, dtype=torch.float32) * 0.11
    weights[2] = 0.0  # all-zero row edge case
    weights[4] = torch.randn(512, dtype=torch.float32) * 2.5e-7  # tiny subnormal scale edge case
    scales = compute_mse_optimal_block_scales(weights, scheme)

    packed_stdlib = pack_kquant_flat_stdlib(
        weights.reshape(-1).tolist(),
        scales.reshape(-1).tolist(),
        scheme,
    )
    if scheme == "Q4_K":
        packed_torch = pack_q4_k_tensor_torch(weights, scales, row_chunk_size=2)
    else:
        packed_torch = pack_q3_k_tensor_torch(weights, scales, row_chunk_size=2)

    assert packed_torch == packed_stdlib


def test_export_mini_2layer_gte_to_gguf_and_verify_forward_parity(tmp_path: Path) -> None:
    torch.manual_seed(303)
    cfg = _make_mini_2layer_config()
    model = _MiniGteModel()
    inject_mixed_kquant_qat(model, cfg)
    model.eval()

    master_weights: dict[str, torch.Tensor] = {}
    quant_scales: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        if key.endswith(".group_scales"):
            quant_scales[key] = tensor.detach().cpu().to(torch.float32).clone()
        else:
            master_weights[key] = tensor.detach().cpu().to(torch.float32).clone()

    state = FP32MasterState(
        master_weights=master_weights,
        quant_scales=quant_scales,
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=StreamCursor(step=1270, epoch=2, shard_id=0, record_offset=0),
    )

    gguf_path = tmp_path / "mini_2layer.gguf"
    report_path = tmp_path / "export_report.json"
    golden_path = tmp_path / "golden.json"

    report = export_phase2_checkpoint_to_gguf(
        state,
        gguf_path,
        config=cfg,
        report_output_path=report_path,
        backbone_model=model,
        min_cosine_similarity=0.9995,
    )
    assert gguf_path.is_file()
    assert report_path.is_file()
    assert report["quantized_reconstruction_summary"]["all_passed"] is True
    assert report["quantized_reconstruction_summary"]["min_cosine_similarity"] >= 0.9995
    assert report["tensor_counts_by_ggml_type"]["Q4_K"] == 1 + 2 * 2 + 1 * 2  # emb + 2*(qkv,o) + L0(up_gate,down)
    assert report["tensor_counts_by_ggml_type"]["Q3_K"] == 2  # L1(up_gate, down)

    # Read back raw GGUF bytes, dequantize every tensor, and run forward pass parity check vs QAT model
    header = read_gguf_v3_header(gguf_path)
    raw_file = gguf_path.read_bytes()
    dequantized_map: dict[str, list[float]] = {}
    for t_info in header.tensors:
        start = header.tensor_data_offset + t_info.offset
        t_bytes = raw_file[start : start + t_info.byte_size]
        numel = 1
        for d in t_info.dims:
            numel *= d
        if t_info.ggml_type == GGML_TYPE_Q4_K:
            dequantized_map[t_info.name] = dequantize_q4_k_bytes_torch(t_bytes, numel).tolist()
        elif t_info.ggml_type == GGML_TYPE_Q3_K:
            dequantized_map[t_info.name] = dequantize_q3_k_bytes_torch(t_bytes, numel).tolist()
        elif t_info.ggml_type == GGML_TYPE_F32:
            dequantized_map[t_info.name] = list(struct.unpack(f"<{numel}f", t_bytes))
        else:
            raise AssertionError(f"Unexpected ggml_type {t_info.ggml_type}")

    tok = _DeterministicToyTokenizer(vocab_size=model.config.vocab_size)
    samples = [
        GoldenSampleSpec("ko_0", "ko", "seen", "short", "한국어 임베딩 테스트"),
        GoldenSampleSpec("de_0", "de", "heldout", "medium", "Deutsche Satzstruktur fuer GGUF Test"),
        GoldenSampleSpec("yo_0", "yo", "heldout", "long", "Ede Yoruba fun idanwo isiro GGUF kquant"),
    ]
    golden = generate_golden_parity_bundle(
        model,
        tok,
        golden_path,
        samples=samples,
        max_seq_length=32,
        device="cpu",
    )
    assert golden["num_samples"] == 3

    for idx, entry in enumerate(golden["samples"]):
        gguf_emb, emb8, l0_8 = run_reference_gte_forward_stdlib(
            dequantized_map,
            header.metadata,
            entry["input_ids"],
            entry["attention_mask"],
            entry["token_type_ids"],
        )
        qat_vec = torch.tensor(entry["expected_embedding"], dtype=torch.float32)
        gguf_vec = torch.tensor(gguf_emb, dtype=torch.float32)
        cos = float(F.cosine_similarity(qat_vec.unsqueeze(0), gguf_vec.unsqueeze(0)).item())
        assert cos >= 0.999, f"Sample {idx} cosine similarity {cos} < 0.999"
        if idx == 0:
            ref_emb8 = torch.tensor(golden["debug_first_sample"]["embedding_output_cls_first8"])
            ref_l0_8 = torch.tensor(golden["debug_first_sample"]["layer0_output_cls_first8"])
            assert float((ref_emb8 - torch.tensor(emb8)).abs().amax().item()) < 0.02
            assert float((ref_l0_8 - torch.tensor(l0_8)).abs().amax().item()) < 0.05

    # Also test padded attention_mask handling (trailing 0s must not alter CLS output)
    unpadded_ids = torch.tensor([[1, 7, 15, 23, 2]], dtype=torch.long)
    unpadded_mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)
    padded_ids = torch.tensor([[1, 7, 15, 23, 2, 0, 0, 0]], dtype=torch.long)
    padded_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        cls_unpadded = extract_student_cls_embeddings_hps(model(unpadded_ids, unpadded_mask))[0]
        cls_padded = extract_student_cls_embeddings_hps(model(padded_ids, padded_mask))[0]
    assert torch.allclose(cls_unpadded, cls_padded, atol=1.0e-6)
    gguf_padded, _, _ = run_reference_gte_forward_stdlib(
        dequantized_map,
        header.metadata,
        padded_ids[0].tolist(),
        padded_mask[0].tolist(),
    )
    cos_pad = float(
        F.cosine_similarity(cls_padded.unsqueeze(0), torch.tensor(gguf_padded).unsqueeze(0)).item()
    )
    assert cos_pad >= 0.999

    # Fail-Loud on rogue unclassified tensor in master_weights
    bad_weights = dict(master_weights)
    bad_weights["rogue_head.weight"] = torch.zeros((4, 256), dtype=torch.float32)
    bad_state = FP32MasterState(
        master_weights=bad_weights,
        quant_scales=quant_scales,
        optimizer_state={},
        scheduler_state={},
        rng_state={},
        cursor=state.cursor,
    )
    with pytest.raises(ValueError, match="Unclassified"):
        export_phase2_checkpoint_to_gguf(bad_state, tmp_path / "fail.gguf", config=cfg)
