"""표준 라이브러리 전용 GGUF v3 (`BlockQ4K`/`BlockQ3K`/`F32`), 정준 텐서 분류기 및 임포트 경계 단위 테스트."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

from dq_embedder.gguf_export import (
    BLOCK_Q3_K_BYTES,
    BLOCK_Q4_K_BYTES,
    GGML_TYPE_F32,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_VALUE_TYPE_BOOL,
    GGUF_VALUE_TYPE_FLOAT32,
    GGUF_VALUE_TYPE_STRING,
    GGUF_VALUE_TYPE_UINT32,
    QK_K,
    GgufTensorPayload,
    build_synthetic_mini_gguf_and_golden_stdlib,
    classify_master_weight_key,
    compute_file_sha256,
    compute_parity_metrics_stdlib,
    dequantize_kquant_bytes_stdlib,
    dequantize_q3_k_block,
    dequantize_q4_k_block,
    f16_bits_to_f32,
    f32_to_f16_bits,
    fake_quantize_lsq_superblock_stdlib,
    gguf_bool,
    gguf_f32,
    gguf_str,
    gguf_u32,
    pack_f32_flat_stdlib,
    pack_kquant_flat_stdlib,
    pack_q3_k_block,
    pack_q3_k_scales,
    pack_q4_k_block,
    pack_q4_k_scales_mins,
    read_gguf_v3_header,
    select_multilingual_golden_texts,
    unpack_q3_k_scales,
    unpack_q4_k_scales_mins,
    write_gguf_v3,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"


class GgufExportStdlibTests(unittest.TestCase):
    def test_import_boundary_excludes_external_ml_packages(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        code = (
            "import sys\n"
            "import dq_embedder.gguf_export\n"
            "forbidden = {'torch', 'transformers', 'safetensors', 'huggingface_hub'} & set(sys.modules.keys())\n"
            "assert not forbidden, f'Forbidden external modules leaked into gguf_export: {forbidden}'\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)

    def test_q4_k_scale_min_bit_layout_and_known_ggml_reference_block(self) -> None:
        scales_in = (0, 7, 19, 63, 1, 32, 45, 62)
        mins_in = (3, 15, 28, 60, 2, 33, 51, 63)
        packed_12 = pack_q4_k_scales_mins(scales_in, mins_in)
        self.assertEqual(len(packed_12), 12)
        sc_out, mn_out = unpack_q4_k_scales_mins(packed_12)
        self.assertEqual(sc_out, scales_in)
        self.assertEqual(mn_out, mins_in)

        # Known GGML BlockQ4K reference vector:
        # d = 0.5 (0x3800), dmin = 0.25 (0x3400), sc = [1..8], m = [2, 1, 0, 3, 4, 2, 1, 5]
        d_bits = f32_to_f16_bits(0.5)
        dmin_bits = f32_to_f16_bits(0.25)
        ref_sc = (1, 2, 3, 4, 5, 6, 7, 8)
        ref_mn = (2, 1, 0, 3, 4, 2, 1, 5)
        raw_qs = bytearray(128)
        for chunk in range(4):
            for l_idx in range(32):
                low_q = (chunk * 3 + l_idx) & 0x0F
                high_q = (15 - ((chunk + l_idx) & 0x0F)) & 0x0F
                raw_qs[chunk * 32 + l_idx] = low_q | (high_q << 4)

        raw_block = (
            struct.pack("<HH", d_bits, dmin_bits)
            + pack_q4_k_scales_mins(ref_sc, ref_mn)
            + bytes(raw_qs)
        )
        self.assertEqual(len(raw_block), BLOCK_Q4_K_BYTES)
        deq = dequantize_q4_k_block(raw_block)
        self.assertEqual(len(deq), QK_K)

        for chunk in range(4):
            is0 = chunk * 2
            is1 = is0 + 1
            for l_idx in range(32):
                low_q = (chunk * 3 + l_idx) & 0x0F
                high_q = (15 - ((chunk + l_idx) & 0x0F)) & 0x0F
                exp_lo = (0.5 * ref_sc[is0]) * low_q - (0.25 * ref_mn[is0])
                exp_hi = (0.5 * ref_sc[is1]) * high_q - (0.25 * ref_mn[is1])
                self.assertAlmostEqual(deq[chunk * 64 + l_idx], exp_lo, places=6)
                self.assertAlmostEqual(deq[chunk * 64 + 32 + l_idx], exp_hi, places=6)

    def test_q3_k_scale_bit_layout_and_known_ggml_reference_block(self) -> None:
        signed_16 = (-32, -17, -5, -1, 0, 1, 7, 15, 16, 19, 23, 31, -20, 4, 12, 29)
        packed_12 = pack_q3_k_scales(signed_16)
        self.assertEqual(len(packed_12), 12)
        self.assertEqual(unpack_q3_k_scales(packed_12), signed_16)

        # Known GGML BlockQ3K reference vector:
        # Verify every element index 0..255 maps to exact 16-element subblock `is` and 3-bit code `q_u3 - 4`.
        d_val = 0.125
        d_bits = f32_to_f16_bits(d_val)
        sc_16 = tuple((i * 3) - 20 for i in range(16))  # in [-20, 25] subset of [-32, 31]
        codes_u3 = [((idx * 5 + 3) & 0x07) for idx in range(QK_K)]

        hmask = bytearray(32)
        qs = bytearray(64)
        for half in range(2):
            for j in range(4):
                shift = j * 2
                bit = 1 << (half * 4 + j)
                for pos32 in range(32):
                    c = codes_u3[half * 128 + j * 32 + pos32]
                    qs[half * 32 + pos32] |= (c & 0x03) << shift
                    if (c & 0x04) != 0:
                        hmask[pos32] |= bit

        raw_block = bytes(hmask) + bytes(qs) + pack_q3_k_scales(sc_16) + struct.pack("<H", d_bits)
        self.assertEqual(len(raw_block), BLOCK_Q3_K_BYTES)
        deq = dequantize_q3_k_block(raw_block)
        self.assertEqual(len(deq), QK_K)

        for idx in range(QK_K):
            subblock_16 = idx // 16
            expected = (d_val * float(sc_16[subblock_16])) * float(codes_u3[idx] - 4)
            self.assertAlmostEqual(deq[idx], expected, places=6)

    def test_q4_k_and_q3_k_g32_roundtrip_parity_and_edge_scales(self) -> None:
        rng = random.Random(20261224)
        for scheme in ("Q4_K", "Q3_K"):
            flat_w: list[float] = []
            flat_s: list[float] = []
            for _sb in range(8):
                scales_8 = [rng.uniform(0.004, 0.085) for _ in range(8)]
                weights_256 = [rng.gauss(0.0, 0.12) for _ in range(QK_K)]
                flat_s.extend(scales_8)
                flat_w.extend(weights_256)

            qat_ref: list[float] = []
            for sb in range(8):
                qat_ref.extend(
                    fake_quantize_lsq_superblock_stdlib(
                        flat_w[sb * QK_K : (sb + 1) * QK_K],
                        flat_s[sb * 8 : (sb + 1) * 8],
                        scheme,
                    )
                )

            packed = pack_kquant_flat_stdlib(flat_w, flat_s, scheme)
            reconstructed = dequantize_kquant_bytes_stdlib(packed, scheme)
            cos_sim, max_abs, _rmse = compute_parity_metrics_stdlib(qat_ref, reconstructed)
            self.assertGreaterEqual(cos_sim, 0.9998)
            self.assertLess(max_abs, 0.015)

        # Exact zero preservation when all quantized codes are 0 (even with 1e-7 scale floor)
        zeros_256 = [0.0] * QK_K
        floor_scales = [1.0e-7] * 8
        self.assertEqual(dequantize_q4_k_block(pack_q4_k_block(zeros_256, floor_scales)), zeros_256)
        self.assertEqual(dequantize_q3_k_block(pack_q3_k_block(zeros_256, floor_scales)), zeros_256)

        # Non-zero subnormal scale floor preservation (`s = 1e-7` -> `s/63 < 2^-24` must not underflow to 0)
        tiny_w = [3.0e-7 if i % 4 == 0 else -2.0e-7 for i in range(QK_K)]
        deq_tiny_q4 = dequantize_q4_k_block(pack_q4_k_block(tiny_w, floor_scales))
        deq_tiny_q3 = dequantize_q3_k_block(pack_q3_k_block(tiny_w, floor_scales))
        self.assertGreater(sum(abs(x) for x in deq_tiny_q4), 0.0)
        self.assertGreater(sum(abs(x) for x in deq_tiny_q3), 0.0)
        self.assertTrue(math.isfinite(f16_bits_to_f32(f32_to_f16_bits(0.1234))))

    def test_gguf_v3_header_alignment_reversed_dims_and_fail_loud(self) -> None:
        w_q4 = [0.05 * math.sin(float(i)) for i in range(4 * 256)]
        s_q4 = [0.015] * (4 * 8)
        w_q3 = [0.04 * math.cos(float(i)) for i in range(2 * 256)]
        s_q3 = [0.02] * (2 * 8)
        b_f32 = [0.1, -0.2, 0.3, -0.4]

        tensors = [
            GgufTensorPayload(
                name="layers.0.attn.o.weight",
                ggml_type=GGML_TYPE_Q4_K,
                dims=(256, 4),  # GGML reversed: [in_features=256, out_features=4]
                raw_bytes=pack_kquant_flat_stdlib(w_q4, s_q4, "Q4_K"),
            ),
            GgufTensorPayload(
                name="layers.3.mlp.down.weight",
                ggml_type=GGML_TYPE_Q3_K,
                dims=(256, 2),
                raw_bytes=pack_kquant_flat_stdlib(w_q3, s_q3, "Q3_K"),
            ),
            GgufTensorPayload(
                name="layers.0.attn.o.bias",
                ggml_type=GGML_TYPE_F32,
                dims=(4,),
                raw_bytes=pack_f32_flat_stdlib(b_f32),
            ),
        ]
        meta = {
            "general.architecture": gguf_str("dq_gte_multilingual"),
            "general.name": gguf_str("unit-test-mini"),
            "gte.hidden_size": gguf_u32(256),
            "gte.layer_norm_eps": gguf_f32(1.0e-12),
            "gte.pack_qkv": gguf_bool(True),
            "gte.test_langs": ["ko", "de", "yo"],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            gguf_path = Path(tmp_dir) / "mini_test.gguf"
            write_gguf_v3(gguf_path, meta, tensors, alignment=GGUF_DEFAULT_ALIGNMENT)
            header = read_gguf_v3_header(gguf_path)

            self.assertEqual(header.version, 3)
            self.assertEqual(header.alignment, 32)
            self.assertEqual(header.tensor_count, 3)
            self.assertEqual(header.tensor_data_offset % 32, 0)
            self.assertEqual(header.metadata["general.architecture"], "dq_gte_multilingual")
            self.assertEqual(header.metadata["gte.hidden_size"], 256)
            self.assertEqual(header.metadata["gte.test_langs"], ["ko", "de", "yo"])
            self.assertEqual(header.metadata_types["general.architecture"], GGUF_VALUE_TYPE_STRING)
            self.assertEqual(header.metadata_types["gte.hidden_size"], GGUF_VALUE_TYPE_UINT32)
            self.assertEqual(header.metadata_types["gte.layer_norm_eps"], GGUF_VALUE_TYPE_FLOAT32)
            self.assertEqual(header.metadata_types["gte.pack_qkv"], GGUF_VALUE_TYPE_BOOL)

            by_name = {t.name: t for t in header.tensors}
            self.assertEqual(by_name["layers.0.attn.o.weight"].dims, (256, 4))
            self.assertEqual(by_name["layers.3.mlp.down.weight"].dims, (256, 2))
            for info in header.tensors:
                self.assertEqual(info.offset % 32, 0)
            self.assertEqual(len(compute_file_sha256(gguf_path)), 64)

            # Fail-Loud on misaligned Q4_K ne0 (e.g. [4, 256] instead of [256, 4])
            bad_payload = [
                GgufTensorPayload(
                    name="bad.weight",
                    ggml_type=GGML_TYPE_Q4_K,
                    dims=(4, 256),
                    raw_bytes=b"\x00" * (4 * BLOCK_Q4_K_BYTES),
                )
            ]
            with self.assertRaisesRegex(ValueError, "divisible by 256"):
                write_gguf_v3(Path(tmp_dir) / "bad.gguf", meta, bad_payload)

    def test_classify_master_weight_key_and_fail_loud_unclassified(self) -> None:
        self.assertEqual(
            classify_master_weight_key("embeddings.word_embeddings.weight", 12),
            ("embedding", None, "word_embeddings", "weight"),
        )
        self.assertEqual(
            classify_master_weight_key("new.embeddings.token_type_embeddings.weight", 12),
            ("embedding", None, "token_type_embeddings", "weight"),
        )
        self.assertEqual(
            classify_master_weight_key("layers.0.self_attn.q_proj.weight", 12),
            ("layer", 0, "q", "weight"),
        )
        self.assertEqual(
            classify_master_weight_key("encoder.layer.3.attention.qkv_proj.bias", 12),
            ("layer", 3, "qkv", "bias"),
        )
        self.assertEqual(
            classify_master_weight_key("layers.11.mlp.up_proj.weight", 12),
            ("layer", 11, "up", "weight"),
        )
        self.assertEqual(
            classify_master_weight_key("encoder.layer.9.mlp.up_gate_proj.weight", 12),
            ("layer", 9, "up_gate", "weight"),
        )
        self.assertEqual(
            classify_master_weight_key("layers.5.attn_ln.weight", 12),
            ("layer", 5, "attn_ln", "weight"),
        )

        # Unclassified / out-of-range / unstripped heads must return None to trigger Fail-Loud
        self.assertIsNone(classify_master_weight_key("pooler.dense.weight", 12))
        self.assertIsNone(classify_master_weight_key("classifier.weight", 12))
        self.assertIsNone(classify_master_weight_key("embeddings.position_embeddings.weight", 12))
        self.assertIsNone(classify_master_weight_key("layers.12.self_attn.q_proj.weight", 12))
        self.assertIsNone(classify_master_weight_key("rogue_module.weight", 12))

    def test_select_multilingual_golden_texts_18_langs_24_samples(self) -> None:
        seen = (
            "ar", "bn", "en", "es", "fa", "fi", "fr", "hi",
            "id", "ja", "ko", "ru", "sw", "te", "th", "zh",
        )
        heldout = ("de", "yo")
        with tempfile.TemporaryDirectory() as tmp_dir:
            prep = Path(tmp_dir)
            for lang in (*seen, *heldout):
                row = {
                    "dataset": "miracl",
                    "split": "dev",
                    "lang": lang,
                    "query_id": f"{lang}_q1",
                    "query_text": f"Short query in {lang}?",
                    "positive_doc_ids": [f"{lang}#1"],
                    "negative_doc_ids": [f"{lang}#2"],
                    "documents": {
                        f"{lang}#1": f"Medium passage for {lang}. " * 8,
                        f"{lang}#2": f"Long detailed passage for {lang} with multi-sentence body. " * 12,
                    },
                }
                (prep / f"dev_{lang}.jsonl").write_text(
                    json.dumps(row, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

            selected = select_multilingual_golden_texts(
                prep,
                seen_languages=seen,
                heldout_eval_languages=heldout,
                total_samples=24,
            )
            self.assertEqual(len(selected), 24)
            covered_langs = {s.lang for s in selected}
            self.assertEqual(covered_langs, set(seen) | set(heldout))
            buckets = {s.length_bucket for s in selected}
            self.assertEqual(buckets, {"short", "medium", "long"})

            with self.assertRaisesRegex(ValueError, "disjoint"):
                select_multilingual_golden_texts(
                    prep,
                    seen_languages=("ko", "de"),
                    heldout_eval_languages=("de", "yo"),
                    total_samples=4,
                )

    def test_build_synthetic_mini_gguf_and_golden_stdlib_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            gguf_p = Path(tmp_dir) / "synth.gguf"
            gold_p = Path(tmp_dir) / "synth_golden.json"
            summary = build_synthetic_mini_gguf_and_golden_stdlib(gguf_p, gold_p)
            self.assertEqual(summary["num_samples"], 24)
            header = read_gguf_v3_header(gguf_p)
            self.assertEqual(header.metadata["gte.num_hidden_layers"], 2)
            golden = json.loads(gold_p.read_text(encoding="utf-8"))
            self.assertEqual(len(golden["languages"]), 18)
            self.assertEqual(len(golden["debug_first_sample"]["layer0_output_cls_first8"]), 8)
            emb0 = golden["samples"][0]["expected_embedding"]
            norm0 = math.sqrt(sum(v * v for v in emb0))
            self.assertAlmostEqual(norm0, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
