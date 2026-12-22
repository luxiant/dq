"""표준 라이브러리 전용 TOML 설정 및 도메인 제약 검증 테스트."""

from __future__ import annotations

import copy
from pathlib import Path
import tomllib
import unittest

from dq_embedder.config import (
    Phase0Config,
    Phase1Config,
    is_allowed_dataset,
    is_superblock_aligned,
    load_config,
    load_phase0_config,
    load_phase1_config,
    parse_config,
    parse_phase0_config,
    parse_phase1_config,
    validate_superblock_dim,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase0_default.toml"
PHASE1_CJK_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase1_cjk.toml"


class Phase0ConfigStdlibTests(unittest.TestCase):
    def _load_raw_default_dict(self) -> dict[str, object]:
        with DEFAULT_CONFIG_PATH.open("rb") as stream:
            return tomllib.load(stream)

    def test_load_default_phase0_config(self) -> None:
        config = load_phase0_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(config.model.student_name, "Alibaba-NLP/gte-multilingual-base")
        self.assertEqual(config.model.num_layers, 12)
        self.assertEqual(config.model.hidden_dim, 768)
        self.assertEqual(config.model.ffn_dim, 3072)
        self.assertEqual(config.model.pooling_mode, "cls")

        self.assertEqual(config.quantization.subblock_size, 32)
        self.assertEqual(config.quantization.superblock_size, 256)
        self.assertEqual(config.quantization.embedding_scheme, "Q4_K")
        self.assertEqual(config.quantization.attention_scheme, "Q4_K")
        self.assertEqual(config.quantization.late_ffn_scheme, "Q3_K")
        self.assertEqual(config.quantization.norm_scheme, "FP32")

        self.assertAlmostEqual(config.loss.tau_kd, 0.05)
        self.assertAlmostEqual(config.loss.false_negative_margin, 0.1)
        self.assertAlmostEqual(config.loss.weight_sd_kl, 1.0)
        self.assertAlmostEqual(config.loss.weight_masked_infonce, 1.0)
        self.assertAlmostEqual(config.loss.weight_gor, 0.1)

        self.assertEqual(config.data.dataset_name, "miracl")
        self.assertAlmostEqual(config.data.multinomial_alpha, 0.5)
        self.assertEqual(config.data.top_k_candidates, 16)

    def test_reject_missing_required_key(self) -> None:
        raw_config = self._load_raw_default_dict()
        loss_section = copy.deepcopy(raw_config["loss"])
        assert isinstance(loss_section, dict)
        del loss_section["tau_kd"]
        raw_config["loss"] = loss_section

        with self.assertRaisesRegex(ValueError, "Missing required keys"):
            parse_phase0_config(raw_config)

    def test_reject_unknown_keys_fail_loud(self) -> None:
        raw_top = self._load_raw_default_dict()
        raw_top["unexpected_section"] = {"flag": 1}
        with self.assertRaisesRegex(ValueError, "Unknown configuration keys"):
            parse_phase0_config(raw_top)

        raw_nested = self._load_raw_default_dict()
        quant_section = copy.deepcopy(raw_nested["quantization"])
        assert isinstance(quant_section, dict)
        quant_section["typo_step_size"] = 0.05
        raw_nested["quantization"] = quant_section
        with self.assertRaisesRegex(ValueError, "Unknown configuration keys"):
            parse_phase0_config(raw_nested)

    def test_reject_disallowed_datasets(self) -> None:
        self.assertTrue(is_allowed_dataset("miracl"))
        self.assertFalse(is_allowed_dataset("mmarco"))
        self.assertFalse(is_allowed_dataset("msmarco"))

        for forbidden_name in ("mmarco", "mldr", "custom_corpus"):
            raw_config = self._load_raw_default_dict()
            data_section = copy.deepcopy(raw_config["data"])
            assert isinstance(data_section, dict)
            data_section["dataset_name"] = forbidden_name
            raw_config["data"] = data_section
            with self.assertRaisesRegex(ValueError, "Disallowed dataset"):
                parse_phase0_config(raw_config)

    def test_reject_unaligned_superblock_dimensions(self) -> None:
        self.assertTrue(is_superblock_aligned(256))
        self.assertTrue(is_superblock_aligned(768))
        self.assertFalse(is_superblock_aligned(128))
        self.assertFalse(is_superblock_aligned(0))
        self.assertFalse(is_superblock_aligned(True))

        with self.assertRaises(ValueError):
            validate_superblock_dim(384, "bad_dim")

        raw_config = self._load_raw_default_dict()
        model_section = copy.deepcopy(raw_config["model"])
        assert isinstance(model_section, dict)
        model_section["hidden_dim"] = 640
        raw_config["model"] = model_section
        with self.assertRaisesRegex(ValueError, "superblock_size"):
            parse_phase0_config(raw_config)

    def test_reject_non_fp32_norm_scheme(self) -> None:
        raw_config = self._load_raw_default_dict()
        quant_section = copy.deepcopy(raw_config["quantization"])
        assert isinstance(quant_section, dict)
        quant_section["norm_scheme"] = "Q4_K"
        raw_config["quantization"] = quant_section
        with self.assertRaisesRegex(ValueError, "norm_scheme"):
            parse_phase0_config(raw_config)

    def _load_raw_phase1_dict(self) -> dict[str, object]:
        with PHASE1_CJK_CONFIG_PATH.open("rb") as stream:
            return tomllib.load(stream)

    def test_load_phase1_cjk_config_and_unified_dispatcher(self) -> None:
        phase1_cfg = load_phase1_config(PHASE1_CJK_CONFIG_PATH)
        self.assertIsInstance(phase1_cfg, Phase1Config)
        self.assertIsInstance(phase1_cfg, Phase0Config)
        self.assertEqual(phase1_cfg.data.languages, ("ko", "ja", "zh"))
        self.assertEqual(phase1_cfg.miracl_prep.splits, ("train", "dev"))
        self.assertEqual(phase1_cfg.storage.drive_root, "/content/drive/MyDrive/analytics/dq")
        self.assertEqual(phase1_cfg.runtime.amp_dtype, "fp16")
        self.assertEqual(phase1_cfg.miracl_prep.download_max_retries, 3)
        self.assertAlmostEqual(phase1_cfg.miracl_prep.max_missing_doc_ratio, 0.01)
        self.assertTrue(phase1_cfg.miracl_prep.cleanup_raw_corpus_after_filter)
        self.assertTrue(phase1_cfg.runtime.should_keep_fp32_master_and_hps)

        self.assertEqual(phase1_cfg.teacher_extract.extract_split, "train")
        self.assertEqual(phase1_cfg.teacher_extract.qwen_model_id, "Qwen/Qwen3-Embedding-4B")
        self.assertEqual(phase1_cfg.teacher_extract.bge_model_id, "BAAI/bge-m3")
        self.assertEqual(
            phase1_cfg.teacher_extract.qwen_query_instruction,
            "Given a web search query, retrieve relevant passages that answer the query",
        )
        self.assertEqual(phase1_cfg.teacher_extract.bge_mode_weights, (0.4, 0.2, 0.4))
        self.assertEqual(phase1_cfg.teacher_extract.max_seq_length, 512)
        self.assertEqual(phase1_cfg.teacher_extract.bge_batch_size, 16)
        self.assertEqual(phase1_cfg.teacher_extract.qwen_batch_size, 8)
        self.assertEqual(phase1_cfg.teacher_extract.shard_size, 256)
        self.assertEqual(phase1_cfg.teacher_extract.dry_run_max_queries, 100)
        self.assertEqual(phase1_cfg.teacher_extract.attn_implementation, "sdpa")

        auto_p0 = load_config(DEFAULT_CONFIG_PATH)
        auto_p1 = load_config(PHASE1_CJK_CONFIG_PATH)
        self.assertNotIsInstance(auto_p0, Phase1Config)
        self.assertIsInstance(auto_p1, Phase1Config)

    def test_reject_phase1_unknown_or_invalid_keys_fail_loud(self) -> None:
        raw_extra = self._load_raw_phase1_dict()
        prep_section = copy.deepcopy(raw_extra["miracl_prep"])
        assert isinstance(prep_section, dict)
        prep_section["unexpected_toggle"] = True
        raw_extra["miracl_prep"] = prep_section
        with self.assertRaisesRegex(ValueError, "Unknown configuration keys"):
            parse_phase1_config(raw_extra)

        raw_partial = self._load_raw_phase1_dict()
        del raw_partial["runtime"]
        with self.assertRaisesRegex(ValueError, "Missing required keys"):
            parse_config(raw_partial)

        raw_bad_hps = self._load_raw_phase1_dict()
        runtime_section = copy.deepcopy(raw_bad_hps["runtime"])
        assert isinstance(runtime_section, dict)
        runtime_section["should_keep_fp32_master_and_hps"] = False
        raw_bad_hps["runtime"] = runtime_section
        with self.assertRaisesRegex(ValueError, "should_keep_fp32_master_and_hps"):
            parse_phase1_config(raw_bad_hps)

        raw_bad_extract_key = self._load_raw_phase1_dict()
        extract_section = copy.deepcopy(raw_bad_extract_key["teacher_extract"])
        assert isinstance(extract_section, dict)
        extract_section["unknown_param"] = 123
        raw_bad_extract_key["teacher_extract"] = extract_section
        with self.assertRaisesRegex(ValueError, "Unknown configuration keys"):
            parse_phase1_config(raw_bad_extract_key)

        raw_dev_extract = self._load_raw_phase1_dict()
        dev_extract_sec = copy.deepcopy(raw_dev_extract["teacher_extract"])
        assert isinstance(dev_extract_sec, dict)
        dev_extract_sec["extract_split"] = "dev"
        raw_dev_extract["teacher_extract"] = dev_extract_sec
        with self.assertRaisesRegex(ValueError, "extract_split"):
            parse_phase1_config(raw_dev_extract)


if __name__ == "__main__":
    unittest.main()
