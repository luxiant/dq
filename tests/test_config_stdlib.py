"""표준 라이브러리 전용 TOML 설정 및 D-001~D-010 도메인 제약 검증 테스트."""

from __future__ import annotations

import copy
from pathlib import Path
import tomllib
import unittest

from dq_embedder.config import (
    Phase0Config,
    Phase1Config,
    Phase2Config,
    is_allowed_dataset,
    is_superblock_aligned,
    load_config,
    load_phase0_config,
    load_phase1_config,
    load_phase2_config,
    parse_config,
    parse_phase0_config,
    parse_phase1_config,
    parse_phase2_config,
    validate_superblock_dim,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase0_default.toml"
PHASE1_CJK_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase1_cjk.toml"
PHASE2_MULTILINGUAL_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase2_multilingual.toml"


class Phase0AndPhase1ConfigStdlibTests(unittest.TestCase):
    def _load_raw_default_dict(self) -> dict[str, object]:
        with DEFAULT_CONFIG_PATH.open("rb") as stream:
            return tomllib.load(stream)

    def _load_raw_phase1_dict(self) -> dict[str, object]:
        with PHASE1_CJK_CONFIG_PATH.open("rb") as stream:
            return tomllib.load(stream)

    def test_load_default_phase0_config_d010_recipe(self) -> None:
        config = load_phase0_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(config.model.student_name, "Alibaba-NLP/gte-multilingual-base")
        self.assertEqual(config.model.num_layers, 12)
        self.assertEqual(config.model.hidden_dim, 768)
        self.assertEqual(config.model.ffn_dim, 3072)
        self.assertEqual(config.model.pooling_mode, "cls")
        self.assertEqual(config.model.tokenizer_padding_side, "right")

        self.assertEqual(config.quantization.subblock_size, 32)
        self.assertEqual(config.quantization.superblock_size, 256)
        self.assertEqual(config.quantization.embedding_scheme, "Q4_K")
        self.assertEqual(config.quantization.attention_scheme, "Q4_K")
        self.assertEqual(config.quantization.late_ffn_scheme, "Q3_K")
        self.assertEqual(config.quantization.norm_scheme, "FP32")
        self.assertEqual(config.quantization.mse_init_grid_points, 61)
        self.assertAlmostEqual(config.quantization.mse_init_min_ratio, 0.45)
        self.assertAlmostEqual(config.quantization.mse_init_max_ratio, 1.15)
        self.assertAlmostEqual(config.quantization.scale_max_rel_step, 0.10)
        self.assertAlmostEqual(config.quantization.min_quant_scale, 1.0e-7)

        self.assertAlmostEqual(config.loss.tau_kd, 0.05)
        self.assertAlmostEqual(config.loss.tau_nce, 0.05)
        self.assertAlmostEqual(config.loss.false_negative_margin, 0.1)
        self.assertAlmostEqual(config.loss.weight_sd_kl, 0.6)
        self.assertAlmostEqual(config.loss.weight_mp_nce, 0.4)
        self.assertAlmostEqual(config.loss.weight_quarto, 1.0)
        self.assertAlmostEqual(config.loss.lambda_ad, 0.1)
        self.assertAlmostEqual(config.loss.quarto_ref_length, 64.0)
        self.assertAlmostEqual(config.loss.quarto_min_weight, 0.25)
        self.assertAlmostEqual(config.loss.quarto_max_weight, 4.0)
        self.assertEqual(config.loss.self_teacher_layer_index, 9)

        self.assertEqual(config.data.dataset_name, "miracl")
        self.assertAlmostEqual(config.data.multinomial_alpha, 0.5)
        self.assertEqual(config.data.batch_size, 32)
        self.assertEqual(config.data.top_k_candidates, 16)

        self.assertEqual(config.training.epochs, 3)
        self.assertEqual(config.training.micro_batch_size, 4)
        self.assertEqual(config.training.effective_batch_size, 32)
        self.assertAlmostEqual(config.training.lr_linear, 1.5e-5)
        self.assertAlmostEqual(config.training.lr_embedding, 1.0e-5)
        self.assertAlmostEqual(config.training.lr_quant_scale, 1.5e-5)
        self.assertAlmostEqual(config.training.lr_norm_bias, 1.5e-5)
        self.assertAlmostEqual(config.training.wd_linear, 0.01)
        self.assertEqual(config.training.wd_embedding, 0.0)
        self.assertEqual(config.training.wd_quant_scale, 0.0)
        self.assertEqual(config.training.wd_norm_bias, 0.0)
        self.assertAlmostEqual(config.training.grad_scaler_init_scale, 8192.0)
        self.assertEqual(config.training.grad_scaler_growth_interval, 2000)
        self.assertTrue(config.training.use_gradient_checkpointing)
        self.assertFalse(config.training.gradient_checkpointing_use_reentrant)

    def test_allow_zero_lambda_ad_vram_fallback(self) -> None:
        raw_config = self._load_raw_default_dict()
        loss_section = copy.deepcopy(raw_config["loss"])
        assert isinstance(loss_section, dict)
        loss_section["lambda_ad"] = 0.0
        raw_config["loss"] = loss_section
        parsed = parse_phase0_config(raw_config)
        self.assertEqual(parsed.loss.lambda_ad, 0.0)

    def test_reject_nonzero_wd_on_protected_groups(self) -> None:
        for protected_key in ("wd_embedding", "wd_quant_scale", "wd_norm_bias"):
            raw_config = self._load_raw_default_dict()
            train_section = copy.deepcopy(raw_config["training"])
            assert isinstance(train_section, dict)
            train_section[protected_key] = 0.01
            raw_config["training"] = train_section
            with self.assertRaisesRegex(ValueError, protected_key):
                parse_phase0_config(raw_config)

    def test_reject_invalid_d010_safeguards(self) -> None:
        # Left padding must be rejected for CLS position-0 student pooling
        raw_pad = self._load_raw_default_dict()
        model_sec = copy.deepcopy(raw_pad["model"])
        assert isinstance(model_sec, dict)
        model_sec["tokenizer_padding_side"] = "left"
        raw_pad["model"] = model_sec
        with self.assertRaisesRegex(ValueError, "tokenizer_padding_side"):
            parse_phase0_config(raw_pad)

        # Out-of-range self_teacher_layer_index (>= num_layers = 12)
        raw_layer = self._load_raw_default_dict()
        loss_sec = copy.deepcopy(raw_layer["loss"])
        assert isinstance(loss_sec, dict)
        loss_sec["self_teacher_layer_index"] = 12
        raw_layer["loss"] = loss_sec
        with self.assertRaisesRegex(ValueError, "self_teacher_layer_index"):
            parse_phase0_config(raw_layer)

        # Reentrant gradient checkpointing must be rejected
        raw_reentrant = self._load_raw_default_dict()
        train_sec = copy.deepcopy(raw_reentrant["training"])
        assert isinstance(train_sec, dict)
        train_sec["gradient_checkpointing_use_reentrant"] = True
        raw_reentrant["training"] = train_sec
        with self.assertRaisesRegex(ValueError, "gradient_checkpointing_use_reentrant"):
            parse_phase0_config(raw_reentrant)

        # Indivisible GradCache micro_batch_size
        raw_chunk = self._load_raw_default_dict()
        train_sec2 = copy.deepcopy(raw_chunk["training"])
        assert isinstance(train_sec2, dict)
        train_sec2["micro_batch_size"] = 6
        raw_chunk["training"] = train_sec2
        with self.assertRaisesRegex(ValueError, "divisible"):
            parse_phase0_config(raw_chunk)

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

        self.assertEqual(phase1_cfg.training.dryrun_steps, 10)
        self.assertEqual(phase1_cfg.training.save_every_steps, 100)
        self.assertEqual(phase1_cfg.training.merge_last_k_epochs, 2)
        self.assertEqual(phase1_cfg.training.eval_batch_size, 32)
        self.assertEqual(phase1_cfg.training.dryrun_eval_queries, 100)
        self.assertEqual(phase1_cfg.training.bootstrap_resamples, 1000)
        self.assertEqual(phase1_cfg.training.student_max_seq_length, 512)
        self.assertEqual(phase1_cfg.runtime.student_attn_implementation, "sdpa")
        self.assertEqual(
            phase1_cfg.runtime.phase1c_dryrun_report_filename,
            "phase1c_dryrun_report.json",
        )
        self.assertEqual(phase1_cfg.runtime.full_corpus_top_k, 100)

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

    def _load_raw_phase2_dict(self) -> dict[str, object]:
        with PHASE2_MULTILINGUAL_CONFIG_PATH.open("rb") as stream:
            return tomllib.load(stream)

    def test_load_phase2_multilingual_config_d011_schema(self) -> None:
        phase2_cfg = load_phase2_config(PHASE2_MULTILINGUAL_CONFIG_PATH)
        self.assertIsInstance(phase2_cfg, Phase2Config)
        self.assertIsInstance(phase2_cfg, Phase1Config)

        expected_16_langs = (
            "ar", "bn", "en", "es", "fa", "fi", "fr", "hi",
            "id", "ja", "ko", "ru", "sw", "te", "th", "zh",
        )
        self.assertEqual(phase2_cfg.data.languages, expected_16_langs)
        self.assertEqual(len(phase2_cfg.data.languages), 16)
        self.assertEqual(phase2_cfg.data.heldout_eval_languages, ("de", "yo"))
        self.assertEqual(phase2_cfg.data.batch_size, 64)
        self.assertEqual(phase2_cfg.data.num_shards, 16)

        self.assertEqual(phase2_cfg.runtime.amp_dtype, "bf16")
        self.assertEqual(phase2_cfg.training.effective_batch_size, 64)
        self.assertEqual(phase2_cfg.training.micro_batch_size, 2)
        self.assertEqual(phase2_cfg.training.eval_batch_size, 32)
        self.assertEqual(phase2_cfg.training.epochs, 2)
        self.assertEqual(phase2_cfg.training.merge_last_k_epochs, 2)
        self.assertEqual(phase2_cfg.training.save_every_steps, 100)
        self.assertEqual(phase2_cfg.training.checkpoint_prefix, "phase2c")
        self.assertAlmostEqual(phase2_cfg.loss.lambda_ad, 0.5)

        self.assertEqual(
            phase2_cfg.paths.prepared_dir,
            "/content/drive/MyDrive/analytics/dq/data/miracl_prep",
        )
        self.assertEqual(
            phase2_cfg.paths.data_prep_dir,
            "/content/drive/MyDrive/analytics/dq/data/miracl_prep",
        )
        self.assertEqual(
            phase2_cfg.paths.shards_dir,
            "/content/drive/MyDrive/analytics/dq/shards",
        )
        self.assertEqual(
            phase2_cfg.paths.checkpoints_dir,
            "/content/drive/MyDrive/analytics/dq/checkpoints_phase2",
        )
        self.assertEqual(
            phase2_cfg.storage.logs_dir,
            "/content/drive/MyDrive/analytics/dq/logs",
        )

        self.assertEqual(
            phase2_cfg.teacher_extract.dry_run_report_filename,
            "phase2b_dryrun_report.json",
        )
        self.assertEqual(
            phase2_cfg.teacher_extract.full_extract_report_filename,
            "phase2b_full_extract_report.json",
        )
        self.assertEqual(phase2_cfg.teacher_extract.bge_batch_size, 32)
        self.assertEqual(phase2_cfg.teacher_extract.qwen_batch_size, 16)
        self.assertEqual(phase2_cfg.teacher_extract.shard_size, 256)

        self.assertEqual(
            phase2_cfg.runtime.dryrun_report_filename,
            "phase2c_dryrun_report.json",
        )
        self.assertEqual(
            phase2_cfg.runtime.final_eval_report_filename,
            "phase2c_final_eval_report.json",
        )
        self.assertEqual(
            phase2_cfg.runtime.full_corpus_eval_languages,
            ("ko", "ar", "hi", "sw"),
        )
        self.assertEqual(phase2_cfg.runtime.full_corpus_eval_batch_size, 128)
        self.assertEqual(
            phase2_cfg.runtime.full_corpus_eval_models,
            ("1_fp16_original", "4_qat_merged_recalibrated"),
        )

        # 기존 Phase 1 설정 로드시 기본값이 무손실로 유지되는지 확인
        phase1_cfg = load_phase1_config(PHASE1_CJK_CONFIG_PATH)
        self.assertEqual(phase1_cfg.data.heldout_eval_languages, ())
        self.assertEqual(phase1_cfg.training.checkpoint_prefix, "phase1c")
        self.assertEqual(phase1_cfg.runtime.full_corpus_eval_languages, ("ko",))
        self.assertEqual(phase1_cfg.runtime.full_corpus_eval_batch_size, 256)
        self.assertEqual(load_config(PHASE2_MULTILINGUAL_CONFIG_PATH), phase2_cfg)

    def test_reject_heldout_and_training_language_intersection_fail_loud(self) -> None:
        for leaked_lang in ("de", "yo", "ko"):
            raw_overlap = self._load_raw_phase2_dict()
            data_sec = copy.deepcopy(raw_overlap["data"])
            assert isinstance(data_sec, dict)
            if leaked_lang in ("de", "yo"):
                data_sec["languages"] = [*list(data_sec["languages"]), leaked_lang]  # type: ignore[arg-type]
            else:
                data_sec["heldout_eval_languages"] = ["de", "yo", "ko"]
            raw_overlap["data"] = data_sec
            with self.assertRaisesRegex(ValueError, "heldout_eval_languages"):
                parse_phase2_config(raw_overlap)

        # 미지 모델 라벨 및 경로 구분자가 섞인 checkpoint_prefix 차단 확인
        raw_bad_model = self._load_raw_phase2_dict()
        runtime_sec = copy.deepcopy(raw_bad_model["runtime"])
        assert isinstance(runtime_sec, dict)
        runtime_sec["full_corpus_eval_models"] = ["1_fp16_original", "9_unknown_model"]
        raw_bad_model["runtime"] = runtime_sec
        with self.assertRaisesRegex(ValueError, "full_corpus_eval_models"):
            parse_phase2_config(raw_bad_model)

        raw_bad_prefix = self._load_raw_phase2_dict()
        train_sec = copy.deepcopy(raw_bad_prefix["training"])
        assert isinstance(train_sec, dict)
        train_sec["checkpoint_prefix"] = "../phase2c"
        raw_bad_prefix["training"] = train_sec
        with self.assertRaisesRegex(ValueError, "checkpoint_prefix"):
            parse_phase2_config(raw_bad_prefix)


if __name__ == "__main__":
    unittest.main()
