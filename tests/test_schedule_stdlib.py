"""표준 라이브러리 전용 4그룹 AdamW 정책, 스케줄러 동결 가드 및 Lean 4 Oracle 교차 검증 테스트."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from dq_embedder.config import load_phase1_config
from dq_embedder.schedule import (
    PARAM_GROUP_NORM_AND_BIAS,
    PARAM_GROUP_QUANT_SCALE,
    PARAM_GROUP_TRANSFORMER_LINEAR,
    PARAM_GROUP_WORD_EMBEDDING,
    ZERO_WEIGHT_DECAY_GROUPS,
    ParamGroupPolicy,
    build_param_group_policies_from_config,
    classify_parameter_group,
    compute_cosine_warmup_lr_multiplier,
    compute_warmup_steps,
    get_default_param_group_policy,
    should_advance_scheduler,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
PHASE1_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase1_cjk.toml"
ORACLE_SNAPSHOT_PATH: Path = REPO_ROOT / "tests" / "fixtures" / "oracle_snapshot.json"


class ScheduleStdlibTests(unittest.TestCase):
    def test_import_schedule_without_heavy_ml_dependencies(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        code = (
            "import sys\n"
            "import dq_embedder.schedule\n"
            "forbidden = {'torch', 'transformers', 'safetensors'} & set(sys.modules.keys())\n"
            "assert not forbidden, f'Forbidden imports leaked: {forbidden}'\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)

    def test_enforce_zero_weight_decay_on_three_protected_groups(self) -> None:
        linear = get_default_param_group_policy(PARAM_GROUP_TRANSFORMER_LINEAR)
        self.assertAlmostEqual(linear.lr, 1.5e-5)
        self.assertEqual(linear.wd_bps, 100)
        self.assertAlmostEqual(linear.weight_decay, 0.01)

        emb = get_default_param_group_policy(PARAM_GROUP_WORD_EMBEDDING)
        self.assertAlmostEqual(emb.lr, 1.0e-5)
        self.assertEqual(emb.wd_bps, 0)
        self.assertEqual(emb.weight_decay, 0.0)

        qscale = get_default_param_group_policy(PARAM_GROUP_QUANT_SCALE)
        self.assertAlmostEqual(qscale.lr, 1.5e-5)
        self.assertEqual(qscale.wd_bps, 0)
        self.assertEqual(qscale.weight_decay, 0.0)

        norm_bias = get_default_param_group_policy(PARAM_GROUP_NORM_AND_BIAS)
        self.assertAlmostEqual(norm_bias.lr, 1.5e-5)
        self.assertEqual(norm_bias.wd_bps, 0)
        self.assertEqual(norm_bias.weight_decay, 0.0)

        for protected in ZERO_WEIGHT_DECAY_GROUPS:
            with self.assertRaisesRegex(ValueError, "0 bps"):
                ParamGroupPolicy(group_name=protected, lr=1.0e-5, wd_bps=10)

        cfg = load_phase1_config(PHASE1_CONFIG_PATH)
        policies = build_param_group_policies_from_config(cfg.training)
        self.assertEqual(policies[PARAM_GROUP_WORD_EMBEDDING].weight_decay, 0.0)
        self.assertEqual(policies[PARAM_GROUP_QUANT_SCALE].weight_decay, 0.0)
        self.assertEqual(policies[PARAM_GROUP_NORM_AND_BIAS].weight_decay, 0.0)
        self.assertAlmostEqual(policies[PARAM_GROUP_TRANSFORMER_LINEAR].weight_decay, 0.01)

    def test_classify_gte_multilingual_base_parameters_into_four_groups(self) -> None:
        # 1. Quantization scales inside both embedding and linear layers -> quant_scale
        self.assertEqual(
            classify_parameter_group(
                "embeddings.word_embeddings.group_scales",
                is_embedding_module=True,
                param_ndim=2,
            ),
            PARAM_GROUP_QUANT_SCALE,
        )
        self.assertEqual(
            classify_parameter_group(
                "encoder.layer.7.intermediate.dense.group_scales",
                param_ndim=2,
            ),
            PARAM_GROUP_QUANT_SCALE,
        )

        # 2. LayerNorm inside embeddings/encoder and all biases -> norm_and_bias
        self.assertEqual(
            classify_parameter_group("embeddings.LayerNorm.weight", param_ndim=1),
            PARAM_GROUP_NORM_AND_BIAS,
        )
        self.assertEqual(
            classify_parameter_group("embeddings.LayerNorm.bias", param_ndim=1),
            PARAM_GROUP_NORM_AND_BIAS,
        )
        self.assertEqual(
            classify_parameter_group(
                "encoder.layer.9.attention.self.query.bias",
                param_ndim=1,
            ),
            PARAM_GROUP_NORM_AND_BIAS,
        )

        # 3. Vocabulary and positional embedding tables -> word_embedding
        self.assertEqual(
            classify_parameter_group(
                "embeddings.word_embeddings.weight",
                is_embedding_module=True,
                param_ndim=2,
            ),
            PARAM_GROUP_WORD_EMBEDDING,
        )
        self.assertEqual(
            classify_parameter_group(
                "embeddings.position_embeddings.weight",
                param_ndim=2,
            ),
            PARAM_GROUP_WORD_EMBEDDING,
        )

        # 4. Transformer linear projection matrices -> transformer_linear
        self.assertEqual(
            classify_parameter_group(
                "encoder.layer.0.attention.self.query.weight",
                param_ndim=2,
            ),
            PARAM_GROUP_TRANSFORMER_LINEAR,
        )
        self.assertEqual(
            classify_parameter_group(
                "encoder.layer.11.output.dense.weight",
                param_ndim=2,
            ),
            PARAM_GROUP_TRANSFORMER_LINEAR,
        )

    def test_freeze_scheduler_when_grad_scaler_skips_step(self) -> None:
        self.assertTrue(should_advance_scheduler(8192.0, 8192.0))
        self.assertTrue(should_advance_scheduler(8192.0, 16384.0))
        self.assertFalse(should_advance_scheduler(8192.0, 4096.0))

        with self.assertRaises(TypeError):
            should_advance_scheduler(True, 8192)
        with self.assertRaises(FloatingPointError):
            should_advance_scheduler(8192.0, float("nan"))
        with self.assertRaises(ValueError):
            should_advance_scheduler(8192.0, -1.0)

    def test_cosine_warmup_schedule_and_lean_oracle_alignment(self) -> None:
        self.assertEqual(compute_warmup_steps(530, 0.10), 53)
        self.assertAlmostEqual(compute_cosine_warmup_lr_multiplier(0, 10, 100), 0.0)
        self.assertAlmostEqual(compute_cosine_warmup_lr_multiplier(5, 10, 100), 0.5)
        self.assertAlmostEqual(compute_cosine_warmup_lr_multiplier(10, 10, 100), 1.0)
        self.assertAlmostEqual(compute_cosine_warmup_lr_multiplier(55, 10, 100), 0.5, places=6)
        self.assertAlmostEqual(compute_cosine_warmup_lr_multiplier(100, 10, 100), 0.0, places=6)

        with ORACLE_SNAPSHOT_PATH.open("r", encoding="utf-8") as stream:
            oracle = json.load(stream)
        sched = oracle["schedule"]

        for entry in sched["param_groups"]:
            policy = get_default_param_group_policy(str(entry["group"]))
            self.assertAlmostEqual(policy.lr, float(entry["lr"]), places=10)
            self.assertEqual(policy.wd_bps, int(entry["wd_bps"]))
            self.assertAlmostEqual(policy.weight_decay, float(entry["weight_decay"]), places=8)

        for case in sched["scheduler_advance_cases"]:
            actual = should_advance_scheduler(int(case["scale_before"]), int(case["scale_after"]))
            self.assertIs(actual, bool(case["should_advance"]))

        cos_cfg = sched["cosine_warmup"]
        warmup = int(cos_cfg["warmup_steps"])
        total = int(cos_cfg["total_steps"])
        for sample in cos_cfg["samples"]:
            mult = compute_cosine_warmup_lr_multiplier(int(sample["step"]), warmup, total)
            self.assertAlmostEqual(mult, float(sample["lr_multiplier"]), places=5)


if __name__ == "__main__":
    unittest.main()
