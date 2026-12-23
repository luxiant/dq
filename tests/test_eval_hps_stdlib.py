"""표준 라이브러리 전용 검색 지표(`nDCG@10`, `MRR@10`, Churn/Retention, Bootstrap CI) 및 임포트 경계 테스트."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

from dq_embedder.eval_hps import (
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_paired_bootstrap_ci,
    compute_top_k_churn_and_retention,
    format_multilingual_comparison_table,
)
from dq_embedder.student_qat import (
    classify_backbone_linear_path,
    parse_semver_prefix,
    resolve_gte_trust_remote_code,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"


class EvalHpsAndPhase1CImportStdlibTests(unittest.TestCase):
    def test_import_boundary_excludes_external_ml_packages(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        code = (
            "import sys\n"
            "for mod in ('config', 'cursor', 'data', 'eval_hps', 'miracl_fetch', "
            "'schedule', 'student_qat', 'teacher_extract', 'train_qat'):\n"
            "    __import__(f'dq_embedder.{mod}')\n"
            "forbidden = {'torch', 'transformers', 'safetensors', 'huggingface_hub'} & set(sys.modules.keys())\n"
            "assert not forbidden, f'Forbidden external modules leaked: {forbidden}'\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)

    def test_compute_ndcg_and_mrr_at_10(self) -> None:
        self.assertAlmostEqual(compute_ndcg_at_k([1, 1, 0, 0], k=10), 1.0)
        self.assertAlmostEqual(compute_mrr_at_k([1, 0, 0], k=10), 1.0)
        self.assertAlmostEqual(compute_mrr_at_k([0, 0, 1, 1], k=10), 1.0 / 3.0)
        self.assertEqual(compute_ndcg_at_k([0, 0, 0], k=10), 0.0)
        self.assertEqual(compute_mrr_at_k([0, 0, 0], k=10), 0.0)

        # 순위 2위에만 정답 1개, 전체 정답이 2개일 때(1개는 Top-10 밖 누락)
        expected_dcg = 1.0 / math.log2(3.0)
        expected_idcg = (1.0 / math.log2(2.0)) + (1.0 / math.log2(3.0))
        self.assertAlmostEqual(
            compute_ndcg_at_k([0, 1, 0], k=10, total_relevant=2),
            expected_dcg / expected_idcg,
            places=7,
        )

        with self.assertRaises(ValueError):
            compute_ndcg_at_k([1, 0], k=0)
        with self.assertRaises(ValueError):
            compute_mrr_at_k([-1, 0], k=10)

    def test_compute_top_k_churn_and_relevant_retention(self) -> None:
        base_ids = [f"d{i}" for i in range(10)]
        same = compute_top_k_churn_and_retention(base_ids, base_ids, {"d0", "d3"}, k=10)
        self.assertAlmostEqual(same.top_k_churn, 0.0)
        self.assertAlmostEqual(same.overlap_ratio, 1.0)
        self.assertAlmostEqual(same.relevant_retention, 1.0)
        self.assertEqual(same.net_relevant_gain, 0)

        # 10개 중 8개 유지(churn=0.2), 기준선 정답 2개(d0, d3) 중 d0만 유지(retention=0.5), 신규 정답 d99 추가
        cand_ids = ["d0", "d1", "d2", "d99", "d4", "d5", "d6", "d7", "d8", "d100"]
        partial = compute_top_k_churn_and_retention(base_ids, cand_ids, {"d0", "d3", "d99"}, k=10)
        self.assertAlmostEqual(partial.top_k_churn, 0.2)
        self.assertAlmostEqual(partial.relevant_retention, 0.5)
        self.assertEqual(partial.baseline_relevant_hits, 2)
        self.assertEqual(partial.candidate_relevant_hits, 2)
        self.assertEqual(partial.net_relevant_gain, 0)

        # 기준선에 정답이 0개였던 경우 retention = 1.0, has_baseline_relevant_hits = False
        no_base_hit = compute_top_k_churn_and_retention(base_ids, cand_ids, {"d99"}, k=10)
        self.assertFalse(no_base_hit.has_baseline_relevant_hits)
        self.assertAlmostEqual(no_base_hit.relevant_retention, 1.0)
        self.assertEqual(no_base_hit.net_relevant_gain, 1)

        with self.assertRaises(ValueError):
            compute_top_k_churn_and_retention(["d1", "d1"], ["d1", "d2"], {"d1"}, k=10)

    def test_paired_bootstrap_ci_determinism_and_attribution(self) -> None:
        baseline = [0.40 + 0.01 * float(i % 5) for i in range(40)]
        improved = [b + 0.06 for b in baseline]
        degraded = [b - 0.05 for b in baseline]

        res_a = compute_paired_bootstrap_ci(baseline, improved, num_resamples=500, seed=42)
        res_b = compute_paired_bootstrap_ci(baseline, improved, num_resamples=500, seed=42)
        self.assertEqual(res_a, res_b)
        self.assertTrue(res_a.is_statistically_improved)
        self.assertFalse(res_a.is_statistically_degraded)
        self.assertGreater(res_a.ci_lower, 0.0)
        self.assertEqual(res_a.attribution, "statistically_significant_improvement")

        res_deg = compute_paired_bootstrap_ci(baseline, degraded, num_resamples=500, seed=42)
        self.assertTrue(res_deg.is_statistically_degraded)
        self.assertLess(res_deg.ci_upper, 0.0)
        self.assertEqual(res_deg.attribution, "statistically_significant_degradation")

        res_same = compute_paired_bootstrap_ci(baseline, baseline, num_resamples=200, seed=42)
        self.assertEqual(res_same.mean_diff, 0.0)
        self.assertEqual(res_same.attribution, "statistically_indistinguishable")

    def test_gte_loader_version_branching_and_linear_path_classifier(self) -> None:
        self.assertEqual(parse_semver_prefix("5.24.1"), (5, 24, 1))
        self.assertFalse(resolve_gte_trust_remote_code("5.24.1"))
        self.assertFalse(resolve_gte_trust_remote_code("5.18.0"))
        self.assertTrue(resolve_gte_trust_remote_code("4.48.2"))
        with self.assertRaises(RuntimeError):
            resolve_gte_trust_remote_code("4.48.2", allow_legacy_remote_code=False)

        self.assertEqual(
            classify_backbone_linear_path("layers.0.self_attn.q_proj", 12),
            (0, "attention"),
        )
        self.assertEqual(
            classify_backbone_linear_path("layers.9.mlp.down_proj", 12),
            (9, "ffn"),
        )
        self.assertEqual(
            classify_backbone_linear_path("encoder.layer.3.attention.qkv_proj", 12),
            (3, "attention"),
        )
        self.assertEqual(
            classify_backbone_linear_path("encoder.layer.11.mlp.up_gate_proj", 12),
            (11, "ffn"),
        )
        self.assertIsNone(classify_backbone_linear_path("pooler.dense", 12))
        self.assertIsNone(classify_backbone_linear_path("layers.12.self_attn.q_proj", 12))

    def test_format_multilingual_comparison_table_separates_seen_and_heldout(self) -> None:
        bundle = {
            "judged_pool": {
                "1_fp16_original": {
                    "seen_languages": ["ko", "ar"],
                    "heldout_eval_languages": ["de", "yo"],
                    "seen_macro_ndcg_at_10": 0.7800,
                    "seen_macro_mrr_at_10": 0.7600,
                    "seen_ndcg_bootstrap_vs_baseline": None,
                    "heldout_macro_ndcg_at_10": 0.7200,
                    "heldout_macro_mrr_at_10": 0.7000,
                    "heldout_ndcg_bootstrap_vs_baseline": None,
                    "per_language": {
                        "ko": {"ndcg_at_10": 0.79},
                        "ar": {"ndcg_at_10": 0.77},
                        "de": {"ndcg_at_10": 0.73},
                        "yo": {"ndcg_at_10": 0.71},
                    },
                },
                "4_qat_merged_recalibrated": {
                    "seen_languages": ["ko", "ar"],
                    "heldout_eval_languages": ["de", "yo"],
                    "seen_macro_ndcg_at_10": 0.8050,
                    "seen_macro_mrr_at_10": 0.7880,
                    "seen_ndcg_bootstrap_vs_baseline": {
                        "mean_diff": 0.025,
                        "ci_lower": 0.015,
                        "ci_upper": 0.035,
                    },
                    "heldout_macro_ndcg_at_10": 0.7380,
                    "heldout_macro_mrr_at_10": 0.7190,
                    "heldout_ndcg_bootstrap_vs_baseline": {
                        "mean_diff": 0.018,
                        "ci_lower": 0.004,
                        "ci_upper": 0.031,
                    },
                    "per_language": {
                        "ko": {"ndcg_at_10": 0.81},
                        "ar": {"ndcg_at_10": 0.80},
                        "de": {"ndcg_at_10": 0.75},
                        "yo": {"ndcg_at_10": 0.726},
                    },
                },
            },
            "full_corpus": {
                "ko": {
                    "1_fp16_original": {
                        "ndcg_at_10": 0.6277,
                        "mrr_at_10": 0.7047,
                        "total_streamed_docs": 1486752,
                        "ndcg_bootstrap_vs_baseline": None,
                    },
                    "4_qat_merged_recalibrated": {
                        "ndcg_at_10": 0.6399,
                        "mrr_at_10": 0.6962,
                        "total_streamed_docs": 1486752,
                        "ndcg_bootstrap_vs_baseline": {
                            "mean_diff": 0.0122,
                            "ci_lower": 0.0031,
                            "ci_upper": 0.0214,
                        },
                    },
                }
            },
        }
        rendered = format_multilingual_comparison_table(bundle)
        self.assertIn("Seen nDCG", rendered)
        self.assertIn("Heldout nDCG", rendered)
        self.assertIn("HELDOUT", rendered)
        self.assertIn("SEEN", rendered)
        self.assertIn("Language: ko", rendered)


if __name__ == "__main__":
    unittest.main()
