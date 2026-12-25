"""표준 라이브러리 전용 `potato-rag` v1.0 릴리스 패키저·Model Card·안전 잠금 단위 테스트."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dq_embedder.config import load_phase2_config
from dq_embedder.gguf_export import (
    build_synthetic_mini_gguf_and_golden_stdlib,
    compute_file_sha256,
)
from dq_embedder.release_export import (
    REQUIRED_MODEL_CARD_PLACEHOLDERS,
    build_sentence_transformers_metadata,
    copy_file_atomic_streaming,
    render_model_card,
    stage_potato_rag_release,
    validate_golden_parity_bundle_stdlib,
    verify_gguf_artifact_integrity,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
MODEL_CARD_TEMPLATE_PATH: Path = REPO_ROOT / "docs" / "model_card_potato_rag.md"
LICENSE_PATH: Path = REPO_ROOT / "LICENSE"
PUBLISH_NOTEBOOK_PATH: Path = REPO_ROOT / "notebooks" / "07_publish_potato_rag.ipynb"
PHASE2_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase2_multilingual.toml"

SAMPLE_GGUF_SHA256: str = "5a167046ac2ba0e283007ab677e4801e25aef1590cf1933f4f7fd77984efa7aa"


class ReleaseExportStdlibTests(unittest.TestCase):
    def test_import_boundary_excludes_external_ml_packages(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        code = (
            "import sys\n"
            "import dq_embedder.release_export\n"
            "forbidden = {'torch', 'transformers', 'safetensors', 'huggingface_hub'} & set(sys.modules.keys())\n"
            "assert not forbidden, f'Forbidden external modules leaked into release_export: {forbidden}'\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)

    def test_build_sentence_transformers_metadata_cls_pooling_and_normalize(self) -> None:
        payloads = build_sentence_transformers_metadata()
        self.assertEqual(
            set(payloads.keys()),
            {"modules.json", "1_Pooling/config.json", "config_sentence_transformers.json"},
        )

        modules = payloads["modules.json"]
        self.assertIsInstance(modules, list)
        self.assertEqual(len(modules), 3)
        self.assertEqual(modules[0]["type"], "sentence_transformers.models.Transformer")
        self.assertEqual(modules[0]["path"], "")
        self.assertEqual(modules[1]["type"], "sentence_transformers.models.Pooling")
        self.assertEqual(modules[1]["path"], "1_Pooling")
        self.assertEqual(modules[2]["type"], "sentence_transformers.models.Normalize")

        pooling_cfg = payloads["1_Pooling/config.json"]
        self.assertEqual(pooling_cfg["word_embedding_dimension"], 768)
        self.assertIs(pooling_cfg["pooling_mode_cls_token"], True)
        for disabled_key in (
            "pooling_mode_mean_tokens",
            "pooling_mode_max_tokens",
            "pooling_mode_mean_sqrt_len_tokens",
            "pooling_mode_weightedmean_tokens",
            "pooling_mode_lasttoken",
        ):
            self.assertIs(pooling_cfg[disabled_key], False)

        st_cfg = payloads["config_sentence_transformers.json"]
        self.assertEqual(st_cfg["similarity_fn_name"], "cosine")

        for invalid_dim in (0, -768, True, False):
            with self.assertRaises(ValueError):
                build_sentence_transformers_metadata(hidden_size=invalid_dim)  # type: ignore[arg-type]

    def test_render_model_card_canonical_template_and_fail_loud_unresolved(self) -> None:
        self.assertTrue(MODEL_CARD_TEMPLATE_PATH.is_file())
        self.assertTrue(LICENSE_PATH.is_file())
        license_text = LICENSE_PATH.read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)

        template_text = MODEL_CARD_TEMPLATE_PATH.read_text(encoding="utf-8")
        for placeholder in REQUIRED_MODEL_CARD_PLACEHOLDERS:
            self.assertIn(placeholder, template_text)

        rendered = render_model_card(
            template_text=template_text,
            hf_repo_id="luxiant/potato-rag",
            github_repo_url="https://github.com/luxiant/dq_mt5",
            gguf_filename="potato-rag-q4k-q3k.gguf",
            gguf_sha256=SAMPLE_GGUF_SHA256.upper(),
            gguf_size_mib=156.0321,
        )
        self.assertNotIn("{{", rendered)
        self.assertNotIn("}}", rendered)
        self.assertIn("luxiant/potato-rag", rendered)
        self.assertIn("https://github.com/luxiant/dq_mt5", rendered)
        self.assertIn("potato-rag-q4k-q3k.gguf", rendered)
        self.assertIn(SAMPLE_GGUF_SHA256, rendered)
        self.assertIn("156.03 MiB", rendered)

        for expected_snippet in (
            "license: apache-2.0",
            "base_model: Alibaba-NLP/gte-multilingual-base",
            "base_model_relation: quantized",
            "pipeline_tag: feature-extraction",
            "library_name: sentence-transformers",
            "miracl/miracl",
            "trust_remote_code=False",
            "160.61 MiB",
            "175.29 ms",
            "0.999758",
            "0.999564",
            "0.8433",
            "0.8537",
            "0.8381",
            "0.8457",
            "4,186,354",
            "0.6405",
            "0.7199",
            "0.5350",
            "0.7056",
            "dq_gte_multilingual",
            "llama.cpp",
            "Ollama",
            "v1.1",
        ):
            self.assertIn(expected_snippet, rendered)

        # Fail-Loud on any unreplaced placeholder left in template
        template_with_extra = template_text + "\nUnresolved: {{FORGOTTEN_PLACEHOLDER}}\n"
        with self.assertRaisesRegex(ValueError, "Unresolved placeholder"):
            render_model_card(
                template_with_extra,
                "luxiant/potato-rag",
                "https://github.com/luxiant/dq_mt5",
                "potato-rag-q4k-q3k.gguf",
                SAMPLE_GGUF_SHA256,
                156.03,
            )

        # Fail-Loud if a replacement argument injects an unresolved placeholder
        with self.assertRaisesRegex(ValueError, "Unresolved placeholder"):
            render_model_card(
                template_text,
                "{{UNSET_REPO_ID}}",
                "https://github.com/luxiant/dq_mt5",
                "potato-rag-q4k-q3k.gguf",
                SAMPLE_GGUF_SHA256,
                156.03,
            )

        # Fail-Loud on invalid SHA256 or size
        with self.assertRaisesRegex(ValueError, "64-character hexadecimal SHA256"):
            render_model_card(
                template_text,
                "luxiant/potato-rag",
                "https://github.com/luxiant/dq_mt5",
                "potato-rag-q4k-q3k.gguf",
                "not-a-valid-sha256",
                156.03,
            )
        with self.assertRaisesRegex(ValueError, "positive finite"):
            render_model_card(
                template_text,
                "luxiant/potato-rag",
                "https://github.com/luxiant/dq_mt5",
                "potato-rag-q4k-q3k.gguf",
                SAMPLE_GGUF_SHA256,
                0.0,
            )

    def test_gguf_sha256_mismatch_fails_loud_in_verifier_and_stage_preflight(self) -> None:
        phase2_cfg = load_phase2_config(PHASE2_CONFIG_PATH)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            gguf_path = root / "dq_gte_multilingual_phase2_q4k_q3k.gguf"
            golden_path = root / "parity_golden_vectors.json"
            report_path = root / "gguf_export_report.json"
            dummy_ckpt_path = root / "dummy_ckpt.txt"
            dummy_ckpt_path.write_text("placeholder", encoding="utf-8")

            build_synthetic_mini_gguf_and_golden_stdlib(gguf_path, golden_path)
            true_sha256 = compute_file_sha256(gguf_path)

            report_path.write_text(
                json.dumps({"sha256": true_sha256}, indent=2) + "\n",
                encoding="utf-8",
            )
            verified = verify_gguf_artifact_integrity(
                gguf_path,
                export_report_path=report_path,
                expected_sha256=true_sha256,
            )
            self.assertEqual(verified["sha256"], true_sha256)
            self.assertEqual(verified["gguf_version"], 3)

            copied_path = copy_file_atomic_streaming(
                gguf_path, root / "potato-rag-q4k-q3k.gguf", chunk_size=1024
            )
            self.assertEqual(compute_file_sha256(copied_path), true_sha256)

            # Corrupt the SHA256 inside gguf_export_report.json and verify Fail-Loud
            wrong_sha256 = ("0" if true_sha256[0] != "0" else "f") + true_sha256[1:]
            report_path.write_text(
                json.dumps({"sha256": wrong_sha256}, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "GGUF SHA256 mismatch"):
                verify_gguf_artifact_integrity(gguf_path, export_report_path=report_path)

            with self.assertRaisesRegex(ValueError, "GGUF SHA256 mismatch"):
                stage_potato_rag_release(
                    root / "staging_out",
                    checkpoint_path=dummy_ckpt_path,
                    source_gguf_path=gguf_path,
                    gguf_export_report_path=report_path,
                    golden_vectors_path=golden_path,
                    model_card_template_path=MODEL_CARD_TEMPLATE_PATH,
                    license_path=LICENSE_PATH,
                    config=phase2_cfg,
                    hf_repo_id="luxiant/potato-rag",
                )

            # Restore report SHA256 and verify explicit expected_gguf_sha256 mismatch also Fails-Loud
            report_path.write_text(
                json.dumps({"sha256": true_sha256}, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "expected_sha256"):
                stage_potato_rag_release(
                    root / "staging_out_2",
                    checkpoint_path=dummy_ckpt_path,
                    source_gguf_path=gguf_path,
                    gguf_export_report_path=report_path,
                    golden_vectors_path=golden_path,
                    model_card_template_path=MODEL_CARD_TEMPLATE_PATH,
                    license_path=LICENSE_PATH,
                    config=phase2_cfg,
                    hf_repo_id="luxiant/potato-rag",
                    expected_gguf_sha256=wrong_sha256,
                )

            # Golden parity bundle dimension / count validation (synthetic mini model has hidden_size=256)
            golden_data = json.loads(golden_path.read_text(encoding="utf-8"))
            valid_samples = validate_golden_parity_bundle_stdlib(
                golden_data,
                hidden_size=256,
                expected_samples=24,
            )
            self.assertEqual(len(valid_samples), 24)
            with self.assertRaisesRegex(ValueError, "expected_embedding length"):
                validate_golden_parity_bundle_stdlib(
                    golden_data,
                    hidden_size=768,
                    expected_samples=24,
                )
            with self.assertRaisesRegex(ValueError, "Expected 10 golden parity samples"):
                validate_golden_parity_bundle_stdlib(
                    golden_data,
                    hidden_size=256,
                    expected_samples=10,
                )

    def test_publish_notebook_json_clean_outputs_ast_and_safety_locks(self) -> None:
        self.assertTrue(PUBLISH_NOTEBOOK_PATH.is_file())
        notebook = json.loads(PUBLISH_NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cells = notebook.get("cells", [])
        self.assertEqual(len(cells), 4)

        observed_locks: dict[str, object] = {}
        observed_repo_id: str | None = None

        for idx, cell in enumerate(cells):
            self.assertEqual(cell.get("cell_type"), "code", msg=f"Cell {idx} must be a code cell")
            self.assertEqual(cell.get("outputs"), [], msg=f"Cell {idx} outputs must be empty []")
            self.assertIsNone(
                cell.get("execution_count"),
                msg=f"Cell {idx} execution_count must be null",
            )
            source_text = "".join(cell.get("source", []))
            tree = ast.parse(source_text, filename=f"07_publish_potato_rag_cell_{idx + 1}.py")
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                            if target.id in {"ALLOW_STAGE_RELEASE", "ALLOW_HF_UPLOAD"}:
                                observed_locks[target.id] = node.value.value
                            elif target.id == "HF_REPO_ID":
                                observed_repo_id = str(node.value.value)

        self.assertEqual(
            observed_locks,
            {"ALLOW_STAGE_RELEASE": False, "ALLOW_HF_UPLOAD": False},
        )
        self.assertEqual(observed_repo_id, "YOUR_HF_USERNAME/potato-rag")


if __name__ == "__main__":
    unittest.main()
