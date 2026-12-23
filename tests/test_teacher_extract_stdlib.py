"""표준 라이브러리 전용 Phase 1-B 교사 추출 헬퍼·후보 선별·샤드 계획·예산 외삽 테스트 (외부 의존성 0개)."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from dq_embedder.config import load_phase1_config
from dq_embedder.data import MiraclRecord
from dq_embedder.teacher_extract import (
    DryRunMetrics,
    compute_binary_file_digest,
    compute_manifest_jsonl_digest,
    extrapolate_extraction_budget,
    format_passage_text,
    format_qwen_query,
    load_extraction_records,
    plan_extraction_shards,
    save_json_atomic,
    select_candidate_passages,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
PHASE1_CJK_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase1_cjk.toml"


def _write_fake_safetensors_binary(target_path: Path, num_records: int) -> None:
    """외부 패키지 없이 유효한 8바이트 리틀엔디언 헤더 규약의 최소 `.safetensors` 바이너리를 생성한다."""
    header_dict: dict[str, object] = {}
    byte_cursor = 0
    for idx in range(num_records):
        end_offset = byte_cursor + 4
        header_dict[f"rec_{idx:06d}.qwen_scores_fp32"] = {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [byte_cursor, end_offset],
        }
        byte_cursor = end_offset

    header_bytes = json.dumps(header_dict).encode("utf-8")
    payload_bytes = b"\x00" * byte_cursor
    target_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload_bytes)


class TeacherExtractStdlibTests(unittest.TestCase):
    def test_import_boundary_excludes_external_ml_packages(self) -> None:
        inline_script = (
            "import json, sys\n"
            "import dq_embedder.teacher_extract\n"
            "leaked = [m for m in ('torch', 'transformers', 'huggingface_hub', 'safetensors') "
            "if m in sys.modules]\n"
            "print(json.dumps(leaked))\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        completed = subprocess.run(
            [sys.executable, "-c", inline_script],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(completed.stdout.strip()), [])

    def test_format_passage_text_and_qwen_query(self) -> None:
        self.assertEqual(
            format_passage_text("서울특별시", "대한민국의 수도이다."),
            "서울특별시\n대한민국의 수도이다.",
        )
        self.assertEqual(
            format_passage_text("", "제목이 비어 있는 본문"),
            "제목이 비어 있는 본문",
        )
        self.assertEqual(
            format_passage_text("   ", "공백 제목 본문"),
            "공백 제목 본문",
        )
        self.assertEqual(
            format_passage_text(None, "None 제목 본문"),
            "None 제목 본문",
        )
        with self.assertRaises(ValueError):
            format_passage_text("", "   ")

        instruction = "Given a web search query, retrieve relevant passages that answer the query"
        formatted_q = format_qwen_query(instruction, "훈민정음을 창제한 왕은?")
        self.assertEqual(
            formatted_q,
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
            "Query:훈민정음을 창제한 왕은?",
        )
        with self.assertRaises(ValueError):
            format_qwen_query("", "질의")
        with self.assertRaises(ValueError):
            format_qwen_query(instruction, "   ")

    def test_select_candidate_passages_preserves_positives_and_fails_loud(self) -> None:
        # 1) 16개 초과(양성 3 + 음성 18 = 21개): 양성 3개 최우선 보존 후 음성 13개로 정확히 16개 구성
        pos_ids = tuple(f"pos_{i}" for i in range(3))
        neg_ids = tuple(f"neg_{i}" for i in range(18))
        docs = {doc_id: f"본문 {doc_id}" for doc_id in (*pos_ids, *neg_ids)}
        over_record = MiraclRecord(
            query_id="q_over",
            lang="ko",
            query_text="후보 초과 질의",
            positive_doc_ids=pos_ids,
            negative_doc_ids=neg_ids,
            documents=docs,
        )
        selected_over = select_candidate_passages(over_record, max_candidates=16)
        self.assertEqual(len(selected_over.candidate_doc_ids), 16)
        self.assertEqual(selected_over.primary_positive_doc_id, "pos_0")
        self.assertEqual(selected_over.positive_doc_ids, pos_ids)
        self.assertEqual(selected_over.candidate_doc_ids[:3], pos_ids)
        self.assertEqual(selected_over.candidate_doc_ids[3:], neg_ids[:13])

        # 2) 16개 미만(양성 1 + 음성 2 = 3개): 더미 패딩 없이 3개 원본 그대로 유지
        under_record = MiraclRecord(
            query_id="q_under",
            lang="ja",
            query_text="日本の首都はどこですか",
            positive_doc_ids=("jp_pos_0",),
            negative_doc_ids=("jp_neg_0", "jp_neg_1"),
            documents={
                "jp_pos_0": "東京\n日本の首都。",
                "jp_neg_0": "大阪\n関西の都市。",
                "jp_neg_1": "京都\n古都。",
            },
        )
        selected_under = select_candidate_passages(under_record, max_candidates=16)
        self.assertEqual(
            selected_under.candidate_doc_ids,
            ("jp_pos_0", "jp_neg_0", "jp_neg_1"),
        )
        self.assertEqual(len(selected_under.candidate_texts), 3)

        # 3) 양성 문서 0건 또는 본문 누락 시 즉시 ValueError (Fail-Loud)
        zero_pos_stub = SimpleNamespace(
            dataset="miracl",
            query_id="q_no_pos",
            lang="ko",
            query_text="양성 없는 질의",
            positive_doc_ids=(),
            negative_doc_ids=("neg_0",),
            documents={"neg_0": "음성만 존재"},
        )
        with self.assertRaisesRegex(ValueError, "zero positive_doc_ids"):
            select_candidate_passages(zero_pos_stub)  # type: ignore[arg-type]

        missing_pos_body = MiraclRecord(
            query_id="q_missing_body",
            lang="zh",
            query_text="中国的首都是哪里",
            positive_doc_ids=("zh_pos_missing",),
            negative_doc_ids=("zh_neg_0",),
            documents={"zh_neg_0": "上海"},
        )
        with self.assertRaisesRegex(ValueError, "missing or empty"):
            select_candidate_passages(missing_pos_body)

    def test_plan_extraction_shards_monolingual_deterministic_and_resume_skip(self) -> None:
        records = [
            MiraclRecord(f"ko_{i}", "ko", f"질문 {i}", ("d0",), (), {"d0": "문서"})
            for i in range(7)
        ] + [
            MiraclRecord(f"ja_{i}", "ja", f"質問 {i}", ("d0",), (), {"d0": "文書"})
            for i in range(5)
        ]

        plans = plan_extraction_shards(records, shard_size=2, num_shards=4)
        self.assertEqual(sum(len(plan.records) for plan in plans), 12)
        for plan in plans:
            self.assertLessEqual(len(plan.records), 2)
            self.assertGreaterEqual(len(plan.records), 1)
            self.assertEqual({rec.lang for rec in plan.records}, {plan.lang})
            self.assertFalse(plan.is_completed)

        # PYTHONHASHSEED 변경에도 샤드 ID와 질의 다이제스트가 완전 불변인지 확인
        inline_hash_check = (
            "import json\n"
            "from dq_embedder.data import MiraclRecord\n"
            "from dq_embedder.teacher_extract import plan_extraction_shards\n"
            "recs = [MiraclRecord(f'ko_{i}', 'ko', f'q{i}', ('d0',), (), {'d0': 't'}) for i in range(6)]\n"
            "plans = plan_extraction_shards(recs, shard_size=2, num_shards=3)\n"
            "print(json.dumps([(p.shard_id, p.query_ids_sha256) for p in plans]))\n"
        )

        def _run_plan_with_seed(seed_str: str) -> list[list[str]]:
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed_str
            env["PYTHONPATH"] = str(SRC_DIR)
            out = subprocess.run(
                [sys.executable, "-c", inline_hash_check],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return list(json.loads(out.stdout.strip()))

        self.assertEqual(_run_plan_with_seed("1"), _run_plan_with_seed("314159265"))

        # 완료된 샤드(매니페스트 + .safetensors 체크섬 일치) 자동 스킵 및 손상 시 재추출 판정 확인
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            shards_dir = Path(tmp_dir_str) / "shards"
            shards_dir.mkdir(parents=True)

            initial_plans = plan_extraction_shards(
                records[:4],
                shard_size=2,
                num_shards=2,
                shards_dir=shards_dir,
            )
            first_shard = initial_plans[0]
            assert first_shard.manifest_jsonl_path is not None
            assert first_shard.safetensors_path is not None

            manifest_lines = [
                json.dumps({"query_id": rec.query_id, "lang": rec.lang}) + "\n"
                for rec in first_shard.records
            ]
            first_shard.manifest_jsonl_path.write_text("".join(manifest_lines), encoding="utf-8")
            _write_fake_safetensors_binary(first_shard.safetensors_path, len(first_shard.records))

            m_sha, m_bytes, _ = compute_manifest_jsonl_digest(first_shard.manifest_jsonl_path)
            t_sha, t_bytes = compute_binary_file_digest(first_shard.safetensors_path)

            save_json_atomic(
                {
                    "schema_version": "0.1.0-phase1b",
                    "shards": {
                        first_shard.shard_id: {
                            "shard_id": first_shard.shard_id,
                            "lang": first_shard.lang,
                            "record_count": len(first_shard.records),
                            "query_ids_sha256": first_shard.query_ids_sha256,
                            "manifest_bytes": m_bytes,
                            "manifest_sha256": m_sha,
                            "safetensors_bytes": t_bytes,
                            "safetensors_sha256": t_sha,
                        }
                    },
                },
                shards_dir / "extract_manifest.json",
            )

            resumed_plans = plan_extraction_shards(
                records[:4],
                shard_size=2,
                num_shards=2,
                shards_dir=shards_dir,
            )
            by_id = {plan.shard_id: plan for plan in resumed_plans}
            self.assertTrue(by_id[first_shard.shard_id].is_completed)
            for other_id, other_plan in by_id.items():
                if other_id != first_shard.shard_id:
                    self.assertFalse(other_plan.is_completed)

            # .safetensors 파일이 변조되면 스킵하지 않고 미완료(is_completed=False)로 전환되어야 한다.
            corrupted_bytes = first_shard.safetensors_path.read_bytes()[:-1] + b"\xff"
            first_shard.safetensors_path.write_bytes(corrupted_bytes)
            rechecked = plan_extraction_shards(
                records[:4],
                shard_size=2,
                num_shards=2,
                shards_dir=shards_dir,
            )
            self.assertFalse({p.shard_id: p for p in rechecked}[first_shard.shard_id].is_completed)

    def test_extrapolate_extraction_budget_and_train_only_sampling(self) -> None:
        metrics = DryRunMetrics(
            measured_queries=100,
            measured_passages=980,
            pass1_elapsed_sec=10.0,
            pass2_elapsed_sec=40.0,
            measured_shard_bytes=5 * 1024 * 1024,
            pass1_peak_vram_mb=2400.0,
            pass2_peak_vram_mb=10500.0,
            total_vram_mb=15360.0,
        )
        estimate = extrapolate_extraction_budget(metrics, total_queries=5657)
        self.assertAlmostEqual(estimate.scale_factor, 56.57)
        self.assertAlmostEqual(estimate.pass1_queries_per_sec, 10.0)
        self.assertAlmostEqual(estimate.pass2_queries_per_sec, 2.5)
        self.assertAlmostEqual(estimate.combined_queries_per_sec, 2.0)
        self.assertAlmostEqual(estimate.estimated_total_sec, 50.0 * 56.57)
        self.assertEqual(estimate.estimated_total_shard_bytes, int(5 * 1024 * 1024 * 56.57) + 1)
        self.assertTrue(estimate.has_safe_vram_headroom)
        assert estimate.vram_headroom_ratio is not None
        self.assertGreater(estimate.vram_headroom_ratio, 0.30)

        tight_vram_est = extrapolate_extraction_budget(
            {
                "measured_queries": 100,
                "measured_passages": 1000,
                "pass1_elapsed_sec": 8.0,
                "pass2_elapsed_sec": 32.0,
                "measured_shard_bytes": 4_000_000,
                "pass1_peak_vram_mb": 3000.0,
                "pass2_peak_vram_mb": 14500.0,
                "total_vram_mb": 15360.0,
            },
            total_queries=5657,
        )
        self.assertFalse(tight_vram_est.has_safe_vram_headroom)

        # train 스플릿만 읽고 dev는 건드리지 않으며 드라이런 라운드로빈 샘플링이 동작하는지 검증
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            prep_dir = Path(tmp_dir_str) / "prep"
            prep_dir.mkdir(parents=True)
            for lang, count in (("ko", 3), ("ja", 4), ("zh", 2)):
                rows = [
                    json.dumps(
                        {
                            "dataset": "miracl",
                            "lang": lang,
                            "query_id": f"{lang}_tr_{idx}",
                            "query_text": f"{lang} query {idx}",
                            "positive_doc_ids": ["p0"],
                            "negative_doc_ids": [],
                            "documents": {"p0": "passage"},
                        }
                    )
                    for idx in range(count)
                ]
                (prep_dir / f"train_{lang}.jsonl").write_text(
                    "\n".join(rows) + "\n",
                    encoding="utf-8",
                )
            # dev 파일에 손상 데이터를 넣어도 train 전용 추출 로더는 절대 읽지 않아야 한다.
            (prep_dir / "dev_ko.jsonl").write_text("{corrupt_dev_should_be_ignored\n", encoding="utf-8")

            base_cfg = load_phase1_config(PHASE1_CJK_CONFIG_PATH)
            local_cfg = replace(
                base_cfg,
                paths=replace(base_cfg.paths, prepared_dir=str(prep_dir)),
            )
            sampled, full_count = load_extraction_records(local_cfg, max_queries=5)
            self.assertEqual(full_count, 9)
            self.assertEqual(len(sampled), 5)
            self.assertEqual([rec.lang for rec in sampled[:3]], ["ko", "ja", "zh"])

    def test_preserve_cjk_shards_incrementally_and_block_heldout_languages(self) -> None:
        cjk_records = [
            MiraclRecord(f"{lang}_{i}", lang, f"{lang} q{i}", ("d0",), (), {"d0": "doc"})
            for lang in ("ko", "ja", "zh")
            for i in range(5)
        ]
        new_lang_records = [
            MiraclRecord(f"{lang}_{i}", lang, f"{lang} q{i}", ("d0",), (), {"d0": "doc"})
            for lang in ("ar", "en", "sw")
            for i in range(4)
        ]

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            shards_dir = Path(tmp_dir_str) / "shards"
            shards_dir.mkdir(parents=True)

            # 1) Phase 1-B CJK 단독 계획 및 샤드 파일·extract_manifest.json 기록
            cjk_plans = plan_extraction_shards(
                cjk_records,
                shard_size=256,
                num_shards=16,
                shards_dir=shards_dir,
            )
            cjk_manifest_shards: dict[str, dict[str, object]] = {}
            for plan in cjk_plans:
                assert plan.manifest_jsonl_path is not None
                assert plan.safetensors_path is not None
                manifest_lines = [
                    json.dumps({"query_id": rec.query_id, "lang": rec.lang}) + "\n"
                    for rec in plan.records
                ]
                plan.manifest_jsonl_path.write_text("".join(manifest_lines), encoding="utf-8")
                _write_fake_safetensors_binary(plan.safetensors_path, len(plan.records))
                m_sha, m_bytes, _ = compute_manifest_jsonl_digest(plan.manifest_jsonl_path)
                t_sha, t_bytes = compute_binary_file_digest(plan.safetensors_path)
                cjk_manifest_shards[plan.shard_id] = {
                    "shard_id": plan.shard_id,
                    "lang": plan.lang,
                    "record_count": len(plan.records),
                    "query_ids_sha256": plan.query_ids_sha256,
                    "manifest_bytes": m_bytes,
                    "manifest_sha256": m_sha,
                    "safetensors_bytes": t_bytes,
                    "safetensors_sha256": t_sha,
                }

            save_json_atomic(
                {"schema_version": "0.1.0-phase1b", "shards": cjk_manifest_shards},
                shards_dir / "extract_manifest.json",
            )

            # 2) 다국어 확장 시 기존 CJK 샤드 ID·query_ids_sha256이 100% 호환·스킵되고 신규 언어만 pending인지 검증
            phase2_plans = plan_extraction_shards(
                [*new_lang_records, *cjk_records],
                shard_size=256,
                num_shards=16,
                shards_dir=shards_dir,
                heldout_eval_languages=("de", "yo"),
            )
            cjk_in_p2 = [p for p in phase2_plans if p.lang in {"ko", "ja", "zh"}]
            new_in_p2 = [p for p in phase2_plans if p.lang in {"ar", "en", "sw"}]

            self.assertEqual(
                [(p.shard_id, p.query_ids_sha256) for p in cjk_in_p2],
                [(p.shard_id, p.query_ids_sha256) for p in cjk_plans],
            )
            self.assertTrue(all(p.is_completed for p in cjk_in_p2))
            self.assertTrue(all(not p.is_completed for p in new_in_p2))

            # 3) 봉인 언어(de, yo)가 샤드 계획 또는 추출 로더에 유입될 경우 즉시 Fail-Loud 차단 검증
            for forbidden_lang in ("de", "yo"):
                leaked_record = MiraclRecord(
                    f"{forbidden_lang}_0",
                    forbidden_lang,
                    "sealed dev query",
                    ("d0",),
                    (),
                    {"d0": "doc"},
                )
                with self.assertRaisesRegex(ValueError, "Heldout evaluation-only language"):
                    plan_extraction_shards(
                        [*cjk_records, leaked_record],
                        shard_size=256,
                        num_shards=16,
                        heldout_eval_languages=("de", "yo"),
                    )

            base_cfg = load_phase1_config(PHASE1_CJK_CONFIG_PATH)
            bad_cfg = replace(
                base_cfg,
                data=replace(
                    base_cfg.data,
                    languages=("ko", "de"),
                    heldout_eval_languages=("de", "yo"),
                ),
            )
            with self.assertRaisesRegex(ValueError, "Heldout evaluation-only"):
                load_extraction_records(bad_cfg)


if __name__ == "__main__":
    unittest.main()
