"""표준 라이브러리 전용 MIRACL 사전 Prep, 스트리밍 로더, 단일 언어 배치, SHA-256 샤딩 테스트."""

from __future__ import annotations

from collections.abc import Iterator
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dq_embedder.data import (
    MiraclRecord,
    SingleLangBatch,
    compute_deterministic_shard_index,
    compute_multinomial_language_weights,
    is_monolingual_batch,
    iter_miracl_records,
    iter_single_lang_batches,
    prepare_miracl_jsonl_atomic,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"


class MiraclDataStdlibTests(unittest.TestCase):
    def _write_dummy_miracl_files(
        self,
        base_dir: Path,
        *,
        corrupt_corpus_lines: int = 0,
    ) -> tuple[Path, Path, Path]:
        topics_path = base_dir / "topics.ko.tsv"
        qrels_path = base_dir / "qrels.ko.tsv"
        corpus_gz_path = base_dir / "corpus.ko.jsonl.gz"

        topics_path.write_text(
            "q1\t한국의 수도는 어디인가?\nq2\t한글을 창제한 왕은 누구인가?\n",
            encoding="utf-8",
        )
        qrels_path.write_text(
            "q1 Q0 doc_pos_1 1\n"
            "q1 Q0 doc_neg_1 0\n"
            "q2 Q0 doc_pos_2 1\n",
            encoding="utf-8",
        )

        corpus_rows = [
            json.dumps({"docid": "doc_pos_1", "title": "서울", "text": "대한민국의 수도는 서울이다."}, ensure_ascii=False),
            json.dumps({"docid": "doc_neg_1", "title": "부산", "text": "부산은 항구 도시이다."}, ensure_ascii=False),
            json.dumps({"docid": "doc_unreferenced", "title": "제주", "text": "이 문서는 필터링되어야 한다."}, ensure_ascii=False),
            json.dumps({"docid": "doc_pos_2", "title": "세종대왕", "text": "훈민정음을 창제하였다."}, ensure_ascii=False),
        ]
        for idx in range(corrupt_corpus_lines):
            corpus_rows.append(f"{{corrupt_json_line_{idx}")

        with gzip.open(corpus_gz_path, mode="wt", encoding="utf-8") as gz_stream:
            for row in corpus_rows:
                gz_stream.write(row + "\n")

        return topics_path, qrels_path, corpus_gz_path

    def test_prepare_miracl_streaming_filter_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_dir = Path(temp_dir_str)
            topics_path, qrels_path, corpus_gz_path = self._write_dummy_miracl_files(temp_dir)
            output_jsonl = temp_dir / "prepared_ko.jsonl"

            stats = prepare_miracl_jsonl_atomic(
                lang="ko",
                topics_paths=[topics_path],
                qrels_paths=[qrels_path],
                corpus_paths=[corpus_gz_path],
                output_jsonl_path=output_jsonl,
            )
            self.assertEqual(stats.total_corpus_rows, 4)
            self.assertEqual(stats.skipped_corpus_rows, 0)
            self.assertEqual(stats.matched_doc_count, 3)
            self.assertEqual(stats.written_query_count, 2)

            record_stream = iter_miracl_records(output_jsonl)
            self.assertIsInstance(record_stream, Iterator)
            records = list(record_stream)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0].query_id, "q1")
            self.assertEqual(records[0].positive_doc_ids, ("doc_pos_1",))
            self.assertEqual(records[0].negative_doc_ids, ("doc_neg_1",))
            self.assertNotIn("doc_unreferenced", records[0].documents)
            self.assertNotIn("doc_unreferenced", records[1].documents)

    def test_enforce_monolingual_batches(self) -> None:
        ko_records = [
            MiraclRecord("ko_1", "ko", "질문 1", ("d1",), (), {"d1": "문서 1"}),
            MiraclRecord("ko_2", "ko", "질문 2", ("d2",), (), {"d2": "문서 2"}),
            MiraclRecord("ko_3", "ko", "질문 3", ("d3",), (), {"d3": "문서 3"}),
        ]
        en_records = [
            MiraclRecord("en_1", "en", "Query 1", ("e1",), (), {"e1": "Doc 1"}),
            MiraclRecord("en_2", "en", "Query 2", ("e2",), (), {"e2": "Doc 2"}),
        ]

        batches = list(
            iter_single_lang_batches(
                {"ko": ko_records, "en": en_records},
                batch_size=2,
                language_record_counts={"ko": 9, "en": 4},
                alpha=0.5,
                seed=7,
            )
        )
        self.assertEqual(sum(len(batch.records) for batch in batches), 5)
        for batch in batches:
            self.assertTrue(is_monolingual_batch(batch))
            self.assertEqual({rec.lang for rec in batch.records}, {batch.lang})

        with self.assertRaisesRegex(ValueError, "Cross-language contamination"):
            SingleLangBatch(lang="ko", records=(ko_records[0], en_records[0]))

        contaminated_stream = [ko_records[0], en_records[0]]
        with self.assertRaisesRegex(ValueError, "mismatched lang"):
            list(iter_single_lang_batches({"ko": contaminated_stream}, batch_size=2))

    def test_compute_multinomial_alpha_half_weights(self) -> None:
        weights = compute_multinomial_language_weights({"en": 100, "yo": 25}, alpha=0.5)
        self.assertAlmostEqual(weights["en"], 10.0 / 15.0)
        self.assertAlmostEqual(weights["yo"], 5.0 / 15.0)

    def test_preserve_sha256_sharding_across_pythonhashseed(self) -> None:
        inline_script = (
            "import json\n"
            "from dq_embedder.data import compute_deterministic_shard_index\n"
            "items = [compute_deterministic_shard_index(lang, f'q_{i}', 16) "
            "for lang in ('ko', 'en', 'ar', 'ja') for i in range(5)]\n"
            "print(json.dumps(items))\n"
        )

        def run_with_hash_seed(seed_value: str) -> list[int]:
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed_value
            env["PYTHONPATH"] = str(SRC_DIR)
            completed = subprocess.run(
                [sys.executable, "-c", inline_script],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return list(json.loads(completed.stdout.strip()))

        shards_seed_a = run_with_hash_seed("1")
        shards_seed_b = run_with_hash_seed("4294967291")
        self.assertEqual(shards_seed_a, shards_seed_b)
        self.assertTrue(all(0 <= idx < 16 for idx in shards_seed_a))

    def test_fail_loud_when_corrupt_rows_exceed_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_dir = Path(temp_dir_str)
            topics_path, qrels_path, corpus_gz_path = self._write_dummy_miracl_files(
                temp_dir,
                corrupt_corpus_lines=2,
            )
            output_jsonl = temp_dir / "should_not_exist.jsonl"

            with self.assertRaisesRegex(ValueError, "Corrupt row ratio"):
                prepare_miracl_jsonl_atomic(
                    lang="ko",
                    topics_paths=[topics_path],
                    qrels_paths=[qrels_path],
                    corpus_paths=[corpus_gz_path],
                    output_jsonl_path=output_jsonl,
                    max_corrupt_row_ratio=0.05,
                )
            self.assertFalse(output_jsonl.exists())

            # 높은 임계치로 생성한 뒤 JSONL 로더의 손상 행 및 비허용 데이터셋 차단 검증
            stats = prepare_miracl_jsonl_atomic(
                lang="ko",
                topics_paths=[topics_path],
                qrels_paths=[qrels_path],
                corpus_paths=[corpus_gz_path],
                output_jsonl_path=output_jsonl,
                max_corrupt_row_ratio=0.50,
            )
            self.assertEqual(stats.skipped_corpus_rows, 2)

            corrupted_normalized = temp_dir / "corrupted_norm.jsonl"
            valid_content = output_jsonl.read_text(encoding="utf-8")
            corrupted_normalized.write_text(valid_content + "{bad_json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Corrupt row ratio"):
                list(iter_miracl_records(corrupted_normalized, max_corrupt_row_ratio=0.01))

            forbidden_jsonl = temp_dir / "forbidden.jsonl"
            forbidden_jsonl.write_text(
                json.dumps({
                    "dataset": "mmarco",
                    "lang": "en",
                    "query_id": "q1",
                    "query_text": "forbidden",
                    "positive_doc_ids": ["d1"],
                    "negative_doc_ids": [],
                    "documents": {"d1": "text"},
                })
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "disallowed dataset"):
                list(iter_miracl_records(forbidden_jsonl, max_corrupt_row_ratio=0.90))


if __name__ == "__main__":
    unittest.main()
