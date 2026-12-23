"""표준 라이브러리 전용 MIRACL CJK 원격 탐색·다중 분할 스트리밍 Prep·재개·재시도 테스트 (네트워크 0회)."""

from __future__ import annotations

import copy
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dq_embedder.config import Phase1Config, load_phase1_config
from dq_embedder.data import iter_miracl_records
from dq_embedder.miracl_fetch import (
    compute_jsonl_file_digest,
    discover_miracl_corpus_files,
    discover_miracl_split_files,
    download_file_with_retry,
    load_prep_manifest,
    run_miracl_prep,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
PHASE1_CJK_CONFIG_PATH: Path = REPO_ROOT / "configs" / "phase1_cjk.toml"


class MiraclFetchStdlibTests(unittest.TestCase):
    def _make_ko_test_config(
        self,
        *,
        prepared_dir: Path,
        tmp_dir: Path,
        max_retries: int = 3,
        initial_backoff_sec: float = 0.25,
        max_missing_doc_ratio: float = 0.01,
        cleanup_raw_corpus_after_filter: bool = True,
    ) -> Phase1Config:
        base_cfg = load_phase1_config(PHASE1_CJK_CONFIG_PATH)
        return replace(
            base_cfg,
            data=replace(base_cfg.data, languages=("ko",)),
            paths=replace(
                base_cfg.paths,
                prepared_dir=str(prepared_dir),
                shards_dir=str(prepared_dir.parent / "shards"),
                checkpoints_dir=str(prepared_dir.parent / "checkpoints"),
                tmp_dir=str(tmp_dir),
            ),
            storage=replace(
                base_cfg.storage,
                drive_root=str(prepared_dir.parent),
                logs_dir=str(prepared_dir.parent / "logs"),
            ),
            miracl_prep=replace(
                base_cfg.miracl_prep,
                download_max_retries=max_retries,
                retry_initial_backoff_sec=initial_backoff_sec,
                max_missing_doc_ratio=max_missing_doc_ratio,
                cleanup_raw_corpus_after_filter=cleanup_raw_corpus_after_filter,
            ),
        )

    def _build_fake_remote_fixture(
        self,
        source_dir: Path,
        *,
        omit_doc_ids: frozenset[str] = frozenset(),
    ) -> tuple[dict[str, list[str]], dict[tuple[str, str], Path]]:
        """`miracl/miracl` 및 `miracl/miracl-corpus` 원격 파일 트리를 로컬 픽스처로 모사한다."""
        remote_tree: dict[tuple[str, str], Path] = {}

        train_topics = source_dir / "topics.miracl-v1.0-ko-train.tsv"
        train_topics.write_text(
            "ko_tr_1\t대한민국의 수도는 어디인가?\n"
            "ko_tr_2\t훈민정음을 창제한 인물은?\n",
            encoding="utf-8",
        )
        train_qrels = source_dir / "qrels.miracl-v1.0-ko-train.tsv"
        train_qrels.write_text(
            "ko_tr_1\t0\t100#0\t1\n"
            "ko_tr_1\t0\t100#1\t0\n"
            "ko_tr_2\t0\t200#0\t1\n",
            encoding="utf-8",
        )

        dev_topics = source_dir / "topics.miracl-v1.0-ko-dev.tsv"
        dev_topics.write_text(
            "ko_dev_1\t제주도에서 가장 높은 산은?\n",
            encoding="utf-8",
        )
        dev_qrels = source_dir / "qrels.miracl-v1.0-ko-dev.tsv"
        dev_qrels.write_text(
            "ko_dev_1\t0\t300#0\t1\n"
            "ko_dev_1\t0\t100#1\t0\n",
            encoding="utf-8",
        )

        shard_0_rows = [
            {"docid": "100#0", "title": "서울특별시", "text": "대한민국의 수도이다."},
            {"docid": "999#0", "title": "미참조 문서 A", "text": "필터링에서 제외되어야 한다."},
            {"docid": "100#1", "title": "부산광역시", "text": "대한민국 남동부의 항구 도시이다."},
        ]
        shard_1_rows = [
            {"docid": "200#0", "title": "세종", "text": "조선 제4대 국왕으로 훈민정음을 창제하였다."},
            {"docid": "999#1", "title": "미참조 문서 B", "text": "메모리에 남지 않아야 한다."},
            {"docid": "300#0", "title": "한라산", "text": "제주도 중앙에 솟은 남한 최고봉이다."},
        ]

        shard_0_gz = source_dir / "docs-0.jsonl.gz"
        with gzip.open(shard_0_gz, mode="wt", encoding="utf-8") as stream_0:
            for row in shard_0_rows:
                if row["docid"] not in omit_doc_ids:
                    stream_0.write(json.dumps(row, ensure_ascii=False) + "\n")

        shard_1_gz = source_dir / "docs-1.jsonl.gz"
        with gzip.open(shard_1_gz, mode="wt", encoding="utf-8") as stream_1:
            for row in shard_1_rows:
                if row["docid"] not in omit_doc_ids:
                    stream_1.write(json.dumps(row, ensure_ascii=False) + "\n")

        queries_repo = "miracl/miracl"
        corpus_repo = "miracl/miracl-corpus"

        remote_tree[(queries_repo, "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-train.tsv")] = (
            train_topics
        )
        remote_tree[(queries_repo, "miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-train.tsv")] = (
            train_qrels
        )
        remote_tree[(queries_repo, "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-dev.tsv")] = (
            dev_topics
        )
        remote_tree[(queries_repo, "miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-dev.tsv")] = (
            dev_qrels
        )
        remote_tree[(corpus_repo, "miracl-corpus-v1.0-ko/docs-0.jsonl.gz")] = shard_0_gz
        remote_tree[(corpus_repo, "miracl-corpus-v1.0-ko/docs-1.jsonl.gz")] = shard_1_gz

        repo_listings = {
            queries_repo: [
                "README.md",
                "miracl.py",
                "miracl-v1.0-ja/topics/topics.miracl-v1.0-ja-train.tsv",
                "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-test-a.tsv",
                "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-train.tsv",
                "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-dev.tsv",
                "miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-train.tsv",
                "miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-dev.tsv",
            ],
            corpus_repo: [
                "README.md",
                "miracl-corpus.py",
                "miracl-v1.0-ko/docs-99.jsonl.gz",
                "miracl-corpus-v1.0-ja/docs-0.jsonl.gz",
                "miracl-corpus-v1.0-ko/docs-1.jsonl.gz",
                "miracl-corpus-v1.0-ko/docs-0.jsonl.gz",
            ],
        }
        return repo_listings, remote_tree

    def test_import_boundary_excludes_external_packages(self) -> None:
        inline_check = (
            "import json, sys\n"
            "import dq_embedder.miracl_fetch\n"
            "leaked = [name for name in ('huggingface_hub', 'torch', 'safetensors', 'transformers') "
            "if name in sys.modules]\n"
            "print(json.dumps(leaked))\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        completed = subprocess.run(
            [sys.executable, "-c", inline_check],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(completed.stdout.strip()), [])

    def test_discover_miracl_files_and_raise_when_unmatched(self) -> None:
        sample_queries_files = [
            "miracl.py",
            "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-train.tsv",
            "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-dev.tsv",
            "miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-test-a.tsv",
            "miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-train.tsv",
            "miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-dev.trec",
        ]
        train_files = discover_miracl_split_files(sample_queries_files, lang="ko", split="train")
        self.assertEqual(
            train_files.topics_files,
            ("miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-train.tsv",),
        )
        self.assertEqual(
            train_files.qrels_files,
            ("miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-train.tsv",),
        )

        dev_files = discover_miracl_split_files(sample_queries_files, lang="ko", split="dev")
        self.assertEqual(
            dev_files.qrels_files,
            ("miracl-v1.0-ko/qrels/qrels.miracl-v1.0-ko-dev.trec",),
        )

        # test 스플릿 검색 시 test-a 파일이 잘못 매칭되면 안 된다.
        with self.assertRaises(FileNotFoundError):
            discover_miracl_split_files(sample_queries_files, lang="ko", split="test")

        # 매칭되는 언어가 없을 때 즉시 FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            discover_miracl_split_files(sample_queries_files, lang="zh", split="train")

        # qrels가 누락된 경우 즉시 FileNotFoundError
        only_topics = ["miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-train.tsv"]
        with self.assertRaises(FileNotFoundError):
            discover_miracl_split_files(only_topics, lang="ko", split="train")

        sample_corpus_files = [
            "miracl-v1.0-ko/docs-0.jsonl.gz",
            "miracl-corpus-v1.0-ko/docs-10.jsonl.gz",
            "miracl-corpus-v1.0-ko/docs-1.jsonl.gz",
            "miracl-corpus-v1.0-ko/docs-0.jsonl.gz",
            "miracl-corpus-v1.0-ja/docs-0.jsonl.gz",
        ]
        ordered_shards = discover_miracl_corpus_files(sample_corpus_files, lang="ko")
        self.assertEqual(
            ordered_shards,
            (
                "miracl-corpus-v1.0-ko/docs-0.jsonl.gz",
                "miracl-corpus-v1.0-ko/docs-1.jsonl.gz",
                "miracl-corpus-v1.0-ko/docs-10.jsonl.gz",
            ),
        )
        # 잘못된 접두사(miracl-v1.0-{lang}/docs-*.jsonl.gz)만 존재할 때는 매칭되지 않고 즉시 FileNotFoundError가 발생해야 한다.
        wrong_prefix_corpus_files = [
            "miracl-v1.0-ko/docs-0.jsonl.gz",
            "miracl-v1.0-ko/docs-1.jsonl.gz",
        ]
        with self.assertRaisesRegex(
            FileNotFoundError,
            r"miracl-corpus-v1\.0-ko/docs-\*\.jsonl\.gz",
        ):
            discover_miracl_corpus_files(wrong_prefix_corpus_files, lang="ko")

        with self.assertRaises(FileNotFoundError):
            discover_miracl_corpus_files(sample_corpus_files, lang="zh")

    def test_multi_part_streaming_filter_atomic_outputs_and_raw_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_root_str:
            temp_root = Path(temp_root_str)
            remote_src = temp_root / "remote_hub"
            remote_src.mkdir()
            prepared_dir = temp_root / "drive" / "data" / "miracl_prep"
            local_tmp = temp_root / "local_tmp"

            repo_listings, remote_tree = self._build_fake_remote_fixture(remote_src)
            cfg = self._make_ko_test_config(prepared_dir=prepared_dir, tmp_dir=local_tmp)

            concurrent_raw_corpus_counts: list[int] = []
            downloaded_corpus_sequence: list[str] = []

            def fake_list_files(repo_id: str) -> list[str]:
                return list(repo_listings[repo_id])

            def fake_download(repo_id: str, remote_filename: str, target_dir: Path) -> Path:
                source_file = remote_tree[(repo_id, remote_filename)]
                target_dir.mkdir(parents=True, exist_ok=True)
                dest_file = target_dir / Path(remote_filename).name
                dest_file.write_bytes(source_file.read_bytes())
                if repo_id == "miracl/miracl-corpus":
                    downloaded_corpus_sequence.append(remote_filename)
                    active_gz = list(local_tmp.rglob("docs-*.jsonl.gz"))
                    concurrent_raw_corpus_counts.append(len(active_gz))
                return dest_file

            summary = run_miracl_prep(
                cfg,
                list_files_fn=fake_list_files,
                download_file_fn=fake_download,
                sleep_fn=lambda _sec: None,
            )

            # docs-0 처리 및 삭제가 끝난 뒤 docs-1이 내려받아지므로 동시 상주 코퍼스 파일은 항상 1개여야 한다.
            self.assertEqual(
                downloaded_corpus_sequence,
                [
                    "miracl-corpus-v1.0-ko/docs-0.jsonl.gz",
                    "miracl-corpus-v1.0-ko/docs-1.jsonl.gz",
                ],
            )
            self.assertEqual(concurrent_raw_corpus_counts, [1, 1])
            self.assertEqual(list(local_tmp.rglob("docs-*.jsonl.gz")), [])
            self.assertFalse(local_tmp.exists())

            train_path = prepared_dir / "train_ko.jsonl"
            dev_path = prepared_dir / "dev_ko.jsonl"
            manifest_path = prepared_dir / "prep_manifest.json"
            self.assertTrue(train_path.is_file())
            self.assertTrue(dev_path.is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(summary.manifest_path, manifest_path)

            # 임시 스테이징 파일이 출력 디렉토리에 남지 않았는지 확인
            self.assertEqual(
                sorted(item.name for item in prepared_dir.iterdir()),
                ["dev_ko.jsonl", "prep_manifest.json", "train_ko.jsonl"],
            )

            train_records = list(iter_miracl_records(train_path))
            dev_records = list(iter_miracl_records(dev_path))
            self.assertEqual(len(train_records), 2)
            self.assertEqual(len(dev_records), 1)
            self.assertEqual(train_records[0].query, "대한민국의 수도는 어디인가?")
            self.assertEqual(len(train_records[0].positive_passages), 1)
            self.assertEqual(len(train_records[0].negative_passages), 1)
            self.assertNotIn("999#0", train_records[0].documents)
            self.assertNotIn("999#1", dev_records[0].documents)

            manifest = load_prep_manifest(manifest_path)
            entries = manifest["entries"]
            assert isinstance(entries, dict)
            ko_entries = entries["ko"]
            assert isinstance(ko_entries, dict)

            train_entry = ko_entries["train"]
            dev_entry = ko_entries["dev"]
            assert isinstance(train_entry, dict)
            assert isinstance(dev_entry, dict)

            train_sha, train_bytes, train_lines = compute_jsonl_file_digest(train_path)
            self.assertEqual(train_entry["query_count"], 2)
            self.assertEqual(train_entry["positive_passage_count"], 2)
            self.assertEqual(train_entry["negative_passage_count"], 1)
            self.assertEqual(train_entry["missing_doc_count"], 0)
            self.assertEqual(train_entry["file_size_bytes"], train_bytes)
            self.assertEqual(train_entry["sha256"], train_sha)
            self.assertEqual(train_lines, 2)

            dev_sha, dev_bytes, dev_lines = compute_jsonl_file_digest(dev_path)
            self.assertEqual(dev_entry["query_count"], 1)
            self.assertEqual(dev_entry["positive_passage_count"], 1)
            self.assertEqual(dev_entry["negative_passage_count"], 1)
            self.assertEqual(dev_entry["missing_doc_count"], 0)
            self.assertEqual(dev_entry["file_size_bytes"], dev_bytes)
            self.assertEqual(dev_entry["sha256"], dev_sha)
            self.assertEqual(dev_lines, 1)

    def test_skip_completed_splits_on_rerun_and_recover_corrupted_split(self) -> None:
        with tempfile.TemporaryDirectory() as temp_root_str:
            temp_root = Path(temp_root_str)
            remote_src = temp_root / "remote_hub"
            remote_src.mkdir()
            prepared_dir = temp_root / "drive" / "data" / "miracl_prep"
            local_tmp = temp_root / "local_tmp"

            repo_listings, remote_tree = self._build_fake_remote_fixture(remote_src)
            cfg = self._make_ko_test_config(prepared_dir=prepared_dir, tmp_dir=local_tmp)

            def fake_list_files(repo_id: str) -> list[str]:
                return list(repo_listings[repo_id])

            def fake_download(repo_id: str, remote_filename: str, target_dir: Path) -> Path:
                source_file = remote_tree[(repo_id, remote_filename)]
                target_dir.mkdir(parents=True, exist_ok=True)
                dest_file = target_dir / Path(remote_filename).name
                dest_file.write_bytes(source_file.read_bytes())
                return dest_file

            first_run = run_miracl_prep(
                cfg,
                list_files_fn=fake_list_files,
                download_file_fn=fake_download,
                sleep_fn=lambda _sec: None,
            )
            self.assertTrue(all(not item.is_skipped for item in first_run.split_summaries))

            # 이미 완료되어 체크섬이 유효하면 원격 조회·다운로드 콜백이 단 한 번도 호출되지 않고 스킵된다.
            def forbidden_lister(_repo_id: str) -> list[str]:
                raise AssertionError("list_files_fn should not be called when all splits are valid")

            def forbidden_downloader(_repo: str, _file: str, _dir: Path) -> Path:
                raise AssertionError("download_file_fn should not be called when all splits are valid")

            second_run = run_miracl_prep(
                cfg,
                list_files_fn=forbidden_lister,
                download_file_fn=forbidden_downloader,
                sleep_fn=lambda _sec: None,
            )
            self.assertTrue(all(item.is_skipped for item in second_run.split_summaries))

            # dev_ko.jsonl만 손상되었을 때 train은 스킵하고 dev만 재작성하는지 확인한다.
            (prepared_dir / "dev_ko.jsonl").write_text("corrupted_partial_line\n", encoding="utf-8")
            partial_run = run_miracl_prep(
                cfg,
                list_files_fn=fake_list_files,
                download_file_fn=fake_download,
                sleep_fn=lambda _sec: None,
            )
            by_split = {item.split: item for item in partial_run.split_summaries}
            self.assertTrue(by_split["train"].is_skipped)
            self.assertFalse(by_split["dev"].is_skipped)
            self.assertEqual(by_split["dev"].query_count, 1)

    def test_retry_transient_download_errors_and_fail_loud_after_max_retries(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_dir = Path(temp_dir_str)
            source_file = temp_dir / "source.tsv"
            source_file.write_text("q1\t테스트 질의\n", encoding="utf-8")

            recorded_sleeps: list[float] = []
            call_counter = 0

            def flaky_succeed_on_third(repo_id: str, remote_name: str, target_dir: Path) -> Path:
                nonlocal call_counter
                call_counter += 1
                if call_counter <= 2:
                    raise ConnectionError(f"Transient HTTP 503 on {repo_id}/{remote_name}")
                target_dir.mkdir(parents=True, exist_ok=True)
                out = target_dir / "downloaded.tsv"
                out.write_bytes(source_file.read_bytes())
                return out

            resolved = download_file_with_retry(
                flaky_succeed_on_third,
                repo_id="miracl/miracl",
                remote_filename="miracl-v1.0-ko/topics/topics.miracl-v1.0-ko-train.tsv",
                target_dir=temp_dir / "staging_ok",
                max_retries=3,
                initial_backoff_sec=0.5,
                sleep_fn=recorded_sleeps.append,
            )
            self.assertTrue(resolved.is_file())
            self.assertEqual(call_counter, 3)
            self.assertEqual(recorded_sleeps, [0.5, 1.0])

            # 최대 재시도(3회 재시도 = 총 4회 시도) 초과 시 Fail-Loud 예외 전파 확인
            fail_sleeps: list[float] = []
            fail_calls = 0

            def always_failing_downloader(
                _repo_id: str,
                _remote_name: str,
                _target_dir: Path,
            ) -> Path:
                nonlocal fail_calls
                fail_calls += 1
                raise TimeoutError("Persistent gateway timeout")

            with self.assertRaisesRegex(TimeoutError, "Persistent gateway timeout"):
                download_file_with_retry(
                    always_failing_downloader,
                    repo_id="miracl/miracl-corpus",
                    remote_filename="miracl-corpus-v1.0-ko/docs-0.jsonl.gz",
                    target_dir=temp_dir / "staging_fail",
                    max_retries=3,
                    initial_backoff_sec=0.5,
                    sleep_fn=fail_sleeps.append,
                )
            self.assertEqual(fail_calls, 4)
            self.assertEqual(fail_sleeps, [0.5, 1.0, 2.0])

    def test_fail_loud_when_missing_doc_ratio_exceeds_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temp_root_str:
            temp_root = Path(temp_root_str)
            remote_src = temp_root / "remote_hub"
            remote_src.mkdir()
            prepared_dir = temp_root / "drive" / "data" / "miracl_prep"
            local_tmp = temp_root / "local_tmp"

            # 필수 문서 4개(100#0, 100#1, 200#0, 300#0) 중 200#0을 누락시켜 25% 누락 비율을 유도한다.
            repo_listings, remote_tree = self._build_fake_remote_fixture(
                remote_src,
                omit_doc_ids=frozenset({"200#0"}),
            )
            cfg = self._make_ko_test_config(
                prepared_dir=prepared_dir,
                tmp_dir=local_tmp,
                max_missing_doc_ratio=0.01,
            )

            def fake_list_files(repo_id: str) -> list[str]:
                return copy.deepcopy(repo_listings[repo_id])

            def fake_download(repo_id: str, remote_filename: str, target_dir: Path) -> Path:
                source_file = remote_tree[(repo_id, remote_filename)]
                target_dir.mkdir(parents=True, exist_ok=True)
                dest_file = target_dir / Path(remote_filename).name
                dest_file.write_bytes(source_file.read_bytes())
                return dest_file

            with self.assertRaisesRegex(ValueError, "Missing document ratio"):
                run_miracl_prep(
                    cfg,
                    list_files_fn=fake_list_files,
                    download_file_fn=fake_download,
                    sleep_fn=lambda _sec: None,
                )

            # 임계치 초과 실패 시 불완전한 JSONL이나 매니페스트가 커밋되지 않고 임시 코퍼스도 정리되어야 한다.
            self.assertFalse((prepared_dir / "train_ko.jsonl").exists())
            self.assertFalse((prepared_dir / "dev_ko.jsonl").exists())
            self.assertFalse((prepared_dir / "prep_manifest.json").exists())
            self.assertEqual(list(local_tmp.rglob("docs-*.jsonl.gz")), [])

    def test_dev_only_heldout_languages_and_incremental_per_language_atomic_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_root_str:
            temp_root = Path(temp_root_str)
            remote_src = temp_root / "remote_hub"
            remote_src.mkdir()
            prepared_dir = temp_root / "drive" / "data" / "miracl_prep"
            local_tmp = temp_root / "local_tmp"

            repo_listings, remote_tree = self._build_fake_remote_fixture(remote_src)
            queries_repo = "miracl/miracl"
            corpus_repo = "miracl/miracl-corpus"

            # 1) ar (train + dev), en (train + dev, 2개 분할), de/yo (train 없음, dev-only!) 픽스처 추가
            for lang in ("ar", "en"):
                tr_t = remote_src / f"topics.miracl-v1.0-{lang}-train.tsv"
                tr_t.write_text(f"{lang}_tr_1\t{lang} train query\n", encoding="utf-8")
                tr_q = remote_src / f"qrels.miracl-v1.0-{lang}-train.tsv"
                tr_q.write_text(f"{lang}_tr_1\t0\t{lang}_doc_1\t1\n", encoding="utf-8")
                dv_t = remote_src / f"topics.miracl-v1.0-{lang}-dev.tsv"
                dv_t.write_text(f"{lang}_dev_1\t{lang} dev query\n", encoding="utf-8")
                dv_q = remote_src / f"qrels.miracl-v1.0-{lang}-dev.tsv"
                dv_q.write_text(f"{lang}_dev_1\t0\t{lang}_doc_2\t1\n", encoding="utf-8")

                for split_name, t_file, q_file in (("train", tr_t, tr_q), ("dev", dv_t, dv_q)):
                    t_rel = f"miracl-v1.0-{lang}/topics/{t_file.name}"
                    q_rel = f"miracl-v1.0-{lang}/qrels/{q_file.name}"
                    repo_listings[queries_repo].extend([t_rel, q_rel])
                    remote_tree[(queries_repo, t_rel)] = t_file
                    remote_tree[(queries_repo, q_rel)] = q_file

                part0 = remote_src / f"{lang}_docs-0.jsonl.gz"
                with gzip.open(part0, mode="wt", encoding="utf-8") as gz0:
                    gz0.write(json.dumps({"docid": f"{lang}_doc_1", "title": "T1", "text": "B1"}) + "\n")
                part1 = remote_src / f"{lang}_docs-1.jsonl.gz"
                with gzip.open(part1, mode="wt", encoding="utf-8") as gz1:
                    gz1.write(json.dumps({"docid": f"{lang}_doc_2", "title": "T2", "text": "B2"}) + "\n")

                for p_idx, p_file in enumerate((part0, part1)):
                    c_rel = f"miracl-corpus-v1.0-{lang}/docs-{p_idx}.jsonl.gz"
                    repo_listings[corpus_repo].append(c_rel)
                    remote_tree[(corpus_repo, c_rel)] = p_file

            # de, yo는 MIRACL과 동일하게 train 없이 dev만 등록한다.
            for held_lang in ("de", "yo"):
                dv_t = remote_src / f"topics.miracl-v1.0-{held_lang}-dev.tsv"
                dv_t.write_text(f"{held_lang}_dev_1\t{held_lang} sealed dev query\n", encoding="utf-8")
                dv_q = remote_src / f"qrels.miracl-v1.0-{held_lang}-dev.tsv"
                dv_q.write_text(f"{held_lang}_dev_1\t0\t{held_lang}_doc_1\t1\n", encoding="utf-8")
                t_rel = f"miracl-v1.0-{held_lang}/topics/{dv_t.name}"
                q_rel = f"miracl-v1.0-{held_lang}/qrels/{dv_q.name}"
                repo_listings[queries_repo].extend([t_rel, q_rel])
                remote_tree[(queries_repo, t_rel)] = dv_t
                remote_tree[(queries_repo, q_rel)] = dv_q

                part0 = remote_src / f"{held_lang}_docs-0.jsonl.gz"
                with gzip.open(part0, mode="wt", encoding="utf-8") as gz0:
                    gz0.write(
                        json.dumps({"docid": f"{held_lang}_doc_1", "title": "HT", "text": "HB"}) + "\n"
                    )
                c_rel = f"miracl-corpus-v1.0-{held_lang}/docs-0.jsonl.gz"
                repo_listings[corpus_repo].append(c_rel)
                remote_tree[(corpus_repo, c_rel)] = part0

            # 2) 먼저 Phase 1(ko 단독)을 완료해 기존 CJK 산출물 상태를 만든다.
            ko_cfg = self._make_ko_test_config(prepared_dir=prepared_dir, tmp_dir=local_tmp)

            def fake_list_files(repo_id: str) -> list[str]:
                return list(repo_listings[repo_id])

            downloaded_log: list[str] = []
            fail_on_en_second_shard = True

            def flaky_en_download(repo_id: str, remote_filename: str, target_dir: Path) -> Path:
                if fail_on_en_second_shard and remote_filename == "miracl-corpus-v1.0-en/docs-1.jsonl.gz":
                    raise ConnectionError("Simulated Colab disconnect mid-way through en corpus")
                downloaded_log.append(remote_filename)
                source_file = remote_tree[(repo_id, remote_filename)]
                target_dir.mkdir(parents=True, exist_ok=True)
                dest_file = target_dir / Path(remote_filename).name
                dest_file.write_bytes(source_file.read_bytes())
                return dest_file

            run_miracl_prep(
                ko_cfg,
                list_files_fn=fake_list_files,
                download_file_fn=flaky_en_download,
                sleep_fn=lambda _sec: None,
                progress_fn=None,
            )
            downloaded_log.clear()

            # 3) Phase 2 확장 설정: languages=("ko", "ar", "en"), heldout_eval_languages=("de", "yo")
            phase2_cfg = replace(
                ko_cfg,
                data=replace(
                    ko_cfg.data,
                    languages=("ko", "ar", "en"),
                    heldout_eval_languages=("de", "yo"),
                ),
                miracl_prep=replace(ko_cfg.miracl_prep, download_max_retries=0),
            )
            progress_messages: list[str] = []
            with self.assertRaisesRegex(ConnectionError, "Simulated Colab disconnect"):
                run_miracl_prep(
                    phase2_cfg,
                    list_files_fn=fake_list_files,
                    download_file_fn=flaky_en_download,
                    sleep_fn=lambda _sec: None,
                    progress_fn=progress_messages.append,
                )

            # en 도중 세션이 끊겼더라도 기존 ko는 다운로드 0회로 스킵되었고, 직전 완료된 ar는 prep_manifest.json에 원자적 커밋되어 있어야 한다!
            self.assertFalse(any("ko" in item for item in downloaded_log))
            partial_manifest = load_prep_manifest(prepared_dir / "prep_manifest.json")
            partial_entries = partial_manifest["entries"]
            assert isinstance(partial_entries, dict)
            self.assertIn("ko", partial_entries)
            self.assertIn("ar", partial_entries)
            self.assertNotIn("en", partial_entries)
            self.assertTrue((prepared_dir / "train_ar.jsonl").is_file())
            self.assertTrue((prepared_dir / "dev_ar.jsonl").is_file())

            # 4) 재실행 시 ko와 ar 모두 자동 스킵되고 en(train+dev)과 de/yo(dev-only)만 완료된다.
            fail_on_en_second_shard = False
            downloaded_log.clear()
            progress_messages.clear()

            resumed_summary = run_miracl_prep(
                phase2_cfg,
                list_files_fn=fake_list_files,
                download_file_fn=flaky_en_download,
                sleep_fn=lambda _sec: None,
                progress_fn=progress_messages.append,
            )
            self.assertFalse(any("ko" in item or "ar" in item for item in downloaded_log))
            self.assertTrue(any("[en] part 2/2" in msg for msg in progress_messages))

            by_lang_split = {(item.lang, item.split): item for item in resumed_summary.split_summaries}
            self.assertTrue(by_lang_split[("ko", "train")].is_skipped)
            self.assertTrue(by_lang_split[("ko", "dev")].is_skipped)
            self.assertTrue(by_lang_split[("ar", "train")].is_skipped)
            self.assertTrue(by_lang_split[("ar", "dev")].is_skipped)
            self.assertFalse(by_lang_split[("en", "train")].is_skipped)
            self.assertFalse(by_lang_split[("en", "dev")].is_skipped)
            self.assertFalse(by_lang_split[("de", "dev")].is_skipped)
            self.assertFalse(by_lang_split[("yo", "dev")].is_skipped)
            self.assertNotIn(("de", "train"), by_lang_split)
            self.assertNotIn(("yo", "train"), by_lang_split)
            self.assertFalse((prepared_dir / "train_de.jsonl").exists())
            self.assertFalse((prepared_dir / "train_yo.jsonl").exists())
            self.assertTrue((prepared_dir / "dev_de.jsonl").is_file())
            self.assertTrue((prepared_dir / "dev_yo.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
