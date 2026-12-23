"""Hugging Face Hub 원격 파일 직접 탐색 기반 MIRACL 다중 분할 스트리밍 전처리 파이프라인 (`D-005`, `D-008`).

구형 `datasets` 로딩 스크립트(`miracl.py`)에 의존하면 최신 런타임에서 실행이 차단되거나
수십 GB 본문 캐시가 디스크를 잠식하므로, `HfApi.list_repo_files`로 원격 파일 목록만 동적 탐색한 뒤
코퍼스 분할(`.jsonl.gz`)을 **한 번에 하나씩만** 로컬 임시 폴더로 내려받아 스트리밍 필터링하고 즉시 삭제한다.
로컬 표준 라이브러리 전용 환경에서도 안전하게 임포트할 수 있도록 `huggingface_hub`는
기본 콜백 내부에서만 지연 임포트한다 (`D-007`).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import TypeVar

from dq_embedder.config import Phase1Config, is_allowed_dataset, load_phase1_config
from dq_embedder.data import (
    collect_required_doc_ids,
    iter_filtered_corpus_documents,
    load_miracl_qrels_tsv,
    load_miracl_topics_tsv,
    select_eligible_query_ids,
    write_normalized_miracl_split_atomic,
)

T = TypeVar("T")

RepoFileLister = Callable[[str], Sequence[str]]
RepoFileDownloader = Callable[[str, str, Path], Path]

PREP_MANIFEST_SCHEMA_VERSION: str = "0.1.0-phase1a"
_TOPICS_EXTENSIONS: tuple[str, ...] = (".tsv.gz", ".tsv")
_QRELS_EXTENSIONS: tuple[str, ...] = (
    ".tsv.gz",
    ".trec.gz",
    ".txt.gz",
    ".tsv",
    ".trec",
    ".txt",
)
_CORPUS_SHARD_FILENAME_RE: re.Pattern[str] = re.compile(r"^docs-.+\.jsonl\.gz$")
_CORPUS_SHARD_INDEX_RE: re.Pattern[str] = re.compile(r"^docs-(\d+)\.jsonl\.gz$")


@dataclass(frozen=True)
class MiraclSplitRemoteFiles:
    """단일 `(lang, split)`에 대응하는 원격 `topics` 및 `qrels` 상대 경로 묶음."""

    lang: str
    split: str
    topics_files: tuple[str, ...]
    qrels_files: tuple[str, ...]


@dataclass(frozen=True)
class SplitPrepSummary:
    """단일 `(lang, split)` 전처리 완료 또는 스킵 결과 요약."""

    lang: str
    split: str
    output_filename: str
    query_count: int
    positive_passage_count: int
    negative_passage_count: int
    required_doc_count: int
    matched_doc_count: int
    missing_doc_count: int
    missing_doc_ratio: float
    file_size_bytes: int
    sha256: str
    is_skipped: bool


@dataclass(frozen=True)
class PrepRunSummary:
    """전체 언어·스플릿 MIRACL Prep 실행 요약."""

    manifest_path: Path
    split_summaries: tuple[SplitPrepSummary, ...]


@dataclass(frozen=True)
class _LoadedSplitMetadata:
    split: str
    queries_by_id: Mapping[str, str]
    positives_by_query: Mapping[str, list[str]]
    negatives_by_query: Mapping[str, list[str]]
    eligible_query_ids: tuple[str, ...]
    required_doc_ids: frozenset[str]


def _create_default_repo_file_lister(hf_token: str | None = None) -> RepoFileLister:
    """외부 의존성 경계를 분리하기 위해 실제 호출 시점에만 `huggingface_hub.HfApi`를 임포트한다."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi(token=hf_token)

    def _list_files(repo_id: str) -> Sequence[str]:
        return list(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))

    return _list_files


def _create_default_repo_file_downloader(hf_token: str | None = None) -> RepoFileDownloader:
    """`~/.cache/huggingface` 중복 적재를 막기 위해 지정된 `local_dir`로 직접 다운로드한다."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    def _download_file(repo_id: str, remote_filename: str, local_dir: Path) -> Path:
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=remote_filename,
            repo_type="dataset",
            local_dir=str(local_dir),
            token=hf_token,
        )
        return Path(downloaded)

    return _download_file


def _strip_known_suffix(filename_lower: str, suffixes: Sequence[str]) -> str | None:
    for suffix in suffixes:
        if filename_lower.endswith(suffix):
            return filename_lower[: -len(suffix)]
    return None


def _has_matching_split_token(stem_lower: str, split: str) -> bool:
    """`test`가 `test-a`에 오매칭되지 않도록 구분자 경계 기준으로 스플릿 토큰을 판정한다."""
    escaped_split = re.escape(split.lower())
    pattern = re.compile(rf"(?:^|[._/-]){escaped_split}(?:$|[._]|-\d+$)")
    return pattern.search(stem_lower) is not None


def discover_miracl_split_files(
    repo_files: Sequence[str],
    *,
    lang: str,
    split: str,
) -> MiraclSplitRemoteFiles:
    """`miracl-v1.0-{lang}/` 하위에서 특정 스플릿의 `topics`와 `qrels` 파일 목록을 동적 탐색한다."""
    if not lang.strip() or not split.strip():
        raise ValueError("lang and split must be non-empty strings")

    lang_prefix = f"miracl-v1.0-{lang}/"
    topics_matches: list[str] = []
    qrels_matches: list[str] = []

    for remote_path in repo_files:
        if not remote_path.startswith(lang_prefix):
            continue
        relative_subpath = remote_path[len(lang_prefix) :]
        subpath_lower = relative_subpath.lower()
        filename_lower = Path(relative_subpath).name.lower()

        if "topics" in subpath_lower and "qrels" not in subpath_lower:
            topics_stem = _strip_known_suffix(filename_lower, _TOPICS_EXTENSIONS)
            if topics_stem is not None and _has_matching_split_token(topics_stem, split):
                topics_matches.append(remote_path)
        elif "qrels" in subpath_lower and "topics" not in subpath_lower:
            qrels_stem = _strip_known_suffix(filename_lower, _QRELS_EXTENSIONS)
            if qrels_stem is not None and _has_matching_split_token(qrels_stem, split):
                qrels_matches.append(remote_path)

    if not topics_matches:
        raise FileNotFoundError(
            f"No MIRACL topics files matched under {lang_prefix!r} for split={split!r}"
        )
    if not qrels_matches:
        raise FileNotFoundError(
            f"No MIRACL qrels files matched under {lang_prefix!r} for split={split!r}"
        )

    return MiraclSplitRemoteFiles(
        lang=lang,
        split=split,
        topics_files=tuple(sorted(topics_matches)),
        qrels_files=tuple(sorted(qrels_matches)),
    )


def _corpus_shard_sort_key(remote_path: str) -> tuple[int, int, str]:
    filename = Path(remote_path).name
    index_match = _CORPUS_SHARD_INDEX_RE.match(filename)
    if index_match is not None:
        return (0, int(index_match.group(1)), remote_path)
    return (1, 0, remote_path)


def discover_miracl_corpus_files(
    repo_files: Sequence[str],
    *,
    lang: str,
) -> tuple[str, ...]:
    """`miracl-corpus-v1.0-{lang}/docs-*.jsonl.gz` 분할 코퍼스 파일 목록을 탐색해 숫자 순으로 정렬한다."""
    if not lang.strip():
        raise ValueError("lang must be a non-empty string")

    corpus_lang_prefix = f"miracl-corpus-v1.0-{lang}/"
    matched_shards: list[str] = []

    for remote_path in repo_files:
        if not remote_path.startswith(corpus_lang_prefix):
            continue
        relative_subpath = remote_path[len(corpus_lang_prefix) :]
        if "/" in relative_subpath:
            continue
        if _CORPUS_SHARD_FILENAME_RE.match(relative_subpath) is not None:
            matched_shards.append(remote_path)

    if not matched_shards:
        raise FileNotFoundError(
            f"No MIRACL corpus shards matched '{corpus_lang_prefix}docs-*.jsonl.gz'"
        )

    return tuple(sorted(matched_shards, key=_corpus_shard_sort_key))


def call_with_exponential_backoff(
    operation: Callable[[], T],
    *,
    max_retries: int,
    initial_backoff_sec: float,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """일시적 네트워크 오류만 `max_retries` 횟수까지 지수 백오프로 재시도하고 초과 시 즉시 예외를 전파한다."""
    if isinstance(max_retries, bool) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}")
    if isinstance(initial_backoff_sec, bool) or initial_backoff_sec < 0.0:
        raise ValueError(
            f"initial_backoff_sec must be a non-negative float, got {initial_backoff_sec!r}"
        )

    retry_index = 0
    while True:
        try:
            return operation()
        except Exception:
            if retry_index >= max_retries:
                raise
            backoff_seconds = initial_backoff_sec * float(2**retry_index)
            sleep_fn(backoff_seconds)
            retry_index += 1


def download_file_with_retry(
    download_file_fn: RepoFileDownloader,
    *,
    repo_id: str,
    remote_filename: str,
    target_dir: Path,
    max_retries: int,
    initial_backoff_sec: float,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """단일 원격 파일을 재시도 정책 하에 내려받고 실제 로컬 파일 존재를 검증한다."""
    downloaded_path = call_with_exponential_backoff(
        lambda: download_file_fn(repo_id, remote_filename, target_dir),
        max_retries=max_retries,
        initial_backoff_sec=initial_backoff_sec,
        sleep_fn=sleep_fn,
    )
    resolved = Path(downloaded_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Downloader returned non-existent file path for {repo_id}:{remote_filename}: {resolved}"
        )
    return resolved


def compute_jsonl_file_digest(file_path: str | Path) -> tuple[str, int, int]:
    """파일 전체를 메모리에 올리지 않고 스트리밍으로 `(sha256, byte_size, record_count)`를 계산한다."""
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"JSONL file not found for digest check: {resolved}")

    hasher = hashlib.sha256()
    total_bytes = 0
    non_empty_lines = 0

    with resolved.open("rb") as binary_stream:
        for raw_line in binary_stream:
            hasher.update(raw_line)
            total_bytes += len(raw_line)
            if raw_line.strip():
                non_empty_lines += 1

    return hasher.hexdigest(), total_bytes, non_empty_lines


def is_valid_completed_split(
    output_jsonl_path: Path,
    manifest_entry: Mapping[str, object] | None,
) -> bool:
    """기존 정규화 JSONL과 `prep_manifest.json` 항목의 바이트 크기·레코드 수·SHA-256 일치 여부를 검증한다."""
    if manifest_entry is None or not output_jsonl_path.is_file():
        return False

    expected_sha256 = manifest_entry.get("sha256")
    expected_bytes = manifest_entry.get("file_size_bytes")
    expected_queries = manifest_entry.get("query_count")

    if not isinstance(expected_sha256, str) or not expected_sha256:
        return False
    if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes <= 0:
        return False
    if (
        isinstance(expected_queries, bool)
        or not isinstance(expected_queries, int)
        or expected_queries <= 0
    ):
        return False

    if output_jsonl_path.stat().st_size != expected_bytes:
        return False

    actual_sha256, actual_bytes, actual_records = compute_jsonl_file_digest(output_jsonl_path)
    return (
        actual_bytes == expected_bytes
        and actual_records == expected_queries
        and actual_sha256 == expected_sha256
    )


def load_prep_manifest(manifest_path: str | Path) -> dict[str, object]:
    """기존 `prep_manifest.json`을 로드하며 손상된 구조일 경우 즉시 예외를 발생시킨다."""
    resolved = Path(manifest_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"prep_manifest.json not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"prep_manifest.json root must be a JSON object, got {type(payload).__name__}")
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("prep_manifest.json must contain an 'entries' object")
    return payload


def save_prep_manifest_atomic(
    manifest_payload: Mapping[str, object],
    manifest_path: str | Path,
) -> Path:
    """세션 중단 시에도 직전 완료 기록을 보존하도록 `tempfile` + `os.fsync` + `os.replace`로 저장한다."""
    destination = Path(manifest_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(manifest_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.tmp_",
            suffix=".json",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(serialized)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise

    return destination


def _validate_missing_doc_ratio(
    *,
    missing_doc_count: int,
    required_doc_count: int,
    max_missing_doc_ratio: float,
    scope_label: str,
) -> float:
    if required_doc_count <= 0:
        return 0.0
    observed_ratio = missing_doc_count / required_doc_count
    if observed_ratio > max_missing_doc_ratio:
        raise ValueError(
            f"Missing document ratio {observed_ratio:.4f} ({missing_doc_count}/{required_doc_count}) "
            f"for {scope_label} exceeded max_missing_doc_ratio={max_missing_doc_ratio:.4f}"
        )
    return observed_ratio


def _summary_from_manifest_entry(
    lang: str,
    split: str,
    entry: Mapping[str, object],
    *,
    is_skipped: bool,
) -> SplitPrepSummary:
    return SplitPrepSummary(
        lang=lang,
        split=split,
        output_filename=str(entry["output_filename"]),
        query_count=int(entry["query_count"]),  # type: ignore[arg-type]
        positive_passage_count=int(entry["positive_passage_count"]),  # type: ignore[arg-type]
        negative_passage_count=int(entry["negative_passage_count"]),  # type: ignore[arg-type]
        required_doc_count=int(entry["required_doc_count"]),  # type: ignore[arg-type]
        matched_doc_count=int(entry["matched_doc_count"]),  # type: ignore[arg-type]
        missing_doc_count=int(entry["missing_doc_count"]),  # type: ignore[arg-type]
        missing_doc_ratio=float(entry["missing_doc_ratio"]),  # type: ignore[arg-type]
        file_size_bytes=int(entry["file_size_bytes"]),  # type: ignore[arg-type]
        sha256=str(entry["sha256"]),
        is_skipped=is_skipped,
    )


def _load_split_topics_qrels(
    *,
    queries_repo_id: str,
    remote_files: MiraclSplitRemoteFiles,
    download_file_fn: RepoFileDownloader,
    staging_root: Path,
    max_retries: int,
    initial_backoff_sec: float,
    max_corrupt_row_ratio: float,
    should_cleanup_raw: bool,
    sleep_fn: Callable[[float], None],
) -> _LoadedSplitMetadata:
    meta_temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".miracl_meta_{remote_files.lang}_{remote_files.split}_",
            dir=staging_root,
        )
    )
    downloaded_topics: list[Path] = []
    downloaded_qrels: list[Path] = []
    try:
        for remote_topic in remote_files.topics_files:
            downloaded_topics.append(
                download_file_with_retry(
                    download_file_fn,
                    repo_id=queries_repo_id,
                    remote_filename=remote_topic,
                    target_dir=meta_temp_dir / "topics",
                    max_retries=max_retries,
                    initial_backoff_sec=initial_backoff_sec,
                    sleep_fn=sleep_fn,
                )
            )
        for remote_qrel in remote_files.qrels_files:
            downloaded_qrels.append(
                download_file_with_retry(
                    download_file_fn,
                    repo_id=queries_repo_id,
                    remote_filename=remote_qrel,
                    target_dir=meta_temp_dir / "qrels",
                    max_retries=max_retries,
                    initial_backoff_sec=initial_backoff_sec,
                    sleep_fn=sleep_fn,
                )
            )

        queries_by_id, _, _ = load_miracl_topics_tsv(
            downloaded_topics,
            max_corrupt_row_ratio=max_corrupt_row_ratio,
        )
        positives_by_query, negatives_by_query, _, _ = load_miracl_qrels_tsv(
            downloaded_qrels,
            max_corrupt_row_ratio=max_corrupt_row_ratio,
        )
    finally:
        if should_cleanup_raw:
            for file_path in (*downloaded_topics, *downloaded_qrels):
                if file_path.exists():
                    file_path.unlink()
            if meta_temp_dir.exists():
                shutil.rmtree(meta_temp_dir)

    eligible_query_ids = select_eligible_query_ids(queries_by_id, positives_by_query)
    if not eligible_query_ids:
        raise ValueError(
            f"No eligible queries with positive qrels found for {remote_files.lang}/{remote_files.split}"
        )
    required_doc_ids = collect_required_doc_ids(
        eligible_query_ids,
        positives_by_query,
        negatives_by_query,
    )
    return _LoadedSplitMetadata(
        split=remote_files.split,
        queries_by_id=queries_by_id,
        positives_by_query=positives_by_query,
        negatives_by_query=negatives_by_query,
        eligible_query_ids=eligible_query_ids,
        required_doc_ids=required_doc_ids,
    )


def _stream_corpus_shards_one_by_one(
    *,
    lang: str,
    corpus_repo_id: str,
    corpus_remote_shards: Sequence[str],
    required_doc_ids: frozenset[str],
    download_file_fn: RepoFileDownloader,
    staging_root: Path,
    max_retries: int,
    initial_backoff_sec: float,
    max_corrupt_row_ratio: float,
    should_cleanup_raw: bool,
    sleep_fn: Callable[[float], None],
    progress_fn: Callable[[str], None] | None = None,
) -> tuple[dict[str, str], int, int]:
    """분할 `.jsonl.gz` 파일을 한 번에 하나씩만 내려받아 스트리밍 필터링 후 즉시 삭제한다."""
    matched_docs: dict[str, str] = {}
    total_corpus_rows = 0
    skipped_corpus_rows = 0
    total_parts = len(corpus_remote_shards)
    required_total = len(required_doc_ids)
    stream_started = time.perf_counter()

    for shard_index, remote_shard in enumerate(corpus_remote_shards):
        shard_temp_dir = Path(
            tempfile.mkdtemp(
                prefix=f".miracl_corpus_{lang}_{shard_index:03d}_",
                dir=staging_root,
            )
        )
        local_shard_path: Path | None = None
        try:
            local_shard_path = download_file_with_retry(
                download_file_fn,
                repo_id=corpus_repo_id,
                remote_filename=remote_shard,
                target_dir=shard_temp_dir,
                max_retries=max_retries,
                initial_backoff_sec=initial_backoff_sec,
                sleep_fn=sleep_fn,
            )
            shard_counters: list[int] = []
            for doc_id, combined_text in iter_filtered_corpus_documents(
                [local_shard_path],
                required_doc_ids,
                max_corrupt_row_ratio=max_corrupt_row_ratio,
                stats_sink=shard_counters,
            ):
                matched_docs[doc_id] = combined_text

            if shard_counters:
                total_corpus_rows += shard_counters[0]
                skipped_corpus_rows += shard_counters[1]

            if progress_fn is not None:
                elapsed = time.perf_counter() - stream_started
                progress_fn(
                    f"[{lang}] part {shard_index + 1}/{total_parts} ({Path(remote_shard).name}), "
                    f"matched {len(matched_docs)}/{required_total} docs, "
                    f"rows={total_corpus_rows}, elapsed={elapsed:.1f}s"
                )
        finally:
            if should_cleanup_raw:
                if local_shard_path is not None and local_shard_path.exists():
                    local_shard_path.unlink()
                if shard_temp_dir.exists():
                    shutil.rmtree(shard_temp_dir)

    return matched_docs, total_corpus_rows, skipped_corpus_rows


def _remove_dir_if_empty(directory: Path) -> None:
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()


def _default_prep_progress_log(message: str) -> None:
    print(message, flush=True)


def run_miracl_prep(
    config: Phase1Config,
    *,
    heldout_eval_languages: Sequence[str] | None = None,
    force_overwrite: bool = False,
    list_files_fn: RepoFileLister | None = None,
    download_file_fn: RepoFileDownloader | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_fn: Callable[[str], None] | None = _default_prep_progress_log,
    hf_token: str | None = None,
) -> PrepRunSummary:
    """`Phase1Config`에 정의된 학습 언어(`splits`)와 봉인 평가 언어(`dev`-only)의 정규화 JSONL을 증분 생성한다."""
    if not is_allowed_dataset(config.data.dataset_name):
        raise ValueError(f"Disallowed dataset {config.data.dataset_name!r}: only 'miracl' is permitted")

    resolved_heldout = tuple(
        config.data.heldout_eval_languages
        if heldout_eval_languages is None
        else heldout_eval_languages
    )
    if len(set(resolved_heldout)) != len(resolved_heldout):
        raise ValueError("heldout_eval_languages must not contain duplicate language codes")
    overlap_langs = sorted(set(config.data.languages) & set(resolved_heldout))
    if overlap_langs:
        raise ValueError(
            f"heldout_eval_languages must be disjoint from training languages (D-011), "
            f"overlap: {overlap_langs}"
        )
    if resolved_heldout and "dev" not in config.miracl_prep.splits:
        raise ValueError(
            "[miracl_prep].splits must include 'dev' when heldout_eval_languages is non-empty"
        )

    language_split_plan: list[tuple[str, tuple[str, ...]]] = [
        (lang, config.miracl_prep.splits) for lang in config.data.languages
    ]
    for heldout_lang in resolved_heldout:
        if not isinstance(heldout_lang, str) or not heldout_lang.strip():
            raise ValueError(f"Invalid heldout language code: {heldout_lang!r}")
        language_split_plan.append((heldout_lang, ("dev",)))

    prepared_dir = Path(config.paths.prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = prepared_dir / config.storage.manifest_filename

    if manifest_path.is_file():
        manifest_payload = load_prep_manifest(manifest_path)
    else:
        manifest_payload = {
            "schema_version": PREP_MANIFEST_SCHEMA_VERSION,
            "dataset": config.data.dataset_name,
            "queries_repo_id": config.miracl_prep.queries_repo_id,
            "corpus_repo_id": config.miracl_prep.corpus_repo_id,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "entries": {},
        }

    entries_by_lang = manifest_payload["entries"]
    if not isinstance(entries_by_lang, dict):
        raise ValueError("prep_manifest.json 'entries' must be a dict")

    repo_files_cache: dict[str, Sequence[str]] = {}
    resolved_lister: RepoFileLister | None = list_files_fn
    resolved_downloader: RepoFileDownloader | None = download_file_fn

    def _get_repo_files(repo_id: str) -> Sequence[str]:
        nonlocal resolved_lister
        if repo_id not in repo_files_cache:
            if resolved_lister is None:
                resolved_lister = _create_default_repo_file_lister(hf_token=hf_token)
            lister = resolved_lister
            repo_files_cache[repo_id] = call_with_exponential_backoff(
                lambda: lister(repo_id),
                max_retries=config.miracl_prep.download_max_retries,
                initial_backoff_sec=config.miracl_prep.retry_initial_backoff_sec,
                sleep_fn=sleep_fn,
            )
        return repo_files_cache[repo_id]

    def _get_downloader() -> RepoFileDownloader:
        nonlocal resolved_downloader
        if resolved_downloader is None:
            resolved_downloader = _create_default_repo_file_downloader(hf_token=hf_token)
        return resolved_downloader

    summaries: list[SplitPrepSummary] = []
    tmp_root = Path(config.paths.tmp_dir)
    should_cleanup_raw = config.miracl_prep.cleanup_raw_corpus_after_filter

    for lang, target_splits in language_split_plan:
        raw_lang_entries = entries_by_lang.get(lang)
        lang_entries: dict[str, object] = (
            dict(raw_lang_entries) if isinstance(raw_lang_entries, Mapping) else {}
        )

        pending_splits: list[str] = []
        skipped_by_split: dict[str, SplitPrepSummary] = {}

        for split in target_splits:
            output_path = prepared_dir / f"{split}_{lang}.jsonl"
            existing_entry = lang_entries.get(split)
            typed_entry = existing_entry if isinstance(existing_entry, Mapping) else None
            if not force_overwrite and is_valid_completed_split(output_path, typed_entry):
                assert typed_entry is not None
                skipped_by_split[split] = _summary_from_manifest_entry(
                    lang,
                    split,
                    typed_entry,
                    is_skipped=True,
                )
            else:
                pending_splits.append(split)

        if not pending_splits:
            if progress_fn is not None:
                progress_fn(
                    f"[{lang}] SKIPPED (checksum-verified splits: {', '.join(target_splits)})"
                )
            for split in target_splits:
                summaries.append(skipped_by_split[split])
            continue

        queries_repo_files = _get_repo_files(config.miracl_prep.queries_repo_id)
        corpus_repo_files = _get_repo_files(config.miracl_prep.corpus_repo_id)

        remote_splits = [
            discover_miracl_split_files(queries_repo_files, lang=lang, split=split)
            for split in pending_splits
        ]
        corpus_remote_shards = discover_miracl_corpus_files(corpus_repo_files, lang=lang)

        downloader = _get_downloader()
        tmp_existed_before = tmp_root.exists()
        staging_root = tmp_root / "miracl_prep_staging"
        staging_root.mkdir(parents=True, exist_ok=True)

        try:
            loaded_splits: list[_LoadedSplitMetadata] = []
            for remote_split in remote_splits:
                loaded_splits.append(
                    _load_split_topics_qrels(
                        queries_repo_id=config.miracl_prep.queries_repo_id,
                        remote_files=remote_split,
                        download_file_fn=downloader,
                        staging_root=staging_root,
                        max_retries=config.miracl_prep.download_max_retries,
                        initial_backoff_sec=config.miracl_prep.retry_initial_backoff_sec,
                        max_corrupt_row_ratio=config.data.max_corrupt_row_ratio,
                        should_cleanup_raw=should_cleanup_raw,
                        sleep_fn=sleep_fn,
                    )
                )

            union_required_doc_ids: frozenset[str] = frozenset().union(
                *(item.required_doc_ids for item in loaded_splits)
            )
            matched_docs, total_corpus_rows, skipped_corpus_rows = _stream_corpus_shards_one_by_one(
                lang=lang,
                corpus_repo_id=config.miracl_prep.corpus_repo_id,
                corpus_remote_shards=corpus_remote_shards,
                required_doc_ids=union_required_doc_ids,
                download_file_fn=downloader,
                staging_root=staging_root,
                max_retries=config.miracl_prep.download_max_retries,
                initial_backoff_sec=config.miracl_prep.retry_initial_backoff_sec,
                max_corrupt_row_ratio=config.data.max_corrupt_row_ratio,
                should_cleanup_raw=should_cleanup_raw,
                sleep_fn=sleep_fn,
                progress_fn=progress_fn,
            )
        finally:
            if should_cleanup_raw:
                _remove_dir_if_empty(staging_root)
                if not tmp_existed_before:
                    _remove_dir_if_empty(tmp_root)

        union_missing_count = len(union_required_doc_ids - matched_docs.keys())
        _validate_missing_doc_ratio(
            missing_doc_count=union_missing_count,
            required_doc_count=len(union_required_doc_ids),
            max_missing_doc_ratio=config.miracl_prep.max_missing_doc_ratio,
            scope_label=f"lang={lang}",
        )

        split_ratios: dict[str, tuple[int, int, float]] = {}
        for loaded_split in loaded_splits:
            split_required_count = len(loaded_split.required_doc_ids)
            split_missing_count = len(loaded_split.required_doc_ids - matched_docs.keys())
            split_ratio = _validate_missing_doc_ratio(
                missing_doc_count=split_missing_count,
                required_doc_count=split_required_count,
                max_missing_doc_ratio=config.miracl_prep.max_missing_doc_ratio,
                scope_label=f"{lang}/{loaded_split.split}",
            )
            split_ratios[loaded_split.split] = (
                split_required_count,
                split_missing_count,
                split_ratio,
            )

        prepared_by_split: dict[str, SplitPrepSummary] = {}
        for loaded_split in loaded_splits:
            output_filename = f"{loaded_split.split}_{lang}.jsonl"
            output_path = prepared_dir / output_filename
            write_stats = write_normalized_miracl_split_atomic(
                lang=lang,
                eligible_query_ids=loaded_split.eligible_query_ids,
                queries_by_id=loaded_split.queries_by_id,
                positives_by_query=loaded_split.positives_by_query,
                negatives_by_query=loaded_split.negatives_by_query,
                matched_docs=matched_docs,
                output_jsonl_path=output_path,
            )
            if write_stats.written_query_count <= 0:
                raise ValueError(
                    f"Zero queries written for {lang}/{loaded_split.split} after corpus filtering"
                )

            sha256_hex, file_size_bytes, verified_records = compute_jsonl_file_digest(output_path)
            if verified_records != write_stats.written_query_count:
                raise ValueError(
                    f"Record count mismatch in {output_path}: "
                    f"written={write_stats.written_query_count}, verified={verified_records}"
                )

            split_required_count, split_missing_count, split_missing_ratio = split_ratios[
                loaded_split.split
            ]
            split_matched_count = split_required_count - split_missing_count

            entry_dict: dict[str, object] = {
                "lang": lang,
                "split": loaded_split.split,
                "output_filename": output_filename,
                "query_count": write_stats.written_query_count,
                "positive_passage_count": write_stats.positive_passage_count,
                "negative_passage_count": write_stats.negative_passage_count,
                "required_doc_count": split_required_count,
                "matched_doc_count": split_matched_count,
                "missing_doc_count": split_missing_count,
                "missing_doc_ratio": split_missing_ratio,
                "total_corpus_rows": total_corpus_rows,
                "skipped_corpus_rows": skipped_corpus_rows,
                "file_size_bytes": file_size_bytes,
                "sha256": sha256_hex,
            }
            lang_entries[loaded_split.split] = entry_dict
            prepared_by_split[loaded_split.split] = _summary_from_manifest_entry(
                lang,
                loaded_split.split,
                entry_dict,
                is_skipped=False,
            )

        entries_by_lang[lang] = lang_entries
        manifest_payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_prep_manifest_atomic(manifest_payload, manifest_path)
        if progress_fn is not None:
            split_desc = ", ".join(
                f"{sp}={prepared_by_split[sp].query_count}q" for sp in pending_splits
            )
            progress_fn(f"[{lang}] COMMITTED to {manifest_path.name} ({split_desc})")

        for split in target_splits:
            if split in skipped_by_split:
                summaries.append(skipped_by_split[split])
            else:
                summaries.append(prepared_by_split[split])

    if not manifest_path.is_file():
        manifest_payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_prep_manifest_atomic(manifest_payload, manifest_path)

    return PrepRunSummary(
        manifest_path=manifest_path,
        split_summaries=tuple(summaries),
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare normalized MIRACL JSONL splits via one-shard-at-a-time streaming."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to Phase 1 TOML configuration (e.g. configs/phase1_cjk.toml).",
    )
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Re-run preparation even when valid output JSONL and manifest entries exist.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    config = load_phase1_config(args.config)
    hf_token = os.environ.get("HF_TOKEN")
    summary = run_miracl_prep(
        config,
        force_overwrite=bool(args.force_overwrite),
        hf_token=hf_token,
    )
    for item in summary.split_summaries:
        action = "SKIPPED" if item.is_skipped else "PREPARED"
        print(
            f"[{action}] {item.lang}/{item.split}: queries={item.query_count}, "
            f"pos={item.positive_passage_count}, neg={item.negative_passage_count}, "
            f"missing_docs={item.missing_doc_count}, bytes={item.file_size_bytes}"
        )
    print(f"Manifest saved at: {summary.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
