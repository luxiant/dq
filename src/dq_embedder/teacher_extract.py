"""오프라인 2교사(`BAAI/bge-m3` + `Qwen/Qwen3-Embedding-4B`) 2-Pass 순차 추출 파이프라인 (`D-004`, `D-005`, `D-008`, `D-009`).

제한된 16GB~24GB GPU(Colab T4/L4)에서 두 교사를 동시에 올리면 즉각 VRAM OOM이 발생하므로,
Pass 1에서 `BAAI/bge-m3` 하이브리드 점수만 단독 산출·원자적 캐싱한 뒤 모델과 CUDA 캐시를 완전 해제하고,
Pass 2에서 `Qwen/Qwen3-Embedding-4B`만 단독 로드해 밀집 유사도 점수와 FP16 문서 벡터를 추출하여
최종 샤드(`JSONL` 매니페스트 + `.safetensors`)로 조인·커밋한다.
로컬 표준 라이브러리 전용 환경에서도 모듈 임포트와 계획·예산 검증이 동작하도록
`torch`, `transformers`, `huggingface_hub`, `safetensors`는 실행 함수 내부에서만 지연 임포트한다 (`D-007`).
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
from typing import TYPE_CHECKING, Protocol

from dq_embedder.config import (
    TOP_K_CANDIDATES_MAX,
    Phase1Config,
    is_allowed_dataset,
    load_phase1_config,
)
from dq_embedder.data import (
    MiraclRecord,
    compute_deterministic_shard_index,
    iter_miracl_records,
)

if TYPE_CHECKING:
    import torch

EXTRACT_MANIFEST_SCHEMA_VERSION: str = "0.1.0-phase1b"
EXTRACTION_REPORT_SCHEMA_VERSION: str = "0.1.0-phase1b"
_SAFETENSORS_MAX_HEADER_BYTES: int = 100 * 1024 * 1024
_VRAM_SAFE_HEADROOM_MIN_RATIO: float = 0.15


@dataclass(frozen=True)
class SelectedCandidates:
    """단일 질의에서 양성 우선 보존 규칙(`K <= 16`, `D-009`)으로 확정된 후보군."""

    query_id: str
    lang: str
    query_text: str
    primary_positive_doc_id: str
    positive_doc_ids: tuple[str, ...]
    candidate_doc_ids: tuple[str, ...]
    candidate_texts: tuple[str, ...]


@dataclass(frozen=True)
class PlannedExtractionShard:
    """단일 언어·결정론적 SHA-256 버킷 기준으로 분할된 추출 대상 샤드 명세."""

    shard_id: str
    lang: str
    bucket_id: int
    chunk_index: int
    records: tuple[MiraclRecord, ...]
    query_ids_sha256: str
    manifest_jsonl_path: Path | None
    safetensors_path: Path | None
    is_completed: bool


@dataclass(frozen=True)
class DryRunMetrics:
    """소규모 드라이런(예: 100질의)에서 실측된 2-Pass 처리량·용량·피크 VRAM 지표."""

    measured_queries: int
    measured_passages: int
    pass1_elapsed_sec: float
    pass2_elapsed_sec: float
    measured_shard_bytes: int
    pass1_peak_vram_mb: float = 0.0
    pass2_peak_vram_mb: float = 0.0
    total_vram_mb: float = 0.0


@dataclass(frozen=True)
class ExtractionBudgetEstimate:
    """드라이런 실측치로부터 외삽한 전체 코퍼스(5,657질의) 예상 소요 시간·용량·VRAM 여유율."""

    measured_queries: int
    total_queries: int
    scale_factor: float
    pass1_queries_per_sec: float
    pass2_queries_per_sec: float
    combined_queries_per_sec: float
    estimated_pass1_sec: float
    estimated_pass2_sec: float
    estimated_total_sec: float
    estimated_total_minutes: float
    estimated_total_shard_bytes: int
    estimated_total_shard_mb: float
    peak_vram_mb: float
    total_vram_mb: float
    vram_headroom_ratio: float | None
    has_safe_vram_headroom: bool | None


@dataclass(frozen=True)
class PassMetrics:
    """단일 교사 Pass 실행 중 실측된 시간·처리량·피크 VRAM 지표."""

    pass_name: str
    model_id: str
    processed_queries: int
    processed_passages: int
    elapsed_sec: float
    queries_per_sec: float
    passages_per_sec: float
    peak_vram_bytes: int
    peak_vram_mb: float


@dataclass(frozen=True)
class ExtractionReport:
    """2-Pass 교사 추출 완료 리포트 (`STOP #2` 측정 게이트 및 본 추출 기록 겸용)."""

    schema_version: str
    mode: str
    split: str
    languages: tuple[str, ...]
    device_name: str
    total_vram_mb: float
    total_planned_queries: int
    newly_extracted_queries: int
    skipped_queries: int
    newly_extracted_passages: int
    total_shards: int
    written_shards: int
    skipped_shards: int
    total_shard_bytes: int
    total_shard_mb: float
    has_zero_non_finite: bool
    pass1_metrics: PassMetrics
    pass2_metrics: PassMetrics
    budget_estimate: ExtractionBudgetEstimate | None
    extract_manifest_path: str
    report_path: str | None
    timestamp_utc: str


class BgeScorerProtocol(Protocol):
    """Pass 1 BGE-M3 하이브리드 채점기 인터페이스 (테스트 더블 주입 지원)."""

    def score_candidates_batch(
        self,
        items: Sequence[SelectedCandidates],
    ) -> list[torch.Tensor]: ...


class QwenEncoderProtocol(Protocol):
    """Pass 2 Qwen3 밀집 인코더 인터페이스 (테스트 더블 주입 지원)."""

    def extract_candidates_batch(
        self,
        items: Sequence[SelectedCandidates],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]: ...


# ---------------------------------------------------------------------------
# 1. 순수 Python / 표준 라이브러리 헬퍼 (외부 의존성 0개)
# ---------------------------------------------------------------------------


def format_passage_text(title: str | None, text: str) -> str:
    """`D-009` 문서 포맷 규약: `title`이 비어 있지 않으면 `f"{title}\\n{text}"`, 비어 있으면 `text`를 반환한다."""
    if title is not None and not isinstance(title, str):
        raise TypeError(f"title must be str or None, got {type(title).__name__}")
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    clean_title = title.strip() if isinstance(title, str) else ""
    clean_text = text.strip()
    if clean_title and clean_text:
        return f"{clean_title}\n{clean_text}"
    if clean_title:
        return clean_title
    if clean_text:
        return clean_text
    raise ValueError("Formatted passage text must be non-empty")


def format_qwen_query(instruction: str, query: str) -> str:
    """`D-009` Qwen3 질의 프롬프트 규약: `Instruct: {instruction}\\nQuery:{query}` 문자열을 생성한다."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    return f"Instruct: {instruction.strip()}\nQuery:{query.strip()}"


def select_candidate_passages(
    record: MiraclRecord,
    max_candidates: int = TOP_K_CANDIDATES_MAX,
) -> SelectedCandidates:
    """양성 문서를 최우선 보존하고 남은 슬롯만 음성으로 채워 `1 <= K <= max_candidates` 후보군을 구성한다."""
    if (
        isinstance(max_candidates, bool)
        or not isinstance(max_candidates, int)
        or max_candidates <= 0
        or max_candidates > TOP_K_CANDIDATES_MAX
    ):
        raise ValueError(
            f"max_candidates must be an integer in 1..{TOP_K_CANDIDATES_MAX}, got {max_candidates!r}"
        )
    if not is_allowed_dataset(record.dataset):
        raise ValueError(f"Disallowed dataset in MiraclRecord: {record.dataset!r}")
    if not record.query_id.strip() or not record.lang.strip() or not record.query_text.strip():
        raise ValueError("MiraclRecord must have non-empty query_id, lang, and query_text")
    if not record.positive_doc_ids:
        raise ValueError(f"Record {record.query_id!r} has zero positive_doc_ids")

    unique_positives: list[str] = []
    seen_pos: set[str] = set()
    for doc_id in record.positive_doc_ids:
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"Invalid empty positive doc_id in record {record.query_id!r}")
        if doc_id in seen_pos:
            continue
        raw_text = record.documents.get(doc_id)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError(
                f"Positive doc_id {doc_id!r} missing or empty in documents for query {record.query_id!r}"
            )
        seen_pos.add(doc_id)
        unique_positives.append(doc_id)

    if not unique_positives:
        raise ValueError(f"Record {record.query_id!r} resolved zero valid positive passages")

    kept_positives = tuple(unique_positives[:max_candidates])
    kept_pos_set = frozenset(kept_positives)
    remaining_slots = max_candidates - len(kept_positives)

    kept_negatives_list: list[str] = []
    seen_neg: set[str] = set()
    if remaining_slots > 0:
        for doc_id in record.negative_doc_ids:
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"Invalid empty negative doc_id in record {record.query_id!r}")
            if doc_id in kept_pos_set or doc_id in seen_neg:
                continue
            raw_text = record.documents.get(doc_id)
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(
                    f"Negative doc_id {doc_id!r} missing or empty in documents for query {record.query_id!r}"
                )
            seen_neg.add(doc_id)
            kept_negatives_list.append(doc_id)
            if len(kept_negatives_list) >= remaining_slots:
                break

    candidate_doc_ids = kept_positives + tuple(kept_negatives_list)
    if not candidate_doc_ids:
        raise ValueError(f"Record {record.query_id!r} produced zero candidate passages")

    candidate_texts = tuple(record.documents[doc_id].strip() for doc_id in candidate_doc_ids)
    return SelectedCandidates(
        query_id=record.query_id,
        lang=record.lang,
        query_text=record.query_text.strip(),
        primary_positive_doc_id=kept_positives[0],
        positive_doc_ids=kept_positives,
        candidate_doc_ids=candidate_doc_ids,
        candidate_texts=candidate_texts,
    )


def compute_query_ids_sha256(query_ids: Iterable[str]) -> str:
    """샤드에 배정된 정렬/순차 질의 ID 목록의 결정론적 SHA-256 다이제스트를 계산한다."""
    canonical = "\n".join(query_ids).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_binary_file_digest(file_path: str | Path) -> tuple[str, int]:
    """대용량 `.safetensors` 파일을 전체 적재 없이 64KB 청크 스트리밍으로 해싱한다."""
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found for binary digest: {resolved}")

    hasher = hashlib.sha256()
    total_bytes = 0
    with resolved.open("rb") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
    return hasher.hexdigest(), total_bytes


def compute_manifest_jsonl_digest(file_path: str | Path) -> tuple[str, int, int]:
    """매니페스트 JSONL의 `(sha256, byte_size, non_empty_line_count)`를 단일 스트리밍 패스로 계산한다."""
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Manifest JSONL not found: {resolved}")

    hasher = hashlib.sha256()
    total_bytes = 0
    line_count = 0
    with resolved.open("rb") as stream:
        for raw_line in stream:
            hasher.update(raw_line)
            total_bytes += len(raw_line)
            if raw_line.strip():
                line_count += 1
    return hasher.hexdigest(), total_bytes, line_count


def _has_valid_safetensors_header(safetensors_path: Path, total_bytes: int) -> bool:
    """외부 패키지 없이 `.safetensors` 8바이트 리틀엔디언 헤더 길이와 JSON 헤더 구조를 검사한다."""
    if total_bytes <= 8:
        return False
    try:
        with safetensors_path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                return False
            header_len = struct.unpack("<Q", prefix)[0]
            if header_len == 0 or header_len > _SAFETENSORS_MAX_HEADER_BYTES:
                return False
            if 8 + header_len > total_bytes:
                return False
            header_bytes = stream.read(header_len)
            if len(header_bytes) != header_len:
                return False
            header_obj = json.loads(header_bytes.decode("utf-8"))
            return isinstance(header_obj, dict) and len(header_obj) > 0
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error):
        return False


def load_extract_manifest(manifest_path: str | Path) -> dict[str, object]:
    """저장된 `extract_manifest.json`을 로드하고 최상위 스키마 무결성을 검증한다."""
    resolved = Path(manifest_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"extract_manifest.json not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("extract_manifest.json root must be a JSON object")
    if not isinstance(payload.get("shards"), dict):
        raise ValueError("extract_manifest.json must contain a 'shards' object")
    return payload


def save_json_atomic(payload: Mapping[str, object], target_path: str | Path) -> Path:
    """JSON 상태 파일·매니페스트·리포트를 `tempfile` + `os.fsync` + `os.replace`로 원자적 저장한다."""
    destination = Path(target_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"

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


def is_valid_completed_extraction_shard(
    *,
    shard_id: str,
    lang: str,
    expected_record_count: int,
    expected_query_ids_sha256: str,
    manifest_jsonl_path: Path,
    safetensors_path: Path,
    manifest_entry: Mapping[str, object] | None,
) -> bool:
    """완료 등록된 추출 샤드의 매니페스트·`.safetensors` 바이트 크기·레코드 수·SHA-256을 모두 대조한다."""
    if manifest_entry is None:
        return False
    if not manifest_jsonl_path.is_file() or not safetensors_path.is_file():
        return False

    if manifest_entry.get("shard_id") != shard_id or manifest_entry.get("lang") != lang:
        return False
    if manifest_entry.get("record_count") != expected_record_count:
        return False
    if manifest_entry.get("query_ids_sha256") != expected_query_ids_sha256:
        return False

    expected_manifest_bytes = manifest_entry.get("manifest_bytes")
    expected_manifest_sha256 = manifest_entry.get("manifest_sha256")
    expected_tensors_bytes = manifest_entry.get("safetensors_bytes")
    expected_tensors_sha256 = manifest_entry.get("safetensors_sha256")

    if (
        isinstance(expected_manifest_bytes, bool)
        or not isinstance(expected_manifest_bytes, int)
        or expected_manifest_bytes <= 0
    ):
        return False
    if (
        isinstance(expected_tensors_bytes, bool)
        or not isinstance(expected_tensors_bytes, int)
        or expected_tensors_bytes <= 8
    ):
        return False
    if not isinstance(expected_manifest_sha256, str) or not expected_manifest_sha256:
        return False
    if not isinstance(expected_tensors_sha256, str) or not expected_tensors_sha256:
        return False

    if manifest_jsonl_path.stat().st_size != expected_manifest_bytes:
        return False
    if safetensors_path.stat().st_size != expected_tensors_bytes:
        return False
    if not _has_valid_safetensors_header(safetensors_path, expected_tensors_bytes):
        return False

    actual_manifest_sha, actual_manifest_bytes, actual_lines = compute_manifest_jsonl_digest(
        manifest_jsonl_path
    )
    if (
        actual_manifest_bytes != expected_manifest_bytes
        or actual_lines != expected_record_count
        or actual_manifest_sha != expected_manifest_sha256
    ):
        return False

    actual_tensors_sha, actual_tensors_bytes = compute_binary_file_digest(safetensors_path)
    return (
        actual_tensors_bytes == expected_tensors_bytes
        and actual_tensors_sha == expected_tensors_sha256
    )


def plan_extraction_shards(
    records: Iterable[MiraclRecord],
    shard_size: int,
    num_shards: int,
    *,
    shards_dir: str | Path | None = None,
    extract_manifest_entries: Mapping[str, Mapping[str, object]] | None = None,
    extract_manifest_filename: str = "extract_manifest.json",
    heldout_eval_languages: Sequence[str] = (),
    force_overwrite: bool = False,
) -> tuple[PlannedExtractionShard, ...]:
    """단일 언어 제약과 `sha256` 결정론적 버킷을 준수해 고정 상한 크기 샤드를 계획하고 완료 샤드를 판별한다."""
    if isinstance(shard_size, bool) or not isinstance(shard_size, int) or shard_size <= 0:
        raise ValueError(f"shard_size must be a positive integer, got {shard_size!r}")
    if isinstance(num_shards, bool) or not isinstance(num_shards, int) or num_shards <= 0:
        raise ValueError(f"num_shards must be a positive integer, got {num_shards!r}")
    heldout_set = frozenset(heldout_eval_languages)

    resolved_shards_dir = Path(shards_dir) if shards_dir is not None else None
    resolved_entries: Mapping[str, Mapping[str, object]] = {}
    if extract_manifest_entries is not None:
        resolved_entries = extract_manifest_entries
    elif resolved_shards_dir is not None:
        auto_manifest_path = resolved_shards_dir / extract_manifest_filename
        if auto_manifest_path.is_file():
            loaded_manifest = load_extract_manifest(auto_manifest_path)
            raw_shards = loaded_manifest.get("shards")
            if isinstance(raw_shards, Mapping):
                resolved_entries = {
                    str(k): v for k, v in raw_shards.items() if isinstance(v, Mapping)
                }

    language_order: list[str] = []
    buckets_by_lang: dict[str, dict[int, list[MiraclRecord]]] = {}

    for record in records:
        if not isinstance(record, MiraclRecord):
            raise TypeError(f"Expected MiraclRecord, got {type(record).__name__}")
        if not is_allowed_dataset(record.dataset):
            raise ValueError(f"Disallowed dataset in extraction planning: {record.dataset!r}")
        if record.lang in heldout_set:
            raise ValueError(
                f"Heldout evaluation-only language {record.lang!r} is forbidden in teacher extraction "
                f"(Fail-Loud per D-011)"
            )
        if record.lang not in buckets_by_lang:
            language_order.append(record.lang)
            buckets_by_lang[record.lang] = {}
        bucket_id = compute_deterministic_shard_index(record.lang, record.query_id, num_shards)
        buckets_by_lang[record.lang].setdefault(bucket_id, []).append(record)

    planned: list[PlannedExtractionShard] = []
    for lang in language_order:
        lang_buckets = buckets_by_lang[lang]
        for bucket_id in sorted(lang_buckets.keys()):
            bucket_records = lang_buckets[bucket_id]
            for offset in range(0, len(bucket_records), shard_size):
                chunk_index = offset // shard_size
                chunk_records = tuple(bucket_records[offset : offset + shard_size])
                if any(item.lang != lang for item in chunk_records):
                    raise ValueError(f"Cross-language contamination in planned shard for {lang!r}")

                shard_id = f"{lang}_b{bucket_id:03d}_c{chunk_index:04d}"
                query_ids_sha = compute_query_ids_sha256(item.query_id for item in chunk_records)

                manifest_jsonl_path: Path | None = None
                safetensors_path: Path | None = None
                is_completed = False

                if resolved_shards_dir is not None:
                    manifest_jsonl_path = resolved_shards_dir / f"{shard_id}.manifest.jsonl"
                    safetensors_path = resolved_shards_dir / f"{shard_id}.safetensors"
                    if not force_overwrite:
                        entry = resolved_entries.get(shard_id)
                        is_completed = is_valid_completed_extraction_shard(
                            shard_id=shard_id,
                            lang=lang,
                            expected_record_count=len(chunk_records),
                            expected_query_ids_sha256=query_ids_sha,
                            manifest_jsonl_path=manifest_jsonl_path,
                            safetensors_path=safetensors_path,
                            manifest_entry=entry,
                        )

                planned.append(
                    PlannedExtractionShard(
                        shard_id=shard_id,
                        lang=lang,
                        bucket_id=bucket_id,
                        chunk_index=chunk_index,
                        records=chunk_records,
                        query_ids_sha256=query_ids_sha,
                        manifest_jsonl_path=manifest_jsonl_path,
                        safetensors_path=safetensors_path,
                        is_completed=is_completed,
                    )
                )

    return tuple(planned)


def _coerce_dryrun_metrics(
    dryrun_metrics: DryRunMetrics | Mapping[str, object],
) -> DryRunMetrics:
    if isinstance(dryrun_metrics, DryRunMetrics):
        return dryrun_metrics
    if not isinstance(dryrun_metrics, Mapping):
        raise TypeError(
            f"dryrun_metrics must be DryRunMetrics or Mapping, got {type(dryrun_metrics).__name__}"
        )

    def _get_int(key: str) -> int:
        val = dryrun_metrics[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"dryrun_metrics[{key!r}] must be an int, got {val!r}")
        return val

    def _get_float(key: str, default: float | None = None) -> float:
        if key not in dryrun_metrics and default is not None:
            return default
        val = dryrun_metrics[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"dryrun_metrics[{key!r}] must be a float, got {val!r}")
        return float(val)

    return DryRunMetrics(
        measured_queries=_get_int("measured_queries"),
        measured_passages=_get_int("measured_passages"),
        pass1_elapsed_sec=_get_float("pass1_elapsed_sec"),
        pass2_elapsed_sec=_get_float("pass2_elapsed_sec"),
        measured_shard_bytes=_get_int("measured_shard_bytes"),
        pass1_peak_vram_mb=_get_float("pass1_peak_vram_mb", 0.0),
        pass2_peak_vram_mb=_get_float("pass2_peak_vram_mb", 0.0),
        total_vram_mb=_get_float("total_vram_mb", 0.0),
    )


def extrapolate_extraction_budget(
    dryrun_metrics: DryRunMetrics | Mapping[str, object],
    total_queries: int,
) -> ExtractionBudgetEstimate:
    """드라이런(예: 100질의) 실측 지표로부터 전체 질의(예: 5,657질의) 시간·용량·VRAM 여유율을 산출한다."""
    if isinstance(total_queries, bool) or not isinstance(total_queries, int) or total_queries <= 0:
        raise ValueError(f"total_queries must be a positive integer, got {total_queries!r}")

    metrics = _coerce_dryrun_metrics(dryrun_metrics)
    if metrics.measured_queries <= 0:
        raise ValueError(f"measured_queries must be positive, got {metrics.measured_queries}")
    if metrics.measured_passages <= 0:
        raise ValueError(f"measured_passages must be positive, got {metrics.measured_passages}")
    if metrics.pass1_elapsed_sec <= 0.0 or metrics.pass2_elapsed_sec <= 0.0:
        raise ValueError("pass1_elapsed_sec and pass2_elapsed_sec must be strictly positive")
    if metrics.measured_shard_bytes < 0:
        raise ValueError("measured_shard_bytes must be non-negative")

    scale_factor = float(total_queries) / float(metrics.measured_queries)
    pass1_qps = float(metrics.measured_queries) / metrics.pass1_elapsed_sec
    pass2_qps = float(metrics.measured_queries) / metrics.pass2_elapsed_sec
    combined_elapsed = metrics.pass1_elapsed_sec + metrics.pass2_elapsed_sec
    combined_qps = float(metrics.measured_queries) / combined_elapsed

    est_pass1_sec = metrics.pass1_elapsed_sec * scale_factor
    est_pass2_sec = metrics.pass2_elapsed_sec * scale_factor
    est_total_sec = combined_elapsed * scale_factor
    est_total_bytes = int(math.ceil(float(metrics.measured_shard_bytes) * scale_factor))
    est_total_mb = float(est_total_bytes) / float(1024**2)

    peak_vram_mb = max(metrics.pass1_peak_vram_mb, metrics.pass2_peak_vram_mb)
    vram_headroom_ratio: float | None = None
    has_safe_headroom: bool | None = None
    if metrics.total_vram_mb > 0.0:
        vram_headroom_ratio = max(
            0.0, (metrics.total_vram_mb - peak_vram_mb) / metrics.total_vram_mb
        )
        has_safe_headroom = vram_headroom_ratio >= _VRAM_SAFE_HEADROOM_MIN_RATIO

    return ExtractionBudgetEstimate(
        measured_queries=metrics.measured_queries,
        total_queries=total_queries,
        scale_factor=scale_factor,
        pass1_queries_per_sec=pass1_qps,
        pass2_queries_per_sec=pass2_qps,
        combined_queries_per_sec=combined_qps,
        estimated_pass1_sec=est_pass1_sec,
        estimated_pass2_sec=est_pass2_sec,
        estimated_total_sec=est_total_sec,
        estimated_total_minutes=est_total_sec / 60.0,
        estimated_total_shard_bytes=est_total_bytes,
        estimated_total_shard_mb=est_total_mb,
        peak_vram_mb=peak_vram_mb,
        total_vram_mb=metrics.total_vram_mb,
        vram_headroom_ratio=vram_headroom_ratio,
        has_safe_vram_headroom=has_safe_headroom,
    )


def load_extraction_records(
    config: Phase1Config,
    *,
    max_queries: int | None = None,
) -> tuple[list[MiraclRecord], int]:
    """`train_{lang}.jsonl`만 스트리밍으로 읽어 추출 대상 레코드와 전체 코퍼스 질의 수를 반환한다 (`D-009`).

    `max_queries`가 지정된 드라이런에서는 설정된 모든 언어(`ko`, `ja`, `zh`)의 토큰 밀도와
    길이가 골고루 측정되도록 언어별 스트림에서 라운드로빈으로 균등 추출한다.
    """
    if config.teacher_extract.extract_split != "train":
        raise ValueError(
            f"Only 'train' split may be extracted per D-009, got {config.teacher_extract.extract_split!r}"
        )
    heldout_set = frozenset(config.data.heldout_eval_languages)
    overlap_langs = sorted(set(config.data.languages) & heldout_set)
    if overlap_langs:
        raise ValueError(
            f"Heldout evaluation-only languages {overlap_langs} must never be included in "
            f"teacher extraction languages (Fail-Loud per D-011)"
        )
    if max_queries is not None and (isinstance(max_queries, bool) or max_queries <= 0):
        raise ValueError(f"max_queries must be a positive integer or None, got {max_queries!r}")

    prepared_dir = Path(config.paths.prepared_dir)
    split_paths: dict[str, Path] = {}
    total_available_queries = 0

    for lang in config.data.languages:
        if lang in heldout_set:
            raise ValueError(
                f"Heldout evaluation-only language {lang!r} forbidden in teacher extraction (D-011)"
            )
        split_file = prepared_dir / f"{config.teacher_extract.extract_split}_{lang}.jsonl"
        if not split_file.is_file():
            raise FileNotFoundError(f"Prepared MIRACL train split not found: {split_file}")
        _, _, line_count = compute_manifest_jsonl_digest(split_file)
        if line_count <= 0:
            raise ValueError(f"Prepared MIRACL train split is empty: {split_file}")
        split_paths[lang] = split_file
        total_available_queries += line_count

    if max_queries is None:
        all_records: list[MiraclRecord] = []
        for lang in config.data.languages:
            for record in iter_miracl_records(
                split_paths[lang],
                max_corrupt_row_ratio=config.data.max_corrupt_row_ratio,
            ):
                if record.lang in heldout_set:
                    raise ValueError(
                        f"Heldout evaluation-only record lang={record.lang!r} detected in {split_paths[lang]} (D-011)"
                    )
                all_records.append(record)
        return all_records, total_available_queries

    active_streams = deque(
        (
            lang,
            iter_miracl_records(
                split_paths[lang],
                max_corrupt_row_ratio=config.data.max_corrupt_row_ratio,
            ),
        )
        for lang in config.data.languages
    )
    sampled_records: list[MiraclRecord] = []
    while active_streams and len(sampled_records) < max_queries:
        lang, stream = active_streams.popleft()
        try:
            record = next(stream)
        except StopIteration:
            continue
        if record.lang in heldout_set:
            raise ValueError(
                f"Heldout evaluation-only record lang={record.lang!r} detected in {split_paths[lang]} (D-011)"
            )
        sampled_records.append(record)
        active_streams.append((lang, stream))

    if not sampled_records:
        raise ValueError("No records could be loaded for teacher extraction")
    return sampled_records, total_available_queries


# ---------------------------------------------------------------------------
# 2. PyTorch / Transformers 추출 엔진 (지연 임포트 전용 — FP32 HPS 경계)
# ---------------------------------------------------------------------------


def _ensure_finite_fp32_tensor(tensor: torch.Tensor, label: str) -> torch.Tensor:
    import torch

    promoted = tensor.to(dtype=torch.float32)
    if not bool(torch.isfinite(promoted).all()):
        raise FloatingPointError(f"Non-finite value (NaN or Inf) detected in {label}")
    return promoted


def _resolve_amp_torch_dtype(amp_dtype: str, device_type: str) -> torch.dtype:
    import torch

    if amp_dtype == "fp16":
        return torch.float16 if device_type == "cuda" else torch.float32
    if amp_dtype == "bf16":
        return torch.bfloat16 if device_type == "cuda" else torch.float32
    if amp_dtype == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported amp_dtype: {amp_dtype!r}")


def last_token_pool(
    last_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """`Qwen3-Embedding-4B`용 마지막 유효 토큰 풀링 (left-padding 및 right-padding 모두 정확히 일치)."""
    import torch

    if last_hidden_states.ndim != 3:
        raise ValueError(
            f"last_hidden_states must be 3D (batch, seq, dim), got shape {tuple(last_hidden_states.shape)}"
        )
    if attention_mask.ndim != 2 or attention_mask.shape != last_hidden_states.shape[:2]:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} must match "
            f"last_hidden_states[:2] {tuple(last_hidden_states.shape[:2])}"
        )

    valid_mask = attention_mask != 0
    valid_counts = valid_mask.to(dtype=torch.long).sum(dim=1)
    if bool((valid_counts <= 0).any()):
        raise ValueError("attention_mask contains an empty sequence with zero valid tokens")

    if bool(valid_mask[:, -1].all()):
        pooled = last_hidden_states[:, -1, :]
    else:
        batch_size, seq_len, _ = last_hidden_states.shape
        positions = torch.arange(seq_len, device=last_hidden_states.device).unsqueeze(0)
        sentinel = torch.full_like(positions, -1)
        last_indices = torch.where(valid_mask, positions, sentinel).amax(dim=1)
        batch_indices = torch.arange(batch_size, device=last_hidden_states.device)
        pooled = last_hidden_states[batch_indices, last_indices, :]

    if not bool(torch.isfinite(pooled.to(dtype=torch.float32)).all()):
        raise FloatingPointError("Non-finite value detected in last_token_pool output")
    return pooled


def compute_bge_dense_embeddings_hps(
    last_hidden_state: torch.Tensor,
    *,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """`BAAI/bge-m3` CLS 표현을 FP32 HPS 경계로 승격 후 L2 정규화한다."""
    import torch.nn.functional as F

    if last_hidden_state.ndim != 3 or last_hidden_state.shape[1] == 0:
        raise ValueError(
            f"last_hidden_state must be non-empty 3D tensor, got shape {tuple(last_hidden_state.shape)}"
        )
    cls_fp32 = _ensure_finite_fp32_tensor(last_hidden_state[:, 0, :], "bge_cls_hidden")
    normalized = F.normalize(cls_fp32, p=2.0, dim=-1, eps=eps)
    return _ensure_finite_fp32_tensor(normalized, "bge_dense_normalized")


def compute_bge_sparse_token_weights_hps(
    last_hidden_state: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    sparse_linear: torch.nn.Module,
    excluded_special_ids: Iterable[int],
) -> torch.Tensor:
    """`sparse_linear.pt` + ReLU 후 `cls/eos/pad/unk` 및 패딩 위치를 0으로 마스킹한 FP32 토큰 가중치를 반환한다."""
    import torch

    hidden_fp32 = _ensure_finite_fp32_tensor(last_hidden_state, "bge_sparse_input_hidden")
    raw_logits = sparse_linear(hidden_fp32).squeeze(-1)
    weights = torch.relu(_ensure_finite_fp32_tensor(raw_logits, "bge_sparse_logits"))

    valid_mask = attention_mask.to(dtype=torch.bool)
    for special_id in excluded_special_ids:
        valid_mask = valid_mask & (input_ids != int(special_id))

    masked_weights = weights.masked_fill(~valid_mask, 0.0)
    return _ensure_finite_fp32_tensor(masked_weights, "bge_sparse_token_weights")


def extract_unique_query_sparse_terms_hps(
    query_input_ids: torch.Tensor,
    query_token_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """질의 내 중복 등장 토큰 ID에 대해 최대(amax) 가중치만 보존한 희소 항 `(unique_ids, max_weights)`를 추출한다."""
    import torch

    weights_fp32 = _ensure_finite_fp32_tensor(query_token_weights, "query_sparse_weights")
    positive_mask = weights_fp32 > 0.0
    if not bool(positive_mask.any()):
        empty_ids = torch.empty((0,), dtype=query_input_ids.dtype, device=query_input_ids.device)
        empty_weights = torch.empty((0,), dtype=torch.float32, device=weights_fp32.device)
        return empty_ids, empty_weights

    active_ids = query_input_ids[positive_mask]
    active_weights = weights_fp32[positive_mask]
    unique_ids, inverse_indices = torch.unique(active_ids, sorted=True, return_inverse=True)
    max_weights = torch.zeros(
        (unique_ids.shape[0],),
        dtype=torch.float32,
        device=weights_fp32.device,
    )
    max_weights.scatter_reduce_(
        0,
        inverse_indices,
        active_weights,
        reduce="amax",
        include_self=True,
    )
    return unique_ids, _ensure_finite_fp32_tensor(max_weights, "query_unique_sparse_weights")


def compute_bge_lexical_scores_from_query_terms_hps(
    unique_query_ids: torch.Tensor,
    unique_query_max_weights: torch.Tensor,
    doc_input_ids: torch.Tensor,
    doc_token_weights: torch.Tensor,
) -> torch.Tensor:
    """거대 어휘 텐서(`250,002` 차원) 할당 없이 질의 활성 토큰에 대해서만 문서별 토큰 최대 가중치 내적을 계산한다."""
    import torch

    num_docs = doc_input_ids.shape[0]
    doc_weights_fp32 = _ensure_finite_fp32_tensor(doc_token_weights, "doc_sparse_weights")
    if unique_query_ids.numel() == 0:
        return torch.zeros((num_docs,), dtype=torch.float32, device=doc_weights_fp32.device)

    query_weights_fp32 = _ensure_finite_fp32_tensor(
        unique_query_max_weights,
        "unique_query_max_weights",
    )
    # match_mask: (num_docs, doc_seq_len, num_unique_query_terms)
    match_mask = doc_input_ids.unsqueeze(-1) == unique_query_ids.view(1, 1, -1)
    zero_val = torch.zeros((), dtype=torch.float32, device=doc_weights_fp32.device)
    matched_doc_weights = torch.where(
        match_mask,
        doc_weights_fp32.unsqueeze(-1),
        zero_val,
    ).amax(dim=1)
    scores = matched_doc_weights @ query_weights_fp32
    return _ensure_finite_fp32_tensor(scores, "bge_sparse_lexical_scores")


def compute_bge_colbert_representations_hps(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    colbert_linear: torch.nn.Module,
    *,
    eps: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`CLS`(인덱스 0)를 제외한 토큰 표현을 `colbert_linear` 투영 후 FP32 L2 정규화한다 (`D-009`)."""
    import torch
    import torch.nn.functional as F

    if last_hidden_state.ndim != 3 or last_hidden_state.shape[1] < 2:
        raise ValueError(
            "ColBERT representation requires sequence length >= 2 (CLS + at least one token)"
        )
    non_cls_hidden = _ensure_finite_fp32_tensor(
        last_hidden_state[:, 1:, :],
        "bge_non_cls_hidden",
    )
    non_cls_mask = attention_mask[:, 1:] != 0
    if bool((non_cls_mask.to(dtype=torch.long).sum(dim=1) <= 0).any()):
        raise ValueError("Sequence has zero valid non-CLS tokens for ColBERT scoring")

    projected = _ensure_finite_fp32_tensor(colbert_linear(non_cls_hidden), "bge_colbert_projected")
    normalized = F.normalize(projected, p=2.0, dim=-1, eps=eps)
    masked_vecs = normalized * non_cls_mask.unsqueeze(-1).to(dtype=torch.float32)
    return _ensure_finite_fp32_tensor(masked_vecs, "bge_colbert_vecs"), non_cls_mask


def compute_bge_colbert_maxsim_scores_hps(
    query_valid_colbert_vecs: torch.Tensor,
    doc_colbert_vecs: torch.Tensor,
    doc_non_cls_mask: torch.Tensor,
) -> torch.Tensor:
    """유효 질의 토큰 벡터(`(M_q, dim)`)와 후보 문서(`(K, L_d, dim)`) 간 패딩 불변 MaxSim 평균을 계산한다."""
    import torch

    q_fp32 = _ensure_finite_fp32_tensor(query_valid_colbert_vecs, "query_valid_colbert_vecs")
    d_fp32 = _ensure_finite_fp32_tensor(doc_colbert_vecs, "doc_colbert_vecs")
    if q_fp32.ndim != 2 or q_fp32.shape[0] == 0:
        raise ValueError("query_valid_colbert_vecs must be non-empty 2D (M_q, dim)")
    if d_fp32.ndim != 3 or doc_non_cls_mask.shape != d_fp32.shape[:2]:
        raise ValueError("doc_colbert_vecs and doc_non_cls_mask shapes are misaligned")
    if bool((doc_non_cls_mask.to(dtype=torch.long).sum(dim=1) <= 0).any()):
        raise ValueError("Candidate document has zero valid non-CLS tokens for ColBERT MaxSim")

    # sim: (K, M_q, L_d)
    token_sim = torch.einsum("md,kld->kml", q_fp32, d_fp32)
    masked_sim = token_sim.masked_fill(
        ~doc_non_cls_mask.unsqueeze(1),
        -torch.inf,
    )
    max_per_query_token = masked_sim.amax(dim=-1)
    scores = max_per_query_token.mean(dim=-1)
    return _ensure_finite_fp32_tensor(scores, "bge_colbert_maxsim_scores")


def combine_bge_mode_scores_hps(
    dense_scores: torch.Tensor,
    sparse_scores: torch.Tensor,
    colbert_scores: torch.Tensor,
    mode_weights: tuple[float, float, float] = (0.4, 0.2, 0.4),
) -> torch.Tensor:
    """`0.4 * dense + 0.2 * sparse + 0.4 * colbert` 하이브리드 점수를 FP32 HPS 경계에서 결합한다."""
    if len(mode_weights) != 3 or any(w < 0.0 for w in mode_weights):
        raise ValueError(f"Invalid BGE-M3 mode_weights: {mode_weights!r}")
    if abs(sum(mode_weights) - 1.0) > 1.0e-6:
        raise ValueError(f"BGE-M3 mode_weights must sum to 1.0, got {sum(mode_weights):.6f}")
    if dense_scores.shape != sparse_scores.shape or dense_scores.shape != colbert_scores.shape:
        raise ValueError("dense_scores, sparse_scores, and colbert_scores shapes must match")

    d_fp32 = _ensure_finite_fp32_tensor(dense_scores, "bge_dense_scores")
    s_fp32 = _ensure_finite_fp32_tensor(sparse_scores, "bge_sparse_scores")
    c_fp32 = _ensure_finite_fp32_tensor(colbert_scores, "bge_colbert_scores")

    w_dense, w_sparse, w_colbert = mode_weights
    combined = float(w_dense) * d_fp32 + float(w_sparse) * s_fp32 + float(w_colbert) * c_fp32
    return _ensure_finite_fp32_tensor(combined, "bge_combined_hybrid_scores")


@dataclass(frozen=True)
class _EncodedBgeQuery:
    dense_vec: torch.Tensor
    unique_sparse_ids: torch.Tensor
    unique_sparse_weights: torch.Tensor
    valid_colbert_vecs: torch.Tensor


class BgeM3HybridScorer:
    """`FlagEmbedding` 없이 `BAAI/bge-m3` 백본과 `sparse_linear.pt`·`colbert_linear.pt`를 직접 결합한 채점기."""

    def __init__(
        self,
        *,
        backbone: torch.nn.Module,
        tokenizer: object,
        sparse_linear: torch.nn.Module,
        colbert_linear: torch.nn.Module,
        device: torch.device | str = "cpu",
        amp_dtype: str = "fp16",
        max_seq_length: int = 512,
        batch_size: int = 16,
        mode_weights: tuple[float, float, float] = (0.4, 0.2, 0.4),
    ) -> None:
        import torch

        if max_seq_length <= 1:
            raise ValueError(f"max_seq_length must be > 1, got {max_seq_length}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if len(mode_weights) != 3 or abs(sum(mode_weights) - 1.0) > 1.0e-6:
            raise ValueError(f"mode_weights must be 3 floats summing to 1.0, got {mode_weights!r}")

        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.backbone_dtype = _resolve_amp_torch_dtype(amp_dtype, self.device.type)
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.mode_weights = mode_weights
        self.tokenizer = tokenizer

        self.backbone = backbone.eval().to(device=self.device)
        # FP32 HPS 경계: 최종 투영 헤드는 항상 FP32 정밀도로 유지한다.
        self.sparse_linear = sparse_linear.eval().to(device=self.device, dtype=torch.float32)
        self.colbert_linear = colbert_linear.eval().to(device=self.device, dtype=torch.float32)

        special_ids: set[int] = set()
        for attr_name in ("cls_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            token_id = getattr(tokenizer, attr_name, None)
            if isinstance(token_id, int) and not isinstance(token_id, bool) and token_id >= 0:
                special_ids.add(token_id)
        self.excluded_special_ids: frozenset[int] = frozenset(special_ids)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "BAAI/bge-m3",
        *,
        device: torch.device | str | None = None,
        amp_dtype: str = "fp16",
        attn_implementation: str = "sdpa",
        max_seq_length: int = 512,
        batch_size: int = 16,
        mode_weights: tuple[float, float, float] = (0.4, 0.2, 0.4),
        hf_token: str | None = None,
    ) -> BgeM3HybridScorer:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        import torch
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

        resolved_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        backbone_dtype = _resolve_amp_torch_dtype(amp_dtype, resolved_device.type)

        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        backbone = AutoModel.from_pretrained(
            model_id,
            torch_dtype=backbone_dtype,
            attn_implementation=attn_implementation,
            token=hf_token,
        )
        hidden_size = int(backbone.config.hidden_size)

        sparse_pt_path = hf_hub_download(
            repo_id=model_id,
            filename="sparse_linear.pt",
            token=hf_token,
        )
        colbert_pt_path = hf_hub_download(
            repo_id=model_id,
            filename="colbert_linear.pt",
            token=hf_token,
        )

        sparse_state = torch.load(sparse_pt_path, map_location="cpu", weights_only=True)
        colbert_state = torch.load(colbert_pt_path, map_location="cpu", weights_only=True)
        if not isinstance(sparse_state, Mapping) or "weight" not in sparse_state:
            raise ValueError(f"Invalid sparse_linear.pt state_dict from {model_id}")
        if not isinstance(colbert_state, Mapping) or "weight" not in colbert_state:
            raise ValueError(f"Invalid colbert_linear.pt state_dict from {model_id}")

        colbert_out_dim = int(colbert_state["weight"].shape[0])
        sparse_linear = torch.nn.Linear(hidden_size, 1, bias="bias" in sparse_state)
        colbert_linear = torch.nn.Linear(
            hidden_size,
            colbert_out_dim,
            bias="bias" in colbert_state,
        )
        sparse_linear.load_state_dict(sparse_state, strict=True)
        colbert_linear.load_state_dict(colbert_state, strict=True)

        return cls(
            backbone=backbone,
            tokenizer=tokenizer,
            sparse_linear=sparse_linear,
            colbert_linear=colbert_linear,
            device=resolved_device,
            amp_dtype=amp_dtype,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
            mode_weights=mode_weights,
        )

    def _forward_backbone(
        self,
        texts: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import torch

        encoded = self.tokenizer(  # type: ignore[operator]
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        use_cuda_amp = self.device.type == "cuda" and self.backbone_dtype in {
            torch.float16,
            torch.bfloat16,
        }
        with torch.inference_mode():
            if use_cuda_amp:
                with torch.autocast(device_type="cuda", dtype=self.backbone_dtype):
                    outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            else:
                outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        last_hidden = (
            outputs.last_hidden_state
            if hasattr(outputs, "last_hidden_state")
            else outputs[0]
        )
        return last_hidden, input_ids, attention_mask

    def _encode_queries(self, query_texts: Sequence[str]) -> list[_EncodedBgeQuery]:
        import torch

        encoded_queries: list[_EncodedBgeQuery] = []
        with torch.inference_mode():
            for offset in range(0, len(query_texts), self.batch_size):
                batch_texts = query_texts[offset : offset + self.batch_size]
                last_hidden, input_ids, attention_mask = self._forward_backbone(batch_texts)
                dense_vecs = compute_bge_dense_embeddings_hps(last_hidden)
                sparse_weights = compute_bge_sparse_token_weights_hps(
                    last_hidden,
                    input_ids,
                    attention_mask,
                    self.sparse_linear,
                    self.excluded_special_ids,
                )
                colbert_vecs, non_cls_mask = compute_bge_colbert_representations_hps(
                    last_hidden,
                    attention_mask,
                    self.colbert_linear,
                )
                for row_idx in range(len(batch_texts)):
                    u_ids, u_weights = extract_unique_query_sparse_terms_hps(
                        input_ids[row_idx],
                        sparse_weights[row_idx],
                    )
                    valid_colbert = colbert_vecs[row_idx][non_cls_mask[row_idx]]
                    encoded_queries.append(
                        _EncodedBgeQuery(
                            dense_vec=dense_vecs[row_idx],
                            unique_sparse_ids=u_ids,
                            unique_sparse_weights=u_weights,
                            valid_colbert_vecs=valid_colbert,
                        )
                    )
        return encoded_queries

    def score_candidates(
        self,
        query_text: str,
        candidate_texts: Sequence[str],
    ) -> torch.Tensor:
        """단일 질의와 `K`개 후보 문서에 대한 FP32 하이브리드 점수 벡터 `(K,)`를 CPU 텐서로 반환한다."""
        import torch

        if not candidate_texts:
            raise ValueError("candidate_texts must be non-empty")

        encoded_query = self._encode_queries([query_text])[0]
        score_chunks: list[torch.Tensor] = []

        with torch.inference_mode():
            for offset in range(0, len(candidate_texts), self.batch_size):
                doc_slice = candidate_texts[offset : offset + self.batch_size]
                doc_hidden, doc_ids, doc_mask = self._forward_backbone(doc_slice)

                doc_dense = compute_bge_dense_embeddings_hps(doc_hidden)
                dense_scores = _ensure_finite_fp32_tensor(
                    doc_dense @ encoded_query.dense_vec,
                    "bge_dense_scores",
                )

                doc_sparse_weights = compute_bge_sparse_token_weights_hps(
                    doc_hidden,
                    doc_ids,
                    doc_mask,
                    self.sparse_linear,
                    self.excluded_special_ids,
                )
                sparse_scores = compute_bge_lexical_scores_from_query_terms_hps(
                    encoded_query.unique_sparse_ids,
                    encoded_query.unique_sparse_weights,
                    doc_ids,
                    doc_sparse_weights,
                )

                doc_colbert, doc_non_cls_mask = compute_bge_colbert_representations_hps(
                    doc_hidden,
                    doc_mask,
                    self.colbert_linear,
                )
                colbert_scores = compute_bge_colbert_maxsim_scores_hps(
                    encoded_query.valid_colbert_vecs,
                    doc_colbert,
                    doc_non_cls_mask,
                )

                combined_slice = combine_bge_mode_scores_hps(
                    dense_scores,
                    sparse_scores,
                    colbert_scores,
                    self.mode_weights,
                )
                score_chunks.append(combined_slice.detach().to(device="cpu", dtype=torch.float32))

        full_scores = torch.cat(score_chunks, dim=0)
        return _ensure_finite_fp32_tensor(full_scores, "bge_query_scores_cpu")

    def score_candidates_batch(
        self,
        items: Sequence[SelectedCandidates],
    ) -> list[torch.Tensor]:
        """다수 질의의 후보군을 배치 크기 단위로 묶어 GPU 활용률을 높이면서 순차 채점한다."""
        import torch

        if not items:
            return []

        encoded_queries = self._encode_queries([item.query_text for item in items])
        score_accumulators: list[list[torch.Tensor]] = [[] for _ in items]

        # 모든 후보 문서를 (query_idx, passage_text) 평탄 스트림으로 묶어 정확히 batch_size씩만 순전파한다.
        flat_owner_indices: list[int] = []
        flat_passages: list[str] = []
        for query_idx, item in enumerate(items):
            for text in item.candidate_texts:
                flat_owner_indices.append(query_idx)
                flat_passages.append(text)

        with torch.inference_mode():
            for offset in range(0, len(flat_passages), self.batch_size):
                slice_texts = flat_passages[offset : offset + self.batch_size]
                slice_owners = flat_owner_indices[offset : offset + self.batch_size]

                doc_hidden, doc_ids, doc_mask = self._forward_backbone(slice_texts)
                doc_dense = compute_bge_dense_embeddings_hps(doc_hidden)
                doc_sparse_weights = compute_bge_sparse_token_weights_hps(
                    doc_hidden,
                    doc_ids,
                    doc_mask,
                    self.sparse_linear,
                    self.excluded_special_ids,
                )
                doc_colbert, doc_non_cls_mask = compute_bge_colbert_representations_hps(
                    doc_hidden,
                    doc_mask,
                    self.colbert_linear,
                )

                # 슬라이스 내 연속된 동일 query_idx 구간별로 묶어 벡터화 채점한다.
                run_start = 0
                while run_start < len(slice_owners):
                    owner_idx = slice_owners[run_start]
                    run_end = run_start + 1
                    while run_end < len(slice_owners) and slice_owners[run_end] == owner_idx:
                        run_end += 1

                    enc_q = encoded_queries[owner_idx]
                    dense_scores = _ensure_finite_fp32_tensor(
                        doc_dense[run_start:run_end] @ enc_q.dense_vec,
                        "bge_batch_dense_scores",
                    )
                    sparse_scores = compute_bge_lexical_scores_from_query_terms_hps(
                        enc_q.unique_sparse_ids,
                        enc_q.unique_sparse_weights,
                        doc_ids[run_start:run_end],
                        doc_sparse_weights[run_start:run_end],
                    )
                    colbert_scores = compute_bge_colbert_maxsim_scores_hps(
                        enc_q.valid_colbert_vecs,
                        doc_colbert[run_start:run_end],
                        doc_non_cls_mask[run_start:run_end],
                    )
                    combined = combine_bge_mode_scores_hps(
                        dense_scores,
                        sparse_scores,
                        colbert_scores,
                        self.mode_weights,
                    )
                    score_accumulators[owner_idx].append(
                        combined.detach().to(device="cpu", dtype=torch.float32)
                    )
                    run_start = run_end

        results: list[torch.Tensor] = []
        for item, chunks in zip(items, score_accumulators):
            merged = _ensure_finite_fp32_tensor(torch.cat(chunks, dim=0), "bge_merged_scores")
            if merged.shape[0] != len(item.candidate_doc_ids):
                raise RuntimeError(
                    f"BGE score length mismatch for {item.query_id!r}: "
                    f"{merged.shape[0]} != {len(item.candidate_doc_ids)}"
                )
            results.append(merged)
        return results


class Qwen3DenseEncoder:
    """`Qwen/Qwen3-Embedding-4B` (`padding_side='left'`, `last_token_pool`) 밀집 인코더 (`D-009`)."""

    def __init__(
        self,
        *,
        backbone: torch.nn.Module,
        tokenizer: object,
        query_instruction: str,
        device: torch.device | str = "cpu",
        amp_dtype: str = "fp16",
        max_seq_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        import torch

        if not query_instruction.strip():
            raise ValueError("query_instruction must be non-empty")
        if max_seq_length <= 0 or batch_size <= 0:
            raise ValueError("max_seq_length and batch_size must be positive")

        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.backbone_dtype = _resolve_amp_torch_dtype(amp_dtype, self.device.type)
        self.query_instruction = query_instruction.strip()
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size

        setattr(tokenizer, "padding_side", "left")
        if getattr(tokenizer, "pad_token_id", None) is None:
            eos_tok = getattr(tokenizer, "eos_token", None)
            if eos_tok is not None:
                setattr(tokenizer, "pad_token", eos_tok)
        self.tokenizer = tokenizer
        self.backbone = backbone.eval().to(device=self.device)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "Qwen/Qwen3-Embedding-4B",
        *,
        query_instruction: str,
        device: torch.device | str | None = None,
        amp_dtype: str = "fp16",
        attn_implementation: str = "sdpa",
        max_seq_length: int = 512,
        batch_size: int = 8,
        hf_token: str | None = None,
    ) -> Qwen3DenseEncoder:
        import torch
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

        resolved_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        backbone_dtype = _resolve_amp_torch_dtype(amp_dtype, resolved_device.type)

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            padding_side="left",
            token=hf_token,
        )
        backbone = AutoModel.from_pretrained(
            model_id,
            torch_dtype=backbone_dtype,
            attn_implementation=attn_implementation,
            token=hf_token,
        )
        return cls(
            backbone=backbone,
            tokenizer=tokenizer,
            query_instruction=query_instruction,
            device=resolved_device,
            amp_dtype=amp_dtype,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
        )

    def encode_texts_hps(self, texts: Sequence[str]) -> torch.Tensor:
        """텍스트 목록을 `last_token_pool` 후 FP32 HPS에서 L2 정규화하여 CPU FP32 텐서로 반환한다."""
        import torch
        import torch.nn.functional as F

        if not texts:
            raise ValueError("texts must be non-empty")

        use_cuda_amp = self.device.type == "cuda" and self.backbone_dtype in {
            torch.float16,
            torch.bfloat16,
        }
        normalized_chunks: list[torch.Tensor] = []

        with torch.inference_mode():
            for offset in range(0, len(texts), self.batch_size):
                batch_texts = list(texts[offset : offset + self.batch_size])
                encoded = self.tokenizer(  # type: ignore[operator]
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)

                if use_cuda_amp:
                    with torch.autocast(device_type="cuda", dtype=self.backbone_dtype):
                        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

                last_hidden = (
                    outputs.last_hidden_state
                    if hasattr(outputs, "last_hidden_state")
                    else outputs[0]
                )
                pooled = last_token_pool(last_hidden, attention_mask)
                pooled_fp32 = _ensure_finite_fp32_tensor(pooled, "qwen_pooled_hidden")
                normalized = F.normalize(pooled_fp32, p=2.0, dim=-1, eps=1.0e-12)
                verified = _ensure_finite_fp32_tensor(normalized, "qwen_normalized_embeddings")
                normalized_chunks.append(verified.detach().to(device="cpu", dtype=torch.float32))

        return torch.cat(normalized_chunks, dim=0)

    def extract_candidates(
        self,
        query_text: str,
        candidate_texts: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """단일 질의와 후보군에 대해 `(qwen_scores_fp32, qwen_doc_vecs_fp16)`를 반환한다."""
        import torch

        if not candidate_texts:
            raise ValueError("candidate_texts must be non-empty")

        instructed_query = format_qwen_query(self.query_instruction, query_text)
        combined_vecs_fp32 = self.encode_texts_hps([instructed_query, *candidate_texts])
        query_vec_fp32 = combined_vecs_fp32[0]
        doc_vecs_fp32 = combined_vecs_fp32[1:]

        scores_fp32 = _ensure_finite_fp32_tensor(
            doc_vecs_fp32 @ query_vec_fp32,
            "qwen_cosine_scores_fp32",
        )
        doc_vecs_fp16 = doc_vecs_fp32.to(dtype=torch.float16).contiguous()
        if not bool(torch.isfinite(doc_vecs_fp16).all()):
            raise FloatingPointError("Non-finite value detected in qwen_doc_vecs_fp16")
        return scores_fp32, doc_vecs_fp16

    def extract_candidates_batch(
        self,
        items: Sequence[SelectedCandidates],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """다수 질의와 후보 문서를 소규모 그룹 단위로 묶어 일괄 인코딩한 뒤 질의별로 분리한다."""
        import torch

        if not items:
            return []

        results: list[tuple[torch.Tensor, torch.Tensor]] = []
        # CPU RAM 점유를 제한하기 위해 한 번에 16질의(최대 ~272개 텍스트)씩만 평탄화해 인코딩한다.
        query_group_size = 16
        for group_start in range(0, len(items), query_group_size):
            group_items = items[group_start : group_start + query_group_size]
            flat_texts: list[str] = []
            spans: list[tuple[int, int]] = []

            for item in group_items:
                q_idx = len(flat_texts)
                flat_texts.append(format_qwen_query(self.query_instruction, item.query_text))
                flat_texts.extend(item.candidate_texts)
                spans.append((q_idx, len(item.candidate_texts)))

            group_vecs_fp32 = self.encode_texts_hps(flat_texts)
            for (q_idx, num_cands) in spans:
                q_vec = group_vecs_fp32[q_idx]
                d_vecs_fp32 = group_vecs_fp32[q_idx + 1 : q_idx + 1 + num_cands]
                scores_fp32 = _ensure_finite_fp32_tensor(
                    d_vecs_fp32 @ q_vec,
                    "qwen_batch_cosine_scores_fp32",
                )
                d_vecs_fp16 = d_vecs_fp32.to(dtype=torch.float16).contiguous()
                if not bool(torch.isfinite(d_vecs_fp16).all()):
                    raise FloatingPointError("Non-finite value detected in qwen_doc_vecs_fp16")
                results.append((scores_fp32, d_vecs_fp16))

        return results


def _save_pass1_cache_atomic(
    *,
    shard_id: str,
    query_ids_sha256: str,
    bge_scores_list: Sequence[torch.Tensor],
    cache_dir: Path,
) -> tuple[Path, Path]:
    from safetensors.torch import save_file

    cache_dir.mkdir(parents=True, exist_ok=True)
    tensors_dest = cache_dir / f"{shard_id}.bge_pass1.safetensors"
    meta_dest = cache_dir / f"{shard_id}.bge_pass1.meta.json"

    tensors_dict: dict[str, torch.Tensor] = {}
    lengths: list[int] = []
    for idx, scores in enumerate(bge_scores_list):
        verified = _ensure_finite_fp32_tensor(scores, f"pass1_bge_scores[{shard_id}:{idx}]")
        tensors_dict[f"rec_{idx:06d}.bge_scores_fp32"] = verified.detach().cpu().contiguous()
        lengths.append(int(verified.shape[0]))

    temp_tensors: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_dir,
            prefix=f".{tensors_dest.name}.tmp_",
            suffix=".safetensors",
            delete=False,
        ) as tmp_file:
            temp_tensors = Path(tmp_file.name)
        save_file(tensors_dict, str(temp_tensors))
        os.replace(temp_tensors, tensors_dest)
        temp_tensors = None
    except BaseException:
        if temp_tensors is not None and temp_tensors.exists():
            temp_tensors.unlink()
        raise

    tensors_sha, tensors_bytes = compute_binary_file_digest(tensors_dest)
    meta_payload = {
        "shard_id": shard_id,
        "query_ids_sha256": query_ids_sha256,
        "record_count": len(bge_scores_list),
        "candidate_counts": lengths,
        "safetensors_bytes": tensors_bytes,
        "safetensors_sha256": tensors_sha,
    }
    save_json_atomic(meta_payload, meta_dest)
    return tensors_dest, meta_dest


def _has_valid_pass1_cache(
    *,
    shard_id: str,
    query_ids_sha256: str,
    expected_candidate_counts: Sequence[int],
    cache_dir: Path,
) -> bool:
    tensors_path = cache_dir / f"{shard_id}.bge_pass1.safetensors"
    meta_path = cache_dir / f"{shard_id}.bge_pass1.meta.json"
    if not tensors_path.is_file() or not meta_path.is_file():
        return False
    try:
        with meta_path.open("r", encoding="utf-8") as stream:
            meta = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(meta, Mapping):
        return False
    if (
        meta.get("shard_id") != shard_id
        or meta.get("query_ids_sha256") != query_ids_sha256
        or meta.get("record_count") != len(expected_candidate_counts)
        or meta.get("candidate_counts") != list(expected_candidate_counts)
    ):
        return False
    expected_bytes = meta.get("safetensors_bytes")
    expected_sha = meta.get("safetensors_sha256")
    if (
        isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or not isinstance(expected_sha, str)
    ):
        return False
    if tensors_path.stat().st_size != expected_bytes:
        return False
    actual_sha, actual_bytes = compute_binary_file_digest(tensors_path)
    return actual_bytes == expected_bytes and actual_sha == expected_sha


def _load_pass1_cached_scores(
    *,
    shard_id: str,
    record_count: int,
    cache_dir: Path,
) -> list[torch.Tensor]:
    from safetensors import safe_open

    tensors_path = cache_dir / f"{shard_id}.bge_pass1.safetensors"
    if not tensors_path.is_file():
        raise FileNotFoundError(f"Pass 1 BGE cache missing for shard {shard_id!r}: {tensors_path}")

    loaded: list[torch.Tensor] = []
    with safe_open(str(tensors_path), framework="pt", device="cpu") as reader:
        for idx in range(record_count):
            key = f"rec_{idx:06d}.bge_scores_fp32"
            tensor = reader.get_tensor(key)
            loaded.append(_ensure_finite_fp32_tensor(tensor, f"cached_{key}"))
    return loaded


def _release_accelerator_memory(*, should_reset_peak_stats: bool) -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if should_reset_peak_stats:
            torch.cuda.reset_peak_memory_stats()


def _remove_dir_if_empty(directory: Path) -> None:
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()


def serialize_extraction_report(report: ExtractionReport) -> dict[str, object]:
    """`ExtractionReport`를 JSON 저장 가능한 표준 딕셔너리로 직렬화한다."""
    payload = asdict(report)
    payload["languages"] = list(report.languages)
    return payload


def _default_extract_progress_log(message: str) -> None:
    print(message, flush=True)


def run_two_pass_extraction(
    config: Phase1Config,
    *,
    records: Sequence[MiraclRecord] | None = None,
    max_queries: int | None = None,
    full_corpus_query_count: int | None = None,
    output_shards_dir: str | Path | None = None,
    pass1_cache_dir: str | Path | None = None,
    report_output_path: str | Path | None = None,
    force_overwrite: bool = False,
    should_cleanup_pass1_cache: bool = True,
    should_cleanup_dry_run_shards: bool = False,
    hf_token: str | None = None,
    bge_scorer_factory: Callable[[], BgeScorerProtocol] | None = None,
    qwen_encoder_factory: Callable[[], QwenEncoderProtocol] | None = None,
    after_pass1_cleanup_hook: Callable[[], None] | None = None,
    progress_fn: Callable[[str], None] | None = _default_extract_progress_log,
) -> ExtractionReport:
    """Pass 1(`BAAI/bge-m3`) → VRAM 완전 해제 → Pass 2(`Qwen3-Embedding-4B`) 순차 추출을 실행한다."""
    import torch
    from dq_embedder.shard_io import TeacherShardRecord, write_teacher_shard_atomic

    if not is_allowed_dataset(config.data.dataset_name):
        raise ValueError(f"Disallowed dataset: {config.data.dataset_name!r}")
    heldout_set = frozenset(config.data.heldout_eval_languages)
    overlap_langs = sorted(set(config.data.languages) & heldout_set)
    if overlap_langs:
        raise ValueError(
            f"Heldout evaluation-only languages {overlap_langs} are forbidden in teacher extraction "
            f"(Fail-Loud per D-011)"
        )

    if records is None:
        loaded_records, detected_total_queries = load_extraction_records(
            config,
            max_queries=max_queries,
        )
        target_records: Sequence[MiraclRecord] = loaded_records
        corpus_total_queries = (
            full_corpus_query_count
            if full_corpus_query_count is not None
            else detected_total_queries
        )
    else:
        target_records = list(records[:max_queries] if max_queries is not None else records)
        if not target_records:
            raise ValueError("records passed to run_two_pass_extraction must be non-empty")
        corpus_total_queries = (
            full_corpus_query_count
            if full_corpus_query_count is not None
            else len(records)
        )

    is_dry_run = max_queries is not None
    tmp_root = Path(config.paths.tmp_dir)
    tmp_existed_before = tmp_root.exists()

    if output_shards_dir is not None:
        resolved_shards_dir = Path(output_shards_dir)
    elif is_dry_run:
        resolved_shards_dir = tmp_root / "phase1b_dryrun_shards"
    else:
        resolved_shards_dir = Path(config.paths.shards_dir)

    resolved_shards_dir.mkdir(parents=True, exist_ok=True)
    extract_manifest_path = (
        resolved_shards_dir / config.teacher_extract.extract_manifest_filename
    )

    if extract_manifest_path.is_file() and not force_overwrite:
        extract_manifest = load_extract_manifest(extract_manifest_path)
    else:
        extract_manifest = {
            "schema_version": EXTRACT_MANIFEST_SCHEMA_VERSION,
            "dataset": config.data.dataset_name,
            "split": config.teacher_extract.extract_split,
            "bge_model_id": config.teacher_extract.bge_model_id,
            "qwen_model_id": config.teacher_extract.qwen_model_id,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "shards": {},
        }

    manifest_shards_map = extract_manifest["shards"]
    if not isinstance(manifest_shards_map, dict):
        raise ValueError("extract_manifest.json 'shards' must be a dict")

    typed_existing_entries = {
        str(k): v for k, v in manifest_shards_map.items() if isinstance(v, Mapping)
    }
    shard_plans = plan_extraction_shards(
        target_records,
        shard_size=config.teacher_extract.shard_size,
        num_shards=config.data.num_shards,
        shards_dir=resolved_shards_dir,
        extract_manifest_entries=typed_existing_entries,
        extract_manifest_filename=config.teacher_extract.extract_manifest_filename,
        heldout_eval_languages=config.data.heldout_eval_languages,
        force_overwrite=force_overwrite,
    )

    pending_plans = [plan for plan in shard_plans if not plan.is_completed]
    skipped_plans = [plan for plan in shard_plans if plan.is_completed]
    skipped_query_total = sum(len(plan.records) for plan in skipped_plans)
    pending_query_total = sum(len(plan.records) for plan in pending_plans)

    # 스킵된 기존 완료 샤드(예: Phase 1-B CJK 48개 샤드)가 extract_manifest["shards"]에 100% 보존되도록 보장한다.
    for skipped_plan in skipped_plans:
        if skipped_plan.shard_id not in manifest_shards_map and skipped_plan.shard_id in typed_existing_entries:
            manifest_shards_map[skipped_plan.shard_id] = dict(
                typed_existing_entries[skipped_plan.shard_id]
            )

    if progress_fn is not None:
        skipped_langs = sorted({plan.lang for plan in skipped_plans})
        pending_langs = sorted({plan.lang for plan in pending_plans})
        progress_fn(
            f"[extract:plan] mode={'dry_run' if is_dry_run else 'full'} "
            f"total_shards={len(shard_plans)} | skipped={len(skipped_plans)} shards "
            f"({skipped_query_total}q, langs={skipped_langs}) | "
            f"pending={len(pending_plans)} shards ({pending_query_total}q, langs={pending_langs})"
        )

    selected_by_shard: dict[str, list[SelectedCandidates]] = {}
    for plan in pending_plans:
        selected_by_shard[plan.shard_id] = [
            select_candidate_passages(rec, max_candidates=config.data.top_k_candidates)
            for rec in plan.records
        ]

    resolved_cache_dir = (
        Path(pass1_cache_dir)
        if pass1_cache_dir is not None
        else (tmp_root / "phase1b_pass1_bge_cache")
    )

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        total_vram_mb = float(torch.cuda.get_device_properties(0).total_memory) / float(1024**2)
    else:
        device_name = "cpu"
        total_vram_mb = 0.0

    # ---------------- Pass 1: BAAI/bge-m3 단독 추출 ----------------
    _release_accelerator_memory(should_reset_peak_stats=True)
    pass1_started = time.perf_counter()
    pass1_queries = 0
    pass1_passages = 0

    plans_needing_pass1 = [
        plan
        for plan in pending_plans
        if force_overwrite
        or not _has_valid_pass1_cache(
            shard_id=plan.shard_id,
            query_ids_sha256=plan.query_ids_sha256,
            expected_candidate_counts=[
                len(item.candidate_doc_ids) for item in selected_by_shard[plan.shard_id]
            ],
            cache_dir=resolved_cache_dir,
        )
    ]

    if plans_needing_pass1:
        bge_scorer: BgeScorerProtocol | None = (
            bge_scorer_factory()
            if bge_scorer_factory is not None
            else BgeM3HybridScorer.from_pretrained(
                config.teacher_extract.bge_model_id,
                amp_dtype=config.runtime.amp_dtype,
                attn_implementation=config.teacher_extract.attn_implementation,
                max_seq_length=config.teacher_extract.max_seq_length,
                batch_size=config.teacher_extract.bge_batch_size,
                mode_weights=config.teacher_extract.bge_mode_weights,
                hf_token=hf_token,
            )
        )
        try:
            total_p1_shards = len(plans_needing_pass1)
            for p1_idx, plan in enumerate(plans_needing_pass1, 1):
                shard_items = selected_by_shard[plan.shard_id]
                bge_scores_list = bge_scorer.score_candidates_batch(shard_items)
                if len(bge_scores_list) != len(shard_items):
                    raise RuntimeError(
                        f"BGE scorer returned {len(bge_scores_list)} results for "
                        f"{len(shard_items)} queries in shard {plan.shard_id!r}"
                    )
                _save_pass1_cache_atomic(
                    shard_id=plan.shard_id,
                    query_ids_sha256=plan.query_ids_sha256,
                    bge_scores_list=bge_scores_list,
                    cache_dir=resolved_cache_dir,
                )
                shard_passages = sum(len(item.candidate_doc_ids) for item in shard_items)
                pass1_queries += len(shard_items)
                pass1_passages += shard_passages
                if progress_fn is not None:
                    elapsed_now = time.perf_counter() - pass1_started
                    progress_fn(
                        f"[Pass1 BGE-M3] shard {p1_idx}/{total_p1_shards} "
                        f"({plan.shard_id}, lang={plan.lang}): "
                        f"queries={len(shard_items)}, passages={shard_passages}, "
                        f"done_q={pass1_queries}, elapsed={elapsed_now:.1f}s"
                    )
        finally:
            bge_scorer = None
            del bge_scorer

    pass1_elapsed = max(time.perf_counter() - pass1_started, 1.0e-9)
    pass1_peak_vram_bytes = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )
    _release_accelerator_memory(should_reset_peak_stats=True)
    if after_pass1_cleanup_hook is not None:
        after_pass1_cleanup_hook()

    pass1_metrics = PassMetrics(
        pass_name="pass1_bge_m3",
        model_id=config.teacher_extract.bge_model_id,
        processed_queries=pass1_queries,
        processed_passages=pass1_passages,
        elapsed_sec=pass1_elapsed,
        queries_per_sec=float(pass1_queries) / pass1_elapsed if pass1_queries > 0 else 0.0,
        passages_per_sec=float(pass1_passages) / pass1_elapsed if pass1_passages > 0 else 0.0,
        peak_vram_bytes=pass1_peak_vram_bytes,
        peak_vram_mb=float(pass1_peak_vram_bytes) / float(1024**2),
    )

    # ---------------- Pass 2: Qwen/Qwen3-Embedding-4B 단독 추출 ----------------
    pass2_started = time.perf_counter()
    pass2_queries = 0
    pass2_passages = 0
    written_shards = 0

    if pending_plans:
        qwen_encoder: QwenEncoderProtocol | None = (
            qwen_encoder_factory()
            if qwen_encoder_factory is not None
            else Qwen3DenseEncoder.from_pretrained(
                config.teacher_extract.qwen_model_id,
                query_instruction=config.teacher_extract.qwen_query_instruction,
                amp_dtype=config.runtime.amp_dtype,
                attn_implementation=config.teacher_extract.attn_implementation,
                max_seq_length=config.teacher_extract.max_seq_length,
                batch_size=config.teacher_extract.qwen_batch_size,
                hf_token=hf_token,
            )
        )
        try:
            total_p2_shards = len(pending_plans)
            for p2_idx, plan in enumerate(pending_plans, 1):
                assert plan.manifest_jsonl_path is not None
                assert plan.safetensors_path is not None
                shard_items = selected_by_shard[plan.shard_id]

                cached_bge_scores = _load_pass1_cached_scores(
                    shard_id=plan.shard_id,
                    record_count=len(shard_items),
                    cache_dir=resolved_cache_dir,
                )
                qwen_outputs = qwen_encoder.extract_candidates_batch(shard_items)
                if len(qwen_outputs) != len(shard_items):
                    raise RuntimeError(
                        f"Qwen encoder returned {len(qwen_outputs)} results for "
                        f"{len(shard_items)} queries in shard {plan.shard_id!r}"
                    )

                shard_records: list[TeacherShardRecord] = []
                for item, bge_scores, (qwen_scores, qwen_doc_vecs_fp16) in zip(
                    shard_items,
                    cached_bge_scores,
                    qwen_outputs,
                ):
                    verified_qwen = _ensure_finite_fp32_tensor(
                        qwen_scores,
                        f"qwen_scores[{item.query_id}]",
                    )
                    verified_bge = _ensure_finite_fp32_tensor(
                        bge_scores,
                        f"bge_scores[{item.query_id}]",
                    )
                    if not bool(torch.isfinite(qwen_doc_vecs_fp16).all()):
                        raise FloatingPointError(
                            f"Non-finite FP16 doc embedding in query {item.query_id!r}"
                        )
                    shard_records.append(
                        TeacherShardRecord(
                            query_id=item.query_id,
                            lang=item.lang,
                            positive_doc_id=item.primary_positive_doc_id,
                            top_k_doc_ids=item.candidate_doc_ids,
                            embeddings_fp16=qwen_doc_vecs_fp16,
                            qwen_scores_fp32=verified_qwen,
                            bge_scores_fp32=verified_bge,
                            extra_metadata={
                                "positive_doc_ids_json": json.dumps(
                                    list(item.positive_doc_ids),
                                    ensure_ascii=False,
                                ),
                            },
                        )
                    )

                written_count = write_teacher_shard_atomic(
                    shard_records,
                    plan.manifest_jsonl_path,
                    plan.safetensors_path,
                )
                manifest_sha, manifest_bytes, manifest_lines = compute_manifest_jsonl_digest(
                    plan.manifest_jsonl_path
                )
                tensors_sha, tensors_bytes = compute_binary_file_digest(plan.safetensors_path)
                if manifest_lines != written_count:
                    raise RuntimeError(
                        f"Shard manifest line count mismatch for {plan.shard_id!r}: "
                        f"{manifest_lines} != {written_count}"
                    )

                shard_passage_count = sum(len(item.candidate_doc_ids) for item in shard_items)
                manifest_shards_map[plan.shard_id] = {
                    "shard_id": plan.shard_id,
                    "lang": plan.lang,
                    "bucket_id": plan.bucket_id,
                    "chunk_index": plan.chunk_index,
                    "record_count": written_count,
                    "passage_count": shard_passage_count,
                    "query_ids_sha256": plan.query_ids_sha256,
                    "manifest_filename": plan.manifest_jsonl_path.name,
                    "manifest_bytes": manifest_bytes,
                    "manifest_sha256": manifest_sha,
                    "safetensors_filename": plan.safetensors_path.name,
                    "safetensors_bytes": tensors_bytes,
                    "safetensors_sha256": tensors_sha,
                }
                extract_manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
                save_json_atomic(extract_manifest, extract_manifest_path)

                if should_cleanup_pass1_cache:
                    for suffix in (".bge_pass1.safetensors", ".bge_pass1.meta.json"):
                        cache_file = resolved_cache_dir / f"{plan.shard_id}{suffix}"
                        if cache_file.exists():
                            cache_file.unlink()

                written_shards += 1
                pass2_queries += len(shard_items)
                pass2_passages += shard_passage_count
                if progress_fn is not None:
                    elapsed_now = time.perf_counter() - pass2_started
                    progress_fn(
                        f"[Pass2 Qwen3-4B] shard {p2_idx}/{total_p2_shards} "
                        f"({plan.shard_id}, lang={plan.lang}): "
                        f"queries={written_count}, passages={shard_passage_count}, "
                        f"done_q={pass2_queries}/{pending_query_total}, "
                        f"total_manifest_shards={len(manifest_shards_map)}, "
                        f"elapsed={elapsed_now:.1f}s"
                    )
        finally:
            qwen_encoder = None
            del qwen_encoder

    pass2_elapsed = max(time.perf_counter() - pass2_started, 1.0e-9)
    pass2_peak_vram_bytes = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )
    _release_accelerator_memory(should_reset_peak_stats=False)

    if not extract_manifest_path.is_file() or (skipped_plans and not pending_plans):
        extract_manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_json_atomic(extract_manifest, extract_manifest_path)

    pass2_metrics = PassMetrics(
        pass_name="pass2_qwen3_4b",
        model_id=config.teacher_extract.qwen_model_id,
        processed_queries=pass2_queries,
        processed_passages=pass2_passages,
        elapsed_sec=pass2_elapsed,
        queries_per_sec=float(pass2_queries) / pass2_elapsed if pass2_queries > 0 else 0.0,
        passages_per_sec=float(pass2_passages) / pass2_elapsed if pass2_passages > 0 else 0.0,
        peak_vram_bytes=pass2_peak_vram_bytes,
        peak_vram_mb=float(pass2_peak_vram_bytes) / float(1024**2),
    )

    total_shard_bytes = 0
    for plan in shard_plans:
        entry = manifest_shards_map.get(plan.shard_id)
        if isinstance(entry, Mapping):
            m_bytes = entry.get("manifest_bytes", 0)
            t_bytes = entry.get("safetensors_bytes", 0)
            if isinstance(m_bytes, int) and isinstance(t_bytes, int):
                total_shard_bytes += m_bytes + t_bytes

    budget_estimate: ExtractionBudgetEstimate | None = None
    if pass2_queries > 0 and pass1_queries > 0 and corpus_total_queries > 0:
        budget_estimate = extrapolate_extraction_budget(
            DryRunMetrics(
                measured_queries=pass2_queries,
                measured_passages=pass2_passages,
                pass1_elapsed_sec=pass1_elapsed,
                pass2_elapsed_sec=pass2_elapsed,
                measured_shard_bytes=total_shard_bytes,
                pass1_peak_vram_mb=pass1_metrics.peak_vram_mb,
                pass2_peak_vram_mb=pass2_metrics.peak_vram_mb,
                total_vram_mb=total_vram_mb,
            ),
            total_queries=corpus_total_queries,
        )

    if should_cleanup_pass1_cache:
        _remove_dir_if_empty(resolved_cache_dir)
    if is_dry_run and should_cleanup_dry_run_shards and resolved_shards_dir.is_dir():
        shutil.rmtree(resolved_shards_dir)
    if not tmp_existed_before:
        _remove_dir_if_empty(tmp_root)

    resolved_report_str = str(Path(report_output_path)) if report_output_path is not None else None
    report = ExtractionReport(
        schema_version=EXTRACTION_REPORT_SCHEMA_VERSION,
        mode="dry_run" if is_dry_run else "full",
        split=config.teacher_extract.extract_split,
        languages=config.data.languages,
        device_name=device_name,
        total_vram_mb=total_vram_mb,
        total_planned_queries=len(target_records),
        newly_extracted_queries=pass2_queries,
        skipped_queries=sum(len(plan.records) for plan in skipped_plans),
        newly_extracted_passages=pass2_passages,
        total_shards=len(shard_plans),
        written_shards=written_shards,
        skipped_shards=len(skipped_plans),
        total_shard_bytes=total_shard_bytes,
        total_shard_mb=float(total_shard_bytes) / float(1024**2),
        has_zero_non_finite=True,
        pass1_metrics=pass1_metrics,
        pass2_metrics=pass2_metrics,
        budget_estimate=budget_estimate,
        extract_manifest_path=str(extract_manifest_path),
        report_path=resolved_report_str,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )

    if report_output_path is not None:
        save_json_atomic(serialize_extraction_report(report), report_output_path)

    return report


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 1-B offline two-pass dual-teacher extraction."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to Phase 1 TOML configuration (e.g. configs/phase1_cjk.toml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run measurement gate on dry_run_max_queries only.",
    )
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Re-extract shards even if valid outputs already exist.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    config = load_phase1_config(args.config)
    hf_token = os.environ.get("HF_TOKEN")
    max_queries = config.teacher_extract.dry_run_max_queries if args.dry_run else None
    report_path = (
        Path(config.storage.logs_dir) / config.teacher_extract.dry_run_report_filename
        if args.dry_run
        else Path(config.storage.logs_dir) / config.teacher_extract.full_extract_report_filename
    )
    report = run_two_pass_extraction(
        config,
        max_queries=max_queries,
        report_output_path=report_path,
        force_overwrite=bool(args.force_overwrite),
        should_cleanup_dry_run_shards=bool(args.dry_run),
        hf_token=hf_token,
    )
    print(json.dumps(serialize_extraction_report(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
