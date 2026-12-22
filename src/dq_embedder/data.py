"""MIRACL 단일 화이트리스트 사전 Prep, 스트리밍 로더, 단일 언어 배치 및 결정론적 샤딩 (표준 라이브러리 전용).

수백만 문서를 담은 `miracl-corpus` 전체를 메모리에 올리면 노트북/VM RAM OOM이 발생하므로,
상한 크기가 보장된 `topics`/`qrels`에서 참조 문서 ID 집합만 먼저 추출한 뒤 본문 코퍼스는
제너레이터로 라인 단위 스트리밍 필터링하여 원자적으로 정규화 JSONL을 생성한다 (`D-005`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from typing import TextIO

from dq_embedder.config import is_allowed_dataset


@dataclass(frozen=True)
class MiraclRecord:
    """사전 Prep을 통과한 단일 질의 기준 MIRACL 정규화 레코드."""

    query_id: str
    lang: str
    query_text: str
    positive_doc_ids: tuple[str, ...]
    negative_doc_ids: tuple[str, ...]
    documents: Mapping[str, str]
    dataset: str = "miracl"

    def __post_init__(self) -> None:
        if not is_allowed_dataset(self.dataset):
            raise ValueError(f"Disallowed dataset in MiraclRecord: {self.dataset!r}")
        if not self.query_id.strip():
            raise ValueError("MiraclRecord.query_id must be non-empty")
        if not self.lang.strip():
            raise ValueError("MiraclRecord.lang must be non-empty")
        if not self.query_text.strip():
            raise ValueError("MiraclRecord.query_text must be non-empty")
        if not self.positive_doc_ids:
            raise ValueError(f"MiraclRecord ({self.query_id}) requires at least one positive_doc_id")

    @property
    def query(self) -> str:
        """질의 본문 텍스트 별칭 프로퍼티."""
        return self.query_text

    @property
    def positive_passages(self) -> tuple[str, ...]:
        """양성 문서 ID 순서에 대응하는 정규화 본문 패시지 튜플."""
        return tuple(
            self.documents[doc_id] for doc_id in self.positive_doc_ids if doc_id in self.documents
        )

    @property
    def negative_passages(self) -> tuple[str, ...]:
        """음성 문서 ID 순서에 대응하는 정규화 본문 패시지 튜플."""
        return tuple(
            self.documents[doc_id] for doc_id in self.negative_doc_ids if doc_id in self.documents
        )


@dataclass(frozen=True)
class SingleLangBatch:
    """`formal/DqEmbedder/Data.lean`의 `SingleLangBatch` 불변식을 강제하는 단일 언어 미니배치."""

    lang: str
    records: tuple[MiraclRecord, ...]

    def __post_init__(self) -> None:
        if not self.lang.strip():
            raise ValueError("SingleLangBatch.lang must be non-empty")
        if not self.records:
            raise ValueError("SingleLangBatch.records must be non-empty")
        for record in self.records:
            if record.lang != self.lang:
                raise ValueError(
                    f"Cross-language contamination in SingleLangBatch({self.lang!r}): "
                    f"found record {record.query_id!r} with lang={record.lang!r}"
                )


@dataclass(frozen=True)
class PrepStats:
    """1회 MIRACL Prep 실행 중 관측된 행 수 및 스킵 카운터 통계."""

    total_topic_rows: int
    skipped_topic_rows: int
    total_qrel_rows: int
    skipped_qrel_rows: int
    total_corpus_rows: int
    skipped_corpus_rows: int
    matched_doc_count: int
    written_query_count: int


@dataclass(frozen=True)
class SplitWriteStats:
    """단일 `(lang, split)` 정규화 JSONL 원자적 기록 결과 통계."""

    written_query_count: int
    positive_passage_count: int
    negative_passage_count: int


def is_monolingual_batch(batch: SingleLangBatch) -> bool:
    """배치 내 모든 레코드가 배치 언어 코드와 일치하는지 검사한다."""
    return len(batch.records) > 0 and all(record.lang == batch.lang for record in batch.records)


def _check_corrupt_ratio(
    skipped_rows: int,
    total_rows: int,
    max_corrupt_row_ratio: float,
    source_label: str,
) -> None:
    """파싱 불량 행을 조용히 삼키지 않고 허용 비율 초과 시 즉시 예외를 발생시킨다."""
    if max_corrupt_row_ratio < 0.0 or max_corrupt_row_ratio >= 1.0:
        raise ValueError(f"max_corrupt_row_ratio must be in [0.0, 1.0), got {max_corrupt_row_ratio}")
    if total_rows == 0:
        return
    observed_ratio = skipped_rows / total_rows
    if observed_ratio > max_corrupt_row_ratio:
        raise ValueError(
            f"Corrupt row ratio {observed_ratio:.4f} ({skipped_rows}/{total_rows}) in {source_label} "
            f"exceeded max_corrupt_row_ratio={max_corrupt_row_ratio:.4f}"
        )


def _open_text_stream(file_path: Path) -> TextIO:
    if file_path.suffix == ".gz":
        return gzip.open(file_path, mode="rt", encoding="utf-8")
    return file_path.open(mode="r", encoding="utf-8")


def load_miracl_topics_tsv(
    topics_paths: Iterable[str | Path],
    *,
    max_corrupt_row_ratio: float = 0.01,
) -> tuple[dict[str, str], int, int]:
    """상한 크기가 보장된 `miracl/miracl` topics TSV 파일들에서 `query_id -> query_text`를 로드한다."""
    queries_by_id: dict[str, str] = {}
    total_rows = 0
    skipped_rows = 0

    for raw_path in topics_paths:
        resolved = Path(raw_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"MIRACL topics file not found: {resolved}")
        with _open_text_stream(resolved) as stream:
            for raw_line in stream:
                stripped = raw_line.rstrip("\r\n")
                if not stripped:
                    continue
                total_rows += 1
                columns = stripped.split("\t")
                if len(columns) < 2:
                    skipped_rows += 1
                    continue
                query_id = columns[0].strip()
                query_text = columns[1].strip()
                if not query_id or not query_text:
                    skipped_rows += 1
                    continue
                queries_by_id[query_id] = query_text

    _check_corrupt_ratio(skipped_rows, total_rows, max_corrupt_row_ratio, "topics_tsv")
    return queries_by_id, total_rows, skipped_rows


def load_miracl_qrels_tsv(
    qrels_paths: Iterable[str | Path],
    *,
    max_corrupt_row_ratio: float = 0.01,
) -> tuple[dict[str, list[str]], dict[str, list[str]], int, int]:
    """TREC 4열 형식(`qid Q0 docid rel`) qrels에서 질의별 양성/음성 문서 ID 목록을 구성한다."""
    positives_by_query: dict[str, list[str]] = {}
    negatives_by_query: dict[str, list[str]] = {}
    total_rows = 0
    skipped_rows = 0

    for raw_path in qrels_paths:
        resolved = Path(raw_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"MIRACL qrels file not found: {resolved}")
        with _open_text_stream(resolved) as stream:
            for raw_line in stream:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                total_rows += 1
                parts = stripped.split()
                if len(parts) < 4:
                    skipped_rows += 1
                    continue
                query_id, _, doc_id, rel_token = parts[0], parts[1], parts[2], parts[3]
                try:
                    relevance = int(rel_token)
                except ValueError:
                    skipped_rows += 1
                    continue
                if not query_id or not doc_id:
                    skipped_rows += 1
                    continue
                if relevance > 0:
                    pos_list = positives_by_query.setdefault(query_id, [])
                    if doc_id not in pos_list:
                        pos_list.append(doc_id)
                else:
                    neg_list = negatives_by_query.setdefault(query_id, [])
                    if doc_id not in neg_list:
                        neg_list.append(doc_id)

    _check_corrupt_ratio(skipped_rows, total_rows, max_corrupt_row_ratio, "qrels_tsv")
    return positives_by_query, negatives_by_query, total_rows, skipped_rows


def iter_filtered_corpus_documents(
    corpus_paths: Iterable[str | Path],
    required_doc_ids: frozenset[str],
    *,
    max_corrupt_row_ratio: float = 0.01,
    stats_sink: list[int] | None = None,
) -> Iterator[tuple[str, str]]:
    """`miracl-corpus` `.jsonl`/`.jsonl.gz`를 스트리밍 순회하며 필요한 `docid`만 방출한다."""
    total_rows = 0
    skipped_rows = 0

    for raw_path in corpus_paths:
        resolved = Path(raw_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"MIRACL corpus file not found: {resolved}")
        with _open_text_stream(resolved) as stream:
            for raw_line in stream:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                total_rows += 1
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError:
                    skipped_rows += 1
                    continue
                if not isinstance(payload, Mapping):
                    skipped_rows += 1
                    continue
                doc_id = payload.get("docid")
                text_body = payload.get("text")
                title = payload.get("title", "")
                if not isinstance(doc_id, str) or not doc_id.strip():
                    skipped_rows += 1
                    continue
                if not isinstance(text_body, str) or not isinstance(title, str):
                    skipped_rows += 1
                    continue
                if doc_id not in required_doc_ids:
                    continue
                combined_text = f"{title.strip()}\n{text_body.strip()}".strip() if title.strip() else text_body.strip()
                if not combined_text:
                    skipped_rows += 1
                    continue
                yield doc_id, combined_text

    if stats_sink is not None:
        stats_sink.clear()
        stats_sink.extend([total_rows, skipped_rows])
    _check_corrupt_ratio(skipped_rows, total_rows, max_corrupt_row_ratio, "miracl_corpus")


def select_eligible_query_ids(
    queries_by_id: Mapping[str, str],
    positives_by_query: Mapping[str, Iterable[str]],
) -> tuple[str, ...]:
    """양성 판정 문서가 최소 1개 존재하는 질의 ID만 정렬된 순서로 선별한다."""
    eligible: list[str] = []
    for query_id in sorted(queries_by_id.keys()):
        if any(True for _ in positives_by_query.get(query_id, ())):
            eligible.append(query_id)
    return tuple(eligible)


def collect_required_doc_ids(
    eligible_query_ids: Iterable[str],
    positives_by_query: Mapping[str, Iterable[str]],
    negatives_by_query: Mapping[str, Iterable[str]],
) -> frozenset[str]:
    """선별된 질의들이 참조하는 양성·음성 문서 ID 합집합을 구성한다."""
    required: set[str] = set()
    for query_id in eligible_query_ids:
        required.update(positives_by_query.get(query_id, ()))
        required.update(negatives_by_query.get(query_id, ()))
    return frozenset(required)


def write_normalized_miracl_split_atomic(
    *,
    lang: str,
    eligible_query_ids: Iterable[str],
    queries_by_id: Mapping[str, str],
    positives_by_query: Mapping[str, Iterable[str]],
    negatives_by_query: Mapping[str, Iterable[str]],
    matched_docs: Mapping[str, str],
    output_jsonl_path: str | Path,
) -> SplitWriteStats:
    """필터링된 본문 사전을 이용해 `MiraclRecord` 호환 정규화 JSONL을 원자적으로 저장한다."""
    if not lang.strip():
        raise ValueError("lang must be a non-empty language code")

    destination = Path(output_jsonl_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    written_queries = 0
    positive_passages_total = 0
    negative_passages_total = 0
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.tmp_",
            suffix=".jsonl",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            for query_id in eligible_query_ids:
                present_positives = [
                    doc_id
                    for doc_id in positives_by_query.get(query_id, ())
                    if doc_id in matched_docs
                ]
                if not present_positives:
                    continue
                present_negatives = [
                    doc_id
                    for doc_id in negatives_by_query.get(query_id, ())
                    if doc_id in matched_docs and doc_id not in present_positives
                ]
                referenced_ids = present_positives + present_negatives
                record_payload = {
                    "dataset": "miracl",
                    "lang": lang,
                    "query_id": query_id,
                    "query_text": queries_by_id[query_id],
                    "positive_doc_ids": present_positives,
                    "negative_doc_ids": present_negatives,
                    "documents": {doc_id: matched_docs[doc_id] for doc_id in referenced_ids},
                }
                temp_file.write(json.dumps(record_payload, ensure_ascii=False) + "\n")
                written_queries += 1
                positive_passages_total += len(present_positives)
                negative_passages_total += len(present_negatives)

            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise

    return SplitWriteStats(
        written_query_count=written_queries,
        positive_passage_count=positive_passages_total,
        negative_passage_count=negative_passages_total,
    )


def prepare_miracl_jsonl_atomic(
    *,
    lang: str,
    topics_paths: Iterable[str | Path],
    qrels_paths: Iterable[str | Path],
    corpus_paths: Iterable[str | Path],
    output_jsonl_path: str | Path,
    max_corrupt_row_ratio: float = 0.01,
) -> PrepStats:
    """단일 언어 MIRACL `topics`/`qrels`와 스트리밍 코퍼스를 결합해 정규화 JSONL을 원자적으로 생성한다."""
    if not lang.strip():
        raise ValueError("lang must be a non-empty language code")

    queries_by_id, total_topics, skipped_topics = load_miracl_topics_tsv(
        topics_paths,
        max_corrupt_row_ratio=max_corrupt_row_ratio,
    )
    positives_by_query, negatives_by_query, total_qrels, skipped_qrels = load_miracl_qrels_tsv(
        qrels_paths,
        max_corrupt_row_ratio=max_corrupt_row_ratio,
    )

    eligible_query_ids = select_eligible_query_ids(queries_by_id, positives_by_query)
    required_doc_ids = collect_required_doc_ids(
        eligible_query_ids,
        positives_by_query,
        negatives_by_query,
    )

    corpus_counters: list[int] = []
    matched_docs: dict[str, str] = {}
    for doc_id, combined_text in iter_filtered_corpus_documents(
        corpus_paths,
        required_doc_ids,
        max_corrupt_row_ratio=max_corrupt_row_ratio,
        stats_sink=corpus_counters,
    ):
        matched_docs[doc_id] = combined_text

    total_corpus = corpus_counters[0] if corpus_counters else 0
    skipped_corpus = corpus_counters[1] if corpus_counters else 0

    write_stats = write_normalized_miracl_split_atomic(
        lang=lang,
        eligible_query_ids=eligible_query_ids,
        queries_by_id=queries_by_id,
        positives_by_query=positives_by_query,
        negatives_by_query=negatives_by_query,
        matched_docs=matched_docs,
        output_jsonl_path=output_jsonl_path,
    )

    return PrepStats(
        total_topic_rows=total_topics,
        skipped_topic_rows=skipped_topics,
        total_qrel_rows=total_qrels,
        skipped_qrel_rows=skipped_qrels,
        total_corpus_rows=total_corpus,
        skipped_corpus_rows=skipped_corpus,
        matched_doc_count=len(matched_docs),
        written_query_count=write_stats.written_query_count,
    )


def _parse_miracl_record_payload(payload: Mapping[str, object]) -> MiraclRecord:
    dataset = payload.get("dataset")
    lang = payload.get("lang")
    query_id = payload.get("query_id")
    query_text = payload.get("query_text")
    positive_ids = payload.get("positive_doc_ids")
    negative_ids = payload.get("negative_doc_ids")
    documents = payload.get("documents")

    if not isinstance(dataset, str) or not is_allowed_dataset(dataset):
        raise ValueError(f"Invalid or disallowed dataset in normalized JSONL: {dataset!r}")
    if not isinstance(lang, str) or not isinstance(query_id, str) or not isinstance(query_text, str):
        raise ValueError("lang, query_id, and query_text must be strings")
    if not isinstance(positive_ids, list) or not all(isinstance(item, str) for item in positive_ids):
        raise ValueError("positive_doc_ids must be a list of strings")
    if not isinstance(negative_ids, list) or not all(isinstance(item, str) for item in negative_ids):
        raise ValueError("negative_doc_ids must be a list of strings")
    if not isinstance(documents, Mapping):
        raise ValueError("documents must be a mapping of doc_id -> text")
    typed_docs: dict[str, str] = {}
    for doc_key, doc_val in documents.items():
        if not isinstance(doc_key, str) or not isinstance(doc_val, str):
            raise ValueError("documents entries must be str -> str")
        typed_docs[doc_key] = doc_val

    return MiraclRecord(
        query_id=query_id,
        lang=lang,
        query_text=query_text,
        positive_doc_ids=tuple(positive_ids),
        negative_doc_ids=tuple(negative_ids),
        documents=typed_docs,
        dataset=dataset,
    )


def iter_miracl_records(
    jsonl_path: str | Path,
    *,
    max_corrupt_row_ratio: float = 0.01,
) -> Iterator[MiraclRecord]:
    """정규화 MIRACL JSONL 파일을 전체 메모리 적재 없이 라인 단위 제너레이터로 순회한다."""
    resolved = Path(jsonl_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Normalized MIRACL JSONL not found: {resolved}")

    total_rows = 0
    skipped_rows = 0

    with _open_text_stream(resolved) as stream:
        for raw_line in stream:
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_rows += 1
            try:
                raw_obj = json.loads(stripped)
                if not isinstance(raw_obj, Mapping):
                    raise ValueError("Row JSON must be an object")
                record = _parse_miracl_record_payload(raw_obj)
            except (json.JSONDecodeError, ValueError) as exc:
                # 비허용 데이터셋(예: mmarco) 혼입은 데이터 손상이 아니라 라이선스 위반이므로 즉시 차단한다.
                if isinstance(exc, ValueError) and "disallowed dataset" in str(exc).lower():
                    raise
                skipped_rows += 1
                continue
            yield record

    _check_corrupt_ratio(skipped_rows, total_rows, max_corrupt_row_ratio, str(resolved))


def compute_multinomial_language_weights(
    language_record_counts: Mapping[str, int],
    *,
    alpha: float = 0.5,
) -> dict[str, float]:
    """언어별 샘플 수 $n_l$에 대해 다항 평활화 분포 $p_l = n_l^\\alpha / \\sum_k n_k^\\alpha$를 계산한다 (D-005)."""
    if alpha <= 0.0:
        raise ValueError(f"Multinomial smoothing alpha must be positive, got {alpha}")
    if not language_record_counts:
        raise ValueError("language_record_counts must be non-empty")

    unnormalized: dict[str, float] = {}
    total_mass = 0.0
    for lang, record_count in sorted(language_record_counts.items()):
        if isinstance(record_count, bool) or not isinstance(record_count, int) or record_count <= 0:
            raise ValueError(f"Record count for {lang!r} must be a positive int, got {record_count!r}")
        weight = float(record_count) ** alpha
        unnormalized[lang] = weight
        total_mass += weight

    return {lang: weight / total_mass for lang, weight in unnormalized.items()}


def iter_single_lang_batches(
    language_streams: Mapping[str, Iterable[MiraclRecord]],
    batch_size: int,
    *,
    language_record_counts: Mapping[str, int] | None = None,
    alpha: float = 0.5,
    seed: int = 42,
    should_drop_incomplete: bool = False,
) -> Iterator[SingleLangBatch]:
    """다항 샘플링(`alpha = 0.5`)으로 언어를 선택하며 단일 언어 미니배치(`SingleLangBatch`)만 방출한다."""
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not language_streams:
        raise ValueError("language_streams must be non-empty")

    if language_record_counts is not None:
        sampling_weights = compute_multinomial_language_weights(language_record_counts, alpha=alpha)
    else:
        uniform_counts = {lang: 1 for lang in language_streams}
        sampling_weights = compute_multinomial_language_weights(uniform_counts, alpha=alpha)

    iterators: dict[str, Iterator[MiraclRecord]] = {
        lang: iter(stream) for lang, stream in sorted(language_streams.items())
    }
    peeks: dict[str, MiraclRecord] = {}
    active_languages: list[str] = []

    for lang, stream_iter in iterators.items():
        if lang not in sampling_weights:
            raise ValueError(f"Missing sampling weight for language {lang!r}")
        try:
            first_record = next(stream_iter)
        except StopIteration:
            continue
        if first_record.lang != lang:
            raise ValueError(
                f"Language stream {lang!r} yielded record {first_record.query_id!r} with lang={first_record.lang!r}"
            )
        peeks[lang] = first_record
        active_languages.append(lang)

    rng = random.Random(seed)

    while active_languages:
        weights = [sampling_weights[lang] for lang in active_languages]
        chosen_lang = rng.choices(active_languages, weights=weights, k=1)[0]
        stream_iter = iterators[chosen_lang]

        collected: list[MiraclRecord] = [peeks.pop(chosen_lang)]
        while len(collected) < batch_size:
            try:
                next_record = next(stream_iter)
            except StopIteration:
                break
            if next_record.lang != chosen_lang:
                raise ValueError(
                    f"Language stream {chosen_lang!r} yielded record {next_record.query_id!r} "
                    f"with mismatched lang={next_record.lang!r}"
                )
            collected.append(next_record)

        try:
            next_peek = next(stream_iter)
            if next_peek.lang != chosen_lang:
                raise ValueError(
                    f"Language stream {chosen_lang!r} yielded record {next_peek.query_id!r} "
                    f"with mismatched lang={next_peek.lang!r}"
                )
            peeks[chosen_lang] = next_peek
        except StopIteration:
            active_languages.remove(chosen_lang)

        if len(collected) < batch_size and should_drop_incomplete:
            continue
        yield SingleLangBatch(lang=chosen_lang, records=tuple(collected))


def compute_deterministic_shard_from_digest(sha256_digest_int: int, num_shards: int) -> int:
    """`formal/DqEmbedder/Data.lean`의 `deterministicShardIndex`와 정확히 일치하는 모듈러 사상."""
    if isinstance(sha256_digest_int, bool) or sha256_digest_int < 0:
        raise ValueError(f"sha256_digest_int must be a non-negative integer, got {sha256_digest_int!r}")
    if isinstance(num_shards, bool) or num_shards <= 0:
        raise ValueError(f"num_shards must be a positive integer, got {num_shards!r}")
    return sha256_digest_int % num_shards


def compute_deterministic_shard_index(lang: str, query_id: str, num_shards: int) -> int:
    """`PYTHONHASHSEED`에 영향받지 않도록 `sha256(f"{lang}:{query_id}")`로 결정론적 샤드 번호를 계산한다."""
    if not lang.strip() or not query_id.strip():
        raise ValueError("lang and query_id must be non-empty strings")
    canonical_key = f"{lang}:{query_id}".encode("utf-8")
    digest_bytes = hashlib.sha256(canonical_key).digest()
    digest_int = int.from_bytes(digest_bytes, byteorder="big", signed=False)
    return compute_deterministic_shard_from_digest(digest_int, num_shards)
