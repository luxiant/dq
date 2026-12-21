"""2교사 오프라인 추출 샤드의 원자적 쓰기 및 스트리밍 읽기 (`D-005`).

디스크 용량 폭발을 유발하는 원시 어텐션 맵 저장을 스키마·키 검증 단계에서 원천 차단하고,
JSONL 매니페스트와 `.safetensors` 텐서 파일을 분리하여 스트리밍 학습 시 필요한 레코드의
FP16 정규화 벡터와 상위 `K <= 16` 두 교사 FP32 점수만 지연 로드한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from dq_embedder.config import TOP_K_CANDIDATES_MAX

_FORBIDDEN_ATTENTION_SUBSTRINGS: tuple[str, ...] = (
    "attention",
    "attn",
    "qk_map",
    "qk_scores",
)


def has_forbidden_attention_key(key_name: str) -> bool:
    """키 이름에 원시 어텐션 맵 관련 식별자가 포함되어 있는지 판정한다 (`D-005`)."""
    lowered = key_name.lower()
    return any(token in lowered for token in _FORBIDDEN_ATTENTION_SUBSTRINGS)


def validate_shard_tensor_keys(tensor_keys: Iterable[str]) -> None:
    """어텐션 맵 계열 텐서 키가 단 하나라도 포함되면 즉시 `ValueError`로 차단한다."""
    for key_name in tensor_keys:
        if has_forbidden_attention_key(key_name):
            raise ValueError(
                f"Raw attention map storage is strictly forbidden in teacher shards (D-005): {key_name!r}"
            )


@dataclass(frozen=True)
class TeacherShardRecord:
    """단일 질의에 대한 2교사 오프라인 추출 레코드(`formal/DqEmbedder/Data.lean` `TeacherShardRecord`)."""

    query_id: str
    lang: str
    positive_doc_id: str
    top_k_doc_ids: tuple[str, ...]
    embeddings_fp16: torch.Tensor
    qwen_scores_fp32: torch.Tensor
    bge_scores_fp32: torch.Tensor
    extra_metadata: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.query_id.strip() or not self.lang.strip() or not self.positive_doc_id.strip():
            raise ValueError("query_id, lang, and positive_doc_id must be non-empty strings")
        num_candidates = len(self.top_k_doc_ids)
        if num_candidates == 0 or num_candidates > TOP_K_CANDIDATES_MAX:
            raise ValueError(
                f"top_k_doc_ids length must be in 1..{TOP_K_CANDIDATES_MAX}, got {num_candidates}"
            )
        if self.positive_doc_id not in self.top_k_doc_ids:
            raise ValueError("positive_doc_id must be included in top_k_doc_ids")
        if self.qwen_scores_fp32.ndim != 1 or self.qwen_scores_fp32.shape[0] != num_candidates:
            raise ValueError("qwen_scores_fp32 must be 1D aligned with top_k_doc_ids")
        if self.bge_scores_fp32.ndim != 1 or self.bge_scores_fp32.shape[0] != num_candidates:
            raise ValueError("bge_scores_fp32 must be 1D aligned with top_k_doc_ids")
        if self.embeddings_fp16.ndim != 2 or self.embeddings_fp16.shape[0] not in {
            num_candidates,
            num_candidates + 1,
        }:
            raise ValueError(
                "embeddings_fp16 must have shape (K, dim) or (K + 1, dim) for query + K candidates"
            )
        if self.extra_metadata is not None:
            validate_shard_tensor_keys(self.extra_metadata.keys())


def write_teacher_shard_atomic(
    records: Iterable[TeacherShardRecord],
    manifest_jsonl_path: str | Path,
    safetensors_path: str | Path,
    *,
    extra_tensors: Mapping[str, torch.Tensor] | None = None,
) -> int:
    """2교사 샤드의 `.safetensors`와 JSONL 매니페스트를 모두 임시 파일 기록 후 원자적 교체한다."""
    if extra_tensors is not None:
        validate_shard_tensor_keys(extra_tensors.keys())

    manifest_dest = Path(manifest_jsonl_path)
    tensors_dest = Path(safetensors_path)
    manifest_dest.parent.mkdir(parents=True, exist_ok=True)
    tensors_dest.parent.mkdir(parents=True, exist_ok=True)

    tensors_dict: dict[str, torch.Tensor] = {}
    manifest_rows: list[str] = []

    for record_index, record in enumerate(records):
        if not isinstance(record, TeacherShardRecord):
            raise TypeError(f"Expected TeacherShardRecord, got {type(record).__name__}")
        if not bool(torch.isfinite(record.embeddings_fp16).all()):
            raise FloatingPointError(f"Non-finite embedding in shard record {record.query_id!r}")
        if not bool(torch.isfinite(record.qwen_scores_fp32).all()) or not bool(
            torch.isfinite(record.bge_scores_fp32).all()
        ):
            raise FloatingPointError(f"Non-finite teacher score in shard record {record.query_id!r}")

        prefix = f"rec_{record_index:06d}"
        emb_key = f"{prefix}.embeddings_fp16"
        qwen_key = f"{prefix}.qwen_scores_fp32"
        bge_key = f"{prefix}.bge_scores_fp32"

        tensors_dict[emb_key] = record.embeddings_fp16.detach().to(
            device="cpu", dtype=torch.float16
        ).contiguous()
        tensors_dict[qwen_key] = record.qwen_scores_fp32.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        tensors_dict[bge_key] = record.bge_scores_fp32.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()

        manifest_entry: dict[str, object] = {
            "query_id": record.query_id,
            "lang": record.lang,
            "positive_doc_id": record.positive_doc_id,
            "top_k_doc_ids": list(record.top_k_doc_ids),
            "embeddings_fp16_key": emb_key,
            "qwen_scores_fp32_key": qwen_key,
            "bge_scores_fp32_key": bge_key,
        }
        if record.extra_metadata:
            manifest_entry["extra_metadata"] = dict(record.extra_metadata)
        manifest_rows.append(json.dumps(manifest_entry, ensure_ascii=False))

    if not manifest_rows:
        raise ValueError("Cannot write an empty teacher shard")

    if extra_tensors is not None:
        for extra_key, extra_tensor in extra_tensors.items():
            tensors_dict[extra_key] = extra_tensor.detach().cpu().contiguous()

    validate_shard_tensor_keys(tensors_dict.keys())

    temp_tensors_path: Path | None = None
    temp_manifest_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=tensors_dest.parent,
            prefix=f".{tensors_dest.name}.tmp_",
            suffix=".safetensors",
            delete=False,
        ) as temp_tensor_file:
            temp_tensors_path = Path(temp_tensor_file.name)

        save_file(tensors_dict, str(temp_tensors_path))

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_dest.parent,
            prefix=f".{manifest_dest.name}.tmp_",
            suffix=".jsonl",
            delete=False,
        ) as temp_manifest_file:
            temp_manifest_path = Path(temp_manifest_file.name)
            for row in manifest_rows:
                temp_manifest_file.write(row + "\n")
            temp_manifest_file.flush()
            os.fsync(temp_manifest_file.fileno())

        os.replace(temp_tensors_path, tensors_dest)
        temp_tensors_path = None
        os.replace(temp_manifest_path, manifest_dest)
        temp_manifest_path = None
    except BaseException:
        if temp_tensors_path is not None and temp_tensors_path.exists():
            temp_tensors_path.unlink()
        if temp_manifest_path is not None and temp_manifest_path.exists():
            temp_manifest_path.unlink()
        raise

    return len(manifest_rows)


def iter_teacher_shard_records(
    manifest_jsonl_path: str | Path,
    safetensors_path: str | Path,
    *,
    start_record_offset: int = 0,
) -> Iterator[TeacherShardRecord]:
    """`safe_open` 메모리 매핑으로 전체 텐서를 적재하지 않고 레코드 단위로 샤드를 스트리밍한다."""
    if isinstance(start_record_offset, bool) or start_record_offset < 0:
        raise ValueError(f"start_record_offset must be non-negative, got {start_record_offset!r}")

    manifest_file = Path(manifest_jsonl_path)
    tensors_file = Path(safetensors_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Shard manifest not found: {manifest_file}")
    if not tensors_file.is_file():
        raise FileNotFoundError(f"Shard safetensors file not found: {tensors_file}")

    with safe_open(str(tensors_file), framework="pt", device="cpu") as tensor_reader:
        validate_shard_tensor_keys(tensor_reader.keys())
        with manifest_file.open("r", encoding="utf-8") as manifest_stream:
            record_offset = 0
            for raw_line in manifest_stream:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                current_index = record_offset
                record_offset += 1
                if current_index < start_record_offset:
                    continue

                entry = json.loads(stripped)
                if not isinstance(entry, Mapping):
                    raise ValueError("Shard manifest line must decode to a JSON object")
                validate_shard_tensor_keys(entry.keys())

                emb_key = str(entry["embeddings_fp16_key"])
                qwen_key = str(entry["qwen_scores_fp32_key"])
                bge_key = str(entry["bge_scores_fp32_key"])
                validate_shard_tensor_keys((emb_key, qwen_key, bge_key))

                embeddings_fp16 = tensor_reader.get_tensor(emb_key)
                qwen_scores_fp32 = tensor_reader.get_tensor(qwen_key)
                bge_scores_fp32 = tensor_reader.get_tensor(bge_key)

                if embeddings_fp16.dtype != torch.float16:
                    raise ValueError(
                        f"Expected embeddings tensor dtype float16, got {embeddings_fp16.dtype}"
                    )
                if qwen_scores_fp32.dtype != torch.float32 or bge_scores_fp32.dtype != torch.float32:
                    raise ValueError("Expected teacher score tensors to have dtype float32")

                raw_extra = entry.get("extra_metadata")
                extra_meta: dict[str, str] | None = None
                if isinstance(raw_extra, Mapping):
                    validate_shard_tensor_keys(raw_extra.keys())
                    extra_meta = {str(k): str(v) for k, v in raw_extra.items()}

                yield TeacherShardRecord(
                    query_id=str(entry["query_id"]),
                    lang=str(entry["lang"]),
                    positive_doc_id=str(entry["positive_doc_id"]),
                    top_k_doc_ids=tuple(str(doc_id) for doc_id in entry["top_k_doc_ids"]),
                    embeddings_fp16=embeddings_fp16,
                    qwen_scores_fp32=qwen_scores_fp32,
                    bge_scores_fp32=bge_scores_fp32,
                    extra_metadata=extra_meta,
                )
