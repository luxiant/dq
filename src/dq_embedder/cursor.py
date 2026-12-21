"""스트리밍 데이터셋 재개용 커서 및 원자적 파일 저장 유틸리티 (표준 라이브러리 전용).

Colab 세션 종료나 선점형 VM 회수가 파일 쓰기 도중에 발생하더라도 직전 정상 커밋이
깨지지 않도록, 반드시 같은 디렉토리 내 `tempfile`에 기록·`fsync`를 마친 뒤
`os.replace`로 원자적 교체를 수행한다 (`D-006`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

_CURSOR_REQUIRED_KEYS: frozenset[str] = frozenset({
    "step",
    "epoch",
    "shard_id",
    "record_offset",
})


def _validate_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"StreamCursor.{field_name} must be a non-negative integer, got {value!r}")
    return value


@dataclass(frozen=True)
class StreamCursor:
    """`formal/DqEmbedder/Checkpoint.lean`의 `StreamCursor`와 1:1 대응하는 불변 커서."""

    step: int
    epoch: int
    shard_id: int
    record_offset: int

    def __post_init__(self) -> None:
        _validate_non_negative_int(self.step, "step")
        _validate_non_negative_int(self.epoch, "epoch")
        _validate_non_negative_int(self.shard_id, "shard_id")
        _validate_non_negative_int(self.record_offset, "record_offset")


def serialize_cursor_to_dict(cursor: StreamCursor) -> dict[str, int]:
    """직렬화용 표준 딕셔너리로 변환한다."""
    return {
        "step": cursor.step,
        "epoch": cursor.epoch,
        "shard_id": cursor.shard_id,
        "record_offset": cursor.record_offset,
    }


def parse_cursor_from_dict(payload: Mapping[str, object]) -> StreamCursor:
    """키 누락·미지 키를 허용하지 않고 `StreamCursor`를 복원한다."""
    present_keys = frozenset(payload.keys())
    missing_keys = sorted(_CURSOR_REQUIRED_KEYS - present_keys)
    if missing_keys:
        raise ValueError(f"Missing keys in StreamCursor payload: {missing_keys}")
    unknown_keys = sorted(present_keys - _CURSOR_REQUIRED_KEYS)
    if unknown_keys:
        raise ValueError(f"Unknown keys in StreamCursor payload: {unknown_keys}")
    return StreamCursor(
        step=_validate_non_negative_int(payload["step"], "step"),
        epoch=_validate_non_negative_int(payload["epoch"], "epoch"),
        shard_id=_validate_non_negative_int(payload["shard_id"], "shard_id"),
        record_offset=_validate_non_negative_int(payload["record_offset"], "record_offset"),
    )


def save_stream_cursor_atomic(
    cursor: StreamCursor,
    target_path: str | Path,
    *,
    before_replace_hook: Callable[[Path], None] | None = None,
) -> Path:
    """임시 파일 기록 완료 후 `os.replace`로 커서 파일을 원자적 교체한다.

    `before_replace_hook`는 테스트에서 스테이징 직후·커밋 직전 예외를 주입해
    `failed_save_preserves_committed` 불변식을 검증하기 위한 선택적 훅이다.
    """
    if not isinstance(cursor, StreamCursor):
        raise TypeError(f"Expected StreamCursor instance, got {type(cursor).__name__}")

    destination = Path(target_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(serialize_cursor_to_dict(cursor), indent=2, sort_keys=True) + "\n"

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

        if before_replace_hook is not None:
            before_replace_hook(temp_path)

        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise

    return destination


def load_stream_cursor(source_path: str | Path) -> StreamCursor:
    """저장된 JSON 커서 파일을 읽어 검증된 `StreamCursor`로 복원한다."""
    resolved_path = Path(source_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"StreamCursor file not found: {resolved_path}")
    with resolved_path.open("r", encoding="utf-8") as stream:
        raw_payload = json.load(stream)
    if not isinstance(raw_payload, Mapping):
        raise ValueError(f"StreamCursor JSON root must be an object, got {type(raw_payload).__name__}")
    return parse_cursor_from_dict(raw_payload)
