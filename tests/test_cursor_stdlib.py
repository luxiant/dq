"""표준 라이브러리 전용 `StreamCursor` 원자적 저장 및 실패 복구 불변식 테스트."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from dq_embedder.cursor import (
    StreamCursor,
    load_stream_cursor,
    parse_cursor_from_dict,
    save_stream_cursor_atomic,
)


class StreamCursorStdlibTests(unittest.TestCase):
    def test_preserve_committed_cursor_on_injected_write_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_dir = Path(temp_dir_str)
            cursor_file = temp_dir / "latest_cursor.json"

            committed_cursor = StreamCursor(step=100, epoch=0, shard_id=2, record_offset=480)
            save_stream_cursor_atomic(committed_cursor, cursor_file)
            self.assertEqual(load_stream_cursor(cursor_file), committed_cursor)

            def inject_interruption(_staged_temp: Path) -> None:
                raise RuntimeError("Simulated session interruption before os.replace")

            aborted_cursor = StreamCursor(step=101, epoch=0, shard_id=2, record_offset=512)
            with self.assertRaisesRegex(RuntimeError, "Simulated session interruption"):
                save_stream_cursor_atomic(
                    aborted_cursor,
                    cursor_file,
                    before_replace_hook=inject_interruption,
                )

            # 직전 커밋 파일이 손상되지 않았으며 임시 파일도 정리되었는지 확인한다.
            self.assertEqual(load_stream_cursor(cursor_file), committed_cursor)
            leftover_files = [item.name for item in temp_dir.iterdir()]
            self.assertEqual(leftover_files, ["latest_cursor.json"])

    def test_overwrite_cursor_atomically_on_clean_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            cursor_file = Path(temp_dir_str) / "cursor.json"
            first = StreamCursor(step=10, epoch=0, shard_id=0, record_offset=32)
            second = StreamCursor(step=150, epoch=1, shard_id=3, record_offset=128)

            save_stream_cursor_atomic(first, cursor_file)
            save_stream_cursor_atomic(second, cursor_file)
            self.assertEqual(load_stream_cursor(cursor_file), second)

    def test_reject_invalid_cursor_values(self) -> None:
        with self.assertRaises(ValueError):
            StreamCursor(step=-1, epoch=0, shard_id=0, record_offset=0)
        with self.assertRaises(ValueError):
            StreamCursor(step=True, epoch=0, shard_id=0, record_offset=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_cursor_from_dict({"step": 1, "epoch": 0, "shard_id": 0})
        with self.assertRaises(ValueError):
            parse_cursor_from_dict(
                {"step": 1, "epoch": 0, "shard_id": 0, "record_offset": 0, "extra": 9}
            )

        with tempfile.TemporaryDirectory() as temp_dir_str:
            bad_json_path = Path(temp_dir_str) / "bad_cursor.json"
            bad_json_path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_stream_cursor(bad_json_path)


if __name__ == "__main__":
    unittest.main()
