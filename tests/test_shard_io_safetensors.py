"""2교사 오프라인 샤드(`JSONL` + `.safetensors`) 왕복 정합성 및 원시 어텐션 맵 차단 테스트."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from dq_embedder.shard_io import (
    TeacherShardRecord,
    iter_teacher_shard_records,
    write_teacher_shard_atomic,
)


def _make_sample_record(query_id: str, lang: str) -> TeacherShardRecord:
    raw_vecs = F.normalize(torch.randn(5, 64, dtype=torch.float32), p=2.0, dim=-1).to(
        dtype=torch.float16
    )
    qwen_scores = torch.tensor([0.85, 0.72, 0.44, 0.19], dtype=torch.float32)
    bge_scores = torch.tensor([21.5, 17.0, 9.25, 4.0], dtype=torch.float32)
    return TeacherShardRecord(
        query_id=query_id,
        lang=lang,
        positive_doc_id="doc_0",
        top_k_doc_ids=("doc_0", "doc_1", "doc_2", "doc_3"),
        embeddings_fp16=raw_vecs,
        qwen_scores_fp32=qwen_scores,
        bge_scores_fp32=bge_scores,
    )


def test_roundtrip_dual_teacher_shard_atomic(tmp_path: Path) -> None:
    rec_a = _make_sample_record("q_ko_1", "ko")
    rec_b = _make_sample_record("q_ko_2", "ko")

    manifest_path = tmp_path / "shard_000.manifest.jsonl"
    safetensors_path = tmp_path / "shard_000.safetensors"

    written = write_teacher_shard_atomic([rec_a, rec_b], manifest_path, safetensors_path)
    assert written == 2
    assert manifest_path.is_file()
    assert safetensors_path.is_file()

    loaded = list(iter_teacher_shard_records(manifest_path, safetensors_path))
    assert len(loaded) == 2
    for orig, got in zip((rec_a, rec_b), loaded, strict=True):
        assert got.query_id == orig.query_id
        assert got.lang == orig.lang
        assert got.positive_doc_id == orig.positive_doc_id
        assert got.top_k_doc_ids == orig.top_k_doc_ids
        assert got.embeddings_fp16.dtype == torch.float16
        assert got.qwen_scores_fp32.dtype == torch.float32
        assert got.bge_scores_fp32.dtype == torch.float32
        assert torch.equal(got.embeddings_fp16, orig.embeddings_fp16)
        assert torch.allclose(got.qwen_scores_fp32, orig.qwen_scores_fp32, atol=1.0e-6)
        assert torch.allclose(got.bge_scores_fp32, orig.bge_scores_fp32, atol=1.0e-6)

    # 스트리밍 오프셋 재개 검증
    resumed_tail = list(
        iter_teacher_shard_records(manifest_path, safetensors_path, start_record_offset=1)
    )
    assert len(resumed_tail) == 1
    assert resumed_tail[0].query_id == "q_ko_2"


def test_reject_raw_attention_map_keys(tmp_path: Path) -> None:
    record = _make_sample_record("q_en_1", "en")
    manifest_path = tmp_path / "forbidden.manifest.jsonl"
    safetensors_path = tmp_path / "forbidden.safetensors"

    with pytest.raises(ValueError, match="attention"):
        write_teacher_shard_atomic(
            [record],
            manifest_path,
            safetensors_path,
            extra_tensors={"layer_11_attention_map": torch.zeros(4, 4)},
        )
    assert not manifest_path.exists()
    assert not safetensors_path.exists()

    with pytest.raises(ValueError, match="attention"):
        TeacherShardRecord(
            query_id="q_bad",
            lang="en",
            positive_doc_id="doc_0",
            top_k_doc_ids=("doc_0",),
            embeddings_fp16=torch.ones(1, 16, dtype=torch.float16),
            qwen_scores_fp32=torch.ones(1, dtype=torch.float32),
            bge_scores_fp32=torch.ones(1, dtype=torch.float32),
            extra_metadata={"self_attn_weights": "forbidden"},
        )
