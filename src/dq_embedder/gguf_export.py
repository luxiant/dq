"""표준 GGUF v3 (`Q4_K`/`Q3_K`/`F32`) 익스포터, K-Quant 블록 패커 및 18개 언어 골든 패리티 추출기 (`D-012`).

표준 라이브러리만 설치된 로컬 환경에서도 GGUF v3 헤더·정렬, `BlockQ4K`(144B)/`BlockQ3K`(110B)
비트 패킹·역양자화, 그리고 Python↔Rust 교차 검증용 참조 순전파가 즉시 동작하도록 모듈 최상단에서는
`torch`와 `transformers`를 절대 임포트하지 않는다 (`D-007`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from typing import TYPE_CHECKING, Any, BinaryIO, TypeVar

from dq_embedder.config import (
    SUBBLOCK_SIZE_DEFAULT,
    SUPERBLOCK_SIZE_DEFAULT,
    Phase0Config,
    Phase1Config,
    is_allowed_dataset,
    validate_superblock_dim,
)
from dq_embedder.data import MiraclRecord, iter_miracl_records

if TYPE_CHECKING:
    import torch
    from dq_embedder.checkpoint import FP32MasterState

# ---------------------------------------------------------------------------
# 1. 표준 GGUF v3 및 GGML K-Quant 상수 정의
# ---------------------------------------------------------------------------

GGUF_MAGIC: bytes = b"GGUF"
GGUF_VERSION_V3: int = 3
GGUF_DEFAULT_ALIGNMENT: int = 32
GGUF_ARCHITECTURE_NAME: str = "dq_gte_multilingual"

GGML_TYPE_F32: int = 0
GGML_TYPE_F16: int = 1
GGML_TYPE_Q3_K: int = 11
GGML_TYPE_Q4_K: int = 12

GGML_TYPE_NAMES: Mapping[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q3_K: "Q3_K",
    GGML_TYPE_Q4_K: "Q4_K",
}

QK_K: int = SUPERBLOCK_SIZE_DEFAULT  # 256
K_SCALE_SIZE: int = 12
BLOCK_Q4_K_BYTES: int = 144  # d(2) + dmin(2) + scales(12) + qs(128)
BLOCK_Q3_K_BYTES: int = 110  # hmask(32) + qs(64) + scales(12) + d(2)

GGUF_VALUE_TYPE_UINT8: int = 0
GGUF_VALUE_TYPE_INT8: int = 1
GGUF_VALUE_TYPE_UINT16: int = 2
GGUF_VALUE_TYPE_INT16: int = 3
GGUF_VALUE_TYPE_UINT32: int = 4
GGUF_VALUE_TYPE_INT32: int = 5
GGUF_VALUE_TYPE_FLOAT32: int = 6
GGUF_VALUE_TYPE_BOOL: int = 7
GGUF_VALUE_TYPE_STRING: int = 8
GGUF_VALUE_TYPE_ARRAY: int = 9
GGUF_VALUE_TYPE_UINT64: int = 10
GGUF_VALUE_TYPE_INT64: int = 11
GGUF_VALUE_TYPE_FLOAT64: int = 12

F16_MAX_FINITE: float = 65504.0
Q4K_MAX_SAFE_D: float = F16_MAX_FINITE / 8.0  # 8188.0 so dmin = 8 * d never overflows f16
MIN_RECONSTRUCTION_COSINE_DEFAULT: float = 0.9995

_T = TypeVar("_T")
_S = TypeVar("_S")

_KNOWN_CONSTANT_BUFFER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:[\w]+\.)*embeddings\.token_type_ids$"),
    re.compile(r"^(?:[\w]+\.)*embeddings\.position_ids$"),
    re.compile(r"^(?:[\w]+\.)*rotary_emb\.(?:original_)?inv_freq$"),
)

_LAYER_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:[\w]+\.)*layers\.(\d+)\.(.+)$"),
    re.compile(r"^(?:[\w]+\.)*encoder\.layer\.(\d+)\.(.+)$"),
)

_ATTN_LAYERNORM_SUBPATHS: frozenset[str] = frozenset({
    "attn_ln",
    "attn_layernorm",
    "attn_layer_norm",
    "post_attention_layernorm",
    "post_self_attn_layernorm",
    "input_layernorm",
    "attention_layernorm",
    "self_attn_layer_norm",
    "attention.LayerNorm",
    "attention.output.LayerNorm",
})

_MLP_LAYERNORM_SUBPATHS: frozenset[str] = frozenset({
    "mlp_ln",
    "post_mlp_layernorm",
    "post_feedforward_layernorm",
    "post_ffn_layernorm",
    "mlp_layernorm",
    "ffn_layernorm",
    "feedforward_layernorm",
    "mlp_layer_norm",
    "ffn_layer_norm",
    "final_layer_norm",
    "output.LayerNorm",
})

_POST_LN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "attn_ln",
    "mlp_ln",
    "post_mlp_layernorm",
    "post_feedforward_layernorm",
    "post_ffn_layernorm",
)


# ---------------------------------------------------------------------------
# 2. GGUF 메타데이터 타입 래퍼 및 헤더 데이터클래스
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GgufTypedScalar:
    """GGUF v3 메타데이터 스칼라 타입을 명시적으로 지정하기 위한 불변 래퍼."""

    value_type: int
    value: int | float | bool | str


def gguf_u32(value: int) -> GgufTypedScalar:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 0xFFFFFFFF:
        raise ValueError(f"UINT32 out of range: {value!r}")
    return GgufTypedScalar(GGUF_VALUE_TYPE_UINT32, value)


def gguf_i32(value: int) -> GgufTypedScalar:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < -0x80000000
        or value > 0x7FFFFFFF
    ):
        raise ValueError(f"INT32 out of range: {value!r}")
    return GgufTypedScalar(GGUF_VALUE_TYPE_INT32, value)


def gguf_u64(value: int) -> GgufTypedScalar:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > 0xFFFFFFFFFFFFFFFF
    ):
        raise ValueError(f"UINT64 out of range: {value!r}")
    return GgufTypedScalar(GGUF_VALUE_TYPE_UINT64, value)


def gguf_f32(value: float) -> GgufTypedScalar:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"FLOAT32 requires numeric value, got {value!r}")
    val_f = float(value)
    if not math.isfinite(val_f):
        raise ValueError(f"FLOAT32 metadata value must be finite, got {value!r}")
    return GgufTypedScalar(GGUF_VALUE_TYPE_FLOAT32, val_f)


def gguf_bool(value: bool) -> GgufTypedScalar:
    if not isinstance(value, bool):
        raise ValueError(f"BOOL requires bool, got {value!r}")
    return GgufTypedScalar(GGUF_VALUE_TYPE_BOOL, value)


def gguf_str(value: str) -> GgufTypedScalar:
    if not isinstance(value, str):
        raise ValueError(f"STRING requires str, got {value!r}")
    return GgufTypedScalar(GGUF_VALUE_TYPE_STRING, value)


@dataclass(frozen=True)
class GgufTensorPayload:
    """GGUF v3 기록용 단일 텐서 페이로드 (`dims`는 GGML 역순 `[ne0, ne1, ...]`)."""

    name: str
    ggml_type: int
    dims: tuple[int, ...]
    raw_bytes: bytes


@dataclass(frozen=True)
class GgufTensorInfo:
    """GGUF v3 헤더에서 파싱된 텐서 디스크립터."""

    name: str
    ggml_type: int
    dims: tuple[int, ...]
    offset: int
    byte_size: int


@dataclass(frozen=True)
class GgufHeader:
    """GGUF v3 파일 헤더 및 메타데이터 파싱 결과."""

    version: int
    tensor_count: int
    metadata_kv_count: int
    alignment: int
    tensor_data_offset: int
    file_size_bytes: int
    metadata: dict[str, Any]
    metadata_types: dict[str, int]
    tensors: tuple[GgufTensorInfo, ...]


@dataclass(frozen=True)
class TensorExportParityRecord:
    """익스포트된 단일 텐서의 양자화·바이트 크기·복원 정밀도 리포트 항목."""

    canonical_name: str
    source_names: tuple[str, ...]
    scheme: str
    ggml_type: int
    ggml_type_name: str
    pytorch_shape: tuple[int, ...]
    ggml_dims: tuple[int, ...]
    num_elements: int
    byte_size: int
    cosine_similarity: float
    max_abs_error: float
    rmse: float


# ---------------------------------------------------------------------------
# 3. 순수 Python `struct` 기반 IEEE-754 f16 및 K-Quant 패킹·역양자화
# ---------------------------------------------------------------------------


def align_gguf_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    """GGUF v3 `GGUF_PAD(offset, alignment)` 규약에 따라 `alignment` 배수로 올림 정렬한다."""
    if isinstance(offset, bool) or offset < 0:
        raise ValueError(f"offset must be non-negative int, got {offset!r}")
    if isinstance(alignment, bool) or alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of 2, got {alignment!r}")
    return ((offset + alignment - 1) // alignment) * alignment


def compute_ggml_tensor_byte_size(ggml_type: int, dims: Sequence[int]) -> int:
    """GGML 역순 차원 `[ne0, ne1, ...]`과 타입 코드로부터 정확한 텐서 바이트 크기를 계산한다."""
    if not dims:
        raise ValueError("Tensor dims must have at least 1 dimension")
    total_elements = 1
    for idx, dim in enumerate(dims):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"Invalid dimension dims[{idx}]={dim!r}; must be positive int")
        total_elements *= dim

    ne0 = int(dims[0])
    if ggml_type == GGML_TYPE_F32:
        return total_elements * 4
    if ggml_type == GGML_TYPE_F16:
        return total_elements * 2
    if ggml_type == GGML_TYPE_Q4_K:
        if ne0 % QK_K != 0:
            raise ValueError(f"Q4_K requires dims[0] (ne0={ne0}) divisible by {QK_K}")
        return (total_elements // QK_K) * BLOCK_Q4_K_BYTES
    if ggml_type == GGML_TYPE_Q3_K:
        if ne0 % QK_K != 0:
            raise ValueError(f"Q3_K requires dims[0] (ne0={ne0}) divisible by {QK_K}")
        return (total_elements // QK_K) * BLOCK_Q3_K_BYTES
    raise ValueError(f"Unsupported ggml_type code: {ggml_type!r}")


def f32_to_f16_bits(value: float) -> int:
    """유한 실수를 유한 IEEE-754 binary16 리틀엔디언 16비트 정수로 변환한다."""
    if not math.isfinite(value):
        raise FloatingPointError(f"Cannot convert non-finite float {value!r} to f16 scale")
    clamped = max(-F16_MAX_FINITE, min(F16_MAX_FINITE, float(value)))
    packed = struct.pack("<e", clamped)
    return int(struct.unpack("<H", packed)[0])


def f16_bits_to_f32(bits: int) -> float:
    """16비트 IEEE-754 binary16 비트 패턴을 Python float(FP32 정밀도 값)으로 변환한다."""
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 0 or bits > 0xFFFF:
        raise ValueError(f"f16 bits must be uint16 in [0, 65535], got {bits!r}")
    val = float(struct.unpack("<e", struct.pack("<H", bits))[0])
    return val


def pack_q4_k_scales_mins(scales_8: Sequence[int], mins_8: Sequence[int]) -> bytes:
    """8개 6비트 스케일과 8개 6비트 min 값을 `llama.cpp` `get_scale_min_k4` 호환 12바이트로 패킹한다."""
    if len(scales_8) != 8 or len(mins_8) != 8:
        raise ValueError(f"Expected 8 scales and 8 mins for Q4_K, got {len(scales_8)} and {len(mins_8)}")
    sc = [int(x) for x in scales_8]
    mn = [int(x) for x in mins_8]
    for idx in range(8):
        if sc[idx] < 0 or sc[idx] > 63 or mn[idx] < 0 or mn[idx] > 63:
            raise ValueError(
                f"Q4_K 6-bit scale/min out of [0, 63] at index {idx}: sc={sc[idx]}, m={mn[idx]}"
            )

    out = bytearray(K_SCALE_SIZE)
    for j in range(4):
        out[j] = (sc[j] & 0x3F) | (((sc[j + 4] >> 4) & 0x03) << 6)
        out[j + 4] = (mn[j] & 0x3F) | (((mn[j + 4] >> 4) & 0x03) << 6)
        out[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)
    return bytes(out)


def unpack_q4_k_scales_mins(
    raw_scales_12: bytes | bytearray | memoryview,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """`llama.cpp`/`candle`의 `get_scale_min_k4`와 비트 단위로 동일하게 12바이트 `scales`를 언패킹한다."""
    if len(raw_scales_12) != K_SCALE_SIZE:
        raise ValueError(f"Expected 12-byte Q4_K scale array, got {len(raw_scales_12)} bytes")
    q = raw_scales_12
    sc_list: list[int] = []
    mn_list: list[int] = []
    for j in range(8):
        if j < 4:
            d_val = int(q[j]) & 63
            m_val = int(q[j + 4]) & 63
        else:
            d_val = (int(q[j + 4]) & 0x0F) | ((int(q[j - 4]) >> 6) << 4)
            m_val = (int(q[j + 4]) >> 4) | ((int(q[j]) >> 6) << 4)
        sc_list.append(d_val)
        mn_list.append(m_val)
    return tuple(sc_list), tuple(mn_list)


def pack_q3_k_scales(signed_scales_16: Sequence[int]) -> bytes:
    """16개 부호 있는 6비트 스케일(`[-32, 31]`)을 `+32` 오프셋 적용 후 `BlockQ3K` 12바이트 레이아웃으로 패킹한다."""
    if len(signed_scales_16) != 16:
        raise ValueError(f"Expected 16 subblock scales for Q3_K, got {len(signed_scales_16)}")
    u_scales: list[int] = []
    for idx, val in enumerate(signed_scales_16):
        iv = int(val)
        if iv < -32 or iv > 31:
            raise ValueError(f"Q3_K signed scale out of [-32, 31] at index {idx}: {iv}")
        u_scales.append(iv + 32)

    out = bytearray(K_SCALE_SIZE)
    for b in range(4):
        out[b] = (u_scales[b] & 0x0F) | ((u_scales[8 + b] & 0x0F) << 4)
        out[4 + b] = (u_scales[4 + b] & 0x0F) | ((u_scales[12 + b] & 0x0F) << 4)
        out[8 + b] = (
            ((u_scales[b] >> 4) & 0x03)
            | (((u_scales[4 + b] >> 4) & 0x03) << 2)
            | (((u_scales[8 + b] >> 4) & 0x03) << 4)
            | (((u_scales[12 + b] >> 4) & 0x03) << 6)
        )
    return bytes(out)


def unpack_q3_k_scales(raw_scales_12: bytes | bytearray | memoryview) -> tuple[int, ...]:
    """`llama.cpp`/`candle`의 `dequantize_row_q3_K` `aux[4]` 비트 연산과 동일하게 16개 부호 있는 스케일을 복원한다."""
    if len(raw_scales_12) != K_SCALE_SIZE:
        raise ValueError(f"Expected 12-byte Q3_K scale array, got {len(raw_scales_12)} bytes")
    kmask1 = 0x03030303
    kmask2 = 0x0F0F0F0F
    aux0, aux1, tmp = struct.unpack("<III", bytes(raw_scales_12))
    w2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
    w3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
    w0 = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
    w1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
    raw_16 = struct.pack("<IIII", w0, w1, w2, w3)
    return tuple(int(byte_val) - 32 for byte_val in raw_16)


def fake_quantize_lsq_superblock_stdlib(
    weights_256: Sequence[float],
    scales_8: Sequence[float],
    scheme: str,
) -> list[float]:
    """`quant.py`의 `fake_quantize_kquant_groups`와 동일한 256원소 슈퍼블록 가짜 양자화(순수 Python)."""
    if len(weights_256) != QK_K or len(scales_8) != 8:
        raise ValueError("Superblock requires 256 weights and 8 G=32 group scales")
    if scheme == "Q4_K":
        q_min, q_max = -8, 7
    elif scheme == "Q3_K":
        q_min, q_max = -4, 3
    else:
        raise ValueError(f"Unsupported K-Quant LSQ scheme: {scheme!r}")

    out: list[float] = []
    for g in range(8):
        s_g = max(float(scales_8[g]), 1.0e-7)
        if not math.isfinite(s_g):
            raise FloatingPointError("Non-finite scale in fake_quantize_lsq_superblock_stdlib")
        base = g * 32
        for l_idx in range(32):
            w_val = float(weights_256[base + l_idx])
            if not math.isfinite(w_val):
                raise FloatingPointError("Non-finite weight in fake_quantize_lsq_superblock_stdlib")
            q_sym = max(q_min, min(q_max, int(round(w_val / s_g))))
            out.append(float(q_sym) * s_g)
    return out


def pack_q4_k_block(
    weights_256: Sequence[float],
    scales_8: Sequence[float],
) -> bytes:
    """256개 FP32 마스터 가중치와 8개 `G=32` 스케일을 표준 144바이트 `BlockQ4K`로 패킹한다 (`D-012`)."""
    if len(weights_256) != QK_K:
        raise ValueError(f"BlockQ4K requires 256 weights, got {len(weights_256)}")
    if len(scales_8) != 8:
        raise ValueError(f"BlockQ4K requires 8 G=32 scales, got {len(scales_8)}")

    safe_scales: list[float] = []
    for s_raw in scales_8:
        s_val = max(float(s_raw), 1.0e-7)
        if not math.isfinite(s_val):
            raise FloatingPointError(f"Non-finite Q4_K group scale: {s_raw!r}")
        safe_scales.append(s_val)

    q_u4: list[int] = [8] * QK_K
    has_nonzero = False
    for g in range(8):
        s_g = safe_scales[g]
        base = g * 32
        for l_idx in range(32):
            w_val = float(weights_256[base + l_idx])
            if not math.isfinite(w_val):
                raise FloatingPointError(f"Non-finite weight in Q4_K packing: {w_val!r}")
            q_sym = max(-8, min(7, int(round(w_val / s_g))))
            if q_sym != 0:
                has_nonzero = True
            q_u4[base + l_idx] = q_sym + 8

    if not has_nonzero:
        d_bits = 0
        dmin_bits = 0
        sc_8 = [0] * 8
    else:
        s_max = max(safe_scales)
        raw_d = min(s_max / 63.0, Q4K_MAX_SAFE_D)
        d_bits = f32_to_f16_bits(raw_d)
        if d_bits == 0:
            d_bits = 1
        d_val = f16_bits_to_f32(d_bits)
        dmin_bits = f32_to_f16_bits(8.0 * d_val)
        sc_8 = [max(0, min(63, int(round(s_g / d_val)))) for s_g in safe_scales]

    scales_12 = pack_q4_k_scales_mins(sc_8, sc_8)
    qs = bytearray(128)
    for chunk_idx in range(4):
        elem_base = chunk_idx * 64
        qs_base = chunk_idx * 32
        for l_idx in range(32):
            low_nibble = q_u4[elem_base + l_idx] & 0x0F
            high_nibble = q_u4[elem_base + 32 + l_idx] & 0x0F
            qs[qs_base + l_idx] = low_nibble | (high_nibble << 4)

    return struct.pack("<HH", d_bits, dmin_bits) + scales_12 + bytes(qs)


def dequantize_q4_k_block(block_144: bytes | bytearray | memoryview) -> list[float]:
    """표준 144바이트 `BlockQ4K`를 `llama.cpp`/`candle`의 `dequantize_row_q4_K` 규약 그대로 복원한다."""
    if len(block_144) != BLOCK_Q4_K_BYTES:
        raise ValueError(f"Expected {BLOCK_Q4_K_BYTES}-byte BlockQ4K, got {len(block_144)} bytes")

    d_bits, dmin_bits = struct.unpack_from("<HH", block_144, 0)
    d = f16_bits_to_f32(d_bits)
    dmin = f16_bits_to_f32(dmin_bits)
    sc_8, mn_8 = unpack_q4_k_scales_mins(block_144[4:16])
    qs = block_144[16:144]

    out: list[float] = []
    for chunk_idx in range(4):
        is_idx = chunk_idx * 2
        d1 = d * float(sc_8[is_idx])
        m1 = dmin * float(mn_8[is_idx])
        d2 = d * float(sc_8[is_idx + 1])
        m2 = dmin * float(mn_8[is_idx + 1])
        q_slice = qs[chunk_idx * 32 : (chunk_idx + 1) * 32]
        for l_idx in range(32):
            out.append(d1 * float(int(q_slice[l_idx]) & 0x0F) - m1)
        for l_idx in range(32):
            out.append(d2 * float(int(q_slice[l_idx]) >> 4) - m2)
    return out


def pack_q3_k_block(
    weights_256: Sequence[float],
    scales_8: Sequence[float],
) -> bytes:
    """256개 FP32 마스터 가중치와 8개 `G=32` 스케일을 표준 110바이트 `BlockQ3K`로 패킹한다 (`D-012`)."""
    if len(weights_256) != QK_K:
        raise ValueError(f"BlockQ3K requires 256 weights, got {len(weights_256)}")
    if len(scales_8) != 8:
        raise ValueError(f"BlockQ3K requires 8 G=32 scales, got {len(scales_8)}")

    safe_scales: list[float] = []
    for s_raw in scales_8:
        s_val = max(float(s_raw), 1.0e-7)
        if not math.isfinite(s_val):
            raise FloatingPointError(f"Non-finite Q3_K group scale: {s_raw!r}")
        safe_scales.append(s_val)

    q_u3: list[int] = [4] * QK_K
    has_nonzero = False
    for g in range(8):
        s_g = safe_scales[g]
        base = g * 32
        for l_idx in range(32):
            w_val = float(weights_256[base + l_idx])
            if not math.isfinite(w_val):
                raise FloatingPointError(f"Non-finite weight in Q3_K packing: {w_val!r}")
            q_sym = max(-4, min(3, int(round(w_val / s_g))))
            if q_sym != 0:
                has_nonzero = True
            q_u3[base + l_idx] = q_sym + 4

    if not has_nonzero:
        d_bits = 0
        sc_16 = [0] * 16
    else:
        s_max = max(safe_scales)
        raw_d = min(s_max / 31.0, F16_MAX_FINITE)
        d_bits = f32_to_f16_bits(raw_d)
        if d_bits == 0:
            d_bits = 1
        d_val = f16_bits_to_f32(d_bits)
        sc_16 = []
        for s_g in safe_scales:
            sc_val = max(0, min(31, int(round(s_g / d_val))))
            sc_16.append(sc_val)
            sc_16.append(sc_val)

    hmask = bytearray(32)
    qs = bytearray(64)
    for half in range(2):
        half_elem_base = half * 128
        qs_half_base = half * 32
        for j in range(4):
            shift = j * 2
            hm_bit = 1 << (half * 4 + j)
            group_base = half_elem_base + j * 32
            for pos_in_32 in range(32):
                code = q_u3[group_base + pos_in_32]
                qs[qs_half_base + pos_in_32] |= (code & 0x03) << shift
                if (code & 0x04) != 0:
                    hmask[pos_in_32] |= hm_bit

    scales_12 = pack_q3_k_scales(sc_16)
    return bytes(hmask) + bytes(qs) + scales_12 + struct.pack("<H", d_bits)


def dequantize_q3_k_block(block_110: bytes | bytearray | memoryview) -> list[float]:
    """표준 110바이트 `BlockQ3K`를 `llama.cpp`/`candle`의 `dequantize_row_q3_K` 규약 그대로 복원한다."""
    if len(block_110) != BLOCK_Q3_K_BYTES:
        raise ValueError(f"Expected {BLOCK_Q3_K_BYTES}-byte BlockQ3K, got {len(block_110)} bytes")

    hm = block_110[0:32]
    qs = block_110[32:96]
    sc_16 = unpack_q3_k_scales(block_110[96:108])
    (d_bits,) = struct.unpack_from("<H", block_110, 108)
    d_all = f16_bits_to_f32(d_bits)

    out: list[float] = []
    is_idx = 0
    m_bit = 1
    for half in range(2):
        q_base = half * 32
        shift = 0
        for _j in range(4):
            dl_0 = d_all * float(sc_16[is_idx])
            is_idx += 1
            for l_idx in range(16):
                low2 = (int(qs[q_base + l_idx]) >> shift) & 0x03
                sub4 = 0 if (int(hm[l_idx]) & m_bit) != 0 else 4
                out.append(dl_0 * float(low2 - sub4))

            dl_1 = d_all * float(sc_16[is_idx])
            is_idx += 1
            for l_idx in range(16):
                low2 = (int(qs[q_base + 16 + l_idx]) >> shift) & 0x03
                sub4 = 0 if (int(hm[16 + l_idx]) & m_bit) != 0 else 4
                out.append(dl_1 * float(low2 - sub4))

            shift += 2
            m_bit <<= 1
    return out


def pack_kquant_flat_stdlib(
    flat_weights: Sequence[float],
    flat_scales: Sequence[float],
    scheme: str,
) -> bytes:
    """순수 Python으로 `256 * N` 길이의 평탄화 가중치와 `8 * N` 그룹 스케일을 패킹한다."""
    if len(flat_weights) == 0 or (len(flat_weights) % QK_K != 0):
        raise ValueError(
            f"flat_weights length ({len(flat_weights)}) must be a positive multiple of {QK_K}"
        )
    num_superblocks = len(flat_weights) // QK_K
    if len(flat_scales) != num_superblocks * 8:
        raise ValueError(
            f"flat_scales length ({len(flat_scales)}) != expected {num_superblocks * 8}"
        )
    if scheme not in {"Q4_K", "Q3_K"}:
        raise ValueError(f"pack_kquant_flat_stdlib expects 'Q4_K' or 'Q3_K', got {scheme!r}")

    packer = pack_q4_k_block if scheme == "Q4_K" else pack_q3_k_block
    chunks: list[bytes] = []
    for sb_idx in range(num_superblocks):
        w_slice = flat_weights[sb_idx * QK_K : (sb_idx + 1) * QK_K]
        s_slice = flat_scales[sb_idx * 8 : (sb_idx + 1) * 8]
        chunks.append(packer(w_slice, s_slice))
    return b"".join(chunks)


def dequantize_kquant_bytes_stdlib(
    packed_bytes: bytes | bytearray | memoryview,
    scheme: str,
) -> list[float]:
    """순수 Python으로 패킹된 `Q4_K` 또는 `Q3_K` 바이트 스트림을 FP32 리스트로 복원한다."""
    if scheme == "Q4_K":
        block_bytes = BLOCK_Q4_K_BYTES
        dequant_fn = dequantize_q4_k_block
    elif scheme == "Q3_K":
        block_bytes = BLOCK_Q3_K_BYTES
        dequant_fn = dequantize_q3_k_block
    else:
        raise ValueError(f"Unsupported K-Quant scheme {scheme!r}")

    if len(packed_bytes) == 0 or (len(packed_bytes) % block_bytes != 0):
        raise ValueError(
            f"Packed {scheme} byte length ({len(packed_bytes)}) must be a positive multiple of {block_bytes}"
        )
    mv = memoryview(packed_bytes)
    num_blocks = len(packed_bytes) // block_bytes
    out: list[float] = []
    for idx in range(num_blocks):
        out.extend(dequant_fn(mv[idx * block_bytes : (idx + 1) * block_bytes]))
    return out


def pack_f32_flat_stdlib(values: Sequence[float]) -> bytes:
    """순수 Python `struct`로 FP32 배열을 리틀엔디언 바이트로 직렬화한다."""
    if not values:
        raise ValueError("Cannot pack empty float sequence")
    for idx, val in enumerate(values):
        if not math.isfinite(float(val)):
            raise FloatingPointError(f"Non-finite float at index {idx} in pack_f32_flat_stdlib")
    return struct.pack(f"<{len(values)}f", *(float(v) for v in values))


def compute_parity_metrics_stdlib(
    reference: Sequence[float],
    reconstructed: Sequence[float],
) -> tuple[float, float, float]:
    """두 FP32 벡터 사이의 `(cosine_similarity, max_abs_error, rmse)`를 FP64 누산으로 계산한다."""
    if len(reference) != len(reconstructed) or not reference:
        raise ValueError(
            f"Vector lengths must be equal and non-empty: {len(reference)} vs {len(reconstructed)}"
        )
    dot = 0.0
    norm_ref_sq = 0.0
    norm_rec_sq = 0.0
    sq_err_sum = 0.0
    max_abs = 0.0
    for a_raw, b_raw in zip(reference, reconstructed):
        a = float(a_raw)
        b = float(b_raw)
        diff = abs(a - b)
        if diff > max_abs:
            max_abs = diff
        sq_err_sum += (a - b) * (a - b)
        dot += a * b
        norm_ref_sq += a * a
        norm_rec_sq += b * b

    rmse = math.sqrt(sq_err_sum / float(len(reference)))
    if norm_ref_sq == 0.0 and norm_rec_sq == 0.0:
        cosine = 1.0
    elif norm_ref_sq == 0.0 or norm_rec_sq == 0.0:
        cosine = 0.0
    else:
        cosine = max(-1.0, min(1.0, dot / (math.sqrt(norm_ref_sq) * math.sqrt(norm_rec_sq))))
    return (cosine, max_abs, rmse)


# ---------------------------------------------------------------------------
# 4. PyTorch 벡터화 고속 K-Quant 패킹·역양자화 (지연 임포트, 순수 Python과 비트 일치)
# ---------------------------------------------------------------------------


def pack_q4_k_tensor_torch(
    weights: torch.Tensor,
    group_scales: torch.Tensor,
    *,
    row_chunk_size: int = 16384,
) -> bytes:
    """`pack_q4_k_block`과 100% 비트 일치하는 PyTorch 청크 벡터화 `BlockQ4K` 패커."""
    import torch

    if weights.ndim != 2 or group_scales.ndim != 2:
        raise ValueError(
            f"Expected 2D weights and group_scales, got {tuple(weights.shape)} and {tuple(group_scales.shape)}"
        )
    rows, cols = int(weights.shape[0]), int(weights.shape[1])
    validate_superblock_dim(cols, "weights.shape[1]")
    if tuple(group_scales.shape) != (rows, cols // SUBBLOCK_SIZE_DEFAULT):
        raise ValueError(
            f"group_scales shape {tuple(group_scales.shape)} != ({rows}, {cols // SUBBLOCK_SIZE_DEFAULT})"
        )

    out_chunks: list[bytes] = []
    with torch.no_grad():
        for start in range(0, rows, row_chunk_size):
            end = min(start + row_chunk_size, rows)
            w_chunk = weights[start:end].detach().to(device="cpu", dtype=torch.float32)
            s_chunk = group_scales[start:end].detach().to(device="cpu", dtype=torch.float32)
            if not bool(torch.isfinite(w_chunk).all()) or not bool(torch.isfinite(s_chunk).all()):
                raise FloatingPointError("Non-finite weights or scales in pack_q4_k_tensor_torch")

            s_safe = torch.clamp(s_chunk, min=1.0e-7).reshape(-1, 8)  # (N, 8)
            w_sb = w_chunk.reshape(-1, 8, 32)  # (N, 8, 32)
            n_sb = int(s_safe.shape[0])

            q_sym = torch.clamp(torch.round(w_sb / s_safe.unsqueeze(-1)), -8.0, 7.0).to(torch.int16)
            has_nonzero = (q_sym != 0).any(dim=-1).any(dim=-1)  # (N,)
            q_u4 = (q_sym + 8).to(torch.uint8)  # (N, 8, 32) in [0, 15]

            s_max = s_safe.amax(dim=-1)  # (N,)
            raw_d = torch.clamp(s_max / 63.0, max=Q4K_MAX_SAFE_D)
            d_f16 = raw_d.to(torch.float16)
            d_bits = d_f16.view(torch.uint16).to(torch.int32)
            d_bits = torch.where(has_nonzero & (d_bits == 0), torch.ones_like(d_bits), d_bits)
            d_bits = torch.where(has_nonzero, d_bits, torch.zeros_like(d_bits))

            d_actual_f16 = d_bits.to(torch.uint16).view(torch.float16)
            d_val = d_actual_f16.to(torch.float32)
            dmin_f16 = (8.0 * d_val).to(torch.float16)

            safe_denom = torch.where(d_val > 0.0, d_val, torch.ones_like(d_val)).unsqueeze(-1)
            sc = torch.clamp(torch.round(s_safe / safe_denom), 0.0, 63.0).to(torch.uint8)
            sc = torch.where(has_nonzero.unsqueeze(-1), sc, torch.zeros_like(sc))
            mn = sc

            scales_12 = torch.empty((n_sb, 12), dtype=torch.uint8)
            scales_12[:, 0:4] = (sc[:, 0:4] & 0x3F) | (((sc[:, 4:8] >> 4) & 0x03) << 6)
            scales_12[:, 4:8] = (mn[:, 0:4] & 0x3F) | (((mn[:, 4:8] >> 4) & 0x03) << 6)
            scales_12[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)

            q_pairs = q_u4.reshape(n_sb, 4, 2, 32)
            qs_128 = ((q_pairs[:, :, 0, :] & 0x0F) | ((q_pairs[:, :, 1, :] & 0x0F) << 4)).reshape(
                n_sb, 128
            )

            blocks = torch.empty((n_sb, BLOCK_Q4_K_BYTES), dtype=torch.uint8)
            blocks[:, 0:2] = d_actual_f16.view(torch.uint8).reshape(n_sb, 2)
            blocks[:, 2:4] = dmin_f16.view(torch.uint8).reshape(n_sb, 2)
            blocks[:, 4:16] = scales_12
            blocks[:, 16:144] = qs_128
            out_chunks.append(bytes(blocks.contiguous().numpy().tobytes()) if _has_numpy_bridge(blocks) else _uint8_tensor_to_bytes(blocks))

    return b"".join(out_chunks)


def dequantize_q4_k_bytes_torch(packed_bytes: bytes, num_elements: int) -> torch.Tensor:
    """패킹된 `BlockQ4K` 바이트를 PyTorch 벡터화 연산으로 FP32 텐서로 역양자화한다."""
    import torch

    if num_elements <= 0 or (num_elements % QK_K != 0):
        raise ValueError(f"num_elements ({num_elements}) must be a positive multiple of {QK_K}")
    n_sb = num_elements // QK_K
    if len(packed_bytes) != n_sb * BLOCK_Q4_K_BYTES:
        raise ValueError(
            f"packed_bytes length ({len(packed_bytes)}) != {n_sb * BLOCK_Q4_K_BYTES}"
        )

    raw = torch.frombuffer(bytearray(packed_bytes), dtype=torch.uint8).reshape(
        n_sb, BLOCK_Q4_K_BYTES
    )
    d = raw[:, 0:2].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)  # (N,)
    dmin = raw[:, 2:4].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)
    q_sc = raw[:, 4:16].to(torch.int32)

    sc = torch.empty((n_sb, 8), dtype=torch.float32)
    mn = torch.empty((n_sb, 8), dtype=torch.float32)
    sc[:, 0:4] = (q_sc[:, 0:4] & 63).to(torch.float32)
    mn[:, 0:4] = (q_sc[:, 4:8] & 63).to(torch.float32)
    sc[:, 4:8] = ((q_sc[:, 8:12] & 0x0F) | ((q_sc[:, 0:4] >> 6) << 4)).to(torch.float32)
    mn[:, 4:8] = ((q_sc[:, 8:12] >> 4) | ((q_sc[:, 4:8] >> 6) << 4)).to(torch.float32)

    qs = raw[:, 16:144].reshape(n_sb, 4, 32)
    low = (qs & 0x0F).to(torch.float32)
    high = (qs >> 4).to(torch.float32)

    d_eff = (d.unsqueeze(-1) * sc).reshape(n_sb, 4, 2, 1)
    m_eff = (dmin.unsqueeze(-1) * mn).reshape(n_sb, 4, 2, 1)
    nibbles = torch.stack([low, high], dim=2)  # (N, 4, 2, 32)
    out = d_eff * nibbles - m_eff
    return out.reshape(num_elements)


def pack_q3_k_tensor_torch(
    weights: torch.Tensor,
    group_scales: torch.Tensor,
    *,
    row_chunk_size: int = 16384,
) -> bytes:
    """`pack_q3_k_block`과 100% 비트 일치하는 PyTorch 청크 벡터화 `BlockQ3K` 패커."""
    import torch

    if weights.ndim != 2 or group_scales.ndim != 2:
        raise ValueError(
            f"Expected 2D weights and group_scales, got {tuple(weights.shape)} and {tuple(group_scales.shape)}"
        )
    rows, cols = int(weights.shape[0]), int(weights.shape[1])
    validate_superblock_dim(cols, "weights.shape[1]")
    if tuple(group_scales.shape) != (rows, cols // SUBBLOCK_SIZE_DEFAULT):
        raise ValueError(
            f"group_scales shape {tuple(group_scales.shape)} != ({rows}, {cols // SUBBLOCK_SIZE_DEFAULT})"
        )

    out_chunks: list[bytes] = []
    with torch.no_grad():
        for start in range(0, rows, row_chunk_size):
            end = min(start + row_chunk_size, rows)
            w_chunk = weights[start:end].detach().to(device="cpu", dtype=torch.float32)
            s_chunk = group_scales[start:end].detach().to(device="cpu", dtype=torch.float32)
            if not bool(torch.isfinite(w_chunk).all()) or not bool(torch.isfinite(s_chunk).all()):
                raise FloatingPointError("Non-finite weights or scales in pack_q3_k_tensor_torch")

            s_safe = torch.clamp(s_chunk, min=1.0e-7).reshape(-1, 8)
            w_sb = w_chunk.reshape(-1, 8, 32)
            n_sb = int(s_safe.shape[0])

            q_sym = torch.clamp(torch.round(w_sb / s_safe.unsqueeze(-1)), -4.0, 3.0).to(torch.int16)
            has_nonzero = (q_sym != 0).any(dim=-1).any(dim=-1)
            q_u3 = (q_sym + 4).to(torch.uint8)  # (N, 8, 32) in [0, 7]

            s_max = s_safe.amax(dim=-1)
            raw_d = torch.clamp(s_max / 31.0, max=F16_MAX_FINITE)
            d_f16 = raw_d.to(torch.float16)
            d_bits = d_f16.view(torch.uint16).to(torch.int32)
            d_bits = torch.where(has_nonzero & (d_bits == 0), torch.ones_like(d_bits), d_bits)
            d_bits = torch.where(has_nonzero, d_bits, torch.zeros_like(d_bits))

            d_actual_f16 = d_bits.to(torch.uint16).view(torch.float16)
            d_val = d_actual_f16.to(torch.float32)

            safe_denom = torch.where(d_val > 0.0, d_val, torch.ones_like(d_val)).unsqueeze(-1)
            sc_8 = torch.clamp(torch.round(s_safe / safe_denom), 0.0, 31.0).to(torch.int16)
            sc_8 = torch.where(has_nonzero.unsqueeze(-1), sc_8, torch.zeros_like(sc_8))
            u_16 = (sc_8.repeat_interleave(2, dim=1) + 32).to(torch.uint8)  # (N, 16)

            scales_12 = torch.empty((n_sb, 12), dtype=torch.uint8)
            scales_12[:, 0:4] = (u_16[:, 0:4] & 0x0F) | ((u_16[:, 8:12] & 0x0F) << 4)
            scales_12[:, 4:8] = (u_16[:, 4:8] & 0x0F) | ((u_16[:, 12:16] & 0x0F) << 4)
            scales_12[:, 8:12] = (
                ((u_16[:, 0:4] >> 4) & 0x03)
                | (((u_16[:, 4:8] >> 4) & 0x03) << 2)
                | (((u_16[:, 8:12] >> 4) & 0x03) << 4)
                | (((u_16[:, 12:16] >> 4) & 0x03) << 6)
            )

            q_halves = q_u3.reshape(n_sb, 2, 4, 32)
            low2 = q_halves & 0x03  # (N, 2, 4, 32)
            qs_halves = (
                low2[:, :, 0, :]
                | (low2[:, :, 1, :] << 2)
                | (low2[:, :, 2, :] << 4)
                | (low2[:, :, 3, :] << 6)
            )
            qs_64 = qs_halves.reshape(n_sb, 64)

            high1 = (q_u3 >> 2) & 0x01  # (N, 8, 32)
            hmask_32 = torch.zeros((n_sb, 32), dtype=torch.uint8)
            for bit_idx in range(8):
                hmask_32 |= high1[:, bit_idx, :] << bit_idx

            blocks = torch.empty((n_sb, BLOCK_Q3_K_BYTES), dtype=torch.uint8)
            blocks[:, 0:32] = hmask_32
            blocks[:, 32:96] = qs_64
            blocks[:, 96:108] = scales_12
            blocks[:, 108:110] = d_actual_f16.view(torch.uint8).reshape(n_sb, 2)
            out_chunks.append(
                bytes(blocks.contiguous().numpy().tobytes())
                if _has_numpy_bridge(blocks)
                else _uint8_tensor_to_bytes(blocks)
            )

    return b"".join(out_chunks)


def dequantize_q3_k_bytes_torch(packed_bytes: bytes, num_elements: int) -> torch.Tensor:
    """패킹된 `BlockQ3K` 바이트를 PyTorch 벡터화 연산으로 FP32 텐서로 역양자화한다."""
    import torch

    if num_elements <= 0 or (num_elements % QK_K != 0):
        raise ValueError(f"num_elements ({num_elements}) must be a positive multiple of {QK_K}")
    n_sb = num_elements // QK_K
    if len(packed_bytes) != n_sb * BLOCK_Q3_K_BYTES:
        raise ValueError(
            f"packed_bytes length ({len(packed_bytes)}) != {n_sb * BLOCK_Q3_K_BYTES}"
        )

    raw = torch.frombuffer(bytearray(packed_bytes), dtype=torch.uint8).reshape(
        n_sb, BLOCK_Q3_K_BYTES
    )
    hm = raw[:, 0:32]  # (N, 32)
    qs = raw[:, 32:96].reshape(n_sb, 2, 32)
    sc_raw = raw[:, 96:108].to(torch.int32)
    d_all = raw[:, 108:110].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)

    u_16 = torch.empty((n_sb, 16), dtype=torch.int32)
    u_16[:, 0:4] = (sc_raw[:, 0:4] & 0x0F) | (((sc_raw[:, 8:12] >> 0) & 0x03) << 4)
    u_16[:, 4:8] = (sc_raw[:, 4:8] & 0x0F) | (((sc_raw[:, 8:12] >> 2) & 0x03) << 4)
    u_16[:, 8:12] = ((sc_raw[:, 0:4] >> 4) & 0x0F) | (((sc_raw[:, 8:12] >> 4) & 0x03) << 4)
    u_16[:, 12:16] = ((sc_raw[:, 4:8] >> 4) & 0x0F) | (((sc_raw[:, 8:12] >> 6) & 0x03) << 4)
    dl = d_all.unsqueeze(-1) * (u_16 - 32).to(torch.float32)  # (N, 16)

    subblocks: list[torch.Tensor] = []
    for half in range(2):
        for j in range(4):
            shift = j * 2
            bit_idx = half * 4 + j
            low2_32 = ((qs[:, half, :] >> shift) & 0x03).to(torch.int32)
            high1_32 = ((hm >> bit_idx) & 0x01).to(torch.int32)
            q_signed_32 = (low2_32 - torch.where(high1_32 != 0, 0, 4)).to(torch.float32)
            is0 = half * 8 + j * 2
            subblocks.append(dl[:, is0 : is0 + 1] * q_signed_32[:, 0:16])
            subblocks.append(dl[:, is0 + 1 : is0 + 2] * q_signed_32[:, 16:32])

    return torch.cat(subblocks, dim=1).reshape(num_elements)


def _has_numpy_bridge(tensor: Any) -> bool:
    try:
        tensor[:0].numpy()
        return True
    except Exception:
        return False


def _uint8_tensor_to_bytes(tensor: Any) -> bytes:
    import ctypes

    contig = tensor.contiguous().view(-1)
    size = int(contig.numel())
    if size == 0:
        return b""
    buf = (ctypes.c_ubyte * size).from_address(int(contig.data_ptr()))
    return bytes(buf)


def _fp32_tensor_to_bytes(tensor: Any) -> bytes:
    import torch

    fp32_cpu = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(fp32_cpu).all()):
        raise FloatingPointError("Non-finite float32 tensor encountered during GGUF serialization")
    if _has_numpy_bridge(fp32_cpu):
        return bytes(fp32_cpu.numpy().tobytes())
    return _uint8_tensor_to_bytes(fp32_cpu.view(torch.uint8))


def _compute_parity_metrics_torch(
    reference: torch.Tensor,
    reconstructed: torch.Tensor,
) -> tuple[float, float, float]:
    import torch

    ref64 = reference.reshape(-1).to(device="cpu", dtype=torch.float64)
    rec64 = reconstructed.reshape(-1).to(device="cpu", dtype=torch.float64)
    diff = rec64 - ref64
    max_abs = float(diff.abs().amax().item())
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
    norm_ref = float(torch.linalg.vector_norm(ref64).item())
    norm_rec = float(torch.linalg.vector_norm(rec64).item())
    if norm_ref == 0.0 and norm_rec == 0.0:
        cosine = 1.0
    elif norm_ref == 0.0 or norm_rec == 0.0:
        cosine = 0.0
    else:
        dot = float(torch.dot(ref64, rec64).item())
        cosine = max(-1.0, min(1.0, dot / (norm_ref * norm_rec)))
    return (cosine, max_abs, rmse)


# ---------------------------------------------------------------------------
# 5. 표준 GGUF v3 바이너리 라이터 및 리더
# ---------------------------------------------------------------------------


def _write_gguf_string(stream: BinaryIO, text: str) -> None:
    encoded = text.encode("utf-8")
    stream.write(struct.pack("<Q", len(encoded)))
    stream.write(encoded)


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    chunk = stream.read(count)
    if len(chunk) != count:
        raise EOFError(f"Unexpected EOF in GGUF stream: expected {count} bytes, got {len(chunk)}")
    return chunk


def _read_gguf_string(stream: BinaryIO) -> str:
    (byte_len,) = struct.unpack("<Q", _read_exact(stream, 8))
    if byte_len > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string byte length: {byte_len}")
    raw = _read_exact(stream, byte_len)
    return raw.decode("utf-8")


def _infer_gguf_scalar(raw_val: Any) -> GgufTypedScalar:
    if isinstance(raw_val, GgufTypedScalar):
        return raw_val
    if isinstance(raw_val, bool):
        return gguf_bool(raw_val)
    if isinstance(raw_val, str):
        return gguf_str(raw_val)
    if isinstance(raw_val, int):
        if 0 <= raw_val <= 0xFFFFFFFF:
            return gguf_u32(raw_val)
        if 0 <= raw_val <= 0xFFFFFFFFFFFFFFFF:
            return gguf_u64(raw_val)
        if -0x80000000 <= raw_val <= 0x7FFFFFFF:
            return gguf_i32(raw_val)
        return GgufTypedScalar(GGUF_VALUE_TYPE_INT64, raw_val)
    if isinstance(raw_val, float):
        return gguf_f32(raw_val)
    raise TypeError(f"Unsupported GGUF metadata scalar value: {raw_val!r}")


def _write_gguf_scalar_payload(stream: BinaryIO, vtype: int, value: Any) -> None:
    if vtype == GGUF_VALUE_TYPE_UINT8:
        stream.write(struct.pack("<B", int(value)))
    elif vtype == GGUF_VALUE_TYPE_INT8:
        stream.write(struct.pack("<b", int(value)))
    elif vtype == GGUF_VALUE_TYPE_UINT16:
        stream.write(struct.pack("<H", int(value)))
    elif vtype == GGUF_VALUE_TYPE_INT16:
        stream.write(struct.pack("<h", int(value)))
    elif vtype == GGUF_VALUE_TYPE_UINT32:
        stream.write(struct.pack("<I", int(value)))
    elif vtype == GGUF_VALUE_TYPE_INT32:
        stream.write(struct.pack("<i", int(value)))
    elif vtype == GGUF_VALUE_TYPE_FLOAT32:
        stream.write(struct.pack("<f", float(value)))
    elif vtype == GGUF_VALUE_TYPE_BOOL:
        if not isinstance(value, bool):
            raise TypeError(f"GGUF BOOL expects bool, got {value!r}")
        stream.write(struct.pack("<B", 1 if value else 0))
    elif vtype == GGUF_VALUE_TYPE_STRING:
        _write_gguf_string(stream, str(value))
    elif vtype == GGUF_VALUE_TYPE_UINT64:
        stream.write(struct.pack("<Q", int(value)))
    elif vtype == GGUF_VALUE_TYPE_INT64:
        stream.write(struct.pack("<q", int(value)))
    elif vtype == GGUF_VALUE_TYPE_FLOAT64:
        stream.write(struct.pack("<d", float(value)))
    else:
        raise ValueError(f"Unsupported GGUF scalar type code: {vtype!r}")


def _write_gguf_metadata_value(stream: BinaryIO, raw_val: Any) -> None:
    if isinstance(raw_val, (list, tuple)):
        if not raw_val:
            raise ValueError("Empty GGUF metadata arrays are not permitted")
        typed_items = [_infer_gguf_scalar(item) for item in raw_val]
        elem_type = typed_items[0].value_type
        if any(item.value_type != elem_type for item in typed_items):
            raise ValueError("GGUF metadata array must have homogeneous element types")
        stream.write(struct.pack("<IIQ", GGUF_VALUE_TYPE_ARRAY, elem_type, len(typed_items)))
        for item in typed_items:
            _write_gguf_scalar_payload(stream, elem_type, item.value)
        return

    typed = _infer_gguf_scalar(raw_val)
    stream.write(struct.pack("<I", typed.value_type))
    _write_gguf_scalar_payload(stream, typed.value_type, typed.value)


def _read_gguf_value_payload(stream: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_VALUE_TYPE_UINT8:
        return int(struct.unpack("<B", _read_exact(stream, 1))[0])
    if vtype == GGUF_VALUE_TYPE_INT8:
        return int(struct.unpack("<b", _read_exact(stream, 1))[0])
    if vtype == GGUF_VALUE_TYPE_UINT16:
        return int(struct.unpack("<H", _read_exact(stream, 2))[0])
    if vtype == GGUF_VALUE_TYPE_INT16:
        return int(struct.unpack("<h", _read_exact(stream, 2))[0])
    if vtype == GGUF_VALUE_TYPE_UINT32:
        return int(struct.unpack("<I", _read_exact(stream, 4))[0])
    if vtype == GGUF_VALUE_TYPE_INT32:
        return int(struct.unpack("<i", _read_exact(stream, 4))[0])
    if vtype == GGUF_VALUE_TYPE_FLOAT32:
        return float(struct.unpack("<f", _read_exact(stream, 4))[0])
    if vtype == GGUF_VALUE_TYPE_BOOL:
        (raw_b,) = struct.unpack("<B", _read_exact(stream, 1))
        if raw_b not in (0, 1):
            raise ValueError(f"Invalid GGUF v3 bool byte {raw_b}; expected 0 or 1")
        return bool(raw_b == 1)
    if vtype == GGUF_VALUE_TYPE_STRING:
        return _read_gguf_string(stream)
    if vtype == GGUF_VALUE_TYPE_UINT64:
        return int(struct.unpack("<Q", _read_exact(stream, 8))[0])
    if vtype == GGUF_VALUE_TYPE_INT64:
        return int(struct.unpack("<q", _read_exact(stream, 8))[0])
    if vtype == GGUF_VALUE_TYPE_FLOAT64:
        return float(struct.unpack("<d", _read_exact(stream, 8))[0])
    if vtype == GGUF_VALUE_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        if count > 10_000_000:
            raise ValueError(f"Unreasonable GGUF metadata array count: {count}")
        return [_read_gguf_value_payload(stream, elem_type) for _ in range(count)]
    raise ValueError(f"Unknown GGUF metadata value type code: {vtype}")


def write_gguf_v3(
    output_path: str | Path,
    metadata: Mapping[str, Any],
    tensors: Sequence[GgufTensorPayload],
    *,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """표준 GGUF v3 파일을 32바이트 정렬 및 원자적 교체(`.tmp` -> `os.replace`) 규약으로 생성한다 (`D-006`, `D-012`)."""
    if isinstance(alignment, bool) or alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of 2, got {alignment!r}")
    if not tensors:
        raise ValueError("GGUF export requires at least 1 tensor")

    ordered_meta: dict[str, Any] = dict(metadata)
    if "general.alignment" in ordered_meta:
        existing_align = ordered_meta["general.alignment"]
        raw_align = (
            existing_align.value
            if isinstance(existing_align, GgufTypedScalar)
            else existing_align
        )
        if isinstance(raw_align, bool) or int(raw_align) != alignment:
            raise ValueError(
                f"metadata['general.alignment']={raw_align!r} disagrees with alignment={alignment}"
            )
    ordered_meta["general.alignment"] = gguf_u32(alignment)

    seen_names: set[str] = set()
    tensor_offsets: list[int] = []
    running_data_offset = 0
    for payload in tensors:
        if not payload.name or not payload.name.strip():
            raise ValueError("GGUF tensor name must be non-empty")
        if payload.name in seen_names:
            raise ValueError(f"Duplicate GGUF tensor name: {payload.name!r}")
        seen_names.add(payload.name)

        expected_bytes = compute_ggml_tensor_byte_size(payload.ggml_type, payload.dims)
        if len(payload.raw_bytes) != expected_bytes:
            raise ValueError(
                f"Tensor {payload.name!r} byte length {len(payload.raw_bytes)} != expected {expected_bytes} "
                f"for ggml_type={payload.ggml_type}, dims={payload.dims}"
            )
        aligned_offset = align_gguf_offset(running_data_offset, alignment)
        tensor_offsets.append(aligned_offset)
        running_data_offset = aligned_offset + expected_bytes

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.tmp_",
            suffix=".gguf",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            header_buf = io.BytesIO()
            header_buf.write(GGUF_MAGIC)
            header_buf.write(struct.pack("<IQQ", GGUF_VERSION_V3, len(tensors), len(ordered_meta)))

            for key, raw_val in ordered_meta.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"Invalid GGUF metadata key: {key!r}")
                _write_gguf_string(header_buf, key)
                _write_gguf_metadata_value(header_buf, raw_val)

            for payload, offset in zip(tensors, tensor_offsets):
                _write_gguf_string(header_buf, payload.name)
                header_buf.write(struct.pack("<I", len(payload.dims)))
                for dim in payload.dims:
                    header_buf.write(struct.pack("<Q", int(dim)))
                header_buf.write(struct.pack("<IQ", int(payload.ggml_type), int(offset)))

            header_bytes = header_buf.getvalue()
            temp_file.write(header_bytes)

            aligned_data_start = align_gguf_offset(len(header_bytes), alignment)
            pad_header = aligned_data_start - len(header_bytes)
            if pad_header > 0:
                temp_file.write(b"\x00" * pad_header)

            written_in_data = 0
            for payload, offset in zip(tensors, tensor_offsets):
                pad_between = offset - written_in_data
                if pad_between < 0:
                    raise RuntimeError("Internal GGUF offset misalignment detected")
                if pad_between > 0:
                    temp_file.write(b"\x00" * pad_between)
                    written_in_data += pad_between
                temp_file.write(payload.raw_bytes)
                written_in_data += len(payload.raw_bytes)

            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise

    return destination


def read_gguf_v3_header(gguf_path: str | Path) -> GgufHeader:
    """GGUF v3 파일의 매직·버전·메타데이터·텐서 정보·32바이트 정렬 무결성을 파싱·검증한다."""
    resolved = Path(gguf_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"GGUF file not found: {resolved}")
    file_size = resolved.stat().st_size

    with resolved.open("rb") as stream:
        magic = _read_exact(stream, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}; expected {GGUF_MAGIC!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(stream, 20))
        if version != GGUF_VERSION_V3:
            raise ValueError(f"Unsupported GGUF version {version}; expected {GGUF_VERSION_V3}")

        metadata: dict[str, Any] = {}
        metadata_types: dict[str, int] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(stream)
            if key in metadata:
                raise ValueError(f"Duplicate GGUF metadata key: {key!r}")
            (vtype,) = struct.unpack("<I", _read_exact(stream, 4))
            metadata[key] = _read_gguf_value_payload(stream, vtype)
            metadata_types[key] = vtype

        raw_align = metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        if isinstance(raw_align, bool) or not isinstance(raw_align, int) or raw_align <= 0:
            raise ValueError(f"Invalid general.alignment in GGUF metadata: {raw_align!r}")
        alignment = int(raw_align)
        if (alignment & (alignment - 1)) != 0:
            raise ValueError(f"GGUF general.alignment ({alignment}) must be a power of 2")

        tensors: list[GgufTensorInfo] = []
        seen_names: set[str] = set()
        for _ in range(tensor_count):
            t_name = _read_gguf_string(stream)
            if t_name in seen_names:
                raise ValueError(f"Duplicate tensor name in GGUF header: {t_name!r}")
            seen_names.add(t_name)
            (n_dims,) = struct.unpack("<I", _read_exact(stream, 4))
            if n_dims <= 0 or n_dims > 8:
                raise ValueError(f"Invalid n_dimensions={n_dims} for tensor {t_name!r}")
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(stream, 8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(stream, 12))
            if offset % alignment != 0:
                raise ValueError(
                    f"Tensor {t_name!r} offset {offset} violates alignment {alignment}"
                )
            byte_size = compute_ggml_tensor_byte_size(ggml_type, dims)
            tensors.append(
                GgufTensorInfo(
                    name=t_name,
                    ggml_type=ggml_type,
                    dims=tuple(int(d) for d in dims),
                    offset=int(offset),
                    byte_size=byte_size,
                )
            )

        header_end = stream.tell()
        tensor_data_offset = align_gguf_offset(header_end, alignment)
        for info in tensors:
            end_pos = tensor_data_offset + info.offset + info.byte_size
            if end_pos > file_size:
                raise ValueError(
                    f"Tensor {info.name!r} slice [+{info.offset}, +{info.offset + info.byte_size}) "
                    f"exceeds file size {file_size} (data_offset={tensor_data_offset})"
                )

    return GgufHeader(
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
        alignment=alignment,
        tensor_data_offset=tensor_data_offset,
        file_size_bytes=file_size,
        metadata=metadata,
        metadata_types=metadata_types,
        tensors=tuple(tensors),
    )


def compute_file_sha256(file_path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """대용량 `.gguf` 파일을 전체 메모리 적재 없이 고정 청크 스트리밍으로 SHA256 해싱한다."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def save_json_atomic_stdlib(payload: Mapping[str, Any], destination_path: str | Path) -> Path:
    """JSON 리포트·골든 벡터 파일을 임시 파일 동기화 후 `os.replace`로 원자적 기록한다 (`D-006`)."""
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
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
            json.dump(payload, temp_file, indent=2, ensure_ascii=False)
            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise
    return destination


# ---------------------------------------------------------------------------
# 6. `gte-multilingual-base` 정준 텐서 이름 분류기 (표준 라이브러리 전용, Fail-Loud)
# ---------------------------------------------------------------------------


def classify_master_weight_key(
    param_key: str,
    num_layers: int,
) -> tuple[str, int | None, str, str] | None:
    """체크포인트 `master_weights` 키를 `(category, layer_idx, slot, param_kind)` 정준 튜플로 분류한다.

    반환 예시:
    - `("embedding", None, "word_embeddings", "weight")`
    - `("embedding", None, "token_type_embeddings", "weight")`
    - `("embedding", None, "LayerNorm", "weight" | "bias")`
    - `("buffer", None, "constant_buffer", param_key)`
    - `("layer", i, "qkv" | "q" | "k" | "v" | "o" | "attn_ln" | "up_gate" | "gate_up" | "up" | "gate" | "down" | "mlp_ln", "weight" | "bias")`

    미분류·범위 초과·잔여 헤드(`pooler`, `classifier`) 키는 `None`을 반환해 즉시 Fail-Loud 예외를 유발한다.
    """
    if isinstance(num_layers, bool) or num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers!r}")
    if not isinstance(param_key, str) or not param_key.strip():
        return None

    stripped = param_key.strip()
    for buf_pat in _KNOWN_CONSTANT_BUFFER_PATTERNS:
        if buf_pat.match(stripped) is not None:
            return ("buffer", None, "constant_buffer", stripped)

    # Top-level embeddings (supports optional prefix such as `new.` or `backbone.`)
    emb_match = re.match(r"^(?:[\w]+\.)*embeddings\.(.+)\.(weight|bias)$", stripped)
    if emb_match is not None:
        sub_name, kind = emb_match.group(1), emb_match.group(2)
        if sub_name == "word_embeddings" and kind == "weight":
            return ("embedding", None, "word_embeddings", "weight")
        if sub_name == "token_type_embeddings" and kind == "weight":
            return ("embedding", None, "token_type_embeddings", "weight")
        if sub_name in {"LayerNorm", "layer_norm"} and kind in {"weight", "bias"}:
            return ("embedding", None, "LayerNorm", kind)
        return None

    for layer_pat in _LAYER_KEY_PATTERNS:
        match = layer_pat.match(stripped)
        if match is None:
            continue
        layer_idx = int(match.group(1))
        rest = match.group(2)
        if layer_idx < 0 or layer_idx >= num_layers:
            return None
        if "." not in rest:
            return None
        subpath, kind = rest.rsplit(".", 1)
        if kind not in {"weight", "bias"}:
            return None

        if subpath in {"self_attn.qkv_proj", "attention.qkv_proj"}:
            return ("layer", layer_idx, "qkv", kind)
        if subpath in {"self_attn.q_proj", "attention.q_proj", "attention.self.query"}:
            return ("layer", layer_idx, "q", kind)
        if subpath in {"self_attn.k_proj", "attention.k_proj", "attention.self.key"}:
            return ("layer", layer_idx, "k", kind)
        if subpath in {"self_attn.v_proj", "attention.v_proj", "attention.self.value"}:
            return ("layer", layer_idx, "v", kind)
        if subpath in {
            "self_attn.o_proj",
            "self_attn.out_proj",
            "attention.o_proj",
            "attention.out_proj",
            "attention.output.dense",
        }:
            return ("layer", layer_idx, "o", kind)
        if subpath in _ATTN_LAYERNORM_SUBPATHS:
            return ("layer", layer_idx, "attn_ln", kind)
        if subpath == "mlp.up_gate_proj":
            return ("layer", layer_idx, "up_gate", kind)
        if subpath == "mlp.gate_up_proj":
            return ("layer", layer_idx, "gate_up", kind)
        if subpath == "mlp.up_proj":
            return ("layer", layer_idx, "up", kind)
        if subpath == "mlp.gate_proj":
            return ("layer", layer_idx, "gate", kind)
        if subpath in {"mlp.down_proj", "mlp.fc2", "output.dense"}:
            return ("layer", layer_idx, "down", kind)
        if subpath in _MLP_LAYERNORM_SUBPATHS:
            return ("layer", layer_idx, "mlp_ln", kind)
        return None

    return None


def _pair_and_validate_quant_scales(
    master_weights: Mapping[str, _T],
    quant_scales: Mapping[str, _S],
) -> dict[str, tuple[str, _S]]:
    """양자화 스케일 키(`*.group_scales` / `*.quant_scale`)를 마스터 가중치 키와 1:1 매칭하고 고아·중복 키를 차단한다."""
    scale_by_weight_key: dict[str, tuple[str, _S]] = {}
    for scale_key, scale_tensor in quant_scales.items():
        if scale_key.endswith(".group_scales"):
            paired_w = f"{scale_key[:-len('.group_scales')]}.weight"
        elif scale_key.endswith(".quant_scale"):
            paired_w = f"{scale_key[:-len('.quant_scale')]}.weight"
        else:
            raise ValueError(f"Unrecognized quant_scales key format (Fail-Loud): {scale_key!r}")
        if paired_w not in master_weights:
            raise ValueError(
                f"Orphan quant_scales entry {scale_key!r} without master_weights[{paired_w!r}]"
            )
        if paired_w in scale_by_weight_key:
            raise ValueError(
                f"Duplicate quant_scales entries for {paired_w!r}: "
                f"{scale_by_weight_key[paired_w][0]!r} vs {scale_key!r}"
            )
        scale_by_weight_key[paired_w] = (scale_key, scale_tensor)
    return scale_by_weight_key


def organize_and_validate_master_weight_slots(
    master_weights: Mapping[str, _T],
    num_layers: int,
) -> tuple[dict[str, tuple[str, _T]], list[dict[str, tuple[str, _T]]], list[str]]:
    """`master_weights`를 정준 임베딩·레이어 슬롯으로 분류하고 미분류·중복·필수 슬롯(`attn_ln`/`mlp_ln` 등) 누락을 검증한다."""
    if isinstance(num_layers, bool) or num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers!r}")

    emb_slots: dict[str, tuple[str, _T]] = {}
    layer_slots: list[dict[str, tuple[str, _T]]] = [{} for _ in range(num_layers)]
    skipped_buffers: list[str] = []
    unclassified_keys: list[str] = []

    for key, tensor in master_weights.items():
        classified = classify_master_weight_key(key, num_layers)
        if classified is None:
            unclassified_keys.append(key)
            continue
        cat, layer_idx, slot, kind = classified
        if cat == "buffer":
            skipped_buffers.append(key)
            continue
        slot_id = f"{slot}.{kind}"
        if cat == "embedding":
            if slot_id in emb_slots:
                raise ValueError(
                    f"Duplicate embedding tensor slot {slot_id!r}: {emb_slots[slot_id][0]!r} vs {key!r}"
                )
            emb_slots[slot_id] = (key, tensor)
        elif cat == "layer":
            assert layer_idx is not None
            if slot_id in layer_slots[layer_idx]:
                raise ValueError(
                    f"Duplicate layer {layer_idx} slot {slot_id!r}: "
                    f"{layer_slots[layer_idx][slot_id][0]!r} vs {key!r}"
                )
            layer_slots[layer_idx][slot_id] = (key, tensor)

    if unclassified_keys:
        raise ValueError(
            f"Unclassified master_weights tensor(s) detected during GGUF export (Fail-Loud): "
            f"{sorted(unclassified_keys)}"
        )

    for required_emb in ("word_embeddings.weight", "LayerNorm.weight", "LayerNorm.bias"):
        if required_emb not in emb_slots:
            raise ValueError(f"Missing required embedding tensor slot: {required_emb!r}")

    allowed_emb_slots = {
        "word_embeddings.weight",
        "token_type_embeddings.weight",
        "LayerNorm.weight",
        "LayerNorm.bias",
    }
    unexpected_emb_slots = sorted(set(emb_slots.keys()) - allowed_emb_slots)
    if unexpected_emb_slots:
        raise ValueError(f"Unexpected embedding slot(s) in master_weights: {unexpected_emb_slots}")

    observed_bias_flags: tuple[bool, bool, bool, bool] | None = None
    for layer_idx in range(num_layers):
        lmap = layer_slots[layer_idx]
        expected_layer_slots: set[str] = set()

        # 1. Attention QKV
        if "qkv.weight" in lmap:
            if any(
                k in lmap
                for k in ("q.weight", "k.weight", "v.weight", "q.bias", "k.bias", "v.bias")
            ):
                raise ValueError(f"Layer {layer_idx} mixes fused qkv and split q/k/v projections")
            expected_layer_slots.add("qkv.weight")
            has_qkv_bias = "qkv.bias" in lmap
            if has_qkv_bias:
                expected_layer_slots.add("qkv.bias")
        else:
            if "qkv.bias" in lmap:
                raise ValueError(f"Layer {layer_idx} has orphan qkv.bias without qkv.weight")
            for req_qkv in ("q.weight", "k.weight", "v.weight"):
                if req_qkv not in lmap:
                    raise ValueError(
                        f"Layer {layer_idx} missing required attention projection {req_qkv!r}"
                    )
                expected_layer_slots.add(req_qkv)
            bias_presence = tuple(bk in lmap for bk in ("q.bias", "k.bias", "v.bias"))
            if any(bias_presence) and not all(bias_presence):
                raise ValueError(
                    f"Layer {layer_idx} has inconsistent partial Q/K/V biases: {bias_presence}"
                )
            has_qkv_bias = all(bias_presence)
            if has_qkv_bias:
                expected_layer_slots.update(("q.bias", "k.bias", "v.bias"))

        # 2. Attention Output
        if "o.weight" not in lmap:
            raise ValueError(f"Layer {layer_idx} missing required attn.o.weight")
        expected_layer_slots.add("o.weight")
        has_o_bias = "o.bias" in lmap
        if has_o_bias:
            expected_layer_slots.add("o.bias")

        # 3. Attention LayerNorm (`layers.{i}.attn_ln.{weight,bias}`)
        for ln_part in ("attn_ln.weight", "attn_ln.bias"):
            if ln_part not in lmap:
                raise ValueError(
                    f"Layer {layer_idx} missing required layers.{layer_idx}.{ln_part}"
                )
            expected_layer_slots.add(ln_part)

        # 4. MLP Up+Gate
        if "up_gate.weight" in lmap and "gate_up.weight" in lmap:
            raise ValueError(
                f"Layer {layer_idx} has conflicting fused up_gate.weight and gate_up.weight"
            )
        if "up_gate.weight" in lmap or "gate_up.weight" in lmap:
            ug_slot = "gate_up" if "gate_up.weight" in lmap else "up_gate"
            other_ug_bias = "up_gate.bias" if ug_slot == "gate_up" else "gate_up.bias"
            if any(
                k in lmap
                for k in ("up.weight", "gate.weight", "up.bias", "gate.bias", other_ug_bias)
            ):
                raise ValueError(f"Layer {layer_idx} mixes fused {ug_slot} and split up/gate")
            expected_layer_slots.add(f"{ug_slot}.weight")
            has_ug_bias = f"{ug_slot}.bias" in lmap
            if has_ug_bias:
                expected_layer_slots.add(f"{ug_slot}.bias")
        else:
            if "up_gate.bias" in lmap or "gate_up.bias" in lmap:
                raise ValueError(
                    f"Layer {layer_idx} has orphan fused up_gate/gate_up bias without weight"
                )
            for req_ug in ("up.weight", "gate.weight"):
                if req_ug not in lmap:
                    raise ValueError(
                        f"Layer {layer_idx} missing required MLP projection {req_ug!r}"
                    )
                expected_layer_slots.add(req_ug)
            ug_bias_presence = ("up.bias" in lmap, "gate.bias" in lmap)
            if any(ug_bias_presence) and not all(ug_bias_presence):
                raise ValueError(
                    f"Layer {layer_idx} has inconsistent partial up/gate biases: {ug_bias_presence}"
                )
            has_ug_bias = all(ug_bias_presence)
            if has_ug_bias:
                expected_layer_slots.update(("up.bias", "gate.bias"))

        # 5. MLP Down
        if "down.weight" not in lmap:
            raise ValueError(f"Layer {layer_idx} missing required mlp.down.weight")
        expected_layer_slots.add("down.weight")
        has_down_bias = "down.bias" in lmap
        if has_down_bias:
            expected_layer_slots.add("down.bias")

        # 6. MLP LayerNorm (`layers.{i}.mlp_ln.{weight,bias}`)
        for ln_part in ("mlp_ln.weight", "mlp_ln.bias"):
            if ln_part not in lmap:
                raise ValueError(
                    f"Layer {layer_idx} missing required layers.{layer_idx}.{ln_part}"
                )
            expected_layer_slots.add(ln_part)

        unexpected_layer_slots = sorted(set(lmap.keys()) - expected_layer_slots)
        if unexpected_layer_slots:
            raise ValueError(
                f"Layer {layer_idx} contains unexpected/orphan slot(s): {unexpected_layer_slots}"
            )

        layer_bias_tuple = (has_qkv_bias, has_o_bias, has_ug_bias, has_down_bias)
        if observed_bias_flags is None:
            observed_bias_flags = layer_bias_tuple
        elif observed_bias_flags != layer_bias_tuple:
            raise ValueError(
                f"Inconsistent bias presence across Transformer layers: layer 0 {observed_bias_flags} "
                f"vs layer {layer_idx} {layer_bias_tuple}"
            )

    return emb_slots, layer_slots, skipped_buffers


def export_master_weights_to_gguf_stdlib(
    master_weights: Mapping[str, tuple[tuple[int, ...], Sequence[float]]],
    quant_scales: Mapping[str, tuple[tuple[int, ...], Sequence[float]]],
    output_gguf_path: str | Path,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_layers: int = 2,
    num_heads: int = 4,
    early_layer_cutoff: int = 1,
    embedding_scheme: str = "Q4_K",
    attention_scheme: str = "Q4_K",
    early_linear_scheme: str = "Q4_K",
    late_ffn_scheme: str = "Q3_K",
    max_position_embeddings: int = 512,
    layer_norm_eps: float = 1.0e-12,
    rope_theta: float = 160000.0,
    hidden_act: str = "gelu",
    layer_norm_type: str | None = None,
    unpad_inputs: bool = True,
    has_rope: bool = True,
    model_name: str = "dq-gte-multilingual-base-stdlib-q4k-q3k",
    min_cosine_similarity: float = MIN_RECONSTRUCTION_COSINE_DEFAULT,
    report_output_path: str | Path | None = None,
) -> dict[str, Any]:
    """외부 ML 패키지 없이(`stdlib` 전용) `master_weights` + `quant_scales`를 정준 GGUF v3로 분류·검증·패킹한다."""
    started = time.perf_counter()
    if min_cosine_similarity <= 0.0 or min_cosine_similarity > 1.0:
        raise ValueError(f"min_cosine_similarity must be in (0.0, 1.0], got {min_cosine_similarity}")
    validate_superblock_dim(hidden_size, "hidden_size")
    validate_superblock_dim(intermediate_size, "intermediate_size")
    if num_heads <= 0 or (hidden_size % num_heads != 0) or ((hidden_size // num_heads) % 2 != 0):
        raise ValueError(
            f"Invalid attention head geometry: hidden_size={hidden_size}, num_heads={num_heads}"
        )
    if embedding_scheme not in {"Q4_K", "Q3_K", "FP32"}:
        raise ValueError(f"Unsupported embedding_scheme: {embedding_scheme!r}")
    for lbl, sch in (
        ("attention_scheme", attention_scheme),
        ("early_linear_scheme", early_linear_scheme),
        ("late_ffn_scheme", late_ffn_scheme),
    ):
        if sch not in {"Q4_K", "Q3_K"}:
            raise ValueError(f"Unsupported {lbl}: {sch!r}")

    scale_by_weight_key = _pair_and_validate_quant_scales(master_weights, quant_scales)
    emb_slots, layer_slots, skipped_buffers = organize_and_validate_master_weight_slots(
        master_weights,
        num_layers,
    )

    if layer_norm_type is None:
        has_pre = any("input_layernorm" in k for k in master_weights)
        has_post = any(
            any(marker in k for marker in _POST_LN_KEY_SUBSTRINGS) for k in master_weights
        )
        resolved_ln_type = "pre" if (has_pre and not has_post) else "post"
    else:
        resolved_ln_type = layer_norm_type.strip().lower()
    if resolved_ln_type not in {"post", "pre"}:
        raise ValueError(f"Invalid layer_norm_type {resolved_ln_type!r}; expected 'post' or 'pre'")

    def _validate_entry(
        name: str,
        entry: tuple[tuple[int, ...], Sequence[float]],
        expected_rank: int | None = None,
    ) -> tuple[tuple[int, ...], list[float]]:
        shape_raw, vals_raw = entry
        shape = tuple(int(d) for d in shape_raw)
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(f"Invalid shape {shape_raw!r} for {name}")
        if expected_rank is not None and len(shape) != expected_rank:
            raise ValueError(f"Expected {expected_rank}D tensor for {name}, got shape {shape}")
        expected_numel = 1
        for d in shape:
            expected_numel *= d
        vals = [float(v) for v in vals_raw]
        if len(vals) != expected_numel:
            raise ValueError(
                f"Value count {len(vals)} != shape product {expected_numel} for {name} ({shape})"
            )
        return shape, vals

    consumed_scale_weight_keys: set[str] = set()
    payloads: list[GgufTensorPayload] = []
    parity_records: list[TensorExportParityRecord] = []

    def _require_scale(
        weight_src_key: str,
        expected_rows: int,
        expected_cols: int,
    ) -> tuple[str, list[float]]:
        if weight_src_key not in scale_by_weight_key:
            raise ValueError(
                f"Missing quantization group_scales for quantized tensor {weight_src_key!r} (Fail-Loud)"
            )
        consumed_scale_weight_keys.add(weight_src_key)
        s_key, s_entry = scale_by_weight_key[weight_src_key]
        s_shape, s_vals = _validate_entry(s_key, s_entry, expected_rank=2)
        exp_s_shape = (expected_rows, expected_cols // SUBBLOCK_SIZE_DEFAULT)
        if s_shape != exp_s_shape:
            raise ValueError(f"{s_key} scales shape {s_shape} != {exp_s_shape}")
        return s_key, s_vals

    def _pack_quant_2d(
        canonical_name: str,
        source_names: tuple[str, ...],
        rows: int,
        cols: int,
        flat_w: Sequence[float],
        flat_s: Sequence[float],
        scheme: str,
    ) -> None:
        validate_superblock_dim(cols, f"{canonical_name}.in_features")
        num_sb = (rows * cols) // QK_K
        qat_ref: list[float] = []
        for sb_i in range(num_sb):
            qat_ref.extend(
                fake_quantize_lsq_superblock_stdlib(
                    flat_w[sb_i * QK_K : (sb_i + 1) * QK_K],
                    flat_s[sb_i * 8 : (sb_i + 1) * 8],
                    scheme,
                )
            )
        packed_bytes = pack_kquant_flat_stdlib(flat_w, flat_s, scheme)
        reconstructed = dequantize_kquant_bytes_stdlib(packed_bytes, scheme)
        cos_sim, max_abs_err, rmse = compute_parity_metrics_stdlib(qat_ref, reconstructed)
        if cos_sim < min_cosine_similarity:
            raise ValueError(
                f"Reconstruction cosine similarity {cos_sim:.6f} < {min_cosine_similarity:.6f} "
                f"for {canonical_name} ({scheme}) — Fail-Loud aborting GGUF export"
            )
        ggml_type = GGML_TYPE_Q4_K if scheme == "Q4_K" else GGML_TYPE_Q3_K
        ggml_dims = (cols, rows)
        payloads.append(
            GgufTensorPayload(
                name=canonical_name,
                ggml_type=ggml_type,
                dims=ggml_dims,
                raw_bytes=packed_bytes,
            )
        )
        parity_records.append(
            TensorExportParityRecord(
                canonical_name=canonical_name,
                source_names=source_names,
                scheme=scheme,
                ggml_type=ggml_type,
                ggml_type_name=GGML_TYPE_NAMES[ggml_type],
                pytorch_shape=(rows, cols),
                ggml_dims=ggml_dims,
                num_elements=rows * cols,
                byte_size=len(packed_bytes),
                cosine_similarity=cos_sim,
                max_abs_error=max_abs_err,
                rmse=rmse,
            )
        )

    def _pack_f32(
        canonical_name: str,
        source_names: tuple[str, ...],
        pt_shape: tuple[int, ...],
        flat_vals: Sequence[float],
    ) -> None:
        if len(pt_shape) == 1:
            ggml_dims: tuple[int, ...] = (pt_shape[0],)
        elif len(pt_shape) == 2:
            ggml_dims = (pt_shape[1], pt_shape[0])
        else:
            raise ValueError(f"Unsupported FP32 tensor rank {len(pt_shape)} for {canonical_name}")
        raw_bytes = pack_f32_flat_stdlib(flat_vals)
        payloads.append(
            GgufTensorPayload(
                name=canonical_name,
                ggml_type=GGML_TYPE_F32,
                dims=ggml_dims,
                raw_bytes=raw_bytes,
            )
        )
        parity_records.append(
            TensorExportParityRecord(
                canonical_name=canonical_name,
                source_names=source_names,
                scheme="FP32",
                ggml_type=GGML_TYPE_F32,
                ggml_type_name="F32",
                pytorch_shape=pt_shape,
                ggml_dims=ggml_dims,
                num_elements=len(flat_vals),
                byte_size=len(raw_bytes),
                cosine_similarity=1.0,
                max_abs_error=0.0,
                rmse=0.0,
            )
        )

    # 1. Embeddings
    word_w_key, word_entry = emb_slots["word_embeddings.weight"]
    word_shape, word_vals = _validate_entry(word_w_key, word_entry, expected_rank=2)
    if word_shape[1] != hidden_size:
        raise ValueError(
            f"word_embeddings.weight shape {word_shape} incompatible with hidden_size={hidden_size}"
        )
    vocab_size = word_shape[0]
    if embedding_scheme == "FP32":
        _pack_f32("embeddings.word_embeddings.weight", (word_w_key,), word_shape, word_vals)
    else:
        word_s_key, word_s_vals = _require_scale(word_w_key, vocab_size, hidden_size)
        _pack_quant_2d(
            "embeddings.word_embeddings.weight",
            (word_w_key, word_s_key),
            vocab_size,
            hidden_size,
            word_vals,
            word_s_vals,
            embedding_scheme,
        )

    has_token_type_emb = "token_type_embeddings.weight" in emb_slots
    type_vocab_size = 0
    if has_token_type_emb:
        tt_key, tt_entry = emb_slots["token_type_embeddings.weight"]
        if tt_key in scale_by_weight_key:
            raise ValueError("token_type_embeddings must remain unquantized FP32")
        tt_shape, tt_vals = _validate_entry(tt_key, tt_entry, expected_rank=2)
        if tt_shape[1] != hidden_size:
            raise ValueError(
                f"token_type_embeddings.weight shape {tt_shape} incompatible with hidden_size={hidden_size}"
            )
        type_vocab_size = tt_shape[0]
        _pack_f32("embeddings.token_type_embeddings.weight", (tt_key,), tt_shape, tt_vals)

    ln_w_key, ln_w_entry = emb_slots["LayerNorm.weight"]
    ln_b_key, ln_b_entry = emb_slots["LayerNorm.bias"]
    ln_w_shape, ln_w_vals = _validate_entry(ln_w_key, ln_w_entry, expected_rank=1)
    ln_b_shape, ln_b_vals = _validate_entry(ln_b_key, ln_b_entry, expected_rank=1)
    if ln_w_shape != (hidden_size,) or ln_b_shape != (hidden_size,):
        raise ValueError("embeddings.LayerNorm weight/bias shape mismatch")
    _pack_f32("embeddings.LayerNorm.weight", (ln_w_key,), ln_w_shape, ln_w_vals)
    _pack_f32("embeddings.LayerNorm.bias", (ln_b_key,), ln_b_shape, ln_b_vals)

    # 2. Layers
    has_qkv_bias_all = False
    has_o_bias_all = False
    has_ug_bias_all = False
    has_down_bias_all = False

    for layer_idx in range(num_layers):
        lmap = layer_slots[layer_idx]
        ffn_scheme = early_linear_scheme if layer_idx < early_layer_cutoff else late_ffn_scheme

        # 2-a. QKV
        if "qkv.weight" in lmap:
            qkv_w_key, qkv_w_entry = lmap["qkv.weight"]
            qkv_shape, qkv_w_vals = _validate_entry(qkv_w_key, qkv_w_entry, expected_rank=2)
            if qkv_shape != (3 * hidden_size, hidden_size):
                raise ValueError(
                    f"Layer {layer_idx} qkv.weight shape {qkv_shape} != ({3 * hidden_size}, {hidden_size})"
                )
            qkv_s_key, qkv_s_vals = _require_scale(qkv_w_key, 3 * hidden_size, hidden_size)
            qkv_sources: tuple[str, ...] = (qkv_w_key, qkv_s_key)
            has_qkv_bias = "qkv.bias" in lmap
            if has_qkv_bias:
                qkv_b_key, qkv_b_entry = lmap["qkv.bias"]
                qkv_b_shape, qkv_b_vals = _validate_entry(qkv_b_key, qkv_b_entry, expected_rank=1)
                if qkv_b_shape != (3 * hidden_size,):
                    raise ValueError(f"Layer {layer_idx} attn.qkv.bias shape mismatch")
                qkv_b_sources: tuple[str, ...] = (qkv_b_key,)
        else:
            qw_key, qw_entry = lmap["q.weight"]
            kw_key, kw_entry = lmap["k.weight"]
            vw_key, vw_entry = lmap["v.weight"]
            qw_shape, qw_vals = _validate_entry(qw_key, qw_entry, expected_rank=2)
            kw_shape, kw_vals = _validate_entry(kw_key, kw_entry, expected_rank=2)
            vw_shape, vw_vals = _validate_entry(vw_key, vw_entry, expected_rank=2)
            for sub_lbl, sub_sh in (("q", qw_shape), ("k", kw_shape), ("v", vw_shape)):
                if sub_sh != (hidden_size, hidden_size):
                    raise ValueError(
                        f"Layer {layer_idx} {sub_lbl}.weight shape {sub_sh} != ({hidden_size}, {hidden_size})"
                    )
            qs_key, qs_vals = _require_scale(qw_key, hidden_size, hidden_size)
            ks_key, ks_vals = _require_scale(kw_key, hidden_size, hidden_size)
            vs_key, vs_vals = _require_scale(vw_key, hidden_size, hidden_size)
            qkv_w_vals = qw_vals + kw_vals + vw_vals
            qkv_s_vals = qs_vals + ks_vals + vs_vals
            qkv_sources = (qw_key, kw_key, vw_key, qs_key, ks_key, vs_key)
            has_qkv_bias = "q.bias" in lmap
            if has_qkv_bias:
                qb_key, qb_entry = lmap["q.bias"]
                kb_key, kb_entry = lmap["k.bias"]
                vb_key, vb_entry = lmap["v.bias"]
                qb_sh, qb_vals = _validate_entry(qb_key, qb_entry, expected_rank=1)
                kb_sh, kb_vals = _validate_entry(kb_key, kb_entry, expected_rank=1)
                vb_sh, vb_vals = _validate_entry(vb_key, vb_entry, expected_rank=1)
                if (
                    qb_sh != (hidden_size,)
                    or kb_sh != (hidden_size,)
                    or vb_sh != (hidden_size,)
                ):
                    raise ValueError(f"Layer {layer_idx} Q/K/V bias shape mismatch")
                qkv_b_vals = qb_vals + kb_vals + vb_vals
                qkv_b_sources = (qb_key, kb_key, vb_key)

        _pack_quant_2d(
            f"layers.{layer_idx}.attn.qkv.weight",
            qkv_sources,
            3 * hidden_size,
            hidden_size,
            qkv_w_vals,
            qkv_s_vals,
            attention_scheme,
        )
        if has_qkv_bias:
            _pack_f32(
                f"layers.{layer_idx}.attn.qkv.bias",
                qkv_b_sources,
                (3 * hidden_size,),
                qkv_b_vals,
            )

        # 2-b. Attention Output
        ow_key, ow_entry = lmap["o.weight"]
        ow_shape, ow_vals = _validate_entry(ow_key, ow_entry, expected_rank=2)
        if ow_shape != (hidden_size, hidden_size):
            raise ValueError(f"Layer {layer_idx} attn.o.weight shape {ow_shape} invalid")
        os_key, os_vals = _require_scale(ow_key, hidden_size, hidden_size)
        _pack_quant_2d(
            f"layers.{layer_idx}.attn.o.weight",
            (ow_key, os_key),
            hidden_size,
            hidden_size,
            ow_vals,
            os_vals,
            attention_scheme,
        )
        has_o_bias = "o.bias" in lmap
        if has_o_bias:
            ob_key, ob_entry = lmap["o.bias"]
            ob_shape, ob_vals = _validate_entry(ob_key, ob_entry, expected_rank=1)
            if ob_shape != (hidden_size,):
                raise ValueError(f"Layer {layer_idx} attn.o.bias shape mismatch")
            _pack_f32(f"layers.{layer_idx}.attn.o.bias", (ob_key,), ob_shape, ob_vals)

        # 2-c. Attention LayerNorm (`layers.{i}.attn_ln.{weight,bias}` F32)
        alnw_key, alnw_entry = lmap["attn_ln.weight"]
        alnb_key, alnb_entry = lmap["attn_ln.bias"]
        alnw_sh, alnw_vals = _validate_entry(alnw_key, alnw_entry, expected_rank=1)
        alnb_sh, alnb_vals = _validate_entry(alnb_key, alnb_entry, expected_rank=1)
        if alnw_sh != (hidden_size,) or alnb_sh != (hidden_size,):
            raise ValueError(f"Layer {layer_idx} attn_ln shape mismatch")
        _pack_f32(f"layers.{layer_idx}.attn_ln.weight", (alnw_key,), alnw_sh, alnw_vals)
        _pack_f32(f"layers.{layer_idx}.attn_ln.bias", (alnb_key,), alnb_sh, alnb_vals)

        # 2-d. MLP Up+Gate (`[up; gate]` canonical order)
        if "up_gate.weight" in lmap or "gate_up.weight" in lmap:
            is_gate_up_named = "gate_up.weight" in lmap
            ug_slot = "gate_up" if is_gate_up_named else "up_gate"
            ugw_key, ugw_entry = lmap[f"{ug_slot}.weight"]
            ugw_sh, ugw_vals = _validate_entry(ugw_key, ugw_entry, expected_rank=2)
            if ugw_sh != (2 * intermediate_size, hidden_size):
                raise ValueError(
                    f"Layer {layer_idx} {ug_slot}.weight shape {ugw_sh} != ({2 * intermediate_size}, {hidden_size})"
                )
            ugs_key, ugs_vals = _require_scale(ugw_key, 2 * intermediate_size, hidden_size)
            if is_gate_up_named:
                half_w = intermediate_size * hidden_size
                half_s = intermediate_size * (hidden_size // SUBBLOCK_SIZE_DEFAULT)
                ugw_vals = ugw_vals[half_w:] + ugw_vals[:half_w]
                ugs_vals = ugs_vals[half_s:] + ugs_vals[:half_s]
            ug_sources: tuple[str, ...] = (ugw_key, ugs_key)
            has_ug_bias = f"{ug_slot}.bias" in lmap
            if has_ug_bias:
                ugb_key, ugb_entry = lmap[f"{ug_slot}.bias"]
                ugb_sh, ugb_vals = _validate_entry(ugb_key, ugb_entry, expected_rank=1)
                if ugb_sh != (2 * intermediate_size,):
                    raise ValueError(f"Layer {layer_idx} mlp.up_gate.bias shape mismatch")
                if is_gate_up_named:
                    ugb_vals = ugb_vals[intermediate_size:] + ugb_vals[:intermediate_size]
                ugb_sources: tuple[str, ...] = (ugb_key,)
        else:
            upw_key, upw_entry = lmap["up.weight"]
            gw_key, gw_entry = lmap["gate.weight"]
            upw_sh, upw_vals = _validate_entry(upw_key, upw_entry, expected_rank=2)
            gw_sh, gw_vals = _validate_entry(gw_key, gw_entry, expected_rank=2)
            if upw_sh != (intermediate_size, hidden_size) or gw_sh != (
                intermediate_size,
                hidden_size,
            ):
                raise ValueError(f"Layer {layer_idx} up/gate weight shape mismatch")
            ups_key, ups_vals = _require_scale(upw_key, intermediate_size, hidden_size)
            gs_key, gs_vals = _require_scale(gw_key, intermediate_size, hidden_size)
            ugw_vals = upw_vals + gw_vals
            ugs_vals = ups_vals + gs_vals
            ug_sources = (upw_key, gw_key, ups_key, gs_key)
            has_ug_bias = "up.bias" in lmap
            if has_ug_bias:
                upb_key, upb_entry = lmap["up.bias"]
                gb_key, gb_entry = lmap["gate.bias"]
                upb_sh, upb_vals = _validate_entry(upb_key, upb_entry, expected_rank=1)
                gb_sh, gb_vals = _validate_entry(gb_key, gb_entry, expected_rank=1)
                if upb_sh != (intermediate_size,) or gb_sh != (intermediate_size,):
                    raise ValueError(f"Layer {layer_idx} up/gate bias shape mismatch")
                ugb_vals = upb_vals + gb_vals
                ugb_sources = (upb_key, gb_key)

        _pack_quant_2d(
            f"layers.{layer_idx}.mlp.up_gate.weight",
            ug_sources,
            2 * intermediate_size,
            hidden_size,
            ugw_vals,
            ugs_vals,
            ffn_scheme,
        )
        if has_ug_bias:
            _pack_f32(
                f"layers.{layer_idx}.mlp.up_gate.bias",
                ugb_sources,
                (2 * intermediate_size,),
                ugb_vals,
            )

        # 2-e. MLP Down
        dw_key, dw_entry = lmap["down.weight"]
        dw_sh, dw_vals = _validate_entry(dw_key, dw_entry, expected_rank=2)
        if dw_sh != (hidden_size, intermediate_size):
            raise ValueError(
                f"Layer {layer_idx} mlp.down.weight shape {dw_sh} != ({hidden_size}, {intermediate_size})"
            )
        ds_key, ds_vals = _require_scale(dw_key, hidden_size, intermediate_size)
        _pack_quant_2d(
            f"layers.{layer_idx}.mlp.down.weight",
            (dw_key, ds_key),
            hidden_size,
            intermediate_size,
            dw_vals,
            ds_vals,
            ffn_scheme,
        )
        has_down_bias = "down.bias" in lmap
        if has_down_bias:
            db_key, db_entry = lmap["down.bias"]
            db_sh, db_vals = _validate_entry(db_key, db_entry, expected_rank=1)
            if db_sh != (hidden_size,):
                raise ValueError(f"Layer {layer_idx} mlp.down.bias shape mismatch")
            _pack_f32(f"layers.{layer_idx}.mlp.down.bias", (db_key,), db_sh, db_vals)

        # 2-f. MLP LayerNorm (`layers.{i}.mlp_ln.{weight,bias}` F32)
        mlnw_key, mlnw_entry = lmap["mlp_ln.weight"]
        mlnb_key, mlnb_entry = lmap["mlp_ln.bias"]
        mlnw_sh, mlnw_vals = _validate_entry(mlnw_key, mlnw_entry, expected_rank=1)
        mlnb_sh, mlnb_vals = _validate_entry(mlnb_key, mlnb_entry, expected_rank=1)
        if mlnw_sh != (hidden_size,) or mlnb_sh != (hidden_size,):
            raise ValueError(f"Layer {layer_idx} mlp_ln shape mismatch")
        _pack_f32(f"layers.{layer_idx}.mlp_ln.weight", (mlnw_key,), mlnw_sh, mlnw_vals)
        _pack_f32(f"layers.{layer_idx}.mlp_ln.bias", (mlnb_key,), mlnb_sh, mlnb_vals)

        has_qkv_bias_all = has_qkv_bias
        has_o_bias_all = has_o_bias
        has_ug_bias_all = has_ug_bias
        has_down_bias_all = has_down_bias

    unused_scales = sorted(set(scale_by_weight_key.keys()) - consumed_scale_weight_keys)
    if unused_scales:
        raise ValueError(f"Unconsumed quant_scales detected (Fail-Loud): {unused_scales}")

    metadata: dict[str, Any] = {
        "general.architecture": gguf_str(GGUF_ARCHITECTURE_NAME),
        "general.name": gguf_str(model_name),
        "general.alignment": gguf_u32(GGUF_DEFAULT_ALIGNMENT),
        "general.quantization_version": gguf_u32(2),
        "gte.vocab_size": gguf_u32(vocab_size),
        "gte.hidden_size": gguf_u32(hidden_size),
        "gte.num_hidden_layers": gguf_u32(num_layers),
        "gte.num_attention_heads": gguf_u32(num_heads),
        "gte.intermediate_size": gguf_u32(intermediate_size),
        "gte.max_position_embeddings": gguf_u32(max_position_embeddings),
        "gte.type_vocab_size": gguf_u32(type_vocab_size),
        "gte.layer_norm_eps": gguf_f32(layer_norm_eps),
        "gte.rope_theta": gguf_f32(rope_theta),
        "gte.rope_scaling_type": gguf_str("none"),
        "gte.rope_scaling_factor": gguf_f32(1.0),
        "gte.rope_style": gguf_str("neox"),
        "gte.has_rope": gguf_bool(bool(has_rope)),
        "gte.hidden_act": gguf_str(hidden_act),
        "gte.layer_norm_type": gguf_str(resolved_ln_type),
        "gte.unpad_inputs": gguf_bool(bool(unpad_inputs)),
        "gte.pack_qkv": gguf_bool(True),
        "gte.pack_up_gate": gguf_bool(True),
        "gte.qkv_order": gguf_str("q,k,v"),
        "gte.up_gate_order": gguf_str("up,gate"),
        "gte.has_position_embeddings": gguf_bool(False),
        "gte.has_token_type_embeddings": gguf_bool(has_token_type_emb),
        "gte.has_qkv_bias": gguf_bool(has_qkv_bias_all),
        "gte.has_o_bias": gguf_bool(has_o_bias_all),
        "gte.has_up_gate_bias": gguf_bool(has_ug_bias_all),
        "gte.has_down_bias": gguf_bool(has_down_bias_all),
        "gte.pooling_mode": gguf_str("cls"),
        "gte.normalize_eps": gguf_f32(1.0e-12),
        "gte.early_layer_cutoff": gguf_u32(early_layer_cutoff),
    }

    written_path = write_gguf_v3(
        output_gguf_path,
        metadata=metadata,
        tensors=payloads,
        alignment=GGUF_DEFAULT_ALIGNMENT,
    )
    parsed_header = read_gguf_v3_header(written_path)
    sha256_hex = compute_file_sha256(written_path)
    elapsed_sec = time.perf_counter() - started

    quant_records = [rec for rec in parity_records if rec.scheme != "FP32"]
    min_quant_cos = min((rec.cosine_similarity for rec in quant_records), default=1.0)
    mean_quant_cos = (
        sum(rec.cosine_similarity for rec in quant_records) / float(len(quant_records))
        if quant_records
        else 1.0
    )
    max_quant_abs_err = max((rec.max_abs_error for rec in quant_records), default=0.0)

    bytes_by_type: dict[str, int] = {}
    counts_by_type: dict[str, int] = {}
    for rec in parity_records:
        bytes_by_type[rec.ggml_type_name] = (
            bytes_by_type.get(rec.ggml_type_name, 0) + rec.byte_size
        )
        counts_by_type[rec.ggml_type_name] = counts_by_type.get(rec.ggml_type_name, 0) + 1

    report: dict[str, Any] = {
        "schema_version": "1.0.0-phase3a-gguf-export",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint_path": None,
        "exported_from_step": 0,
        "exported_from_epoch": 0,
        "gguf_path": str(written_path),
        "gguf_version": parsed_header.version,
        "alignment": parsed_header.alignment,
        "file_size_bytes": parsed_header.file_size_bytes,
        "file_size_mib": round(float(parsed_header.file_size_bytes) / float(1024 * 1024), 4),
        "sha256": sha256_hex,
        "tensor_count": parsed_header.tensor_count,
        "metadata_kv_count": parsed_header.metadata_kv_count,
        "tensor_counts_by_ggml_type": counts_by_type,
        "tensor_bytes_by_ggml_type": bytes_by_type,
        "quantized_reconstruction_summary": {
            "num_quantized_tensors": len(quant_records),
            "min_required_cosine_similarity": min_cosine_similarity,
            "min_cosine_similarity": min_quant_cos,
            "mean_cosine_similarity": mean_quant_cos,
            "max_abs_error": max_quant_abs_err,
            "all_passed": bool(min_quant_cos >= min_cosine_similarity),
        },
        "architecture_metadata": parsed_header.metadata,
        "skipped_constant_buffers": skipped_buffers,
        "elapsed_sec": round(elapsed_sec, 4),
        "tensors": [asdict(rec) for rec in parity_records],
    }
    if report_output_path is not None:
        saved_rep = save_json_atomic_stdlib(report, report_output_path)
        report["report_path"] = str(saved_rep)
    return report


# ---------------------------------------------------------------------------
# 7. `GteModel` 아키텍처 메타데이터 추출·검증 및 체크포인트 → GGUF v3 변환
# ---------------------------------------------------------------------------


def _extract_architecture_spec_from_model_and_state(
    *,
    config: Phase0Config,
    master_weights: Mapping[str, Any],
    backbone_model: Any | None = None,
    model_name: str = "dq-gte-multilingual-base-phase2-q4k-q3k",
    explicit_num_heads: int | None = None,
    explicit_layer_norm_eps: float | None = None,
    explicit_rope_theta: float | None = None,
    explicit_hidden_act: str | None = None,
    explicit_layer_norm_type: str | None = None,
) -> dict[str, Any]:
    """`GteModel` 설정 객체·실제 서브모듈 속성·가중치 형상으로부터 정준 GGUF 메타데이터 사양을 추출한다."""
    hf_cfg = getattr(backbone_model, "config", None) if backbone_model is not None else None

    hidden_size = int(config.model.hidden_dim)
    num_layers = int(config.model.num_layers)
    intermediate_size = int(config.model.ffn_dim)

    if explicit_num_heads is not None:
        num_heads = int(explicit_num_heads)
    elif hf_cfg is not None and isinstance(getattr(hf_cfg, "num_attention_heads", None), int):
        num_heads = int(hf_cfg.num_attention_heads)
    elif hidden_size % 64 == 0:
        num_heads = hidden_size // 64
    else:
        raise ValueError(
            f"Cannot infer num_attention_heads for hidden_size={hidden_size}; pass explicit_num_heads"
        )
    if num_heads <= 0 or (hidden_size % num_heads != 0) or ((hidden_size // num_heads) % 2 != 0):
        raise ValueError(
            f"Invalid attention head geometry: hidden_size={hidden_size}, num_heads={num_heads}"
        )

    max_pos = int(getattr(config.training, "student_max_seq_length", 512))
    if hf_cfg is not None and isinstance(getattr(hf_cfg, "max_position_embeddings", None), int):
        max_pos = int(hf_cfg.max_position_embeddings)

    # LayerNorm eps: prefer actual PyTorch LayerNorm module attribute if backbone_model is present
    ln_eps: float = 1.0e-12
    if explicit_layer_norm_eps is not None:
        ln_eps = float(explicit_layer_norm_eps)
    elif backbone_model is not None:
        found_eps: float | None = None
        for _, mod in backbone_model.named_modules():
            if type(mod).__name__ == "LayerNorm" and hasattr(mod, "eps"):
                found_eps = float(mod.eps)
                break
        if found_eps is not None:
            ln_eps = found_eps
        elif hf_cfg is not None and hasattr(hf_cfg, "layer_norm_eps"):
            ln_eps = float(hf_cfg.layer_norm_eps)
    elif hf_cfg is not None and hasattr(hf_cfg, "layer_norm_eps"):
        ln_eps = float(hf_cfg.layer_norm_eps)

    # RoPE theta & scaling (handles both transformers v4 `rope_theta`/`rope_scaling` and v5 `rope_parameters`)
    rope_theta = 160000.0
    rope_scaling_type = "none"
    rope_scaling_factor = 1.0
    if explicit_rope_theta is not None:
        rope_theta = float(explicit_rope_theta)
    elif hf_cfg is not None:
        rope_params = getattr(hf_cfg, "rope_parameters", None)
        if isinstance(rope_params, Mapping):
            if rope_params.get("rope_theta") is not None:
                rope_theta = float(rope_params["rope_theta"])
            raw_rtype = rope_params.get("rope_type") or rope_params.get("type")
            if isinstance(raw_rtype, str) and raw_rtype.strip() and raw_rtype != "default":
                rope_scaling_type = raw_rtype.strip()
            if rope_params.get("factor") is not None:
                rope_scaling_factor = float(rope_params["factor"])
        if getattr(hf_cfg, "rope_theta", None) is not None:
            rope_theta = float(hf_cfg.rope_theta)
        raw_scaling = getattr(hf_cfg, "rope_scaling", None)
        if isinstance(raw_scaling, Mapping):
            raw_stype = raw_scaling.get("rope_type") or raw_scaling.get("type")
            if isinstance(raw_stype, str) and raw_stype.strip() and raw_stype != "default":
                rope_scaling_type = raw_stype.strip()
            if raw_scaling.get("factor") is not None:
                rope_scaling_factor = float(raw_scaling["factor"])

    # Activation function (`gelu` in gte-multilingual-base GEGLU)
    hidden_act = "gelu"
    if explicit_hidden_act is not None:
        hidden_act = str(explicit_hidden_act).strip().lower()
    elif hf_cfg is not None and isinstance(getattr(hf_cfg, "hidden_act", None), str):
        hidden_act = str(hf_cfg.hidden_act).strip().lower()
    if hidden_act not in {"gelu", "gelu_new", "gelu_pytorch_tanh", "silu", "relu"}:
        raise ValueError(f"Unsupported hidden_act {hidden_act!r} for GGUF export")

    unpad_inputs = bool(getattr(hf_cfg, "unpad_inputs", False)) if hf_cfg is not None else False

    # LayerNorm placement (`post` in GteModel/NewModel vs `pre` in synthetic Pre-LN test models)
    layer_norm_type = "post"
    if explicit_layer_norm_type is not None:
        layer_norm_type = explicit_layer_norm_type.strip().lower()
    elif backbone_model is not None:
        layer_norm_type = _detect_layer_norm_placement_from_backbone(backbone_model, master_weights)
    else:
        has_pre_ln_names = any("input_layernorm" in k for k in master_weights)
        has_post_ln_names = any(
            any(marker in k for marker in _POST_LN_KEY_SUBSTRINGS) for k in master_weights
        )
        if has_pre_ln_names and not has_post_ln_names:
            layer_norm_type = "pre"

    if layer_norm_type not in {"post", "pre"}:
        raise ValueError(f"Invalid layer_norm_type {layer_norm_type!r}; expected 'post' or 'pre'")

    return {
        "model_name": model_name,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": max_pos,
        "layer_norm_eps": ln_eps,
        "rope_theta": rope_theta,
        "rope_scaling_type": rope_scaling_type,
        "rope_scaling_factor": rope_scaling_factor,
        "rope_style": "neox",
        "hidden_act": hidden_act,
        "layer_norm_type": layer_norm_type,
        "unpad_inputs": unpad_inputs,
    }


def _detect_layer_norm_placement_from_backbone(
    backbone_model: Any,
    master_weights: Mapping[str, Any],
) -> str:
    """실제 PyTorch 레이어의 `forward` 구현 또는 모듈 이름으로부터 Post-LN vs Pre-LN을 판별한다."""
    layer0: Any | None = None
    for candidate in ("layers.0", "encoder.layer.0"):
        try:
            layer0 = backbone_model.get_submodule(candidate)
            break
        except AttributeError:
            continue
    if layer0 is None:
        for mod_path, mod in backbone_model.named_modules():
            if mod_path.endswith((".layers.0", ".encoder.layer.0")):
                layer0 = mod
                break

    if layer0 is not None:
        try:
            src = inspect.getsource(type(layer0).forward)
            compact = re.sub(r"\s+", "", src)
            if (
                "attn_ln(" in compact
                or "post_mlp_layernorm(" in compact
                or "post_feedforward_layernorm(" in compact
                or "layernorm(hidden_states+" in compact.lower()
            ):
                return "post"
            if "self_attn(self.input_layernorm(" in compact or "attention(self.input_layernorm(" in compact:
                return "pre"
        except (OSError, TypeError):
            pass

    if any(any(marker in k for marker in _POST_LN_KEY_SUBSTRINGS) for k in master_weights):
        return "post"
    if any("input_layernorm" in k for k in master_weights):
        return "pre"
    return "post"


def _probe_fused_up_gate_needs_swap(
    backbone_model: Any | None,
    intermediate_size: int,
    hidden_act: str,
) -> bool:
    """융합 `up_gate_proj`가 있는 백본에서 첫 절반(`0..I`)과 둘째 절반(`I..2I`) 중 어느 쪽에 활성화가 걸리는지 검증한다.

    정준 GGUF `layers.{i}.mlp.up_gate.weight`는 항상 `up = first_half`, `gate = second_half`
    (`down(up * act(gate))`) 규약으로 통일한다.
    """
    if backbone_model is None:
        return False
    import torch
    import torch.nn.functional as F

    mlp0: Any | None = None
    for candidate in ("layers.0.mlp", "encoder.layer.0.mlp"):
        try:
            mlp0 = backbone_model.get_submodule(candidate)
            break
        except AttributeError:
            continue
    if mlp0 is None or not hasattr(mlp0, "up_gate_proj") or not hasattr(mlp0, "down_proj"):
        return False

    def _apply_act(t: torch.Tensor) -> torch.Tensor:
        if hidden_act == "gelu":
            return F.gelu(t)
        if hidden_act in {"gelu_new", "gelu_pytorch_tanh"}:
            return F.gelu(t, approximate="tanh")
        if hidden_act == "silu":
            return F.silu(t)
        if hidden_act == "relu":
            return F.relu(t)
        raise ValueError(f"Unsupported hidden_act: {hidden_act!r}")

    was_training = bool(getattr(mlp0, "training", False))
    mlp0.eval()
    try:
        with torch.no_grad():
            first_param = next(mlp0.parameters())
            hidden_dim = int(mlp0.up_gate_proj.in_features)
            gen = torch.Generator(device="cpu").manual_seed(20261224)
            probe_x = torch.randn((2, hidden_dim), generator=gen, dtype=torch.float32).to(
                device=first_param.device, dtype=first_param.dtype
            )
            actual = mlp0(probe_x).to(dtype=torch.float32)
            ug = mlp0.up_gate_proj(probe_x).to(dtype=torch.float32)
            first_half, second_half = ug[:, :intermediate_size], ug[:, intermediate_size:]

            down_mod = mlp0.down_proj
            cand_up_first = down_mod(
                (first_half * _apply_act(second_half)).to(dtype=first_param.dtype)
            ).to(dtype=torch.float32)
            cand_gate_first = down_mod(
                (_apply_act(first_half) * second_half).to(dtype=first_param.dtype)
            ).to(dtype=torch.float32)

            err_up_first = float((actual - cand_up_first).abs().amax().item())
            err_gate_first = float((actual - cand_gate_first).abs().amax().item())
            return bool(err_gate_first + 1.0e-5 < err_up_first)
    finally:
        if was_training:
            mlp0.train()


def export_phase2_checkpoint_to_gguf(
    checkpoint_or_state: str | Path | FP32MasterState,
    output_gguf_path: str | Path,
    *,
    config: Phase0Config | Phase1Config,
    report_output_path: str | Path | None = None,
    backbone_model: Any | None = None,
    model_name: str = "dq-gte-multilingual-base-phase2-q4k-q3k",
    min_cosine_similarity: float = MIN_RECONSTRUCTION_COSINE_DEFAULT,
    explicit_num_heads: int | None = None,
    explicit_layer_norm_eps: float | None = None,
    explicit_rope_theta: float | None = None,
    explicit_hidden_act: str | None = None,
    explicit_layer_norm_type: str | None = None,
    has_rope: bool = True,
) -> dict[str, Any]:
    """`FP32MasterState` 체크포인트를 표준 GGUF v3(`Q4_K`/`Q3_K`/`F32`)로 패킹·검증 후 원자적 저장한다 (`D-012`)."""
    import torch
    from dq_embedder.checkpoint import FP32MasterState, load_checkpoint_for_resume
    from dq_embedder.quant import fake_quantize_kquant_groups, select_layer_quant_scheme

    started = time.perf_counter()
    if min_cosine_similarity <= 0.0 or min_cosine_similarity > 1.0:
        raise ValueError(f"min_cosine_similarity must be in (0.0, 1.0], got {min_cosine_similarity}")

    source_ckpt_str: str | None = None
    if isinstance(checkpoint_or_state, FP32MasterState):
        state = checkpoint_or_state
    else:
        ckpt_path = Path(checkpoint_or_state)
        source_ckpt_str = str(ckpt_path)
        state = load_checkpoint_for_resume(ckpt_path)

    master_weights: Mapping[str, torch.Tensor] = state.master_weights
    quant_scales: Mapping[str, torch.Tensor] = state.quant_scales
    num_layers = int(config.model.num_layers)
    hidden_size = int(config.model.hidden_dim)
    intermediate_size = int(config.model.ffn_dim)
    q_cfg = config.quantization

    # Map every scale key -> paired weight key and validate canonical embedding/layer slots (Fail-Loud).
    scale_by_weight_key = _pair_and_validate_quant_scales(master_weights, quant_scales)
    emb_slots, layer_slots, skipped_buffers = organize_and_validate_master_weight_slots(
        master_weights,
        num_layers,
    )

    arch_spec = _extract_architecture_spec_from_model_and_state(
        config=config,
        master_weights=master_weights,
        backbone_model=backbone_model,
        model_name=model_name,
        explicit_num_heads=explicit_num_heads,
        explicit_layer_norm_eps=explicit_layer_norm_eps,
        explicit_rope_theta=explicit_rope_theta,
        explicit_hidden_act=explicit_hidden_act,
        explicit_layer_norm_type=explicit_layer_norm_type,
    )
    swap_fused_up_gate = _probe_fused_up_gate_needs_swap(
        backbone_model,
        intermediate_size=intermediate_size,
        hidden_act=str(arch_spec["hidden_act"]),
    )

    consumed_scale_weight_keys: set[str] = set()
    payloads: list[GgufTensorPayload] = []
    parity_records: list[TensorExportParityRecord] = []

    def _pack_and_verify_2d_quantized(
        canonical_name: str,
        source_names: tuple[str, ...],
        weight_2d: torch.Tensor,
        scales_2d: torch.Tensor,
        scheme: str,
    ) -> None:
        if weight_2d.ndim != 2:
            raise ValueError(f"{canonical_name} must be 2D, got shape {tuple(weight_2d.shape)}")
        rows, cols = int(weight_2d.shape[0]), int(weight_2d.shape[1])
        validate_superblock_dim(
            cols,
            f"{canonical_name}.in_features",
            superblock_size=q_cfg.superblock_size,
            subblock_size=q_cfg.subblock_size,
        )
        expected_scale_shape = (rows, cols // q_cfg.subblock_size)
        if tuple(scales_2d.shape) != expected_scale_shape:
            raise ValueError(
                f"{canonical_name} scales shape {tuple(scales_2d.shape)} != {expected_scale_shape}"
            )

        with torch.no_grad():
            qat_ref = fake_quantize_kquant_groups(
                weight_2d.detach(),
                scales_2d.detach(),
                scheme,
                subblock_size=q_cfg.subblock_size,
                superblock_size=q_cfg.superblock_size,
            )
            if scheme == "Q4_K":
                ggml_type = GGML_TYPE_Q4_K
                packed_bytes = pack_q4_k_tensor_torch(weight_2d, scales_2d)
                reconstructed = dequantize_q4_k_bytes_torch(packed_bytes, rows * cols).reshape(
                    rows, cols
                )
            elif scheme == "Q3_K":
                ggml_type = GGML_TYPE_Q3_K
                packed_bytes = pack_q3_k_tensor_torch(weight_2d, scales_2d)
                reconstructed = dequantize_q3_k_bytes_torch(packed_bytes, rows * cols).reshape(
                    rows, cols
                )
            else:
                raise ValueError(
                    f"Standard GGUF v3 K-Quant exporter supports 'Q4_K' and 'Q3_K', got {scheme!r} on {canonical_name}"
                )

            cos_sim, max_abs_err, rmse = _compute_parity_metrics_torch(qat_ref, reconstructed)

        if cos_sim < min_cosine_similarity:
            raise ValueError(
                f"Reconstruction cosine similarity {cos_sim:.6f} < {min_cosine_similarity:.6f} "
                f"for {canonical_name} ({scheme}) — Fail-Loud aborting GGUF export"
            )

        # GGML reversed dims: [ne0 = in_features (cols), ne1 = out_features (rows)]
        ggml_dims = (cols, rows)
        payloads.append(
            GgufTensorPayload(
                name=canonical_name,
                ggml_type=ggml_type,
                dims=ggml_dims,
                raw_bytes=packed_bytes,
            )
        )
        parity_records.append(
            TensorExportParityRecord(
                canonical_name=canonical_name,
                source_names=source_names,
                scheme=scheme,
                ggml_type=ggml_type,
                ggml_type_name=GGML_TYPE_NAMES[ggml_type],
                pytorch_shape=(rows, cols),
                ggml_dims=ggml_dims,
                num_elements=rows * cols,
                byte_size=len(packed_bytes),
                cosine_similarity=cos_sim,
                max_abs_error=max_abs_err,
                rmse=rmse,
            )
        )

    def _pack_fp32_tensor(
        canonical_name: str,
        source_names: tuple[str, ...],
        tensor: torch.Tensor,
    ) -> None:
        if tensor.ndim == 1:
            pt_shape = (int(tensor.shape[0]),)
            ggml_dims = (int(tensor.shape[0]),)
        elif tensor.ndim == 2:
            rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
            pt_shape = (rows, cols)
            ggml_dims = (cols, rows)
        else:
            raise ValueError(
                f"Unsupported FP32 tensor rank {tensor.ndim} for {canonical_name}: {tuple(tensor.shape)}"
            )
        raw_bytes = _fp32_tensor_to_bytes(tensor)
        numel = int(tensor.numel())
        payloads.append(
            GgufTensorPayload(
                name=canonical_name,
                ggml_type=GGML_TYPE_F32,
                dims=ggml_dims,
                raw_bytes=raw_bytes,
            )
        )
        parity_records.append(
            TensorExportParityRecord(
                canonical_name=canonical_name,
                source_names=source_names,
                scheme="FP32",
                ggml_type=GGML_TYPE_F32,
                ggml_type_name="F32",
                pytorch_shape=pt_shape,
                ggml_dims=ggml_dims,
                num_elements=numel,
                byte_size=len(raw_bytes),
                cosine_similarity=1.0,
                max_abs_error=0.0,
                rmse=0.0,
            )
        )

    def _require_scale_for(weight_src_key: str) -> tuple[str, torch.Tensor]:
        if weight_src_key not in scale_by_weight_key:
            raise ValueError(
                f"Missing quantization group_scales for quantized tensor {weight_src_key!r} (Fail-Loud)"
            )
        consumed_scale_weight_keys.add(weight_src_key)
        return scale_by_weight_key[weight_src_key]

    # 1. Embeddings
    word_w_key, word_w = emb_slots["word_embeddings.weight"]
    if word_w.ndim != 2 or int(word_w.shape[1]) != hidden_size:
        raise ValueError(
            f"word_embeddings.weight shape {tuple(word_w.shape)} incompatible with hidden_size={hidden_size}"
        )
    vocab_size = int(word_w.shape[0])
    emb_scheme = q_cfg.embedding_scheme
    if emb_scheme == "FP32":
        _pack_fp32_tensor("embeddings.word_embeddings.weight", (word_w_key,), word_w)
    else:
        word_s_key, word_s = _require_scale_for(word_w_key)
        _pack_and_verify_2d_quantized(
            "embeddings.word_embeddings.weight",
            (word_w_key, word_s_key),
            word_w,
            word_s,
            emb_scheme,
        )

    has_token_type_emb = "token_type_embeddings.weight" in emb_slots
    type_vocab_size = 0
    if has_token_type_emb:
        tt_key, tt_w = emb_slots["token_type_embeddings.weight"]
        if tt_key in scale_by_weight_key:
            raise ValueError("token_type_embeddings must remain unquantized FP32")
        if tt_w.ndim != 2 or int(tt_w.shape[1]) != hidden_size:
            raise ValueError(
                f"token_type_embeddings.weight shape {tuple(tt_w.shape)} incompatible with hidden_size={hidden_size}"
            )
        type_vocab_size = int(tt_w.shape[0])
        _pack_fp32_tensor("embeddings.token_type_embeddings.weight", (tt_key,), tt_w)

    ln_w_key, ln_w = emb_slots["LayerNorm.weight"]
    ln_b_key, ln_b = emb_slots["LayerNorm.bias"]
    if tuple(ln_w.shape) != (hidden_size,) or tuple(ln_b.shape) != (hidden_size,):
        raise ValueError("embeddings.LayerNorm weight/bias shape mismatch")
    _pack_fp32_tensor("embeddings.LayerNorm.weight", (ln_w_key,), ln_w)
    _pack_fp32_tensor("embeddings.LayerNorm.bias", (ln_b_key,), ln_b)

    # 2. Transformer Layers 0 .. num_layers - 1
    observed_bias_flags: tuple[bool, bool, bool, bool] | None = None

    for layer_idx in range(num_layers):
        lmap = layer_slots[layer_idx]
        attn_scheme = q_cfg.attention_scheme
        if layer_idx < q_cfg.early_layer_cutoff:
            ffn_scheme = q_cfg.early_linear_scheme
        else:
            ffn_scheme = select_layer_quant_scheme(
                "ffn",
                layer_idx,
                early_layer_cutoff=q_cfg.early_layer_cutoff,
                embedding_scheme=q_cfg.embedding_scheme,
                late_ffn_scheme=q_cfg.late_ffn_scheme,
            )

        # 2-a. Attention QKV (packed canonical `layers.{i}.attn.qkv.{weight,bias}`)
        if "qkv.weight" in lmap:
            if any(k in lmap for k in ("q.weight", "k.weight", "v.weight")):
                raise ValueError(f"Layer {layer_idx} mixes fused qkv and split q/k/v projections")
            qkv_w_key, qkv_w = lmap["qkv.weight"]
            if tuple(qkv_w.shape) != (3 * hidden_size, hidden_size):
                raise ValueError(
                    f"Layer {layer_idx} qkv.weight shape {tuple(qkv_w.shape)} != ({3 * hidden_size}, {hidden_size})"
                )
            qkv_s_key, qkv_s = _require_scale_for(qkv_w_key)
            qkv_sources: tuple[str, ...] = (qkv_w_key, qkv_s_key)
            has_qkv_bias = "qkv.bias" in lmap
            if has_qkv_bias:
                qkv_b_key, qkv_b = lmap["qkv.bias"]
                qkv_b_sources: tuple[str, ...] = (qkv_b_key,)
        else:
            for req_qkv in ("q.weight", "k.weight", "v.weight"):
                if req_qkv not in lmap:
                    raise ValueError(
                        f"Layer {layer_idx} missing required attention projection {req_qkv!r}"
                    )
            qw_key, qw = lmap["q.weight"]
            kw_key, kw = lmap["k.weight"]
            vw_key, vw = lmap["v.weight"]
            for sub_lbl, sub_t in (("q", qw), ("k", kw), ("v", vw)):
                if tuple(sub_t.shape) != (hidden_size, hidden_size):
                    raise ValueError(
                        f"Layer {layer_idx} {sub_lbl}.weight shape {tuple(sub_t.shape)} != ({hidden_size}, {hidden_size})"
                    )
            qs_key, qs = _require_scale_for(qw_key)
            ks_key, ks = _require_scale_for(kw_key)
            vs_key, vs = _require_scale_for(vw_key)
            qkv_w = torch.cat([qw, kw, vw], dim=0)
            qkv_s = torch.cat([qs, ks, vs], dim=0)
            qkv_sources = (qw_key, kw_key, vw_key, qs_key, ks_key, vs_key)

            bias_presence = tuple(bk in lmap for bk in ("q.bias", "k.bias", "v.bias"))
            if any(bias_presence) and not all(bias_presence):
                raise ValueError(
                    f"Layer {layer_idx} has inconsistent partial Q/K/V biases: {bias_presence}"
                )
            has_qkv_bias = all(bias_presence)
            if has_qkv_bias:
                qb_key, qb = lmap["q.bias"]
                kb_key, kb = lmap["k.bias"]
                vb_key, vb = lmap["v.bias"]
                qkv_b = torch.cat([qb, kb, vb], dim=0)
                qkv_b_sources = (qb_key, kb_key, vb_key)

        _pack_and_verify_2d_quantized(
            f"layers.{layer_idx}.attn.qkv.weight",
            qkv_sources,
            qkv_w,
            qkv_s,
            attn_scheme,
        )
        if has_qkv_bias:
            if tuple(qkv_b.shape) != (3 * hidden_size,):
                raise ValueError(f"Layer {layer_idx} attn.qkv.bias shape mismatch")
            _pack_fp32_tensor(f"layers.{layer_idx}.attn.qkv.bias", qkv_b_sources, qkv_b)

        # 2-b. Attention Output `layers.{i}.attn.o.{weight,bias}`
        if "o.weight" not in lmap:
            raise ValueError(f"Layer {layer_idx} missing required attn.o.weight")
        ow_key, ow = lmap["o.weight"]
        if tuple(ow.shape) != (hidden_size, hidden_size):
            raise ValueError(f"Layer {layer_idx} attn.o.weight shape {tuple(ow.shape)} invalid")
        os_key, os_t = _require_scale_for(ow_key)
        _pack_and_verify_2d_quantized(
            f"layers.{layer_idx}.attn.o.weight",
            (ow_key, os_key),
            ow,
            os_t,
            attn_scheme,
        )
        has_o_bias = "o.bias" in lmap
        if has_o_bias:
            ob_key, ob = lmap["o.bias"]
            if tuple(ob.shape) != (hidden_size,):
                raise ValueError(f"Layer {layer_idx} attn.o.bias shape mismatch")
            _pack_fp32_tensor(f"layers.{layer_idx}.attn.o.bias", (ob_key,), ob)

        # 2-c. Attention LayerNorm `layers.{i}.attn_ln.{weight,bias}`
        for ln_part in ("attn_ln.weight", "attn_ln.bias"):
            if ln_part not in lmap:
                raise ValueError(f"Layer {layer_idx} missing required {ln_part}")
        alnw_key, alnw = lmap["attn_ln.weight"]
        alnb_key, alnb = lmap["attn_ln.bias"]
        if tuple(alnw.shape) != (hidden_size,) or tuple(alnb.shape) != (hidden_size,):
            raise ValueError(f"Layer {layer_idx} attn_ln shape mismatch")
        _pack_fp32_tensor(f"layers.{layer_idx}.attn_ln.weight", (alnw_key,), alnw)
        _pack_fp32_tensor(f"layers.{layer_idx}.attn_ln.bias", (alnb_key,), alnb)

        # 2-d. MLP Up+Gate (`layers.{i}.mlp.up_gate.{weight[,bias]}` in canonical `[up; gate]` order)
        if "up_gate.weight" in lmap or "gate_up.weight" in lmap:
            if any(k in lmap for k in ("up.weight", "gate.weight")):
                raise ValueError(f"Layer {layer_idx} mixes fused up_gate and split up/gate")
            is_gate_up_named = "gate_up.weight" in lmap
            ug_slot = "gate_up" if is_gate_up_named else "up_gate"
            ugw_key, ugw = lmap[f"{ug_slot}.weight"]
            if tuple(ugw.shape) != (2 * intermediate_size, hidden_size):
                raise ValueError(
                    f"Layer {layer_idx} {ug_slot}.weight shape {tuple(ugw.shape)} != "
                    f"({2 * intermediate_size}, {hidden_size})"
                )
            ugs_key, ugs = _require_scale_for(ugw_key)
            should_swap_halves = is_gate_up_named or swap_fused_up_gate
            if should_swap_halves:
                ugw = torch.cat([ugw[intermediate_size:], ugw[:intermediate_size]], dim=0)
                ugs = torch.cat([ugs[intermediate_size:], ugs[:intermediate_size]], dim=0)
            ug_sources: tuple[str, ...] = (ugw_key, ugs_key)
            has_ug_bias = f"{ug_slot}.bias" in lmap
            if has_ug_bias:
                ugb_key, ugb = lmap[f"{ug_slot}.bias"]
                if should_swap_halves:
                    ugb = torch.cat([ugb[intermediate_size:], ugb[:intermediate_size]], dim=0)
                ugb_sources: tuple[str, ...] = (ugb_key,)
        else:
            for req_ug in ("up.weight", "gate.weight"):
                if req_ug not in lmap:
                    raise ValueError(f"Layer {layer_idx} missing required MLP projection {req_ug!r}")
            upw_key, upw = lmap["up.weight"]
            gw_key, gw = lmap["gate.weight"]
            if tuple(upw.shape) != (intermediate_size, hidden_size) or tuple(gw.shape) != (
                intermediate_size,
                hidden_size,
            ):
                raise ValueError(f"Layer {layer_idx} up/gate weight shape mismatch")
            ups_key, ups = _require_scale_for(upw_key)
            gs_key, gs = _require_scale_for(gw_key)
            ugw = torch.cat([upw, gw], dim=0)
            ugs = torch.cat([ups, gs], dim=0)
            ug_sources = (upw_key, gw_key, ups_key, gs_key)

            ug_bias_presence = ("up.bias" in lmap, "gate.bias" in lmap)
            if any(ug_bias_presence) and not all(ug_bias_presence):
                raise ValueError(
                    f"Layer {layer_idx} has inconsistent partial up/gate biases: {ug_bias_presence}"
                )
            has_ug_bias = all(ug_bias_presence)
            if has_ug_bias:
                upb_key, upb = lmap["up.bias"]
                gb_key, gb = lmap["gate.bias"]
                ugb = torch.cat([upb, gb], dim=0)
                ugb_sources = (upb_key, gb_key)

        _pack_and_verify_2d_quantized(
            f"layers.{layer_idx}.mlp.up_gate.weight",
            ug_sources,
            ugw,
            ugs,
            ffn_scheme,
        )
        if has_ug_bias:
            if tuple(ugb.shape) != (2 * intermediate_size,):
                raise ValueError(f"Layer {layer_idx} mlp.up_gate.bias shape mismatch")
            _pack_fp32_tensor(f"layers.{layer_idx}.mlp.up_gate.bias", ugb_sources, ugb)

        # 2-e. MLP Down `layers.{i}.mlp.down.{weight,bias}`
        if "down.weight" not in lmap:
            raise ValueError(f"Layer {layer_idx} missing required mlp.down.weight")
        dw_key, dw = lmap["down.weight"]
        if tuple(dw.shape) != (hidden_size, intermediate_size):
            raise ValueError(
                f"Layer {layer_idx} mlp.down.weight shape {tuple(dw.shape)} != ({hidden_size}, {intermediate_size})"
            )
        ds_key, ds = _require_scale_for(dw_key)
        _pack_and_verify_2d_quantized(
            f"layers.{layer_idx}.mlp.down.weight",
            (dw_key, ds_key),
            dw,
            ds,
            ffn_scheme,
        )
        has_down_bias = "down.bias" in lmap
        if has_down_bias:
            db_key, db = lmap["down.bias"]
            if tuple(db.shape) != (hidden_size,):
                raise ValueError(f"Layer {layer_idx} mlp.down.bias shape mismatch")
            _pack_fp32_tensor(f"layers.{layer_idx}.mlp.down.bias", (db_key,), db)

        # 2-f. MLP LayerNorm `layers.{i}.mlp_ln.{weight,bias}`
        for ln_part in ("mlp_ln.weight", "mlp_ln.bias"):
            if ln_part not in lmap:
                raise ValueError(f"Layer {layer_idx} missing required {ln_part}")
        mlnw_key, mlnw = lmap["mlp_ln.weight"]
        mlnb_key, mlnb = lmap["mlp_ln.bias"]
        if tuple(mlnw.shape) != (hidden_size,) or tuple(mlnb.shape) != (hidden_size,):
            raise ValueError(f"Layer {layer_idx} mlp_ln shape mismatch")
        _pack_fp32_tensor(f"layers.{layer_idx}.mlp_ln.weight", (mlnw_key,), mlnw)
        _pack_fp32_tensor(f"layers.{layer_idx}.mlp_ln.bias", (mlnb_key,), mlnb)

        layer_bias_tuple = (has_qkv_bias, has_o_bias, has_ug_bias, has_down_bias)
        if observed_bias_flags is None:
            observed_bias_flags = layer_bias_tuple
        elif observed_bias_flags != layer_bias_tuple:
            raise ValueError(
                f"Inconsistent bias presence across Transformer layers: layer 0 {observed_bias_flags} "
                f"vs layer {layer_idx} {layer_bias_tuple}"
            )

    unused_scales = sorted(set(scale_by_weight_key.keys()) - consumed_scale_weight_keys)
    if unused_scales:
        raise ValueError(f"Unconsumed quant_scales detected (Fail-Loud): {unused_scales}")
    assert observed_bias_flags is not None
    has_qkv_bias_all, has_o_bias_all, has_ug_bias_all, has_down_bias_all = observed_bias_flags

    metadata: dict[str, Any] = {
        "general.architecture": gguf_str(GGUF_ARCHITECTURE_NAME),
        "general.name": gguf_str(str(arch_spec["model_name"])),
        "general.alignment": gguf_u32(GGUF_DEFAULT_ALIGNMENT),
        "general.quantization_version": gguf_u32(2),
        "gte.vocab_size": gguf_u32(vocab_size),
        "gte.hidden_size": gguf_u32(hidden_size),
        "gte.num_hidden_layers": gguf_u32(num_layers),
        "gte.num_attention_heads": gguf_u32(int(arch_spec["num_attention_heads"])),
        "gte.intermediate_size": gguf_u32(intermediate_size),
        "gte.max_position_embeddings": gguf_u32(int(arch_spec["max_position_embeddings"])),
        "gte.type_vocab_size": gguf_u32(type_vocab_size),
        "gte.layer_norm_eps": gguf_f32(float(arch_spec["layer_norm_eps"])),
        "gte.rope_theta": gguf_f32(float(arch_spec["rope_theta"])),
        "gte.rope_scaling_type": gguf_str(str(arch_spec["rope_scaling_type"])),
        "gte.rope_scaling_factor": gguf_f32(float(arch_spec["rope_scaling_factor"])),
        "gte.rope_style": gguf_str(str(arch_spec["rope_style"])),
        "gte.has_rope": gguf_bool(bool(has_rope)),
        "gte.hidden_act": gguf_str(str(arch_spec["hidden_act"])),
        "gte.layer_norm_type": gguf_str(str(arch_spec["layer_norm_type"])),
        "gte.unpad_inputs": gguf_bool(bool(arch_spec["unpad_inputs"])),
        "gte.pack_qkv": gguf_bool(True),
        "gte.pack_up_gate": gguf_bool(True),
        "gte.qkv_order": gguf_str("q,k,v"),
        "gte.up_gate_order": gguf_str("up,gate"),
        "gte.has_position_embeddings": gguf_bool(False),
        "gte.has_token_type_embeddings": gguf_bool(has_token_type_emb),
        "gte.has_qkv_bias": gguf_bool(has_qkv_bias_all),
        "gte.has_o_bias": gguf_bool(has_o_bias_all),
        "gte.has_up_gate_bias": gguf_bool(has_ug_bias_all),
        "gte.has_down_bias": gguf_bool(has_down_bias_all),
        "gte.pooling_mode": gguf_str("cls"),
        "gte.normalize_eps": gguf_f32(1.0e-12),
        "gte.early_layer_cutoff": gguf_u32(int(q_cfg.early_layer_cutoff)),
    }

    written_path = write_gguf_v3(
        output_gguf_path,
        metadata=metadata,
        tensors=payloads,
        alignment=GGUF_DEFAULT_ALIGNMENT,
    )
    parsed_header = read_gguf_v3_header(written_path)
    sha256_hex = compute_file_sha256(written_path)
    elapsed_sec = time.perf_counter() - started

    quant_records = [rec for rec in parity_records if rec.scheme != "FP32"]
    min_quant_cos = min((rec.cosine_similarity for rec in quant_records), default=1.0)
    mean_quant_cos = (
        sum(rec.cosine_similarity for rec in quant_records) / float(len(quant_records))
        if quant_records
        else 1.0
    )
    max_quant_abs_err = max((rec.max_abs_error for rec in quant_records), default=0.0)

    bytes_by_type: dict[str, int] = {}
    counts_by_type: dict[str, int] = {}
    for rec in parity_records:
        bytes_by_type[rec.ggml_type_name] = bytes_by_type.get(rec.ggml_type_name, 0) + rec.byte_size
        counts_by_type[rec.ggml_type_name] = counts_by_type.get(rec.ggml_type_name, 0) + 1

    report: dict[str, Any] = {
        "schema_version": "1.0.0-phase3a-gguf-export",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint_path": source_ckpt_str,
        "exported_from_step": int(state.cursor.step),
        "exported_from_epoch": int(state.cursor.epoch),
        "gguf_path": str(written_path),
        "gguf_version": parsed_header.version,
        "alignment": parsed_header.alignment,
        "file_size_bytes": parsed_header.file_size_bytes,
        "file_size_mib": round(float(parsed_header.file_size_bytes) / float(1024 * 1024), 4),
        "sha256": sha256_hex,
        "tensor_count": parsed_header.tensor_count,
        "metadata_kv_count": parsed_header.metadata_kv_count,
        "tensor_counts_by_ggml_type": counts_by_type,
        "tensor_bytes_by_ggml_type": bytes_by_type,
        "quantized_reconstruction_summary": {
            "num_quantized_tensors": len(quant_records),
            "min_required_cosine_similarity": min_cosine_similarity,
            "min_cosine_similarity": min_quant_cos,
            "mean_cosine_similarity": mean_quant_cos,
            "max_abs_error": max_quant_abs_err,
            "all_passed": bool(min_quant_cos >= min_cosine_similarity),
        },
        "architecture_metadata": parsed_header.metadata,
        "skipped_constant_buffers": skipped_buffers,
        "elapsed_sec": round(elapsed_sec, 4),
        "tensors": [asdict(rec) for rec in parity_records],
    }

    if report_output_path is not None:
        saved_rep = save_json_atomic_stdlib(report, report_output_path)
        report["report_path"] = str(saved_rep)

    return report


# ---------------------------------------------------------------------------
# 8. 18개 언어 24문장 골든 패리티 벡터 추출기 (`parity_golden_vectors.json`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldenSampleSpec:
    """골든 패리티 번들 입력 문장 명세."""

    sample_id: str
    lang: str
    split_group: str
    length_bucket: str
    text: str


def select_multilingual_golden_texts(
    prepared_dir: str | Path,
    *,
    seen_languages: Sequence[str],
    heldout_eval_languages: Sequence[str] = ("de", "yo"),
    total_samples: int = 24,
    max_corrupt_row_ratio: float = 0.01,
) -> list[GoldenSampleSpec]:
    """18개 언어(`seen` 16 + 봉인 `de`/`yo`) `dev_{lang}.jsonl`을 스트리밍해 단문/중문/장문 혼합 24문장을 결정론적 선택한다."""
    overlap = sorted(set(seen_languages) & set(heldout_eval_languages))
    if overlap:
        raise ValueError(f"seen_languages and heldout_eval_languages must be disjoint: {overlap}")
    all_langs: list[tuple[str, str]] = [(lang, "seen") for lang in seen_languages] + [
        (lang, "heldout") for lang in heldout_eval_languages
    ]
    if not all_langs:
        raise ValueError("At least 1 language is required for golden sample selection")
    if total_samples < len(all_langs):
        raise ValueError(
            f"total_samples ({total_samples}) must be >= total languages ({len(all_langs)})"
        )

    extra_slots = total_samples - len(all_langs)
    # Prioritize held-out languages (`de`, `yo`) and full-corpus multi-script languages (`ko`, `ar`, `hi`, `sw`) for 2nd sample
    priority_order = ["ko", "ar", "hi", "sw", "de", "yo"] + [
        lang for lang, _ in all_langs if lang not in {"ko", "ar", "hi", "sw", "de", "yo"}
    ]
    extra_counts: dict[str, int] = {lang: 0 for lang, _ in all_langs}
    idx = 0
    while extra_slots > 0:
        target_lang = priority_order[idx % len(priority_order)]
        if target_lang in extra_counts:
            extra_counts[target_lang] += 1
            extra_slots -= 1
        idx += 1

    resolved_dir = Path(prepared_dir)
    selected: list[GoldenSampleSpec] = []

    for lang_idx, (lang, split_group) in enumerate(all_langs):
        dev_path = resolved_dir / f"dev_{lang}.jsonl"
        needed = 1 + extra_counts[lang]
        # Stream only the first few records of dev_{lang}.jsonl (bounded O(1) memory)
        head_records: list[MiraclRecord] = []
        for rec in iter_miracl_records(dev_path, max_corrupt_row_ratio=max_corrupt_row_ratio):
            if not is_allowed_dataset(rec.dataset):
                raise ValueError(f"Disallowed dataset {rec.dataset!r} in {dev_path}")
            head_records.append(rec)
            if len(head_records) >= 8:
                break
        if not head_records:
            raise ValueError(f"No valid dev records found in {dev_path}")

        first_rec = head_records[0]
        if needed == 1:
            # Mix short queries, medium passages, and long passages deterministically across single-sample languages
            bucket_cycle = lang_idx % 3
            if bucket_cycle == 0:
                text = first_rec.query_text.strip()
                bucket = "short"
            else:
                cand_docs = [doc.strip() for doc in first_rec.documents.values() if doc.strip()]
                cand_docs.sort(key=len)
                if not cand_docs:
                    text = first_rec.query_text.strip()
                    bucket = "short"
                elif bucket_cycle == 1:
                    text = cand_docs[len(cand_docs) // 2]
                    bucket = "medium"
                else:
                    text = cand_docs[-1]
                    bucket = "long"
            selected.append(
                GoldenSampleSpec(
                    sample_id=f"{lang}_dev_0_{first_rec.query_id}",
                    lang=lang,
                    split_group=split_group,
                    length_bucket=bucket,
                    text=text,
                )
            )
        else:
            # 1st sample: short query; 2nd+ sample: medium/long positive or judged passage
            selected.append(
                GoldenSampleSpec(
                    sample_id=f"{lang}_dev_q_{first_rec.query_id}",
                    lang=lang,
                    split_group=split_group,
                    length_bucket="short",
                    text=first_rec.query_text.strip(),
                )
            )
            passage_candidates: list[tuple[str, str]] = []
            for rec in head_records:
                for doc_id in rec.positive_doc_ids:
                    if doc_id in rec.documents and rec.documents[doc_id].strip():
                        passage_candidates.append((f"{rec.query_id}_{doc_id}", rec.documents[doc_id].strip()))
                for doc_id, doc_txt in rec.documents.items():
                    if doc_txt.strip():
                        passage_candidates.append((f"{rec.query_id}_{doc_id}", doc_txt.strip()))
            passage_candidates.sort(key=lambda item: len(item[1]), reverse=True)
            for extra_i in range(needed - 1):
                pick_idx = min(extra_i, len(passage_candidates) - 1)
                pid, ptext = passage_candidates[pick_idx]
                bucket = "long" if len(ptext) >= 350 else "medium"
                selected.append(
                    GoldenSampleSpec(
                        sample_id=f"{lang}_dev_p{extra_i}_{pid}",
                        lang=lang,
                        split_group=split_group,
                        length_bucket=bucket,
                        text=ptext,
                    )
                )

    return selected


def _locate_embeddings_and_layer0_modules(model: Any) -> tuple[Any, Any]:
    emb_mod: Any | None = getattr(model, "embeddings", None)
    if emb_mod is None:
        for mod_path, mod in model.named_modules():
            if mod_path.endswith(".embeddings"):
                emb_mod = mod
                break
    if emb_mod is None:
        raise ValueError(f"Could not locate embeddings submodule on {type(model).__name__}")

    layer0_mod: Any | None = None
    for candidate in ("layers.0", "encoder.layer.0"):
        try:
            layer0_mod = model.get_submodule(candidate)
            break
        except AttributeError:
            continue
    if layer0_mod is None:
        for mod_path, mod in model.named_modules():
            if mod_path.endswith((".layers.0", ".encoder.layer.0")):
                layer0_mod = mod
                break
    if layer0_mod is None:
        raise ValueError(f"Could not locate layer 0 submodule on {type(model).__name__}")
    return emb_mod, layer0_mod


def generate_golden_parity_bundle(
    qat_model: Any,
    tokenizer: Any,
    output_json_path: str | Path,
    *,
    config: Phase1Config | Phase0Config | None = None,
    prepared_dir: str | Path | None = None,
    samples: Sequence[GoldenSampleSpec] | None = None,
    total_samples: int = 24,
    max_seq_length: int = 512,
    model_label: str = "4_qat_merged_recalibrated",
    device: Any = "cpu",
) -> dict[str, Any]:
    """PyTorch QAT 모델(`4_qat_merged_recalibrated`)의 FP32 HPS 최종 임베딩과 Layer 0 디버그 스칼라를 원자적 추출한다 (`D-012`)."""
    import torch
    from dq_embedder.quant import cached_eval_quantization
    from dq_embedder.student_qat import extract_student_cls_embeddings_hps

    if samples is not None:
        sample_specs = list(samples)
    else:
        if config is None and prepared_dir is None:
            raise ValueError("Provide samples, or config / prepared_dir for dev JSONL sampling")
        resolved_prep = (
            Path(prepared_dir)
            if prepared_dir is not None
            else Path(config.paths.prepared_dir)  # type: ignore[union-attr]
        )
        seen_langs = config.data.languages if config is not None else ("ko",)
        heldout_langs = config.data.heldout_eval_languages if config is not None else ()
        max_corrupt = config.data.max_corrupt_row_ratio if config is not None else 0.01
        sample_specs = select_multilingual_golden_texts(
            resolved_prep,
            seen_languages=seen_langs,
            heldout_eval_languages=heldout_langs,
            total_samples=total_samples,
            max_corrupt_row_ratio=max_corrupt,
        )

    if not sample_specs:
        raise ValueError("Golden parity sample list must be non-empty")

    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError("Golden vector extraction requires tokenizer.padding_side == 'right'")

    resolved_device = torch.device(device)
    was_training = bool(getattr(qat_model, "training", False))
    qat_model = qat_model.to(device=resolved_device, dtype=torch.float32)
    qat_model.eval()

    emb_mod, layer0_mod = _locate_embeddings_and_layer0_modules(qat_model)
    captured_emb_cls8: list[float] | None = None
    captured_layer0_cls8: list[float] | None = None

    serialized_samples: list[dict[str, Any]] = []
    hidden_size_observed: int | None = None

    try:
        with cached_eval_quantization(qat_model), torch.inference_mode():
            for idx, spec in enumerate(sample_specs):
                encoded = tokenizer(
                    [spec.text],
                    padding=False,
                    truncation=True,
                    max_length=max_seq_length,
                    return_tensors="pt",
                )
                input_ids_t = encoded["input_ids"].to(device=resolved_device, dtype=torch.long)
                attn_mask_t = (
                    encoded["attention_mask"].to(device=resolved_device, dtype=torch.long)
                    if "attention_mask" in encoded
                    else torch.ones_like(input_ids_t)
                )
                if "token_type_ids" in encoded:
                    tok_type_t = encoded["token_type_ids"].to(
                        device=resolved_device, dtype=torch.long
                    )
                else:
                    tok_type_t = torch.zeros_like(input_ids_t)

                handles: list[Any] = []
                if idx == 0:

                    def _on_emb(_m: Any, _inp: Any, out: Any) -> None:
                        nonlocal captured_emb_cls8
                        t = out[0] if isinstance(out, tuple) else out
                        captured_emb_cls8 = [
                            float(x) for x in t[0, 0, :8].detach().to(torch.float32).cpu().tolist()
                        ]

                    def _on_layer0(_m: Any, _inp: Any, out: Any) -> None:
                        nonlocal captured_layer0_cls8
                        t = out[0] if isinstance(out, tuple) else out
                        val = t[0, 0, :8] if t.ndim == 3 else t[0, :8]
                        captured_layer0_cls8 = [
                            float(x) for x in val.detach().to(torch.float32).cpu().tolist()
                        ]

                    handles.append(emb_mod.register_forward_hook(_on_emb))
                    handles.append(layer0_mod.register_forward_hook(_on_layer0))

                try:
                    forward_kwargs: dict[str, Any] = {
                        "input_ids": input_ids_t,
                        "attention_mask": attn_mask_t,
                    }
                    # Pass token_type_ids if accepted by model.forward
                    try:
                        sig = inspect.signature(qat_model.forward)
                        has_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                        if "token_type_ids" in sig.parameters or has_var_kw:
                            forward_kwargs["token_type_ids"] = tok_type_t
                    except (TypeError, ValueError):
                        forward_kwargs["token_type_ids"] = tok_type_t

                    outputs = qat_model(**forward_kwargs)
                finally:
                    for h in handles:
                        h.remove()

                cls_emb_fp32 = extract_student_cls_embeddings_hps(outputs)
                assert cls_emb_fp32.dtype == torch.float32
                vec_list = [float(x) for x in cls_emb_fp32[0].detach().cpu().tolist()]
                hidden_size_observed = len(vec_list)

                ids_list = [int(x) for x in input_ids_t[0].detach().cpu().tolist()]
                mask_list = [int(x) for x in attn_mask_t[0].detach().cpu().tolist()]
                tt_list = [int(x) for x in tok_type_t[0].detach().cpu().tolist()]

                serialized_samples.append({
                    "id": spec.sample_id,
                    "lang": spec.lang,
                    "split_group": spec.split_group,
                    "length_bucket": spec.length_bucket,
                    "seq_len": len(ids_list),
                    "input_ids": ids_list,
                    "attention_mask": mask_list,
                    "token_type_ids": tt_list,
                    "expected_embedding": vec_list,
                })
    finally:
        if was_training:
            qat_model.train()

    if captured_emb_cls8 is None or captured_layer0_cls8 is None:
        raise RuntimeError("Failed to capture sample 0 embedding/layer0 debug activations")
    assert hidden_size_observed is not None

    unique_langs = sorted({s["lang"] for s in serialized_samples})
    bundle: dict[str, Any] = {
        "schema_version": "1.0.0-phase3a-golden",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_label": model_label,
        "architecture": GGUF_ARCHITECTURE_NAME,
        "hidden_size": hidden_size_observed,
        "num_samples": len(serialized_samples),
        "languages": unique_langs,
        "debug_first_sample": {
            "sample_index": 0,
            "id": serialized_samples[0]["id"],
            "lang": serialized_samples[0]["lang"],
            "embedding_output_cls_first8": captured_emb_cls8,
            "layer0_output_cls_first8": captured_layer0_cls8,
        },
        "samples": serialized_samples,
    }
    saved = save_json_atomic_stdlib(bundle, output_json_path)
    bundle["golden_path"] = str(saved)
    return bundle


# ---------------------------------------------------------------------------
# 9. 순수 Python 표준 라이브러리 전용 참조 인코더 순전파 (로컬 Python↔Rust E2E 교차 검증용)
# ---------------------------------------------------------------------------


def _gelu_exact_stdlib(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gelu_tanh_stdlib(x: float) -> float:
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(inner))


def _silu_stdlib(x: float) -> float:
    if x >= 0.0:
        return x / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return (x * ex) / (1.0 + ex)


def _apply_act_stdlib(x: float, hidden_act: str) -> float:
    if hidden_act == "gelu":
        return _gelu_exact_stdlib(x)
    if hidden_act in {"gelu_new", "gelu_pytorch_tanh"}:
        return _gelu_tanh_stdlib(x)
    if hidden_act == "silu":
        return _silu_stdlib(x)
    if hidden_act == "relu":
        return x if x > 0.0 else 0.0
    raise ValueError(f"Unsupported hidden_act in reference encoder: {hidden_act!r}")


def _layer_norm_stdlib(
    vec: Sequence[float],
    weight: Sequence[float],
    bias: Sequence[float],
    eps: float,
) -> list[float]:
    n = len(vec)
    mean = sum(vec) / float(n)
    var = sum((x - mean) * (x - mean) for x in vec) / float(n)
    inv_std = 1.0 / math.sqrt(var + eps)
    return [((x - mean) * inv_std) * weight[i] + bias[i] for i, x in enumerate(vec)]


def _matvec_row_major_stdlib(
    mat_flat: Sequence[float],
    out_features: int,
    in_features: int,
    vec: Sequence[float],
    bias: Sequence[float] | None = None,
) -> list[float]:
    out: list[float] = []
    for r in range(out_features):
        base = r * in_features
        acc = bias[r] if bias is not None else 0.0
        for c in range(in_features):
            acc += mat_flat[base + c] * vec[c]
        out.append(acc)
    return out


def run_reference_gte_forward_stdlib(
    dequantized_tensors: Mapping[str, Sequence[float]],
    metadata: Mapping[str, Any],
    input_ids: Sequence[int],
    attention_mask: Sequence[int],
    token_type_ids: Sequence[int] | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """역양자화된 GGUF 가중치 위에서 `dq_gte_multilingual` 인코더 순전파를 순수 Python `math`로 계산한다.

    반환값: `(normalized_cls_embedding, embedding_output_cls_first8, layer0_output_cls_first8)`
    """
    seq_len = len(input_ids)
    if seq_len == 0 or len(attention_mask) != seq_len:
        raise ValueError("input_ids and attention_mask must have matching positive length")
    tok_types = list(token_type_ids) if token_type_ids is not None else ([0] * seq_len)
    if len(tok_types) != seq_len:
        raise ValueError("token_type_ids length mismatch")

    hidden_size = int(metadata["gte.hidden_size"])
    num_layers = int(metadata["gte.num_hidden_layers"])
    num_heads = int(metadata["gte.num_attention_heads"])
    intermediate_size = int(metadata["gte.intermediate_size"])
    ln_eps = float(metadata["gte.layer_norm_eps"])
    rope_theta = float(metadata["gte.rope_theta"])
    rope_scaling_type = str(metadata.get("gte.rope_scaling_type", "none"))
    rope_scaling_factor = float(metadata.get("gte.rope_scaling_factor", 1.0))
    has_rope = bool(metadata.get("gte.has_rope", True))
    hidden_act = str(metadata.get("gte.hidden_act", "gelu"))
    ln_type = str(metadata.get("gte.layer_norm_type", "post"))
    has_tt = bool(metadata.get("gte.has_token_type_embeddings", False))
    norm_eps = float(metadata.get("gte.normalize_eps", 1.0e-12))
    head_dim = hidden_size // num_heads
    half_head = head_dim // 2

    word_emb = dequantized_tensors["embeddings.word_embeddings.weight"]
    tt_emb = dequantized_tensors["embeddings.token_type_embeddings.weight"] if has_tt else None
    emb_ln_w = dequantized_tensors["embeddings.LayerNorm.weight"]
    emb_ln_b = dequantized_tensors["embeddings.LayerNorm.bias"]

    hidden: list[list[float]] = []
    for t in range(seq_len):
        w_off = int(input_ids[t]) * hidden_size
        row = list(word_emb[w_off : w_off + hidden_size])
        if tt_emb is not None:
            tt_off = int(tok_types[t]) * hidden_size
            for d_i in range(hidden_size):
                row[d_i] += tt_emb[tt_off + d_i]
        hidden.append(_layer_norm_stdlib(row, emb_ln_w, emb_ln_b, ln_eps))

    emb_cls_first8 = list(hidden[0][:8])

    effective_theta = rope_theta
    if rope_scaling_type == "ntk" and rope_scaling_factor > 1.0 and head_dim > 2:
        effective_theta = rope_theta * (
            rope_scaling_factor ** (float(head_dim) / float(head_dim - 2))
        )
    inv_freq = [
        1.0 / (effective_theta ** (float(2 * k) / float(head_dim))) for k in range(half_head)
    ]

    layer0_cls_first8: list[float] = []
    scale_attn = 1.0 / math.sqrt(float(head_dim))

    for layer_idx in range(num_layers):
        attn_in = (
            [
                _layer_norm_stdlib(
                    h_tok,
                    dequantized_tensors[f"layers.{layer_idx}.attn_ln.weight"],
                    dequantized_tensors[f"layers.{layer_idx}.attn_ln.bias"],
                    ln_eps,
                )
                for h_tok in hidden
            ]
            if ln_type == "pre"
            else hidden
        )

        qkv_w = dequantized_tensors[f"layers.{layer_idx}.attn.qkv.weight"]
        qkv_b = dequantized_tensors.get(f"layers.{layer_idx}.attn.qkv.bias")
        q_all: list[list[float]] = []
        k_all: list[list[float]] = []
        v_all: list[list[float]] = []

        for pos, h_tok in enumerate(attn_in):
            qkv = _matvec_row_major_stdlib(qkv_w, 3 * hidden_size, hidden_size, h_tok, qkv_b)
            q_vec = qkv[:hidden_size]
            k_vec = qkv[hidden_size : 2 * hidden_size]
            v_vec = qkv[2 * hidden_size :]

            if has_rope:
                scaled_pos = (
                    float(pos) / rope_scaling_factor
                    if (rope_scaling_type == "linear" and rope_scaling_factor > 0.0)
                    else float(pos)
                )
                cos_vals = [math.cos(scaled_pos * freq) for freq in inv_freq]
                sin_vals = [math.sin(scaled_pos * freq) for freq in inv_freq]
                for h_i in range(num_heads):
                    hb = h_i * head_dim
                    for k_i in range(half_head):
                        c_v = cos_vals[k_i]
                        s_v = sin_vals[k_i]
                        q0, q1 = q_vec[hb + k_i], q_vec[hb + half_head + k_i]
                        q_vec[hb + k_i] = q0 * c_v - q1 * s_v
                        q_vec[hb + half_head + k_i] = q1 * c_v + q0 * s_v
                        k0, k1 = k_vec[hb + k_i], k_vec[hb + half_head + k_i]
                        k_vec[hb + k_i] = k0 * c_v - k1 * s_v
                        k_vec[hb + half_head + k_i] = k1 * c_v + k0 * s_v

            q_all.append(q_vec)
            k_all.append(k_vec)
            v_all.append(v_vec)

        o_w = dequantized_tensors[f"layers.{layer_idx}.attn.o.weight"]
        o_b = dequantized_tensors.get(f"layers.{layer_idx}.attn.o.bias")
        has_any_valid = any(m > 0 for m in attention_mask)

        attn_projected: list[list[float]] = []
        for q_pos in range(seq_len):
            ctx = [0.0] * hidden_size
            for h_i in range(num_heads):
                hb = h_i * head_dim
                logits: list[float] = []
                for k_pos in range(seq_len):
                    if has_any_valid and attention_mask[k_pos] <= 0:
                        logits.append(-math.inf)
                    else:
                        dot = 0.0
                        for d_i in range(head_dim):
                            dot += q_all[q_pos][hb + d_i] * k_all[k_pos][hb + d_i]
                        logits.append(dot * scale_attn)
                max_logit = max(logits)
                exps = [0.0 if lg == -math.inf else math.exp(lg - max_logit) for lg in logits]
                denom = sum(exps)
                probs = [val / denom for val in exps]
                for k_pos, p_val in enumerate(probs):
                    if p_val == 0.0:
                        continue
                    for d_i in range(head_dim):
                        ctx[hb + d_i] += p_val * v_all[k_pos][hb + d_i]
            attn_projected.append(
                _matvec_row_major_stdlib(o_w, hidden_size, hidden_size, ctx, o_b)
            )

        if ln_type == "post":
            aln_w = dequantized_tensors[f"layers.{layer_idx}.attn_ln.weight"]
            aln_b = dequantized_tensors[f"layers.{layer_idx}.attn_ln.bias"]
            hidden = [
                _layer_norm_stdlib(
                    [h_tok[d_i] + a_tok[d_i] for d_i in range(hidden_size)],
                    aln_w,
                    aln_b,
                    ln_eps,
                )
                for h_tok, a_tok in zip(hidden, attn_projected)
            ]
            mlp_in = hidden
        else:
            hidden = [
                [h_tok[d_i] + a_tok[d_i] for d_i in range(hidden_size)]
                for h_tok, a_tok in zip(hidden, attn_projected)
            ]
            mln_w = dequantized_tensors[f"layers.{layer_idx}.mlp_ln.weight"]
            mln_b = dequantized_tensors[f"layers.{layer_idx}.mlp_ln.bias"]
            mlp_in = [_layer_norm_stdlib(h_tok, mln_w, mln_b, ln_eps) for h_tok in hidden]

        ug_w = dequantized_tensors[f"layers.{layer_idx}.mlp.up_gate.weight"]
        ug_b = dequantized_tensors.get(f"layers.{layer_idx}.mlp.up_gate.bias")
        down_w = dequantized_tensors[f"layers.{layer_idx}.mlp.down.weight"]
        down_b = dequantized_tensors.get(f"layers.{layer_idx}.mlp.down.bias")

        mlp_out_all: list[list[float]] = []
        for h_tok in mlp_in:
            ug = _matvec_row_major_stdlib(ug_w, 2 * intermediate_size, hidden_size, h_tok, ug_b)
            gated = [
                ug[i_idx] * _apply_act_stdlib(ug[intermediate_size + i_idx], hidden_act)
                for i_idx in range(intermediate_size)
            ]
            mlp_out_all.append(
                _matvec_row_major_stdlib(down_w, hidden_size, intermediate_size, gated, down_b)
            )

        if ln_type == "post":
            mln_w = dequantized_tensors[f"layers.{layer_idx}.mlp_ln.weight"]
            mln_b = dequantized_tensors[f"layers.{layer_idx}.mlp_ln.bias"]
            hidden = [
                _layer_norm_stdlib(
                    [h_tok[d_i] + m_tok[d_i] for d_i in range(hidden_size)],
                    mln_w,
                    mln_b,
                    ln_eps,
                )
                for h_tok, m_tok in zip(hidden, mlp_out_all)
            ]
        else:
            hidden = [
                [h_tok[d_i] + m_tok[d_i] for d_i in range(hidden_size)]
                for h_tok, m_tok in zip(hidden, mlp_out_all)
            ]

        if layer_idx == 0:
            layer0_cls_first8 = list(hidden[0][:8])

    cls_vec = hidden[0]
    l2_norm = max(math.sqrt(sum(x * x for x in cls_vec)), norm_eps)
    normalized_cls = [x / l2_norm for x in cls_vec]
    return (normalized_cls, emb_cls_first8, layer0_cls_first8)


def build_synthetic_mini_gguf_and_golden_stdlib(
    output_gguf_path: str | Path,
    output_golden_json_path: str | Path,
    *,
    vocab_size: int = 48,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    num_layers: int = 2,
    num_heads: int = 4,
    seed: int = 20261224,
) -> dict[str, Any]:
    """외부 ML 패키지 없이 순수 Python으로 초소형 2층 합성 `dq_gte_multilingual` GGUF v3(`Q4_K`+`Q3_K`+`F32`)와
    18개 언어 골든 패리티 JSON을 생성한다 (Python↔Rust E2E 교차 검증용).
    """
    import random

    validate_superblock_dim(hidden_size, "hidden_size")
    validate_superblock_dim(intermediate_size, "intermediate_size")
    if num_layers < 2:
        raise ValueError("num_layers must be >= 2 to exercise both early Q4_K and late Q3_K FFN")

    rng = random.Random(seed)
    payloads: list[GgufTensorPayload] = []
    dequantized_map: dict[str, list[float]] = {}

    def _add_quant_2d(name: str, rows: int, cols: int, scheme: str) -> None:
        num_groups = (rows * cols) // SUBBLOCK_SIZE_DEFAULT
        scales = [rng.uniform(0.008, 0.035) for _ in range(num_groups)]
        weights = [rng.gauss(0.0, 0.06) for _ in range(rows * cols)]
        packed = pack_kquant_flat_stdlib(weights, scales, scheme)
        ggml_t = GGML_TYPE_Q4_K if scheme == "Q4_K" else GGML_TYPE_Q3_K
        payloads.append(
            GgufTensorPayload(
                name=name,
                ggml_type=ggml_t,
                dims=(cols, rows),
                raw_bytes=packed,
            )
        )
        dequantized_map[name] = dequantize_kquant_bytes_stdlib(packed, scheme)

    def _add_f32_1d(name: str, size: int, *, init_ones: bool = False) -> None:
        vals = (
            [1.0 + rng.uniform(-0.05, 0.05) for _ in range(size)]
            if init_ones
            else [rng.uniform(-0.03, 0.03) for _ in range(size)]
        )
        raw = pack_f32_flat_stdlib(vals)
        payloads.append(
            GgufTensorPayload(name=name, ggml_type=GGML_TYPE_F32, dims=(size,), raw_bytes=raw)
        )
        # Roundtrip through IEEE-754 f32 so Python reference uses exact f32 weights identical to Rust
        dequantized_map[name] = list(struct.unpack(f"<{size}f", raw))

    def _add_f32_2d(name: str, rows: int, cols: int) -> None:
        vals = [rng.uniform(-0.02, 0.02) for _ in range(rows * cols)]
        raw = pack_f32_flat_stdlib(vals)
        payloads.append(
            GgufTensorPayload(
                name=name,
                ggml_type=GGML_TYPE_F32,
                dims=(cols, rows),
                raw_bytes=raw,
            )
        )
        dequantized_map[name] = list(struct.unpack(f"<{rows * cols}f", raw))

    _add_quant_2d("embeddings.word_embeddings.weight", vocab_size, hidden_size, "Q4_K")
    _add_f32_2d("embeddings.token_type_embeddings.weight", 1, hidden_size)
    _add_f32_1d("embeddings.LayerNorm.weight", hidden_size, init_ones=True)
    _add_f32_1d("embeddings.LayerNorm.bias", hidden_size, init_ones=False)

    for layer_i in range(num_layers):
        ffn_scheme = "Q4_K" if layer_i < 1 else "Q3_K"
        _add_quant_2d(f"layers.{layer_i}.attn.qkv.weight", 3 * hidden_size, hidden_size, "Q4_K")
        _add_f32_1d(f"layers.{layer_i}.attn.qkv.bias", 3 * hidden_size)
        _add_quant_2d(f"layers.{layer_i}.attn.o.weight", hidden_size, hidden_size, "Q4_K")
        _add_f32_1d(f"layers.{layer_i}.attn.o.bias", hidden_size)
        _add_f32_1d(f"layers.{layer_i}.attn_ln.weight", hidden_size, init_ones=True)
        _add_f32_1d(f"layers.{layer_i}.attn_ln.bias", hidden_size)
        # Match gte-multilingual-base: up_gate has NO bias, down HAS bias
        _add_quant_2d(
            f"layers.{layer_i}.mlp.up_gate.weight",
            2 * intermediate_size,
            hidden_size,
            ffn_scheme,
        )
        _add_quant_2d(
            f"layers.{layer_i}.mlp.down.weight",
            hidden_size,
            intermediate_size,
            ffn_scheme,
        )
        _add_f32_1d(f"layers.{layer_i}.mlp.down.bias", hidden_size)
        _add_f32_1d(f"layers.{layer_i}.mlp_ln.weight", hidden_size, init_ones=True)
        _add_f32_1d(f"layers.{layer_i}.mlp_ln.bias", hidden_size)

    metadata_typed: dict[str, Any] = {
        "general.architecture": gguf_str(GGUF_ARCHITECTURE_NAME),
        "general.name": gguf_str("synthetic-2layer-dq-gte-multilingual"),
        "general.alignment": gguf_u32(GGUF_DEFAULT_ALIGNMENT),
        "general.quantization_version": gguf_u32(2),
        "gte.vocab_size": gguf_u32(vocab_size),
        "gte.hidden_size": gguf_u32(hidden_size),
        "gte.num_hidden_layers": gguf_u32(num_layers),
        "gte.num_attention_heads": gguf_u32(num_heads),
        "gte.intermediate_size": gguf_u32(intermediate_size),
        "gte.max_position_embeddings": gguf_u32(512),
        "gte.type_vocab_size": gguf_u32(1),
        "gte.layer_norm_eps": gguf_f32(1.0e-12),
        "gte.rope_theta": gguf_f32(160000.0),
        "gte.rope_scaling_type": gguf_str("none"),
        "gte.rope_scaling_factor": gguf_f32(1.0),
        "gte.rope_style": gguf_str("neox"),
        "gte.has_rope": gguf_bool(True),
        "gte.hidden_act": gguf_str("gelu"),
        "gte.layer_norm_type": gguf_str("post"),
        "gte.unpad_inputs": gguf_bool(True),
        "gte.pack_qkv": gguf_bool(True),
        "gte.pack_up_gate": gguf_bool(True),
        "gte.qkv_order": gguf_str("q,k,v"),
        "gte.up_gate_order": gguf_str("up,gate"),
        "gte.has_position_embeddings": gguf_bool(False),
        "gte.has_token_type_embeddings": gguf_bool(True),
        "gte.has_qkv_bias": gguf_bool(True),
        "gte.has_o_bias": gguf_bool(True),
        "gte.has_up_gate_bias": gguf_bool(False),
        "gte.has_down_bias": gguf_bool(True),
        "gte.pooling_mode": gguf_str("cls"),
        "gte.normalize_eps": gguf_f32(1.0e-12),
        "gte.early_layer_cutoff": gguf_u32(1),
    }

    written_gguf = write_gguf_v3(output_gguf_path, metadata_typed, payloads)
    header = read_gguf_v3_header(written_gguf)

    langs_18 = (
        "ar", "bn", "en", "es", "fa", "fi", "fr", "hi",
        "id", "ja", "ko", "ru", "sw", "te", "th", "zh",
        "de", "yo",
    )
    samples_out: list[dict[str, Any]] = []
    first_emb8: list[float] = []
    first_l0_8: list[float] = []

    for idx in range(24):
        lang = langs_18[idx % len(langs_18)]
        split_grp = "heldout" if lang in {"de", "yo"} else "seen"
        valid_len = 5 + (idx % 9)
        pad_len = 3 if (idx % 4 == 3) else 0
        seq_len = valid_len + pad_len
        ids = [1] + [2 + ((idx * 7 + t * 5) % (vocab_size - 3)) for t in range(valid_len - 1)] + (
            [0] * pad_len
        )
        mask = ([1] * valid_len) + ([0] * pad_len)
        tt = [0] * seq_len

        emb_vec, emb8, l0_8 = run_reference_gte_forward_stdlib(
            dequantized_map,
            header.metadata,
            ids,
            mask,
            tt,
        )
        if idx == 0:
            first_emb8 = emb8
            first_l0_8 = l0_8

        samples_out.append({
            "id": f"synth_{lang}_{idx}",
            "lang": lang,
            "split_group": split_grp,
            "length_bucket": ("short", "medium", "long")[idx % 3],
            "seq_len": seq_len,
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": tt,
            "expected_embedding": emb_vec,
        })

    golden_payload: dict[str, Any] = {
        "schema_version": "1.0.0-phase3a-golden",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_label": "synthetic_2layer_q4k_q3k",
        "architecture": GGUF_ARCHITECTURE_NAME,
        "hidden_size": hidden_size,
        "num_samples": len(samples_out),
        "languages": sorted(langs_18),
        "debug_first_sample": {
            "sample_index": 0,
            "id": samples_out[0]["id"],
            "lang": samples_out[0]["lang"],
            "embedding_output_cls_first8": first_emb8,
            "layer0_output_cls_first8": first_l0_8,
        },
        "samples": samples_out,
    }
    written_golden = save_json_atomic_stdlib(golden_payload, output_golden_json_path)
    return {
        "gguf_path": str(written_gguf),
        "golden_path": str(written_golden),
        "num_samples": len(samples_out),
        "tensor_count": header.tensor_count,
    }

