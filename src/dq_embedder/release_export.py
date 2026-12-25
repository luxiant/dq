"""`potato-rag` v1.0 오픈소스 릴리스 통합 패키저 (HF `safetensors` + `sentence-transformers` + GGUF v3).

표준 라이브러리만 설치된 로컬 환경에서도 `sentence-transformers` 메타데이터 생성, Model Card
템플릿 렌더링, GGUF SHA256 무결성 검증이 즉시 동작하도록 모듈 최상단에서는 `torch`와
`transformers`를 절대 임포트하지 않는다 (`D-007`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import TYPE_CHECKING, Any

from dq_embedder.config import (
    Phase0Config,
    Phase1Config,
    load_phase2_config,
    validate_superblock_dim,
)
from dq_embedder.gguf_export import (
    _pair_and_validate_quant_scales,
    classify_master_weight_key,
    compute_file_sha256,
    compute_parity_metrics_stdlib,
    organize_and_validate_master_weight_slots,
    read_gguf_v3_header,
)
from dq_embedder.student_qat import (
    GTE_NATIVE_MIN_TRANSFORMERS_VERSION,
    parse_semver_prefix,
)

if TYPE_CHECKING:
    import torch
    from dq_embedder.checkpoint import FP32MasterState

RELEASE_MANIFEST_SCHEMA_VERSION: str = "1.0.0-potato-rag-release"
DEFAULT_RELEASE_GGUF_FILENAME: str = "potato-rag-q4k-q3k.gguf"
DEFAULT_GITHUB_REPO_URL: str = "https://github.com/luxiant/dq_mt5"
DEFAULT_HIDDEN_SIZE: int = 768
MIN_RELEASE_PARITY_COSINE_DEFAULT: float = 0.999

REQUIRED_MODEL_CARD_PLACEHOLDERS: tuple[str, ...] = (
    "{{HF_REPO_ID}}",
    "{{GITHUB_REPO_URL}}",
    "{{GGUF_FILENAME}}",
    "{{GGUF_SHA256}}",
    "{{GGUF_SIZE_MIB}}",
)

_SHA256_HEX_PATTERN: re.Pattern[str] = re.compile(r"^[0-9a-fA-F]{64}$")
_UNRESOLVED_PLACEHOLDER_PATTERN: re.Pattern[str] = re.compile(r"\{\{[^{}\n]*\}\}")


def write_text_atomic_stdlib(content: str, destination_path: str | Path) -> Path:
    """텍스트 파일을 임시 파일에 기록·동기화한 뒤 `os.replace`로 원자적 교체한다 (`D-006`)."""
    if not isinstance(content, str):
        raise TypeError(f"content must be str, got {type(content).__name__}")
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.tmp_",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(content)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise
    return destination


def write_json_atomic_stdlib(payload: Any, destination_path: str | Path) -> Path:
    """JSON 객체 또는 배열을 임시 파일에 기록·동기화한 뒤 `os.replace`로 원자적 교체한다 (`D-006`)."""
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return write_text_atomic_stdlib(serialized, destination_path)


def copy_file_atomic_streaming(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """대용량 바이너리 파일을 메모리에 통째로 올리지 않고 고정 청크 스트리밍으로 원자적 복사한다."""
    if isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(f"Source file not found: {source}")

    destination = Path(destination_path)
    if source.resolve() == destination.resolve():
        raise ValueError(f"source_path and destination_path resolve to the same file: {source}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with (
            source.open("rb") as reader,
            tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.name}.tmp_",
                delete=False,
            ) as writer,
        ):
            temp_path = Path(writer.name)
            while True:
                chunk = reader.read(chunk_size)
                if not chunk:
                    break
                writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temp_path, destination)
        temp_path = None
    except BaseException:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise
    return destination


def build_sentence_transformers_metadata(
    *,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
) -> dict[str, Any]:
    """`gte-multilingual-base` 규격(`CLS` 풀링 + L2 `Normalize`, 768차원)의 `sentence-transformers` 설정을 생성한다."""
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError(f"hidden_size must be a positive integer, got {hidden_size!r}")

    modules_payload: list[dict[str, Any]] = [
        {
            "idx": 0,
            "name": "0",
            "path": "",
            "type": "sentence_transformers.models.Transformer",
        },
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        },
        {
            "idx": 2,
            "name": "2",
            "path": "",
            "type": "sentence_transformers.models.Normalize",
        },
    ]
    pooling_config_payload: dict[str, Any] = {
        "word_embedding_dimension": hidden_size,
        "pooling_mode_cls_token": True,
        "pooling_mode_mean_tokens": False,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
        "pooling_mode_weightedmean_tokens": False,
        "pooling_mode_lasttoken": False,
        "include_prompt": True,
    }
    st_config_payload: dict[str, Any] = {
        "prompts": {},
        "default_prompt_name": None,
        "similarity_fn_name": "cosine",
    }
    return {
        "modules.json": modules_payload,
        "1_Pooling/config.json": pooling_config_payload,
        "config_sentence_transformers.json": st_config_payload,
    }


def _require_non_empty_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value.strip()


def normalize_sha256_hex(sha256_value: str, field_name: str = "gguf_sha256") -> str:
    """64자리 16진수 SHA256 다이제스트 형식을 검증하고 소문자로 정규화한다."""
    cleaned = _require_non_empty_text(sha256_value, field_name)
    if _SHA256_HEX_PATTERN.fullmatch(cleaned) is None:
        raise ValueError(
            f"{field_name} must be a 64-character hexadecimal SHA256 digest, got {sha256_value!r}"
        )
    return cleaned.lower()


def render_model_card(
    template_text: str,
    hf_repo_id: str,
    github_repo_url: str,
    gguf_filename: str,
    gguf_sha256: str,
    gguf_size_mib: float,
) -> str:
    """Model Card 템플릿의 5종 플레이스홀더를 치환하고 미치환 토큰이 남으면 `ValueError`를 발생시킨다."""
    if not isinstance(template_text, str) or not template_text.strip():
        raise ValueError("template_text must be a non-empty string")

    cleaned_repo_id = _require_non_empty_text(hf_repo_id, "hf_repo_id")
    cleaned_github_url = _require_non_empty_text(github_repo_url, "github_repo_url")
    cleaned_gguf_filename = _require_non_empty_text(gguf_filename, "gguf_filename")
    normalized_sha256 = normalize_sha256_hex(gguf_sha256, "gguf_sha256")

    if (
        isinstance(gguf_size_mib, bool)
        or not isinstance(gguf_size_mib, (int, float))
        or not math.isfinite(float(gguf_size_mib))
        or float(gguf_size_mib) <= 0.0
    ):
        raise ValueError(
            f"gguf_size_mib must be a positive finite number, got {gguf_size_mib!r}"
        )
    formatted_size_mib = f"{float(gguf_size_mib):.2f}"

    replacements: tuple[tuple[str, str], ...] = (
        ("{{HF_REPO_ID}}", cleaned_repo_id),
        ("{{GITHUB_REPO_URL}}", cleaned_github_url),
        ("{{GGUF_FILENAME}}", cleaned_gguf_filename),
        ("{{GGUF_SHA256}}", normalized_sha256),
        ("{{GGUF_SIZE_MIB}}", formatted_size_mib),
    )

    rendered = template_text
    for placeholder, replacement in replacements:
        rendered = rendered.replace(placeholder, replacement)

    unresolved = _UNRESOLVED_PLACEHOLDER_PATTERN.findall(rendered)
    if unresolved:
        unique_unresolved = sorted(set(unresolved))
        raise ValueError(
            f"Unresolved placeholder(s) remained in rendered model card (Fail-Loud): "
            f"{unique_unresolved}"
        )
    return rendered


def verify_gguf_artifact_integrity(
    gguf_path: str | Path,
    *,
    export_report_path: str | Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """GGUF v3 헤더·정렬 무결성과 SHA256 체크섬(`gguf_export_report.json` 및 기대 해시)을 검증한다."""
    resolved_gguf = Path(gguf_path)
    if not resolved_gguf.is_file():
        raise FileNotFoundError(f"GGUF file not found: {resolved_gguf}")

    header = read_gguf_v3_header(resolved_gguf)
    live_sha256 = compute_file_sha256(resolved_gguf)

    report_payload: dict[str, Any] | None = None
    if export_report_path is not None:
        resolved_report = Path(export_report_path)
        if not resolved_report.is_file():
            raise FileNotFoundError(f"GGUF export report not found: {resolved_report}")
        loaded_report = json.loads(resolved_report.read_text(encoding="utf-8"))
        if not isinstance(loaded_report, dict):
            raise ValueError(f"GGUF export report must be a JSON object: {resolved_report}")
        raw_report_sha = loaded_report.get("sha256")
        if not isinstance(raw_report_sha, str):
            raise ValueError(
                f"Missing string 'sha256' field in GGUF export report: {resolved_report}"
            )
        normalized_report_sha = normalize_sha256_hex(
            raw_report_sha, "gguf_export_report['sha256']"
        )
        if live_sha256 != normalized_report_sha:
            raise ValueError(
                f"GGUF SHA256 mismatch against {resolved_report.name} (Fail-Loud): "
                f"actual={live_sha256} vs report={normalized_report_sha}"
            )
        report_payload = loaded_report

    if expected_sha256 is not None:
        normalized_expected = normalize_sha256_hex(expected_sha256, "expected_sha256")
        if live_sha256 != normalized_expected:
            raise ValueError(
                f"GGUF SHA256 mismatch against expected_sha256 (Fail-Loud): "
                f"actual={live_sha256} vs expected={normalized_expected}"
            )

    file_size_mib = float(header.file_size_bytes) / float(1024 * 1024)
    return {
        "gguf_path": str(resolved_gguf),
        "sha256": live_sha256,
        "file_size_bytes": header.file_size_bytes,
        "file_size_mib": round(file_size_mib, 4),
        "gguf_version": header.version,
        "alignment": header.alignment,
        "tensor_count": header.tensor_count,
        "report_payload": report_payload,
    }


def validate_golden_parity_bundle_stdlib(
    golden_payload: Mapping[str, Any],
    *,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    expected_samples: int | None = 24,
) -> list[dict[str, Any]]:
    """`parity_golden_vectors.json`의 샘플 수·토큰 입력·기대 임베딩 차원 및 유한성을 검증한다."""
    if not isinstance(golden_payload, Mapping):
        raise ValueError("parity_golden_vectors.json root must be a JSON object")
    raw_samples = golden_payload.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError("parity_golden_vectors.json must contain a non-empty 'samples' list")
    if expected_samples is not None and len(raw_samples) != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} golden parity samples, found {len(raw_samples)}"
        )

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_samples):
        if not isinstance(item, Mapping):
            raise ValueError(f"Golden sample at index {idx} must be a JSON object")
        sample_id = _require_non_empty_text(str(item.get("id", "")), f"samples[{idx}].id")
        lang = _require_non_empty_text(str(item.get("lang", "")), f"samples[{idx}].lang")
        input_ids = item.get("input_ids")
        attention_mask = item.get("attention_mask")
        expected_emb = item.get("expected_embedding")

        if not isinstance(input_ids, list) or not input_ids:
            raise ValueError(f"samples[{idx}] ({sample_id}) has empty or invalid input_ids")
        if not isinstance(attention_mask, list) or len(attention_mask) != len(input_ids):
            raise ValueError(
                f"samples[{idx}] ({sample_id}) attention_mask length does not match input_ids"
            )
        if not isinstance(expected_emb, list) or len(expected_emb) != hidden_size:
            raise ValueError(
                f"samples[{idx}] ({sample_id}) expected_embedding length "
                f"{len(expected_emb) if isinstance(expected_emb, list) else None} != {hidden_size}"
            )
        emb_floats = [float(val) for val in expected_emb]
        if not all(math.isfinite(val) for val in emb_floats):
            raise FloatingPointError(
                f"Non-finite expected_embedding value in samples[{idx}] ({sample_id})"
            )

        token_type_raw = item.get("token_type_ids")
        if token_type_raw is None:
            token_type_ids: list[int] | None = None
        else:
            if not isinstance(token_type_raw, list) or len(token_type_raw) != len(input_ids):
                raise ValueError(
                    f"samples[{idx}] ({sample_id}) token_type_ids length does not match input_ids"
                )
            token_type_ids = [int(tok) for tok in token_type_raw]

        validated.append(
            {
                "id": sample_id,
                "lang": lang,
                "input_ids": [int(tok) for tok in input_ids],
                "attention_mask": [int(mask_val) for mask_val in attention_mask],
                "token_type_ids": token_type_ids,
                "expected_embedding": emb_floats,
            }
        )
    return validated


def discretize_master_state_weights(
    master_state: FP32MasterState,
    *,
    config: Phase0Config | Phase1Config,
    reference_state_dict: Mapping[str, torch.Tensor],
    row_chunk_size: int = 16384,
) -> dict[str, torch.Tensor]:
    """`FP32MasterState` + `quant_scales`를 QAT 양자화 격자(`Q4_K`/`Q3_K`)로 이산화한 `GteModel` `state_dict`로 변환한다."""
    import torch
    from dq_embedder.quant import fake_quantize_kquant_groups, select_layer_quant_scheme

    if isinstance(row_chunk_size, bool) or row_chunk_size <= 0:
        raise ValueError(f"row_chunk_size must be positive, got {row_chunk_size!r}")

    master_weights = master_state.master_weights
    quant_scales = master_state.quant_scales
    num_layers = int(config.model.num_layers)
    q_cfg = config.quantization

    scale_by_weight_key = _pair_and_validate_quant_scales(master_weights, quant_scales)
    organize_and_validate_master_weight_slots(master_weights, num_layers)

    master_keys = set(master_weights.keys())
    reference_keys = set(reference_state_dict.keys())
    missing_in_master = sorted(reference_keys - master_keys)
    unexpected_in_master = sorted(master_keys - reference_keys)
    if missing_in_master or unexpected_in_master:
        raise ValueError(
            f"Master checkpoint keys do not match native GteModel state_dict (Fail-Loud): "
            f"missing={missing_in_master}, unexpected={unexpected_in_master}"
        )

    attention_slots = {"qkv", "q", "k", "v", "o"}
    ffn_slots = {"up_gate", "gate_up", "up", "gate", "down"}
    consumed_scale_weight_keys: set[str] = set()
    discretized_state: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for key, master_tensor in master_weights.items():
            ref_tensor = reference_state_dict[key]
            if tuple(master_tensor.shape) != tuple(ref_tensor.shape):
                raise ValueError(
                    f"Tensor shape mismatch for {key!r}: "
                    f"checkpoint={tuple(master_tensor.shape)} vs model={tuple(ref_tensor.shape)}"
                )

            classified = classify_master_weight_key(key, num_layers)
            if classified is None:
                raise ValueError(f"Unclassified master_weights key (Fail-Loud): {key!r}")
            category, layer_idx, slot, kind = classified

            target_scheme = "FP32"
            if category == "embedding" and slot == "word_embeddings" and kind == "weight":
                target_scheme = q_cfg.embedding_scheme
            elif category == "layer" and kind == "weight":
                assert layer_idx is not None
                if slot in attention_slots:
                    target_scheme = q_cfg.attention_scheme
                elif slot in ffn_slots:
                    if layer_idx < q_cfg.early_layer_cutoff:
                        target_scheme = q_cfg.early_linear_scheme
                    else:
                        target_scheme = select_layer_quant_scheme(
                            "ffn",
                            layer_idx,
                            early_layer_cutoff=q_cfg.early_layer_cutoff,
                            embedding_scheme=q_cfg.embedding_scheme,
                            late_ffn_scheme=q_cfg.late_ffn_scheme,
                        )

            if target_scheme == "FP32":
                if key in scale_by_weight_key:
                    raise ValueError(
                        f"Unquantized FP32 tensor {key!r} must not have quant_scales"
                    )
                if not ref_tensor.is_floating_point():
                    discretized_state[key] = master_tensor.detach().to(
                        device="cpu", dtype=ref_tensor.dtype
                    )
                else:
                    fp32_copy = master_tensor.detach().to(device="cpu", dtype=torch.float32).clone()
                    if not bool(torch.isfinite(fp32_copy).all()):
                        raise FloatingPointError(f"Non-finite values in unquantized tensor {key!r}")
                    discretized_state[key] = fp32_copy
                continue

            if key not in scale_by_weight_key:
                raise ValueError(
                    f"Missing quant_scales for quantized tensor {key!r} ({target_scheme})"
                )
            consumed_scale_weight_keys.add(key)
            _scale_key, scale_tensor = scale_by_weight_key[key]

            if master_tensor.ndim != 2:
                raise ValueError(
                    f"Expected 2D quantized weight for {key!r}, got {tuple(master_tensor.shape)}"
                )
            total_rows, total_cols = int(master_tensor.shape[0]), int(master_tensor.shape[1])
            validate_superblock_dim(
                total_cols,
                f"{key}.shape[1]",
                superblock_size=q_cfg.superblock_size,
                subblock_size=q_cfg.subblock_size,
            )

            chunks: list[torch.Tensor] = []
            for start in range(0, total_rows, row_chunk_size):
                end = min(start + row_chunk_size, total_rows)
                q_chunk = fake_quantize_kquant_groups(
                    master_tensor[start:end].detach().to(device="cpu", dtype=torch.float32),
                    scale_tensor[start:end].detach().to(device="cpu", dtype=torch.float32),
                    target_scheme,
                    subblock_size=q_cfg.subblock_size,
                    superblock_size=q_cfg.superblock_size,
                )
                chunks.append(q_chunk.detach())

            discretized_weight = torch.cat(chunks, dim=0)
            if not bool(torch.isfinite(discretized_weight).all()):
                raise FloatingPointError(f"Non-finite discretized values in {key!r}")
            discretized_state[key] = discretized_weight

    unused_scales = sorted(set(scale_by_weight_key.keys()) - consumed_scale_weight_keys)
    if unused_scales:
        raise ValueError(f"Unconsumed quant_scales entries detected (Fail-Loud): {unused_scales}")

    return discretized_state


def verify_reloaded_hf_model_parity(
    staging_dir: str | Path,
    golden_samples: Sequence[Mapping[str, Any]],
    *,
    min_cosine_similarity: float = MIN_RELEASE_PARITY_COSINE_DEFAULT,
) -> dict[str, Any]:
    """스테이징된 HF 디렉터리를 `AutoModel.from_pretrained(..., trust_remote_code=False)`로 재로드해
    골든 벡터 24문장과 FP32 CLS+L2 임베딩 패리티(`>= 0.999`)를 검증한다.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
    from dq_embedder.student_qat import extract_student_cls_embeddings_hps

    if min_cosine_similarity <= 0.0 or min_cosine_similarity > 1.0:
        raise ValueError(
            f"min_cosine_similarity must be in (0.0, 1.0], got {min_cosine_similarity}"
        )
    if not golden_samples:
        raise ValueError("golden_samples must be non-empty")

    resolved_staging = Path(staging_dir)
    reloaded_tokenizer = AutoTokenizer.from_pretrained(
        str(resolved_staging),
        trust_remote_code=False,
    )
    smoke_encoded = reloaded_tokenizer(
        ["potato-rag multilingual safetensors reload verification"],
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt",
    )
    if int(smoke_encoded["input_ids"].numel()) == 0:
        raise RuntimeError("Reloaded tokenizer returned empty input_ids on smoke test")

    reloaded_model = AutoModel.from_pretrained(
        str(resolved_staging),
        trust_remote_code=False,
    )
    reloaded_model = reloaded_model.to(device=torch.device("cpu"))
    reloaded_model.eval()

    first_param = next(reloaded_model.parameters())
    reloaded_dtype_str = str(first_param.dtype)
    reloaded_class_name = type(reloaded_model).__name__

    accepts_token_type_ids = True
    try:
        forward_sig = inspect.signature(reloaded_model.forward)
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in forward_sig.parameters.values()
        )
        accepts_token_type_ids = ("token_type_ids" in forward_sig.parameters) or has_var_kw
    except (TypeError, ValueError):
        accepts_token_type_ids = True

    min_cos = 1.0
    sum_cos = 0.0
    global_max_abs = 0.0
    unique_langs: set[str] = set()
    per_sample_records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for sample in golden_samples:
            sample_id = str(sample["id"])
            lang = str(sample["lang"])
            unique_langs.add(lang)

            input_ids_t = torch.tensor([sample["input_ids"]], dtype=torch.long)
            attn_mask_t = torch.tensor([sample["attention_mask"]], dtype=torch.long)
            forward_kwargs: dict[str, Any] = {
                "input_ids": input_ids_t,
                "attention_mask": attn_mask_t,
            }
            if accepts_token_type_ids:
                raw_tt = sample.get("token_type_ids")
                tok_type_t = (
                    torch.tensor([raw_tt], dtype=torch.long)
                    if raw_tt is not None
                    else torch.zeros_like(input_ids_t)
                )
                forward_kwargs["token_type_ids"] = tok_type_t

            outputs = reloaded_model(**forward_kwargs)
            cls_emb_fp32 = extract_student_cls_embeddings_hps(outputs)
            actual_vec = [float(val) for val in cls_emb_fp32[0].detach().cpu().tolist()]
            expected_vec = [float(val) for val in sample["expected_embedding"]]

            cos_sim, max_abs_err, rmse = compute_parity_metrics_stdlib(expected_vec, actual_vec)
            if cos_sim < min_cos:
                min_cos = cos_sim
            sum_cos += cos_sim
            if max_abs_err > global_max_abs:
                global_max_abs = max_abs_err

            per_sample_records.append(
                {
                    "id": sample_id,
                    "lang": lang,
                    "seq_len": len(sample["input_ids"]),
                    "cosine_similarity": cos_sim,
                    "max_abs_error": max_abs_err,
                    "rmse": rmse,
                }
            )

    mean_cos = sum_cos / float(len(golden_samples))
    if min_cos < min_cosine_similarity:
        raise ValueError(
            f"Reloaded HF safetensors parity check failed (Fail-Loud): "
            f"min_cosine_similarity={min_cos:.6f} < required {min_cosine_similarity:.6f}"
        )

    return {
        "reloaded_model_class": reloaded_class_name,
        "reloaded_parameter_dtype": reloaded_dtype_str,
        "trust_remote_code": False,
        "num_samples": len(golden_samples),
        "num_unique_languages": len(unique_langs),
        "min_required_cosine_similarity": min_cosine_similarity,
        "min_cosine_similarity": min_cos,
        "mean_cosine_similarity": mean_cos,
        "max_abs_error": global_max_abs,
        "all_passed": True,
        "per_sample": per_sample_records,
    }


def stage_potato_rag_release(
    staging_dir: str | Path,
    *,
    checkpoint_path: str | Path,
    source_gguf_path: str | Path,
    gguf_export_report_path: str | Path,
    golden_vectors_path: str | Path,
    model_card_template_path: str | Path = "docs/model_card_potato_rag.md",
    license_path: str | Path = "LICENSE",
    config_path: str | Path = "configs/phase2_multilingual.toml",
    config: Phase0Config | Phase1Config | None = None,
    hf_repo_id: str = "YOUR_HF_USERNAME/potato-rag",
    github_repo_url: str = DEFAULT_GITHUB_REPO_URL,
    target_gguf_filename: str = DEFAULT_RELEASE_GGUF_FILENAME,
    expected_gguf_sha256: str | None = None,
    min_parity_cosine: float = MIN_RELEASE_PARITY_COSINE_DEFAULT,
    expected_golden_samples: int | None = 24,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """`potato-rag` v1.0 HF `safetensors` + `sentence-transformers` + GGUF v3 배포 디렉터리를 구축하고 패리티를 검증한다."""
    started = time.perf_counter()
    if min_parity_cosine <= 0.0 or min_parity_cosine > 1.0:
        raise ValueError(f"min_parity_cosine must be in (0.0, 1.0], got {min_parity_cosine}")

    cleaned_gguf_name = _require_non_empty_text(target_gguf_filename, "target_gguf_filename")
    if Path(cleaned_gguf_name).name != cleaned_gguf_name or not cleaned_gguf_name.endswith(".gguf"):
        raise ValueError(
            f"target_gguf_filename must be a plain '*.gguf' filename, got {target_gguf_filename!r}"
        )

    resolved_cfg = load_phase2_config(config_path) if config is None else config
    hidden_size = int(resolved_cfg.model.hidden_dim)

    # 1. Pre-flight stdlib verification (template, LICENSE, GGUF SHA256, golden vectors, checkpoint path)
    resolved_template = Path(model_card_template_path)
    if not resolved_template.is_file():
        raise FileNotFoundError(f"Model card template not found: {resolved_template}")
    template_text = resolved_template.read_text(encoding="utf-8")
    missing_placeholders = [
        token for token in REQUIRED_MODEL_CARD_PLACEHOLDERS if token not in template_text
    ]
    if missing_placeholders:
        raise ValueError(
            f"Model card template {resolved_template} is missing required placeholder(s): "
            f"{missing_placeholders}"
        )

    resolved_license = Path(license_path)
    if not resolved_license.is_file():
        raise FileNotFoundError(f"LICENSE file not found: {resolved_license}")
    license_text = resolved_license.read_text(encoding="utf-8")
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        raise ValueError(f"LICENSE at {resolved_license} does not contain Apache License 2.0 text")

    gguf_check = verify_gguf_artifact_integrity(
        source_gguf_path,
        export_report_path=gguf_export_report_path,
        expected_sha256=expected_gguf_sha256,
    )
    rendered_readme = render_model_card(
        template_text=template_text,
        hf_repo_id=hf_repo_id,
        github_repo_url=github_repo_url,
        gguf_filename=cleaned_gguf_name,
        gguf_sha256=str(gguf_check["sha256"]),
        gguf_size_mib=float(gguf_check["file_size_mib"]),
    )
    st_metadata = build_sentence_transformers_metadata(hidden_size=hidden_size)

    resolved_golden = Path(golden_vectors_path)
    if not resolved_golden.is_file():
        raise FileNotFoundError(f"Golden parity vectors file not found: {resolved_golden}")
    golden_payload = json.loads(resolved_golden.read_text(encoding="utf-8"))
    validated_golden_samples = validate_golden_parity_bundle_stdlib(
        golden_payload,
        hidden_size=hidden_size,
        expected_samples=expected_golden_samples,
    )

    resolved_ckpt = Path(checkpoint_path)
    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"Phase 2 merged checkpoint not found: {resolved_ckpt}")

    # 2. Lazy ML imports & transformers >= 5.18 native GteModel check
    import torch
    import transformers  # type: ignore[import-not-found]
    from dq_embedder.checkpoint import load_checkpoint_for_resume
    from dq_embedder.student_qat import (
        load_gte_student_backbone,
        load_gte_student_tokenizer,
    )

    parsed_tf_ver = parse_semver_prefix(transformers.__version__)
    if parsed_tf_ver < GTE_NATIVE_MIN_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"Native GteModel export requires transformers >= 5.18.0, "
            f"got transformers=={transformers.__version__}"
        )

    master_state = load_checkpoint_for_resume(resolved_ckpt)
    native_model = load_gte_student_backbone(
        resolved_cfg.model.student_name,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code_override=False,
        allow_legacy_remote_code=False,
        should_strip_unused_pooler=True,
        device="cpu",
        hf_token=hf_token,
    )
    tokenizer = load_gte_student_tokenizer(
        resolved_cfg.model.student_name,
        trust_remote_code_override=False,
        allow_legacy_remote_code=False,
        hf_token=hf_token,
    )

    discretized_sd = discretize_master_state_weights(
        master_state,
        config=resolved_cfg,
        reference_state_dict=native_model.state_dict(),
    )
    native_model.load_state_dict(discretized_sd, strict=True)
    if hasattr(native_model, "config") and getattr(native_model.config, "auto_map", None) is not None:
        delattr(native_model.config, "auto_map")
    native_model = native_model.to(dtype=torch.float16)
    native_model.eval()

    # 3. Stage HF model.safetensors, config.json, tokenizer, sentence-transformers configs, GGUF, docs
    resolved_staging = Path(staging_dir)
    resolved_staging.mkdir(parents=True, exist_ok=True)

    save_sig = inspect.signature(native_model.save_pretrained)
    has_save_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in save_sig.parameters.values()
    )
    if "safe_serialization" in save_sig.parameters or has_save_var_kw:
        native_model.save_pretrained(str(resolved_staging), safe_serialization=True)
    else:
        native_model.save_pretrained(str(resolved_staging))
    tokenizer.save_pretrained(str(resolved_staging))

    safetensors_file = resolved_staging / "model.safetensors"
    if not safetensors_file.is_file():
        raise RuntimeError(
            f"Expected model.safetensors was not created in staging directory: {resolved_staging}"
        )

    for rel_json_path, json_payload in st_metadata.items():
        write_json_atomic_stdlib(json_payload, resolved_staging / rel_json_path)

    staged_gguf_path = resolved_staging / cleaned_gguf_name
    copy_file_atomic_streaming(source_gguf_path, staged_gguf_path)
    staged_gguf_sha256 = compute_file_sha256(staged_gguf_path)
    if staged_gguf_sha256 != gguf_check["sha256"]:
        raise RuntimeError(
            f"Staged GGUF SHA256 mismatch after copy: {staged_gguf_sha256} != {gguf_check['sha256']}"
        )

    copy_file_atomic_streaming(
        gguf_export_report_path, resolved_staging / "gguf_export_report.json"
    )
    copy_file_atomic_streaming(
        golden_vectors_path, resolved_staging / "parity_golden_vectors.json"
    )
    write_text_atomic_stdlib(rendered_readme, resolved_staging / "README.md")
    write_text_atomic_stdlib(license_text, resolved_staging / "LICENSE")

    forbidden_pt_files = [
        p.name for p in resolved_staging.rglob("*") if p.is_file() and p.suffix in {".pt", ".bin"}
    ]
    if forbidden_pt_files:
        raise RuntimeError(
            f"Unexpected raw PyTorch binary file(s) present in release staging directory: "
            f"{forbidden_pt_files}"
        )

    # 4. Reload from staging_dir with trust_remote_code=False and enforce >= 0.999 cosine parity
    del native_model
    del discretized_sd
    del master_state

    parity_summary = verify_reloaded_hf_model_parity(
        resolved_staging,
        validated_golden_samples,
        min_cosine_similarity=min_parity_cosine,
    )

    manifest_path = resolved_staging / "release_manifest.json"
    staged_entries: list[dict[str, Any]] = []
    total_staged_bytes = 0
    for file_path in sorted(resolved_staging.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.startswith(".") or file_path.resolve() == manifest_path.resolve():
            continue
        rel_name = file_path.relative_to(resolved_staging).as_posix()
        size_bytes = file_path.stat().st_size
        total_staged_bytes += size_bytes
        staged_entries.append(
            {
                "path": rel_name,
                "size_bytes": size_bytes,
                "size_mib": round(float(size_bytes) / float(1024 * 1024), 4),
                "sha256": compute_file_sha256(file_path),
            }
        )

    elapsed_sec = time.perf_counter() - started
    manifest_payload: dict[str, Any] = {
        "schema_version": RELEASE_MANIFEST_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hf_repo_id": _require_non_empty_text(hf_repo_id, "hf_repo_id"),
        "github_repo_url": _require_non_empty_text(github_repo_url, "github_repo_url"),
        "base_model": resolved_cfg.model.student_name,
        "staging_dir": str(resolved_staging),
        "source_checkpoint_path": str(resolved_ckpt),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "gguf": {
            "filename": cleaned_gguf_name,
            "size_bytes": gguf_check["file_size_bytes"],
            "size_mib": gguf_check["file_size_mib"],
            "sha256": staged_gguf_sha256,
            "gguf_version": gguf_check["gguf_version"],
            "tensor_count": gguf_check["tensor_count"],
        },
        "hf_safetensors_reload_parity": parity_summary,
        "total_staged_files": len(staged_entries),
        "total_staged_size_bytes": total_staged_bytes,
        "total_staged_size_mib": round(float(total_staged_bytes) / float(1024 * 1024), 4),
        "elapsed_sec": round(elapsed_sec, 4),
        "staged_files": staged_entries,
    }
    write_json_atomic_stdlib(manifest_payload, manifest_path)
    manifest_payload["manifest_path"] = str(manifest_path)
    return manifest_payload
