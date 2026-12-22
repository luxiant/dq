"""TOML 기반 Phase 0 / Phase 1 설정 로더 및 도메인 불변식 검증기 (표준 라이브러리 전용).

`dict.get(key, DEFAULT)`로 누락·오타 설정 키를 조용히 덮으면 장시간 GPU 학습 후반까지
잘못된 하이퍼파라미터가 숨어들기 때문에, 모든 섹션과 키는 정확한 스키마 일치 여부를
검사하고 위반 시 즉시 `ValueError`를 발생시킨다 (Fail-Loud).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import tomllib

SUBBLOCK_SIZE_DEFAULT: int = 32
SUPERBLOCK_SIZE_DEFAULT: int = 256
TOP_K_CANDIDATES_MAX: int = 16

ALLOWED_DATASETS: frozenset[str] = frozenset({"miracl"})
ALLOWED_MIRACL_SPLITS: frozenset[str] = frozenset({"train", "dev", "test-a", "test-b"})
VALID_QUANT_SCHEMES: frozenset[str] = frozenset({"FP32", "Q4_K", "Q3_K", "Q2_K"})
VALID_AMP_DTYPES: frozenset[str] = frozenset({"fp16", "bf16", "fp32"})
VALID_ATTN_IMPLEMENTATIONS: frozenset[str] = frozenset({"sdpa", "eager", "flash_attention_2"})

_PHASE0_TOP_SECTIONS: frozenset[str] = frozenset({
    "model",
    "quantization",
    "loss",
    "data",
    "training",
    "paths",
})
_PHASE1_EXTRA_SECTIONS: frozenset[str] = frozenset({
    "storage",
    "miracl_prep",
    "runtime",
    "teacher_extract",
})
_PHASE1_TOP_SECTIONS: frozenset[str] = _PHASE0_TOP_SECTIONS | _PHASE1_EXTRA_SECTIONS


def is_allowed_dataset(dataset_name: str) -> bool:
    """`formal/DqEmbedder/Config.lean`의 `isAllowedDataset` 계약과 동일하게 `miracl`만 허용한다."""
    return dataset_name in ALLOWED_DATASETS


def is_superblock_aligned(dim: int, superblock_size: int = SUPERBLOCK_SIZE_DEFAULT) -> bool:
    """양자화 차원이 양수이며 256원소 슈퍼블록 크기로 나누어떨어지는지 판정한다."""
    if isinstance(dim, bool) or isinstance(superblock_size, bool):
        return False
    return dim > 0 and superblock_size > 0 and (dim % superblock_size == 0)


def validate_superblock_dim(
    dim: int,
    field_name: str,
    *,
    superblock_size: int = SUPERBLOCK_SIZE_DEFAULT,
    subblock_size: int = SUBBLOCK_SIZE_DEFAULT,
) -> None:
    """32원소 서브블록 스케일과 256원소 슈퍼블록 정렬 불변식(D-003)을 강제한다."""
    if isinstance(subblock_size, bool) or subblock_size != SUBBLOCK_SIZE_DEFAULT:
        raise ValueError(
            f"subblock_size must equal {SUBBLOCK_SIZE_DEFAULT}, got {subblock_size!r}"
        )
    if isinstance(superblock_size, bool) or superblock_size != SUPERBLOCK_SIZE_DEFAULT:
        raise ValueError(
            f"superblock_size must equal {SUPERBLOCK_SIZE_DEFAULT}, got {superblock_size!r}"
        )
    if superblock_size % subblock_size != 0:
        raise ValueError(
            f"superblock_size ({superblock_size}) must be divisible by subblock_size ({subblock_size})"
        )
    if not is_superblock_aligned(dim, superblock_size):
        raise ValueError(
            f"{field_name} ({dim}) must be a positive multiple of superblock_size ({superblock_size})"
        )


def _require_exact_keys(
    raw_section: Mapping[str, object],
    expected_keys: frozenset[str],
    section_label: str,
) -> None:
    """누락 키와 미지 키를 동시에 차단해 조용한 기본값 대체를 원천 방지한다."""
    present_keys = frozenset(raw_section.keys())
    missing_keys = sorted(expected_keys - present_keys)
    if missing_keys:
        raise ValueError(f"Missing required keys in {section_label}: {missing_keys}")
    unknown_keys = sorted(present_keys - expected_keys)
    if unknown_keys:
        raise ValueError(f"Unknown configuration keys in {section_label}: {unknown_keys}")


def _require_mapping(raw_value: object, section_label: str) -> Mapping[str, object]:
    if not isinstance(raw_value, Mapping):
        raise ValueError(f"Section {section_label} must be a TOML table, got {type(raw_value).__name__}")
    return raw_value


def _require_str(section: Mapping[str, object], key: str, section_label: str) -> str:
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{section_label}.{key} must be a non-empty string, got {value!r}")
    return value


def _require_int(section: Mapping[str, object], key: str, section_label: str) -> int:
    value = section[key]
    # Python에서 bool은 int의 서브클래스이므로 명시적으로 배제한다.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{section_label}.{key} must be an integer, got {value!r}")
    return value


def _require_float(section: Mapping[str, object], key: str, section_label: str) -> float:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{section_label}.{key} must be a float, got {value!r}")
    return float(value)


def _require_bool(section: Mapping[str, object], key: str, section_label: str) -> bool:
    value = section[key]
    if not isinstance(value, bool):
        raise ValueError(f"{section_label}.{key} must be a boolean, got {value!r}")
    return value


def _require_str_tuple(
    section: Mapping[str, object],
    key: str,
    section_label: str,
) -> tuple[str, ...]:
    value = section[key]
    if not isinstance(value, list) or not value:
        raise ValueError(f"{section_label}.{key} must be a non-empty list of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{section_label}.{key} contains invalid string entry: {item!r}")
        items.append(item)
    return tuple(items)


def _require_float_triple(
    section: Mapping[str, object],
    key: str,
    section_label: str,
) -> tuple[float, float, float]:
    value = section[key]
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{section_label}.{key} must be a list of exactly 3 floats, got {value!r}")
    parsed: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{section_label}.{key} contains non-float entry: {item!r}")
        parsed.append(float(item))
    return (parsed[0], parsed[1], parsed[2])


@dataclass(frozen=True)
class ModelConfig:
    student_name: str
    teacher_dense_name: str
    teacher_hybrid_name: str
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    pooling_mode: str


@dataclass(frozen=True)
class QuantizationConfig:
    subblock_size: int
    superblock_size: int
    early_layer_cutoff: int
    embedding_scheme: str
    early_linear_scheme: str
    attention_scheme: str
    late_ffn_scheme: str
    norm_scheme: str
    initial_lsq_step: float
    initial_seq_alpha: float


@dataclass(frozen=True)
class LossConfig:
    teacher_qwen_weight: float
    teacher_bge_weight: float
    minmax_eps: float
    tau_kd: float
    tau_student: float
    false_negative_margin: float
    weight_sd_kl: float
    weight_masked_infonce: float
    weight_gor: float


@dataclass(frozen=True)
class DataConfig:
    dataset_name: str
    languages: tuple[str, ...]
    multinomial_alpha: float
    batch_size: int
    top_k_candidates: int
    num_shards: int
    shard_max_records: int
    stream_buffer_size: int
    max_corrupt_row_ratio: float


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    learning_rate_stage1: float
    learning_rate_stage2: float
    weight_decay_stage1: float
    weight_decay_stage2: float
    max_grad_norm: float
    dry_run_steps: int
    checkpoint_interval_steps: int


@dataclass(frozen=True)
class PathsConfig:
    prepared_dir: str
    shards_dir: str
    checkpoints_dir: str
    tmp_dir: str


@dataclass(frozen=True)
class StorageConfig:
    drive_root: str
    logs_dir: str
    manifest_filename: str


@dataclass(frozen=True)
class MiraclPrepConfig:
    queries_repo_id: str
    corpus_repo_id: str
    splits: tuple[str, ...]
    download_max_retries: int
    retry_initial_backoff_sec: float
    max_missing_doc_ratio: float
    cleanup_raw_corpus_after_filter: bool


@dataclass(frozen=True)
class RuntimeConfig:
    amp_dtype: str
    prefer_gpu: str
    fallback_gpu: str
    should_keep_fp32_master_and_hps: bool
    bge_m3_dense_weight: float
    bge_m3_sparse_weight: float
    bge_m3_colbert_weight: float


@dataclass(frozen=True)
class TeacherExtractConfig:
    extract_split: str
    qwen_model_id: str
    bge_model_id: str
    qwen_query_instruction: str
    bge_mode_weights: tuple[float, float, float]
    max_seq_length: int
    bge_batch_size: int
    qwen_batch_size: int
    shard_size: int
    dry_run_max_queries: int
    attn_implementation: str
    extract_manifest_filename: str
    dry_run_report_filename: str


@dataclass(frozen=True)
class Phase0Config:
    model: ModelConfig
    quantization: QuantizationConfig
    loss: LossConfig
    data: DataConfig
    training: TrainingConfig
    paths: PathsConfig


@dataclass(frozen=True)
class Phase1Config(Phase0Config):
    storage: StorageConfig
    miracl_prep: MiraclPrepConfig
    runtime: RuntimeConfig
    teacher_extract: TeacherExtractConfig


def _parse_model_section(raw_section: Mapping[str, object]) -> ModelConfig:
    expected = frozenset({
        "student_name",
        "teacher_dense_name",
        "teacher_hybrid_name",
        "num_layers",
        "hidden_dim",
        "ffn_dim",
        "pooling_mode",
    })
    _require_exact_keys(raw_section, expected, "[model]")
    config = ModelConfig(
        student_name=_require_str(raw_section, "student_name", "[model]"),
        teacher_dense_name=_require_str(raw_section, "teacher_dense_name", "[model]"),
        teacher_hybrid_name=_require_str(raw_section, "teacher_hybrid_name", "[model]"),
        num_layers=_require_int(raw_section, "num_layers", "[model]"),
        hidden_dim=_require_int(raw_section, "hidden_dim", "[model]"),
        ffn_dim=_require_int(raw_section, "ffn_dim", "[model]"),
        pooling_mode=_require_str(raw_section, "pooling_mode", "[model]"),
    )
    if config.num_layers <= 0:
        raise ValueError(f"[model].num_layers must be positive, got {config.num_layers}")
    if config.pooling_mode != "cls":
        raise ValueError(f"[model].pooling_mode must be 'cls' per D-001, got {config.pooling_mode!r}")
    return config


def _parse_quantization_section(raw_section: Mapping[str, object]) -> QuantizationConfig:
    expected = frozenset({
        "subblock_size",
        "superblock_size",
        "early_layer_cutoff",
        "embedding_scheme",
        "early_linear_scheme",
        "attention_scheme",
        "late_ffn_scheme",
        "norm_scheme",
        "initial_lsq_step",
        "initial_seq_alpha",
    })
    _require_exact_keys(raw_section, expected, "[quantization]")
    config = QuantizationConfig(
        subblock_size=_require_int(raw_section, "subblock_size", "[quantization]"),
        superblock_size=_require_int(raw_section, "superblock_size", "[quantization]"),
        early_layer_cutoff=_require_int(raw_section, "early_layer_cutoff", "[quantization]"),
        embedding_scheme=_require_str(raw_section, "embedding_scheme", "[quantization]"),
        early_linear_scheme=_require_str(raw_section, "early_linear_scheme", "[quantization]"),
        attention_scheme=_require_str(raw_section, "attention_scheme", "[quantization]"),
        late_ffn_scheme=_require_str(raw_section, "late_ffn_scheme", "[quantization]"),
        norm_scheme=_require_str(raw_section, "norm_scheme", "[quantization]"),
        initial_lsq_step=_require_float(raw_section, "initial_lsq_step", "[quantization]"),
        initial_seq_alpha=_require_float(raw_section, "initial_seq_alpha", "[quantization]"),
    )
    for scheme_name, scheme_val in (
        ("embedding_scheme", config.embedding_scheme),
        ("early_linear_scheme", config.early_linear_scheme),
        ("attention_scheme", config.attention_scheme),
        ("late_ffn_scheme", config.late_ffn_scheme),
        ("norm_scheme", config.norm_scheme),
    ):
        if scheme_val not in VALID_QUANT_SCHEMES:
            raise ValueError(f"[quantization].{scheme_name} invalid scheme: {scheme_val!r}")
    if config.norm_scheme != "FP32":
        raise ValueError(
            f"[quantization].norm_scheme must always be 'FP32' per D-003, got {config.norm_scheme!r}"
        )
    if config.embedding_scheme not in {"Q4_K", "Q3_K"}:
        raise ValueError(
            f"[quantization].embedding_scheme must be 'Q4_K' or 'Q3_K', got {config.embedding_scheme!r}"
        )
    if config.early_linear_scheme != "Q4_K" or config.attention_scheme != "Q4_K":
        raise ValueError("early_linear_scheme and attention_scheme must be 'Q4_K' per D-003")
    if config.late_ffn_scheme not in {"Q3_K", "Q2_K"}:
        raise ValueError(
            f"[quantization].late_ffn_scheme must be 'Q3_K' or 'Q2_K', got {config.late_ffn_scheme!r}"
        )
    if config.early_layer_cutoff < 0:
        raise ValueError("[quantization].early_layer_cutoff must be non-negative")
    if config.initial_lsq_step <= 0.0 or config.initial_seq_alpha <= 0.0:
        raise ValueError("initial_lsq_step and initial_seq_alpha must be strictly positive")
    return config


def _parse_loss_section(raw_section: Mapping[str, object]) -> LossConfig:
    expected = frozenset({
        "teacher_qwen_weight",
        "teacher_bge_weight",
        "minmax_eps",
        "tau_kd",
        "tau_student",
        "false_negative_margin",
        "weight_sd_kl",
        "weight_masked_infonce",
        "weight_gor",
    })
    _require_exact_keys(raw_section, expected, "[loss]")
    config = LossConfig(
        teacher_qwen_weight=_require_float(raw_section, "teacher_qwen_weight", "[loss]"),
        teacher_bge_weight=_require_float(raw_section, "teacher_bge_weight", "[loss]"),
        minmax_eps=_require_float(raw_section, "minmax_eps", "[loss]"),
        tau_kd=_require_float(raw_section, "tau_kd", "[loss]"),
        tau_student=_require_float(raw_section, "tau_student", "[loss]"),
        false_negative_margin=_require_float(raw_section, "false_negative_margin", "[loss]"),
        weight_sd_kl=_require_float(raw_section, "weight_sd_kl", "[loss]"),
        weight_masked_infonce=_require_float(raw_section, "weight_masked_infonce", "[loss]"),
        weight_gor=_require_float(raw_section, "weight_gor", "[loss]"),
    )
    if config.teacher_qwen_weight < 0.0 or config.teacher_bge_weight < 0.0:
        raise ValueError("Teacher combination weights must be non-negative")
    if (config.teacher_qwen_weight + config.teacher_bge_weight) <= 0.0:
        raise ValueError("Sum of teacher weights must be positive")
    if config.minmax_eps <= 0.0:
        raise ValueError("[loss].minmax_eps must be positive")
    if config.tau_kd <= 0.0 or config.tau_student <= 0.0:
        raise ValueError("Distillation temperatures tau_kd and tau_student must be positive")
    if config.false_negative_margin < 0.0:
        raise ValueError("[loss].false_negative_margin must be non-negative")
    if config.weight_sd_kl < 0.0 or config.weight_masked_infonce < 0.0 or config.weight_gor < 0.0:
        raise ValueError("Distillation term weights must be non-negative")
    return config


def _parse_data_section(raw_section: Mapping[str, object]) -> DataConfig:
    expected = frozenset({
        "dataset_name",
        "languages",
        "multinomial_alpha",
        "batch_size",
        "top_k_candidates",
        "num_shards",
        "shard_max_records",
        "stream_buffer_size",
        "max_corrupt_row_ratio",
    })
    _require_exact_keys(raw_section, expected, "[data]")
    config = DataConfig(
        dataset_name=_require_str(raw_section, "dataset_name", "[data]"),
        languages=_require_str_tuple(raw_section, "languages", "[data]"),
        multinomial_alpha=_require_float(raw_section, "multinomial_alpha", "[data]"),
        batch_size=_require_int(raw_section, "batch_size", "[data]"),
        top_k_candidates=_require_int(raw_section, "top_k_candidates", "[data]"),
        num_shards=_require_int(raw_section, "num_shards", "[data]"),
        shard_max_records=_require_int(raw_section, "shard_max_records", "[data]"),
        stream_buffer_size=_require_int(raw_section, "stream_buffer_size", "[data]"),
        max_corrupt_row_ratio=_require_float(raw_section, "max_corrupt_row_ratio", "[data]"),
    )
    if not is_allowed_dataset(config.dataset_name):
        raise ValueError(
            f"Disallowed dataset {config.dataset_name!r}: Phase 0 only permits 'miracl' (D-005)"
        )
    if len(set(config.languages)) != len(config.languages):
        raise ValueError("[data].languages must not contain duplicate language codes")
    if config.multinomial_alpha <= 0.0:
        raise ValueError("[data].multinomial_alpha must be positive")
    if config.batch_size <= 0:
        raise ValueError("[data].batch_size must be positive")
    if config.top_k_candidates <= 0 or config.top_k_candidates > TOP_K_CANDIDATES_MAX:
        raise ValueError(
            f"[data].top_k_candidates must be in 1..{TOP_K_CANDIDATES_MAX}, got {config.top_k_candidates}"
        )
    if config.num_shards <= 0 or config.shard_max_records <= 0 or config.stream_buffer_size <= 0:
        raise ValueError("num_shards, shard_max_records, and stream_buffer_size must be positive")
    if config.max_corrupt_row_ratio < 0.0 or config.max_corrupt_row_ratio >= 1.0:
        raise ValueError("[data].max_corrupt_row_ratio must be in [0.0, 1.0)")
    return config


def _parse_training_section(raw_section: Mapping[str, object]) -> TrainingConfig:
    expected = frozenset({
        "seed",
        "learning_rate_stage1",
        "learning_rate_stage2",
        "weight_decay_stage1",
        "weight_decay_stage2",
        "max_grad_norm",
        "dry_run_steps",
        "checkpoint_interval_steps",
    })
    _require_exact_keys(raw_section, expected, "[training]")
    config = TrainingConfig(
        seed=_require_int(raw_section, "seed", "[training]"),
        learning_rate_stage1=_require_float(raw_section, "learning_rate_stage1", "[training]"),
        learning_rate_stage2=_require_float(raw_section, "learning_rate_stage2", "[training]"),
        weight_decay_stage1=_require_float(raw_section, "weight_decay_stage1", "[training]"),
        weight_decay_stage2=_require_float(raw_section, "weight_decay_stage2", "[training]"),
        max_grad_norm=_require_float(raw_section, "max_grad_norm", "[training]"),
        dry_run_steps=_require_int(raw_section, "dry_run_steps", "[training]"),
        checkpoint_interval_steps=_require_int(raw_section, "checkpoint_interval_steps", "[training]"),
    )
    if config.learning_rate_stage1 <= 0.0 or config.learning_rate_stage2 <= 0.0:
        raise ValueError("Learning rates must be strictly positive")
    if config.weight_decay_stage1 < 0.0 or config.weight_decay_stage2 < 0.0:
        raise ValueError("Weight decay values must be non-negative")
    if config.max_grad_norm <= 0.0:
        raise ValueError("[training].max_grad_norm must be positive")
    if config.dry_run_steps <= 0 or config.checkpoint_interval_steps <= 0:
        raise ValueError("dry_run_steps and checkpoint_interval_steps must be positive")
    return config


def _parse_paths_section(raw_section: Mapping[str, object]) -> PathsConfig:
    expected = frozenset({"prepared_dir", "shards_dir", "checkpoints_dir", "tmp_dir"})
    _require_exact_keys(raw_section, expected, "[paths]")
    return PathsConfig(
        prepared_dir=_require_str(raw_section, "prepared_dir", "[paths]"),
        shards_dir=_require_str(raw_section, "shards_dir", "[paths]"),
        checkpoints_dir=_require_str(raw_section, "checkpoints_dir", "[paths]"),
        tmp_dir=_require_str(raw_section, "tmp_dir", "[paths]"),
    )


def _validate_json_basename(filename: str, field_label: str) -> None:
    if "/" in filename or "\\" in filename:
        raise ValueError(
            f"{field_label} must be a basename without path separators, got {filename!r}"
        )
    if not filename.endswith(".json"):
        raise ValueError(f"{field_label} must end with '.json', got {filename!r}")


def _parse_storage_section(raw_section: Mapping[str, object]) -> StorageConfig:
    expected = frozenset({"drive_root", "logs_dir", "manifest_filename"})
    _require_exact_keys(raw_section, expected, "[storage]")
    config = StorageConfig(
        drive_root=_require_str(raw_section, "drive_root", "[storage]"),
        logs_dir=_require_str(raw_section, "logs_dir", "[storage]"),
        manifest_filename=_require_str(raw_section, "manifest_filename", "[storage]"),
    )
    _validate_json_basename(config.manifest_filename, "[storage].manifest_filename")
    return config


def _parse_miracl_prep_section(raw_section: Mapping[str, object]) -> MiraclPrepConfig:
    expected = frozenset({
        "queries_repo_id",
        "corpus_repo_id",
        "splits",
        "download_max_retries",
        "retry_initial_backoff_sec",
        "max_missing_doc_ratio",
        "cleanup_raw_corpus_after_filter",
    })
    _require_exact_keys(raw_section, expected, "[miracl_prep]")
    config = MiraclPrepConfig(
        queries_repo_id=_require_str(raw_section, "queries_repo_id", "[miracl_prep]"),
        corpus_repo_id=_require_str(raw_section, "corpus_repo_id", "[miracl_prep]"),
        splits=_require_str_tuple(raw_section, "splits", "[miracl_prep]"),
        download_max_retries=_require_int(raw_section, "download_max_retries", "[miracl_prep]"),
        retry_initial_backoff_sec=_require_float(
            raw_section, "retry_initial_backoff_sec", "[miracl_prep]"
        ),
        max_missing_doc_ratio=_require_float(
            raw_section, "max_missing_doc_ratio", "[miracl_prep]"
        ),
        cleanup_raw_corpus_after_filter=_require_bool(
            raw_section, "cleanup_raw_corpus_after_filter", "[miracl_prep]"
        ),
    )
    if "miracl" not in config.queries_repo_id.lower() or "miracl" not in config.corpus_repo_id.lower():
        raise ValueError(
            "queries_repo_id and corpus_repo_id must belong to the MIRACL dataset whitelist (D-005)"
        )
    if len(set(config.splits)) != len(config.splits):
        raise ValueError("[miracl_prep].splits must not contain duplicate split names")
    invalid_splits = [split for split in config.splits if split not in ALLOWED_MIRACL_SPLITS]
    if invalid_splits:
        raise ValueError(
            f"[miracl_prep].splits contains unsupported splits {invalid_splits}; "
            f"allowed: {sorted(ALLOWED_MIRACL_SPLITS)}"
        )
    if config.download_max_retries < 0:
        raise ValueError("[miracl_prep].download_max_retries must be non-negative")
    if config.retry_initial_backoff_sec < 0.0:
        raise ValueError("[miracl_prep].retry_initial_backoff_sec must be non-negative")
    if config.max_missing_doc_ratio < 0.0 or config.max_missing_doc_ratio >= 1.0:
        raise ValueError("[miracl_prep].max_missing_doc_ratio must be in [0.0, 1.0)")
    return config


def _parse_runtime_section(raw_section: Mapping[str, object]) -> RuntimeConfig:
    expected = frozenset({
        "amp_dtype",
        "prefer_gpu",
        "fallback_gpu",
        "should_keep_fp32_master_and_hps",
        "bge_m3_dense_weight",
        "bge_m3_sparse_weight",
        "bge_m3_colbert_weight",
    })
    _require_exact_keys(raw_section, expected, "[runtime]")
    config = RuntimeConfig(
        amp_dtype=_require_str(raw_section, "amp_dtype", "[runtime]"),
        prefer_gpu=_require_str(raw_section, "prefer_gpu", "[runtime]"),
        fallback_gpu=_require_str(raw_section, "fallback_gpu", "[runtime]"),
        should_keep_fp32_master_and_hps=_require_bool(
            raw_section, "should_keep_fp32_master_and_hps", "[runtime]"
        ),
        bge_m3_dense_weight=_require_float(raw_section, "bge_m3_dense_weight", "[runtime]"),
        bge_m3_sparse_weight=_require_float(raw_section, "bge_m3_sparse_weight", "[runtime]"),
        bge_m3_colbert_weight=_require_float(raw_section, "bge_m3_colbert_weight", "[runtime]"),
    )
    if config.amp_dtype not in VALID_AMP_DTYPES:
        raise ValueError(
            f"[runtime].amp_dtype must be one of {sorted(VALID_AMP_DTYPES)}, got {config.amp_dtype!r}"
        )
    if not config.should_keep_fp32_master_and_hps:
        raise ValueError(
            "[runtime].should_keep_fp32_master_and_hps must be true per D-004 and D-008"
        )
    if (
        config.bge_m3_dense_weight < 0.0
        or config.bge_m3_sparse_weight < 0.0
        or config.bge_m3_colbert_weight < 0.0
    ):
        raise ValueError("BGE-M3 hybrid component weights must be non-negative")
    hybrid_weight_sum = (
        config.bge_m3_dense_weight + config.bge_m3_sparse_weight + config.bge_m3_colbert_weight
    )
    if abs(hybrid_weight_sum - 1.0) > 1.0e-6:
        raise ValueError(
            f"BGE-M3 hybrid weights must sum to 1.0 per D-008, got {hybrid_weight_sum:.6f}"
        )
    return config


def _parse_teacher_extract_section(raw_section: Mapping[str, object]) -> TeacherExtractConfig:
    expected = frozenset({
        "extract_split",
        "qwen_model_id",
        "bge_model_id",
        "qwen_query_instruction",
        "bge_mode_weights",
        "max_seq_length",
        "bge_batch_size",
        "qwen_batch_size",
        "shard_size",
        "dry_run_max_queries",
        "attn_implementation",
        "extract_manifest_filename",
        "dry_run_report_filename",
    })
    _require_exact_keys(raw_section, expected, "[teacher_extract]")
    config = TeacherExtractConfig(
        extract_split=_require_str(raw_section, "extract_split", "[teacher_extract]"),
        qwen_model_id=_require_str(raw_section, "qwen_model_id", "[teacher_extract]"),
        bge_model_id=_require_str(raw_section, "bge_model_id", "[teacher_extract]"),
        qwen_query_instruction=_require_str(
            raw_section, "qwen_query_instruction", "[teacher_extract]"
        ),
        bge_mode_weights=_require_float_triple(
            raw_section, "bge_mode_weights", "[teacher_extract]"
        ),
        max_seq_length=_require_int(raw_section, "max_seq_length", "[teacher_extract]"),
        bge_batch_size=_require_int(raw_section, "bge_batch_size", "[teacher_extract]"),
        qwen_batch_size=_require_int(raw_section, "qwen_batch_size", "[teacher_extract]"),
        shard_size=_require_int(raw_section, "shard_size", "[teacher_extract]"),
        dry_run_max_queries=_require_int(
            raw_section, "dry_run_max_queries", "[teacher_extract]"
        ),
        attn_implementation=_require_str(
            raw_section, "attn_implementation", "[teacher_extract]"
        ),
        extract_manifest_filename=_require_str(
            raw_section, "extract_manifest_filename", "[teacher_extract]"
        ),
        dry_run_report_filename=_require_str(
            raw_section, "dry_run_report_filename", "[teacher_extract]"
        ),
    )
    if config.extract_split != "train":
        raise ValueError(
            f"[teacher_extract].extract_split must be 'train' per D-009 (dev is evaluation-only), "
            f"got {config.extract_split!r}"
        )
    if any(weight < 0.0 for weight in config.bge_mode_weights):
        raise ValueError("[teacher_extract].bge_mode_weights must all be non-negative")
    mode_weight_sum = sum(config.bge_mode_weights)
    if abs(mode_weight_sum - 1.0) > 1.0e-6:
        raise ValueError(
            f"[teacher_extract].bge_mode_weights must sum to 1.0 per D-009, got {mode_weight_sum:.6f}"
        )
    if config.max_seq_length <= 0:
        raise ValueError("[teacher_extract].max_seq_length must be positive")
    if config.bge_batch_size <= 0 or config.qwen_batch_size <= 0:
        raise ValueError("bge_batch_size and qwen_batch_size must be strictly positive")
    if config.shard_size <= 0:
        raise ValueError("[teacher_extract].shard_size must be strictly positive")
    if config.dry_run_max_queries <= 0:
        raise ValueError("[teacher_extract].dry_run_max_queries must be strictly positive")
    if config.attn_implementation not in VALID_ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"[teacher_extract].attn_implementation must be one of "
            f"{sorted(VALID_ATTN_IMPLEMENTATIONS)}, got {config.attn_implementation!r}"
        )
    _validate_json_basename(
        config.extract_manifest_filename, "[teacher_extract].extract_manifest_filename"
    )
    _validate_json_basename(
        config.dry_run_report_filename, "[teacher_extract].dry_run_report_filename"
    )
    return config


def _parse_base_sections(raw_config: Mapping[str, object]) -> Phase0Config:
    model = _parse_model_section(_require_mapping(raw_config["model"], "[model]"))
    quantization = _parse_quantization_section(
        _require_mapping(raw_config["quantization"], "[quantization]")
    )
    loss = _parse_loss_section(_require_mapping(raw_config["loss"], "[loss]"))
    data = _parse_data_section(_require_mapping(raw_config["data"], "[data]"))
    training = _parse_training_section(_require_mapping(raw_config["training"], "[training]"))
    paths = _parse_paths_section(_require_mapping(raw_config["paths"], "[paths]"))

    validate_superblock_dim(
        model.hidden_dim,
        "[model].hidden_dim",
        superblock_size=quantization.superblock_size,
        subblock_size=quantization.subblock_size,
    )
    validate_superblock_dim(
        model.ffn_dim,
        "[model].ffn_dim",
        superblock_size=quantization.superblock_size,
        subblock_size=quantization.subblock_size,
    )
    if quantization.early_layer_cutoff > model.num_layers:
        raise ValueError(
            "[quantization].early_layer_cutoff cannot exceed [model].num_layers"
        )

    return Phase0Config(
        model=model,
        quantization=quantization,
        loss=loss,
        data=data,
        training=training,
        paths=paths,
    )


def parse_phase0_config(raw_config: Mapping[str, object]) -> Phase0Config:
    """파싱된 TOML 매핑 전체에 대해 Phase 0 키 완전성 및 D-001~D-006 도메인 제약을 검증한다."""
    _require_exact_keys(raw_config, _PHASE0_TOP_SECTIONS, "root")
    return _parse_base_sections(raw_config)


def parse_phase1_config(raw_config: Mapping[str, object]) -> Phase1Config:
    """Phase 0 기본 섹션과 Phase 1 확장 섹션(`[storage]`, `[miracl_prep]`, `[runtime]`, `[teacher_extract]`)을 모두 엄격 검증한다."""
    _require_exact_keys(raw_config, _PHASE1_TOP_SECTIONS, "root")
    base = _parse_base_sections(raw_config)
    storage = _parse_storage_section(_require_mapping(raw_config["storage"], "[storage]"))
    miracl_prep = _parse_miracl_prep_section(
        _require_mapping(raw_config["miracl_prep"], "[miracl_prep]")
    )
    runtime = _parse_runtime_section(_require_mapping(raw_config["runtime"], "[runtime]"))
    teacher_extract = _parse_teacher_extract_section(
        _require_mapping(raw_config["teacher_extract"], "[teacher_extract]")
    )

    if teacher_extract.qwen_model_id != base.model.teacher_dense_name:
        raise ValueError(
            f"[teacher_extract].qwen_model_id ({teacher_extract.qwen_model_id!r}) must match "
            f"[model].teacher_dense_name ({base.model.teacher_dense_name!r})"
        )
    if teacher_extract.bge_model_id != base.model.teacher_hybrid_name:
        raise ValueError(
            f"[teacher_extract].bge_model_id ({teacher_extract.bge_model_id!r}) must match "
            f"[model].teacher_hybrid_name ({base.model.teacher_hybrid_name!r})"
        )
    if teacher_extract.extract_split not in miracl_prep.splits:
        raise ValueError(
            f"[teacher_extract].extract_split ({teacher_extract.extract_split!r}) must be included "
            f"in [miracl_prep].splits ({list(miracl_prep.splits)})"
        )
    runtime_bge_weights = (
        runtime.bge_m3_dense_weight,
        runtime.bge_m3_sparse_weight,
        runtime.bge_m3_colbert_weight,
    )
    if any(
        abs(w_extract - w_runtime) > 1.0e-6
        for w_extract, w_runtime in zip(teacher_extract.bge_mode_weights, runtime_bge_weights)
    ):
        raise ValueError(
            f"[teacher_extract].bge_mode_weights ({list(teacher_extract.bge_mode_weights)}) must match "
            f"[runtime] BGE-M3 weights ({list(runtime_bge_weights)})"
        )

    return Phase1Config(
        model=base.model,
        quantization=base.quantization,
        loss=base.loss,
        data=base.data,
        training=base.training,
        paths=base.paths,
        storage=storage,
        miracl_prep=miracl_prep,
        runtime=runtime,
        teacher_extract=teacher_extract,
    )


def parse_config(raw_config: Mapping[str, object]) -> Phase0Config | Phase1Config:
    """Phase 0 및 Phase 1 TOML 매핑을 자동 판별하되 미지 섹션·누락 키는 Fail-Loud로 차단한다."""
    present_top_keys = frozenset(raw_config.keys())
    if present_top_keys & _PHASE1_EXTRA_SECTIONS:
        return parse_phase1_config(raw_config)
    return parse_phase0_config(raw_config)


def _read_toml_mapping(config_path: str | Path) -> dict[str, object]:
    resolved_path = Path(config_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")
    with resolved_path.open("rb") as stream:
        return tomllib.load(stream)


def load_phase0_config(config_path: str | Path) -> Phase0Config:
    """TOML 설정 파일을 읽어 검증된 `Phase0Config`를 반환한다."""
    return parse_phase0_config(_read_toml_mapping(config_path))


def load_phase1_config(config_path: str | Path) -> Phase1Config:
    """Phase 1 TOML 설정 파일을 읽어 검증된 `Phase1Config`를 반환한다."""
    return parse_phase1_config(_read_toml_mapping(config_path))


def load_config(config_path: str | Path) -> Phase0Config | Phase1Config:
    """`phase0_default.toml` 또는 `phase1_cjk.toml`을 읽어 엄격히 검증된 설정 객체를 반환한다."""
    return parse_config(_read_toml_mapping(config_path))
