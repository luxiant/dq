"""TOML 기반 Phase 0 설정 로더 및 도메인 불변식 검증기 (표준 라이브러리 전용).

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
VALID_QUANT_SCHEMES: frozenset[str] = frozenset({"FP32", "Q4_K", "Q3_K", "Q2_K"})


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
class Phase0Config:
    model: ModelConfig
    quantization: QuantizationConfig
    loss: LossConfig
    data: DataConfig
    training: TrainingConfig
    paths: PathsConfig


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


def parse_phase0_config(raw_config: Mapping[str, object]) -> Phase0Config:
    """파싱된 TOML 매핑 전체에 대해 키 완전성 및 D-001~D-006 도메인 제약을 검증한다."""
    expected_top_sections = frozenset({
        "model",
        "quantization",
        "loss",
        "data",
        "training",
        "paths",
    })
    _require_exact_keys(raw_config, expected_top_sections, "root")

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


def load_phase0_config(config_path: str | Path) -> Phase0Config:
    """TOML 설정 파일을 읽어 검증된 `Phase0Config`를 반환한다."""
    resolved_path = Path(config_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")
    with resolved_path.open("rb") as stream:
        raw_config = tomllib.load(stream)
    return parse_phase0_config(raw_config)
