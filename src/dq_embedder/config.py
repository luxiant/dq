"""TOML 기반 Phase 0 / Phase 1 설정 로더 및 도메인 불변식 검증기 (표준 라이브러리 전용).

`dict.get(key, DEFAULT)`로 누락·오타 설정 키를 조용히 덮으면 장시간 GPU 학습 후반까지
잘못된 하이퍼파라미터가 숨어들기 때문에, 모든 섹션과 키는 정확한 스키마 일치 여부를
검사하고 위반 시 즉시 `ValueError`를 발생시킨다 (Fail-Loud).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re
import tomllib

SUBBLOCK_SIZE_DEFAULT: int = 32
SUPERBLOCK_SIZE_DEFAULT: int = 256
TOP_K_CANDIDATES_MAX: int = 16

ALLOWED_DATASETS: frozenset[str] = frozenset({"miracl"})
ALLOWED_MIRACL_SPLITS: frozenset[str] = frozenset({"train", "dev", "test-a", "test-b"})
VALID_QUANT_SCHEMES: frozenset[str] = frozenset({"FP32", "Q4_K", "Q3_K", "Q2_K"})
VALID_AMP_DTYPES: frozenset[str] = frozenset({"fp16", "bf16", "fp32"})
VALID_ATTN_IMPLEMENTATIONS: frozenset[str] = frozenset({"sdpa", "eager", "flash_attention_2"})
VALID_EVAL_MODEL_LABELS: frozenset[str] = frozenset({
    "1_fp16_original",
    "2_ptq_step0_mse",
    "3_qat_final_epoch",
    "4_qat_merged_recalibrated",
})
DEFAULT_FULL_CORPUS_EVAL_LANGUAGES: tuple[str, ...] = ("ko",)
DEFAULT_FULL_CORPUS_EVAL_BATCH_SIZE: int = 256
DEFAULT_FULL_CORPUS_EVAL_MODELS: tuple[str, ...] = (
    "1_fp16_original",
    "4_qat_merged_recalibrated",
)
_CHECKPOINT_PREFIX_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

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
    *,
    optional_keys: frozenset[str] = frozenset(),
) -> None:
    """누락 키와 미지 키를 동시에 차단해 조용한 기본값 대체를 원천 방지한다."""
    present_keys = frozenset(raw_section.keys())
    missing_keys = sorted(expected_keys - present_keys)
    if missing_keys:
        raise ValueError(f"Missing required keys in {section_label}: {missing_keys}")
    allowed_keys = expected_keys | optional_keys
    unknown_keys = sorted(present_keys - allowed_keys)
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
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{section_label}.{key} must be finite, got {value!r}")
    return parsed


def _require_bool(section: Mapping[str, object], key: str, section_label: str) -> bool:
    value = section[key]
    if not isinstance(value, bool):
        raise ValueError(f"{section_label}.{key} must be a boolean, got {value!r}")
    return value


def _require_str_tuple(
    section: Mapping[str, object],
    key: str,
    section_label: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    value = section[key]
    if not isinstance(value, list) or (not value and not allow_empty):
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
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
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
    tokenizer_padding_side: str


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
    mse_init_grid_points: int
    mse_init_min_ratio: float
    mse_init_max_ratio: float
    scale_max_rel_step: float
    min_quant_scale: float


@dataclass(frozen=True)
class LossConfig:
    teacher_qwen_weight: float
    teacher_bge_weight: float
    zscore_eps: float
    tau_kd: float
    tau_nce: float
    false_negative_margin: float
    weight_sd_kl: float
    weight_mp_nce: float
    weight_quarto: float
    lambda_ad: float
    quarto_ref_length: float
    quarto_min_weight: float
    quarto_max_weight: float
    self_teacher_layer_index: int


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
    heldout_eval_languages: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    epochs: int
    micro_batch_size: int
    effective_batch_size: int
    warmup_ratio: float
    lr_linear: float
    lr_embedding: float
    lr_quant_scale: float
    lr_norm_bias: float
    wd_linear: float
    wd_embedding: float
    wd_quant_scale: float
    wd_norm_bias: float
    grad_scaler_init_scale: float
    grad_scaler_growth_interval: int
    use_gradient_checkpointing: bool
    gradient_checkpointing_use_reentrant: bool
    max_grad_norm: float
    dry_run_steps: int
    checkpoint_interval_steps: int
    save_every_steps: int = 100
    merge_last_k_epochs: int = 2
    eval_batch_size: int = 32
    dryrun_eval_queries: int = 100
    bootstrap_resamples: int = 1000
    student_max_seq_length: int = 512
    checkpoint_prefix: str = "phase1c"

    @property
    def dryrun_steps(self) -> int:
        return self.dry_run_steps


@dataclass(frozen=True)
class PathsConfig:
    prepared_dir: str
    shards_dir: str
    checkpoints_dir: str
    tmp_dir: str

    @property
    def data_prep_dir(self) -> str:
        return self.prepared_dir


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
    student_attn_implementation: str = "sdpa"
    phase1c_dryrun_report_filename: str = "phase1c_dryrun_report.json"
    full_corpus_top_k: int = 100
    final_eval_report_filename: str = "phase1c_final_eval_report.json"
    full_corpus_eval_languages: tuple[str, ...] = DEFAULT_FULL_CORPUS_EVAL_LANGUAGES
    full_corpus_eval_batch_size: int = DEFAULT_FULL_CORPUS_EVAL_BATCH_SIZE
    full_corpus_eval_models: tuple[str, ...] = DEFAULT_FULL_CORPUS_EVAL_MODELS

    @property
    def dryrun_report_filename(self) -> str:
        return self.phase1c_dryrun_report_filename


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
    full_extract_report_filename: str = "phase1b_full_extract_report.json"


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


Phase2Config = Phase1Config


def _parse_model_section(raw_section: Mapping[str, object]) -> ModelConfig:
    expected = frozenset({
        "student_name",
        "teacher_dense_name",
        "teacher_hybrid_name",
        "num_layers",
        "hidden_dim",
        "ffn_dim",
        "pooling_mode",
        "tokenizer_padding_side",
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
        tokenizer_padding_side=_require_str(raw_section, "tokenizer_padding_side", "[model]"),
    )
    if config.num_layers <= 0:
        raise ValueError(f"[model].num_layers must be positive, got {config.num_layers}")
    if config.pooling_mode != "cls":
        raise ValueError(f"[model].pooling_mode must be 'cls' per D-001, got {config.pooling_mode!r}")
    if config.tokenizer_padding_side != "right":
        raise ValueError(
            f"[model].tokenizer_padding_side must be 'right' for position-0 [CLS] pooling per D-010, "
            f"got {config.tokenizer_padding_side!r}"
        )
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
        "mse_init_grid_points",
        "mse_init_min_ratio",
        "mse_init_max_ratio",
        "scale_max_rel_step",
        "min_quant_scale",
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
        mse_init_grid_points=_require_int(raw_section, "mse_init_grid_points", "[quantization]"),
        mse_init_min_ratio=_require_float(raw_section, "mse_init_min_ratio", "[quantization]"),
        mse_init_max_ratio=_require_float(raw_section, "mse_init_max_ratio", "[quantization]"),
        scale_max_rel_step=_require_float(raw_section, "scale_max_rel_step", "[quantization]"),
        min_quant_scale=_require_float(raw_section, "min_quant_scale", "[quantization]"),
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
    if config.mse_init_grid_points < 2:
        raise ValueError(
            f"[quantization].mse_init_grid_points must be >= 2 per D-010, got {config.mse_init_grid_points}"
        )
    if config.mse_init_min_ratio <= 0.0 or config.mse_init_max_ratio <= config.mse_init_min_ratio:
        raise ValueError(
            "[quantization] requires 0.0 < mse_init_min_ratio < mse_init_max_ratio per D-010"
        )
    if config.scale_max_rel_step <= 0.0 or config.scale_max_rel_step >= 1.0:
        raise ValueError(
            f"[quantization].scale_max_rel_step must be in (0.0, 1.0), got {config.scale_max_rel_step}"
        )
    if config.min_quant_scale <= 0.0:
        raise ValueError("[quantization].min_quant_scale must be strictly positive")
    return config


def _parse_loss_section(raw_section: Mapping[str, object]) -> LossConfig:
    expected = frozenset({
        "teacher_qwen_weight",
        "teacher_bge_weight",
        "zscore_eps",
        "tau_kd",
        "tau_nce",
        "false_negative_margin",
        "weight_sd_kl",
        "weight_mp_nce",
        "weight_quarto",
        "lambda_ad",
        "quarto_ref_length",
        "quarto_min_weight",
        "quarto_max_weight",
        "self_teacher_layer_index",
    })
    _require_exact_keys(raw_section, expected, "[loss]")
    config = LossConfig(
        teacher_qwen_weight=_require_float(raw_section, "teacher_qwen_weight", "[loss]"),
        teacher_bge_weight=_require_float(raw_section, "teacher_bge_weight", "[loss]"),
        zscore_eps=_require_float(raw_section, "zscore_eps", "[loss]"),
        tau_kd=_require_float(raw_section, "tau_kd", "[loss]"),
        tau_nce=_require_float(raw_section, "tau_nce", "[loss]"),
        false_negative_margin=_require_float(raw_section, "false_negative_margin", "[loss]"),
        weight_sd_kl=_require_float(raw_section, "weight_sd_kl", "[loss]"),
        weight_mp_nce=_require_float(raw_section, "weight_mp_nce", "[loss]"),
        weight_quarto=_require_float(raw_section, "weight_quarto", "[loss]"),
        lambda_ad=_require_float(raw_section, "lambda_ad", "[loss]"),
        quarto_ref_length=_require_float(raw_section, "quarto_ref_length", "[loss]"),
        quarto_min_weight=_require_float(raw_section, "quarto_min_weight", "[loss]"),
        quarto_max_weight=_require_float(raw_section, "quarto_max_weight", "[loss]"),
        self_teacher_layer_index=_require_int(raw_section, "self_teacher_layer_index", "[loss]"),
    )
    if config.teacher_qwen_weight < 0.0 or config.teacher_bge_weight < 0.0:
        raise ValueError("Teacher combination weights must be non-negative")
    if (config.teacher_qwen_weight + config.teacher_bge_weight) <= 0.0:
        raise ValueError("Sum of teacher weights must be positive")
    if config.zscore_eps <= 0.0:
        raise ValueError("[loss].zscore_eps must be positive")
    if config.tau_kd <= 0.0 or config.tau_nce <= 0.0:
        raise ValueError("Distillation temperatures tau_kd and tau_nce must be positive")
    if config.false_negative_margin < 0.0:
        raise ValueError("[loss].false_negative_margin must be non-negative")
    if (
        config.weight_sd_kl < 0.0
        or config.weight_mp_nce < 0.0
        or config.weight_quarto < 0.0
        or config.lambda_ad < 0.0
    ):
        raise ValueError("Distillation term weights must be non-negative (lambda_ad >= 0.0)")
    if config.quarto_ref_length <= 1.0:
        raise ValueError(
            f"[loss].quarto_ref_length must be > 1.0 per D-010, got {config.quarto_ref_length}"
        )
    if config.quarto_min_weight <= 0.0 or config.quarto_max_weight < config.quarto_min_weight:
        raise ValueError("[loss] requires 0.0 < quarto_min_weight <= quarto_max_weight")
    if config.self_teacher_layer_index < 0:
        raise ValueError("[loss].self_teacher_layer_index must be non-negative")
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
    optional = frozenset({"heldout_eval_languages"})
    _require_exact_keys(raw_section, expected, "[data]", optional_keys=optional)
    heldout_eval_languages = (
        _require_str_tuple(
            raw_section,
            "heldout_eval_languages",
            "[data]",
            allow_empty=True,
        )
        if "heldout_eval_languages" in raw_section
        else ()
    )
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
        heldout_eval_languages=heldout_eval_languages,
    )
    if not is_allowed_dataset(config.dataset_name):
        raise ValueError(
            f"Disallowed dataset {config.dataset_name!r}: only 'miracl' is permitted (D-005)"
        )
    if len(set(config.languages)) != len(config.languages):
        raise ValueError("[data].languages must not contain duplicate language codes")
    if len(set(config.heldout_eval_languages)) != len(config.heldout_eval_languages):
        raise ValueError(
            "[data].heldout_eval_languages must not contain duplicate language codes"
        )
    overlap_langs = sorted(set(config.languages) & set(config.heldout_eval_languages))
    if overlap_langs:
        raise ValueError(
            f"[data].heldout_eval_languages must be disjoint from [data].languages "
            f"(Fail-Loud per D-011), overlap: {overlap_langs}"
        )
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


def _parse_training_section(
    raw_section: Mapping[str, object],
    *,
    require_phase1c_keys: bool = False,
) -> TrainingConfig:
    base_expected = frozenset({
        "seed",
        "epochs",
        "micro_batch_size",
        "effective_batch_size",
        "warmup_ratio",
        "lr_linear",
        "lr_embedding",
        "lr_quant_scale",
        "lr_norm_bias",
        "wd_linear",
        "wd_embedding",
        "wd_quant_scale",
        "wd_norm_bias",
        "grad_scaler_init_scale",
        "grad_scaler_growth_interval",
        "use_gradient_checkpointing",
        "gradient_checkpointing_use_reentrant",
        "max_grad_norm",
        "dry_run_steps",
        "checkpoint_interval_steps",
    })
    phase1c_extra = frozenset({
        "save_every_steps",
        "merge_last_k_epochs",
        "eval_batch_size",
        "dryrun_eval_queries",
        "bootstrap_resamples",
        "student_max_seq_length",
    })
    phase2_optional = frozenset({"checkpoint_prefix"}) if require_phase1c_keys else frozenset()
    expected = (base_expected | phase1c_extra) if require_phase1c_keys else base_expected
    _require_exact_keys(
        raw_section,
        expected,
        "[training]",
        optional_keys=phase2_optional,
    )

    save_every_steps = (
        _require_int(raw_section, "save_every_steps", "[training]")
        if require_phase1c_keys
        else 100
    )
    merge_last_k_epochs = (
        _require_int(raw_section, "merge_last_k_epochs", "[training]")
        if require_phase1c_keys
        else 2
    )
    eval_batch_size = (
        _require_int(raw_section, "eval_batch_size", "[training]")
        if require_phase1c_keys
        else 32
    )
    dryrun_eval_queries = (
        _require_int(raw_section, "dryrun_eval_queries", "[training]")
        if require_phase1c_keys
        else 100
    )
    bootstrap_resamples = (
        _require_int(raw_section, "bootstrap_resamples", "[training]")
        if require_phase1c_keys
        else 1000
    )
    student_max_seq_length = (
        _require_int(raw_section, "student_max_seq_length", "[training]")
        if require_phase1c_keys
        else 512
    )
    checkpoint_prefix = (
        _require_str(raw_section, "checkpoint_prefix", "[training]")
        if "checkpoint_prefix" in raw_section
        else "phase1c"
    )
    if _CHECKPOINT_PREFIX_RE.match(checkpoint_prefix) is None:
        raise ValueError(
            f"[training].checkpoint_prefix must be a safe filename prefix without path separators, "
            f"got {checkpoint_prefix!r}"
        )

    config = TrainingConfig(
        seed=_require_int(raw_section, "seed", "[training]"),
        epochs=_require_int(raw_section, "epochs", "[training]"),
        micro_batch_size=_require_int(raw_section, "micro_batch_size", "[training]"),
        effective_batch_size=_require_int(raw_section, "effective_batch_size", "[training]"),
        warmup_ratio=_require_float(raw_section, "warmup_ratio", "[training]"),
        lr_linear=_require_float(raw_section, "lr_linear", "[training]"),
        lr_embedding=_require_float(raw_section, "lr_embedding", "[training]"),
        lr_quant_scale=_require_float(raw_section, "lr_quant_scale", "[training]"),
        lr_norm_bias=_require_float(raw_section, "lr_norm_bias", "[training]"),
        wd_linear=_require_float(raw_section, "wd_linear", "[training]"),
        wd_embedding=_require_float(raw_section, "wd_embedding", "[training]"),
        wd_quant_scale=_require_float(raw_section, "wd_quant_scale", "[training]"),
        wd_norm_bias=_require_float(raw_section, "wd_norm_bias", "[training]"),
        grad_scaler_init_scale=_require_float(
            raw_section, "grad_scaler_init_scale", "[training]"
        ),
        grad_scaler_growth_interval=_require_int(
            raw_section, "grad_scaler_growth_interval", "[training]"
        ),
        use_gradient_checkpointing=_require_bool(
            raw_section, "use_gradient_checkpointing", "[training]"
        ),
        gradient_checkpointing_use_reentrant=_require_bool(
            raw_section, "gradient_checkpointing_use_reentrant", "[training]"
        ),
        max_grad_norm=_require_float(raw_section, "max_grad_norm", "[training]"),
        dry_run_steps=_require_int(raw_section, "dry_run_steps", "[training]"),
        checkpoint_interval_steps=_require_int(
            raw_section, "checkpoint_interval_steps", "[training]"
        ),
        save_every_steps=save_every_steps,
        merge_last_k_epochs=merge_last_k_epochs,
        eval_batch_size=eval_batch_size,
        dryrun_eval_queries=dryrun_eval_queries,
        bootstrap_resamples=bootstrap_resamples,
        student_max_seq_length=student_max_seq_length,
        checkpoint_prefix=checkpoint_prefix,
    )
    if config.epochs <= 0:
        raise ValueError(f"[training].epochs must be positive, got {config.epochs}")
    if config.micro_batch_size <= 0 or config.effective_batch_size <= 0:
        raise ValueError("micro_batch_size and effective_batch_size must be strictly positive")
    if config.effective_batch_size % config.micro_batch_size != 0:
        raise ValueError(
            f"[training].effective_batch_size ({config.effective_batch_size}) must be divisible by "
            f"micro_batch_size ({config.micro_batch_size}) for GradCache chunking (D-010)"
        )
    if config.warmup_ratio <= 0.0 or config.warmup_ratio >= 1.0:
        raise ValueError(f"[training].warmup_ratio must be in (0.0, 1.0), got {config.warmup_ratio}")
    if (
        config.lr_linear <= 0.0
        or config.lr_embedding <= 0.0
        or config.lr_quant_scale <= 0.0
        or config.lr_norm_bias <= 0.0
    ):
        raise ValueError("All 4 parameter-group learning rates must be strictly positive")
    if config.wd_linear < 0.0:
        raise ValueError("[training].wd_linear must be non-negative")
    if config.wd_embedding != 0.0:
        raise ValueError(
            f"[training].wd_embedding must be 0.0 per D-010 (embedding_weight_decay_is_zero), "
            f"got {config.wd_embedding}"
        )
    if config.wd_quant_scale != 0.0:
        raise ValueError(
            f"[training].wd_quant_scale must be 0.0 per D-010 (quant_scale_weight_decay_is_zero), "
            f"got {config.wd_quant_scale}"
        )
    if config.wd_norm_bias != 0.0:
        raise ValueError(
            f"[training].wd_norm_bias must be 0.0 per D-010 (norm_and_bias_weight_decay_is_zero), "
            f"got {config.wd_norm_bias}"
        )
    if config.grad_scaler_init_scale <= 0.0 or config.grad_scaler_growth_interval <= 0:
        raise ValueError("GradScaler init_scale and growth_interval must be strictly positive")
    if config.use_gradient_checkpointing and config.gradient_checkpointing_use_reentrant:
        raise ValueError(
            "[training].gradient_checkpointing_use_reentrant must be false per D-010"
        )
    if config.max_grad_norm <= 0.0:
        raise ValueError("[training].max_grad_norm must be positive")
    if config.dry_run_steps <= 0 or config.checkpoint_interval_steps <= 0:
        raise ValueError("dry_run_steps and checkpoint_interval_steps must be positive")
    if config.save_every_steps <= 0:
        raise ValueError(f"[training].save_every_steps must be positive, got {config.save_every_steps}")
    if config.merge_last_k_epochs < 1 or config.merge_last_k_epochs > config.epochs:
        raise ValueError(
            f"[training].merge_last_k_epochs ({config.merge_last_k_epochs}) must be in 1..epochs ({config.epochs})"
        )
    if config.eval_batch_size <= 0 or config.dryrun_eval_queries <= 0:
        raise ValueError("eval_batch_size and dryrun_eval_queries must be strictly positive")
    if config.bootstrap_resamples <= 0:
        raise ValueError(f"[training].bootstrap_resamples must be positive, got {config.bootstrap_resamples}")
    if config.student_max_seq_length <= 1:
        raise ValueError(
            f"[training].student_max_seq_length must be > 1, got {config.student_max_seq_length}"
        )
    return config


def _parse_paths_section(raw_section: Mapping[str, object]) -> PathsConfig:
    required_common = frozenset({"shards_dir", "checkpoints_dir", "tmp_dir"})
    optional_prep = frozenset({"prepared_dir", "data_prep_dir"})
    _require_exact_keys(
        raw_section,
        required_common,
        "[paths]",
        optional_keys=optional_prep,
    )
    has_prepared = "prepared_dir" in raw_section
    has_data_prep = "data_prep_dir" in raw_section
    if not has_prepared and not has_data_prep:
        raise ValueError("Missing required keys in [paths]: ['prepared_dir']")
    if has_prepared and has_data_prep:
        prep_a = _require_str(raw_section, "prepared_dir", "[paths]")
        prep_b = _require_str(raw_section, "data_prep_dir", "[paths]")
        if prep_a != prep_b:
            raise ValueError(
                f"Conflicting [paths].prepared_dir ({prep_a!r}) and "
                f"[paths].data_prep_dir ({prep_b!r})"
            )
        resolved_prep = prep_a
    elif has_prepared:
        resolved_prep = _require_str(raw_section, "prepared_dir", "[paths]")
    else:
        resolved_prep = _require_str(raw_section, "data_prep_dir", "[paths]")

    return PathsConfig(
        prepared_dir=resolved_prep,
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
        "student_attn_implementation",
        "full_corpus_top_k",
    })
    optional = frozenset({
        "phase1c_dryrun_report_filename",
        "dryrun_report_filename",
        "final_eval_report_filename",
        "full_corpus_eval_languages",
        "full_corpus_eval_batch_size",
        "full_corpus_eval_models",
    })
    _require_exact_keys(raw_section, expected, "[runtime]", optional_keys=optional)

    has_p1_dryrun = "phase1c_dryrun_report_filename" in raw_section
    has_generic_dryrun = "dryrun_report_filename" in raw_section
    if not has_p1_dryrun and not has_generic_dryrun:
        raise ValueError(
            "Missing required keys in [runtime]: ['dryrun_report_filename' or 'phase1c_dryrun_report_filename']"
        )
    if has_p1_dryrun and has_generic_dryrun:
        dry_a = _require_str(raw_section, "phase1c_dryrun_report_filename", "[runtime]")
        dry_b = _require_str(raw_section, "dryrun_report_filename", "[runtime]")
        if dry_a != dry_b:
            raise ValueError(
                f"Conflicting [runtime].phase1c_dryrun_report_filename ({dry_a!r}) and "
                f"[runtime].dryrun_report_filename ({dry_b!r})"
            )
        dryrun_report_filename = dry_a
        dryrun_field_label = "[runtime].dryrun_report_filename"
    elif has_p1_dryrun:
        dryrun_report_filename = _require_str(
            raw_section, "phase1c_dryrun_report_filename", "[runtime]"
        )
        dryrun_field_label = "[runtime].phase1c_dryrun_report_filename"
    else:
        dryrun_report_filename = _require_str(
            raw_section, "dryrun_report_filename", "[runtime]"
        )
        dryrun_field_label = "[runtime].dryrun_report_filename"

    final_eval_report_filename = (
        _require_str(raw_section, "final_eval_report_filename", "[runtime]")
        if "final_eval_report_filename" in raw_section
        else "phase1c_final_eval_report.json"
    )
    full_corpus_eval_languages = (
        _require_str_tuple(raw_section, "full_corpus_eval_languages", "[runtime]")
        if "full_corpus_eval_languages" in raw_section
        else DEFAULT_FULL_CORPUS_EVAL_LANGUAGES
    )
    full_corpus_eval_batch_size = (
        _require_int(raw_section, "full_corpus_eval_batch_size", "[runtime]")
        if "full_corpus_eval_batch_size" in raw_section
        else DEFAULT_FULL_CORPUS_EVAL_BATCH_SIZE
    )
    full_corpus_eval_models = (
        _require_str_tuple(raw_section, "full_corpus_eval_models", "[runtime]")
        if "full_corpus_eval_models" in raw_section
        else DEFAULT_FULL_CORPUS_EVAL_MODELS
    )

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
        student_attn_implementation=_require_str(
            raw_section, "student_attn_implementation", "[runtime]"
        ),
        phase1c_dryrun_report_filename=dryrun_report_filename,
        full_corpus_top_k=_require_int(raw_section, "full_corpus_top_k", "[runtime]"),
        final_eval_report_filename=final_eval_report_filename,
        full_corpus_eval_languages=full_corpus_eval_languages,
        full_corpus_eval_batch_size=full_corpus_eval_batch_size,
        full_corpus_eval_models=full_corpus_eval_models,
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
    if config.student_attn_implementation not in VALID_ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"[runtime].student_attn_implementation must be one of "
            f"{sorted(VALID_ATTN_IMPLEMENTATIONS)}, got {config.student_attn_implementation!r}"
        )
    _validate_json_basename(config.phase1c_dryrun_report_filename, dryrun_field_label)
    _validate_json_basename(
        config.final_eval_report_filename, "[runtime].final_eval_report_filename"
    )
    if config.full_corpus_top_k < 10:
        raise ValueError(
            f"[runtime].full_corpus_top_k must be >= 10 for @10 metrics, got {config.full_corpus_top_k}"
        )
    if len(set(config.full_corpus_eval_languages)) != len(config.full_corpus_eval_languages):
        raise ValueError("[runtime].full_corpus_eval_languages must not contain duplicates")
    if config.full_corpus_eval_batch_size <= 0:
        raise ValueError(
            f"[runtime].full_corpus_eval_batch_size must be positive, got {config.full_corpus_eval_batch_size}"
        )
    if len(set(config.full_corpus_eval_models)) != len(config.full_corpus_eval_models):
        raise ValueError("[runtime].full_corpus_eval_models must not contain duplicates")
    unknown_eval_models = [
        label for label in config.full_corpus_eval_models if label not in VALID_EVAL_MODEL_LABELS
    ]
    if unknown_eval_models:
        raise ValueError(
            f"[runtime].full_corpus_eval_models contains unsupported model labels {unknown_eval_models}; "
            f"allowed: {sorted(VALID_EVAL_MODEL_LABELS)}"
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
    optional = frozenset({"full_extract_report_filename"})
    _require_exact_keys(raw_section, expected, "[teacher_extract]", optional_keys=optional)
    full_extract_report_filename = (
        _require_str(raw_section, "full_extract_report_filename", "[teacher_extract]")
        if "full_extract_report_filename" in raw_section
        else "phase1b_full_extract_report.json"
    )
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
        full_extract_report_filename=full_extract_report_filename,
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
    _validate_json_basename(
        config.full_extract_report_filename, "[teacher_extract].full_extract_report_filename"
    )
    return config


def _parse_base_sections(
    raw_config: Mapping[str, object],
    *,
    require_phase1c_training_keys: bool = False,
) -> Phase0Config:
    model = _parse_model_section(_require_mapping(raw_config["model"], "[model]"))
    quantization = _parse_quantization_section(
        _require_mapping(raw_config["quantization"], "[quantization]")
    )
    loss = _parse_loss_section(_require_mapping(raw_config["loss"], "[loss]"))
    data = _parse_data_section(_require_mapping(raw_config["data"], "[data]"))
    training = _parse_training_section(
        _require_mapping(raw_config["training"], "[training]"),
        require_phase1c_keys=require_phase1c_training_keys,
    )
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
    if loss.self_teacher_layer_index >= model.num_layers:
        raise ValueError(
            f"[loss].self_teacher_layer_index ({loss.self_teacher_layer_index}) must be < "
            f"[model].num_layers ({model.num_layers})"
        )
    if training.effective_batch_size != data.batch_size:
        raise ValueError(
            f"[training].effective_batch_size ({training.effective_batch_size}) must match "
            f"[data].batch_size ({data.batch_size})"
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
    """파싱된 TOML 매핑 전체에 대해 Phase 0 기본 키 완전성 및 D-001~D-010 도메인 제약을 검증한다."""
    _require_exact_keys(raw_config, _PHASE0_TOP_SECTIONS, "root")
    return _parse_base_sections(raw_config)


def parse_phase1_config(raw_config: Mapping[str, object]) -> Phase1Config:
    """기본 섹션과 Phase 1 확장 섹션(`[storage]`, `[miracl_prep]`, `[runtime]`, `[teacher_extract]`)을 모두 엄격 검증한다."""
    _require_exact_keys(raw_config, _PHASE1_TOP_SECTIONS, "root")
    base = _parse_base_sections(raw_config, require_phase1c_training_keys=True)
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

    known_eval_pool = frozenset(base.data.languages) | frozenset(base.data.heldout_eval_languages)
    unprepared_full_corpus_langs = [
        lang for lang in runtime.full_corpus_eval_languages if lang not in known_eval_pool
    ]
    if unprepared_full_corpus_langs:
        raise ValueError(
            f"[runtime].full_corpus_eval_languages contains languages outside "
            f"languages | heldout_eval_languages: {unprepared_full_corpus_langs}"
        )
    if base.data.heldout_eval_languages and "dev" not in miracl_prep.splits:
        raise ValueError(
            "[miracl_prep].splits must include 'dev' when [data].heldout_eval_languages is non-empty"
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
    """Phase 1 / Phase 2 TOML 설정 파일을 읽어 검증된 `Phase1Config`를 반환한다."""
    return parse_phase1_config(_read_toml_mapping(config_path))


def parse_phase2_config(raw_config: Mapping[str, object]) -> Phase2Config:
    """Phase 2 다국어 TOML 매핑을 엄격히 검증해 `Phase2Config`를 반환한다."""
    return parse_phase1_config(raw_config)


def load_phase2_config(config_path: str | Path) -> Phase2Config:
    """`configs/phase2_multilingual.toml`을 읽어 검증된 `Phase2Config`를 반환한다."""
    return parse_phase2_config(_read_toml_mapping(config_path))


def load_config(config_path: str | Path) -> Phase0Config | Phase1Config:
    """`phase0_default.toml`, `phase1_cjk.toml`, `phase2_multilingual.toml`을 읽어 검증된 설정 객체를 반환한다."""
    return parse_config(_read_toml_mapping(config_path))
