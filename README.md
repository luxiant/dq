# potato-rag (`DQ-embedder`)

**Apache-2.0 Mixed K-Quant (`Q4_K`/`Q3_K`) Dual-Teacher Distilled Multilingual Embedding Model (`156.03 MiB` GGUF v3 / `160.61 MiB` CPU RSS)**

`potato-rag` (developed in this repository as **`DQ-embedder`**) compresses `Alibaba-NLP/gte-multilingual-base` (`611 MB` FP16, `768`-dim) by **74.5%** into a **`156.03 MiB`** standard GGUF v3 artifact while **improving** multilingual retrieval accuracy over the unquantized FP16 baseline across 18 MIRACL languages.

Every core invariant of the training and quantization recipe was first specified and mechanically proved in **Mathlib-free pure Lean 4** (`formal/`), trained with offline dual-teacher distillation (`Qwen/Qwen3-Embedding-4B` + `BAAI/bge-m3`), and cross-verified against a **zero-crate pure `std` Rust** CPU inference engine (`rust/dq_embedder_rs/`).

- **Hugging Face Model Hub (`safetensors` + `GGUF v3`):** See [`docs/model_card_potato_rag.md`](docs/model_card_potato_rag.md) and [`notebooks/07_publish_potato_rag.ipynb`](notebooks/07_publish_potato_rag.ipynb) (`potato-rag` v1.0 release package)
- **Architecture & Empirical Decision Ledger:** [`docs/decisions.md`](docs/decisions.md) (`D-001` – `D-012`)
- **License:** [Apache-2.0](LICENSE)

---

## Key Empirical Results

| Benchmark / System Metric | Unquantized FP16 Baseline (`gte-multilingual-base`) | `potato-rag` v1.0 (`Q4_K` + `Q3_K` QAT) | Result / Notes |
|---|---:|---:|---|
| **GGUF v3 Binary Size** | `611 MB` (FP16 `safetensors`) | **`156.03 MiB`** (`163,611,552 B`) | **-74.5%** size (`31` `Q4_K`, `18` `Q3_K`, `87` `F32` tensors) |
| **Local CPU Resident Memory (`VmRSS`)** | — | **`160.61 MiB`** (`VmHWM` `532.75 MiB`) | Pure `std` Rust engine (`dq-embedder-rs`) |
| **Local CPU Cold-Start Load** | — | **`175.29 ms`** | Header validation + tensor mapping |
| **PyTorch ↔ Rust Parity (18 langs, 24 samples)** | — | **`0.999758` mean cosine** | **`0.999564` min cosine**, `0.004405` max abs err |
| **MIRACL Dev Judged-Pool (16 Seen Langs)** | `0.8433` Macro nDCG@10 | **`0.8537` Macro nDCG@10** | **`+1.09%p`** (`95% CI [+0.0091, +0.0127]`, significant) |
| **MIRACL Dev Judged-Pool (2 Unseen `de`/`yo`)** | `0.8381` Macro nDCG@10 | **`0.8457` Macro nDCG@10** | **`+0.49%p`** (`de` `0.7878→0.7893`, `yo` `0.8883→0.9021`, 0 forgetting) |
| **Full-Corpus Retrieval (`ko`, `ar`, `hi`, `sw`, 4.19M docs)** | `0.6392` Macro nDCG@10 | **`0.6503` Macro nDCG@10** | **`+1.11%p`** mean (`hi` `+1.76%p`, `ko` `+1.28%p`, `sw` `+0.89%p`, `ar` `+0.50%p`) |

---

## Repository Structure

```text
.
├── configs/
│   ├── phase0_default.toml          # Base D-010 mixed K-Quant QAT & 4-term HPS loss config
│   ├── phase1_cjk.toml              # Phase 1 CJK (ko, ja, zh) pilot verification config
│   └── phase2_multilingual.toml     # Phase 2 16-language QAT + sealed de/yo evaluation config
├── docs/
│   ├── decisions.md                 # Single Source of Truth design ledger (D-001 ~ D-012) & run logs
│   └── model_card_potato_rag.md     # Canonical Hugging Face Model Card template
├── formal/                          # Mathlib-free pure Lean 4 formal specification & proofs
│   ├── DqEmbedder/                  # Quant, Loss, Schedule, Data, Checkpoint theorems (0 sorry/axiom)
│   └── Main.lean                    # Executable JSON Reference Oracle (`lake exe dq_oracle`)
├── notebooks/                       # Reproducible end-to-end Colab notebooks
│   ├── 00_phase0_verify.ipynb       # CPU unit + Lean 4 differential oracle verification
│   ├── 01_phase1a_miracl_prep.ipynb # Streaming MIRACL normalization
│   ├── 02_phase1b_teacher_extract.ipynb # 2-pass sequential BGE-M3 & Qwen3-Embedding-4B extraction
│   ├── 03_phase1c_qat_train.ipynb   # Phase 1-C CJK QAT + ko 1.49M full-corpus Go/No-Go gate
│   ├── 04_phase2_prep_extract.ipynb # Incremental 16-language prep/extraction + sealed de/yo dev prep
│   ├── 05_phase2_qat_train.ipynb    # L4 BF16 16-lang QAT + 18-lang & 4.19M full-corpus evaluation
│   ├── 06_phase3_gguf_export.ipynb  # Free CPU GGUF v3 (Q4_K/Q3_K) export & 24-sample golden vectors
│   └── 07_publish_potato_rag.ipynb  # Free CPU HF safetensors/GGUF release staging & Hub upload
├── rust/
│   └── dq_embedder_rs/              # Zero-dependency (`[dependencies]` empty), #![deny(unsafe_code)]
│       ├── Cargo.toml               # Pure std Rust GGUF v3 (BlockQ4K/BlockQ3K/F32) inference CLI
│       └── src/                     # GGUF v3 parser, K-Quant dequant-dot, RoPE/GEGLU GTE encoder
├── src/
│   └── dq_embedder/                 # Python QAT, HPS evaluation, GGUF v3 & HF release packager
│       ├── checkpoint.py            # Atomic checkpointing & FP32MasterState merge + MSE recalibration
│       ├── config.py                # Fail-Loud TOML schema validation & MIRACL single-dataset guard
│       ├── eval_hps.py              # FP32 HPS Judged-Pool, Paired Bootstrap CI & Streaming Full-Corpus
│       ├── gguf_export.py           # Standard GGUF v3 writer/reader, BlockQ4K/BlockQ3K & golden vectors
│       ├── loss.py                  # Corpus Z-score alignment, SD-KL, MP-NCE, QUARTO & layer-9 L_AD
│       ├── quant.py                 # G=32 MSE-optimal LSQ/SEQ fake quantization & +-10% scale clamping
│       ├── release_export.py        # Unified HF FP16 safetensors + sentence-transformers + GGUF packager
│       ├── student_qat.py           # Native transformers >= 5.18 GteModel mixed K-Quant QAT injector
│       ├── teacher_extract.py       # Sequential offline dual-teacher shard extractor
│       └── train_qat.py             # Monolingual GradCache QAT trainer & 6-gate dry-run harness
├── tests/                           # Stdlib-only fast tests (`test_*_stdlib.py`) & PyTorch/Oracle tests
├── LICENSE                          # Apache License 2.0
└── pyproject.toml                   # Package metadata (`dependencies = []` stdlib import boundary)
```

---

## Quick Start

### 1. Python (`transformers >= 5.18` or `sentence-transformers`)

Once published to Hugging Face Hub (e.g., `<your-hf-org>/potato-rag` via [`notebooks/07_publish_potato_rag.ipynb`](notebooks/07_publish_potato_rag.ipynb)), load the QAT-discretized weights directly with **zero custom remote code**:

```python
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

repo_id = "<your-hf-org>/potato-rag"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
model = AutoModel.from_pretrained(repo_id, trust_remote_code=False).eval()
embeddings = F.normalize(model(**tokenizer(["다국어 임베딩 검색", "Low-memory CPU RAG"], padding=True, truncation=True, max_length=512, return_tensors="pt")).last_hidden_state[:, 0].float(), p=2, dim=-1)
```

Or with `sentence-transformers`:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("<your-hf-org>/potato-rag")
embeddings = model.encode(["다국어 임베딩 검색", "Low-memory CPU RAG"], normalize_embeddings=True)
```

### 2. Zero-Dependency Pure `std` Rust GGUF v3 Inference (`dq-embedder-rs`)

`rust/dq_embedder_rs` compiles with the Rust standard library alone (`0` crates on crates.io, `#![deny(unsafe_code)]`):

```bash
cd rust/dq_embedder_rs
cargo run --release -- \
  --gguf /path/to/potato-rag-q4k-q3k.gguf \
  --golden /path/to/parity_golden_vectors.json \
  --threads 4 \
  --bench-iters 10
```

### 3. Local Verification (Zero External Python Packages Required)

All configuration, streaming data, sharding, GGUF v3 bit-packing, and release packaging modules maintain a strict Python standard-library import boundary (`D-007`):

```bash
# Run pure-stdlib unit test suite (requires only Python >= 3.11)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*_stdlib.py" -v

# Build pure Lean 4 formal proofs & regenerate reference oracle snapshot
cd formal && lake build && lake exe dq_oracle

# Build & test zero-dependency Rust GGUF v3 engine
cd rust/dq_embedder_rs && cargo test --release
```

---

## Scope & v1.0 Limitations

- **GGUF Architecture Key (`dq_gte_multilingual`):** `potato-rag-q4k-q3k.gguf` is a standard GGUF v3 container (`BlockQ4K`/`BlockQ3K`/`F32`), but uses the custom `dq_gte_multilingual` architecture metadata for `gte-multilingual-base`'s NeOX RoPE, `[up; gate]` GEGLU, and Post-LayerNorm layout. It is executed via `dq-embedder-rs` rather than unmodified `llama.cpp` / `Ollama`.
- **Rust Reference Engine (`v1.0` vs `v1.1`):** `dq-embedder-rs` v1.0 is a safe scalar reference implementation prioritizing `160.61 MiB` resident RAM and `0.999758` numerical parity. SIMD (`AVX2`/`AVX-512`/`NEON`) and tiled GEMM throughput acceleration are planned for **v1.1**.
- **Evaluation Domain:** Trained on 16 MIRACL Wikipedia languages (`max_seq_length = 512`) and verified on 2 sealed held-out languages (`de`, `yo`). Domain-specific and full 8K-context QAT evaluations remain future work.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Base model [`Alibaba-NLP/gte-multilingual-base`](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) and dataset [`miracl/miracl`](https://huggingface.co/datasets/miracl/miracl) are Apache-2.0; offline teachers used during training extraction are [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) (Apache-2.0) and [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT).
