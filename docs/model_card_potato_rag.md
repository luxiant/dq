---
license: apache-2.0
base_model: Alibaba-NLP/gte-multilingual-base
base_model_relation: quantized
pipeline_tag: feature-extraction
library_name: sentence-transformers
datasets:
  - miracl/miracl
language:
  - ar
  - bn
  - de
  - en
  - es
  - fa
  - fi
  - fr
  - hi
  - id
  - ja
  - ko
  - ru
  - sw
  - te
  - th
  - yo
  - zh
tags:
  - potato-rag
  - embedding
  - multilingual
  - rag
  - qat
  - gguf
  - q4_k
  - q3_k
  - rust
  - cpu
  - miracl
---

# potato-rag v1.0 — Mixed K-Quant (`Q4_K`/`Q3_K`) Distilled Multilingual Embedding Model

**`potato-rag`** (`{{HF_REPO_ID}}`) is an Apache-2.0 multilingual text embedding model (`768`-dim) produced via **offline dual-teacher distillation** (`Qwen/Qwen3-Embedding-4B` + `BAAI/bge-m3`) and **mixed K-Quant Quantization-Aware Training (QAT)** on top of `Alibaba-NLP/gte-multilingual-base`.

This repository ships **both** formats from the exact same QAT-discretized weight grid:
1. **Low-bit GGUF v3 (`{{GGUF_FILENAME}}`, `{{GGUF_SIZE_MIB}} MiB`):** **74.5% smaller** than the `611 MB` FP16 base checkpoint (`160.61 MiB` resident `VmRSS`, `175.29 ms` cold start on CPU), verified bit-for-bit against PyTorch with **`0.999758` mean cosine similarity** (`0.999564` min across 18 languages / 24 sentences) using our zero-dependency pure `std` Rust inference engine (`dq-embedder-rs`).
2. **Native Hugging Face `model.safetensors` (FP16-stored QAT-discretized grid):** Drop-in compatible with `transformers >= 5.18` (`GteModel`, **`trust_remote_code=False`**) and `sentence-transformers` with `[CLS]` pooling + L2 normalization.

- **Source Code, Formal Lean 4 Spec & Pure `std` Rust Engine:** [{{GITHUB_REPO_URL}}]({{GITHUB_REPO_URL}})
- **GGUF Artifact:** `{{GGUF_FILENAME}}` (`{{GGUF_SIZE_MIB}} MiB`, SHA256: `{{GGUF_SHA256}}`)

### 한국어 핵심 요약 (Korean Summary)

**`potato-rag` v1.0**은 `Alibaba-NLP/gte-multilingual-base`(FP16 원본 `611 MB`)를 학생 모델로 삼아 `Qwen3-Embedding-4B`(밀집 유사도)와 `BGE-M3`(Dense·Sparse·ColBERT 하이브리드 점수) 오프라인 2교사 증류 및 혼합 K-Quant(`Q4_K`/`Q3_K`/`FP32`) 양자화 인식 학습(QAT)으로 압축한 768차원 다국어 임베딩 모델입니다. 표준 GGUF v3 단일 파일(`{{GGUF_FILENAME}}`, **`{{GGUF_SIZE_MIB}} MiB`**, 원본 대비 **74.5% 용량 절감**) 기준 외부 크레이트 0개 순수 `std` Rust 엔진(`dq-embedder-rs`)에서 상주 메모리 **`160.61 MiB` RSS**·콜드 스타트 **`175.29 ms`**로 동작하며, 18개 언어 24문장 PyTorch↔Rust 교차 검증에서 평균 코사인 유사도 **`0.999758`**(최소 **`0.999564`**)을 달성했습니다. 동시에 MIRACL 18개 언어 FP32 HPS 평가에서 학습 16개 언어 평균 nDCG@10을 **`0.8433 → 0.8537`**(`+1.09%p`, 95% CI `[+0.0091, +0.0127]`)로 유의하게 끌어올리고 봉인 미학습 언어(`de`, `yo`)에서도 망각 없이 **`0.8381 → 0.8457`**(`+0.49%p`)을 기록했으며, 4개 다문자 언어(`ko`, `ar`, `hi`, `sw`) 418.6만 패시지 전수 검색에서도 평균 **`+1.11%p`** 향상을 검증했습니다.

---

## Key Highlights at a Glance

| Metric | Unquantized FP16 Baseline (`gte-multilingual-base`) | `potato-rag` v1.0 (`Q4_K` + `Q3_K` QAT) | Delta / Verification |
|---|---:|---:|---|
| Serialized GGUF v3 Size | `611 MB` (FP16 safetensors) | **`{{GGUF_SIZE_MIB}} MiB`** (`163,611,552 B`) | **-74.5%** storage footprint |
| Local CPU Resident Memory (`VmRSS`) | — | **`160.61 MiB`** (`VmHWM` `532.75 MiB`) | `dq-embedder-rs` on Linux x86_64 |
| Local CPU Cold-Start Load Time | — | **`175.29 ms`** | Header parse + mmap/load (136 tensors) |
| PyTorch ↔ Rust Parity (18 langs, 24 samples) | — | **`0.999758` mean cosine** (`0.999564` min) | Max element-wise abs error `0.004405` |
| MIRACL Dev Judged-Pool (16 Seen Langs, Macro nDCG@10) | `0.8433` | **`0.8537`** | **`+1.09%p`** paired delta (`95% CI [+0.0091, +0.0127]`) |
| MIRACL Dev Judged-Pool (2 Held-out Unseen `de`/`yo`) | `0.8381` | **`0.8457`** | **`+0.49%p`** paired delta (zero forgetting) |
| MIRACL Full-Corpus Retrieval (4 Multi-Script Langs, 4.19M docs) | `0.6392` | **`0.6503`** | **`+1.11%p`** macro nDCG@10 gain |

---

## Quick Start (3 Ways to Run)

### 1. Hugging Face `transformers >= 5.18` (3 Lines, Zero Remote Code)

Native `GteModel` support in `transformers >= 5.18` loads `{{HF_REPO_ID}}` directly with `trust_remote_code=False`. Always pool token `0` (`[CLS]`) and L2-normalize in FP32:

```python
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{{HF_REPO_ID}}", trust_remote_code=False)
model = AutoModel.from_pretrained("{{HF_REPO_ID}}", trust_remote_code=False).eval()
embeddings = F.normalize(model(**tokenizer(["다국어 RAG 검색", "Multilingual retrieval"], padding=True, truncation=True, max_length=512, return_tensors="pt")).last_hidden_state[:, 0].float(), p=2, dim=-1)
```

### 2. `sentence-transformers`

`modules.json` and `1_Pooling/config.json` configure `[CLS]` pooling (`768`-dim) followed by L2 `Normalize` automatically:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{{HF_REPO_ID}}")
texts = [
    "고구마 서버에서도 돌아가는 다국어 임베딩",
    "Low-memory multilingual RAG on commodity CPUs",
]
embeddings = model.encode(texts, normalize_embeddings=True)
print(embeddings.shape)  # (2, 768)
```

### 3. Zero-Dependency Pure `std` Rust Engine (`dq-embedder-rs`)

Download `{{GGUF_FILENAME}}` and `parity_golden_vectors.json` from this repository, verify the SHA256 checksum, and run the pure `std` Rust reference engine (`[dependencies]` completely empty, `#![deny(unsafe_code)]`):

```bash
# 1. Verify GGUF v3 SHA256 integrity
echo "{{GGUF_SHA256}}  {{GGUF_FILENAME}}" | sha256sum --check

# 2. Clone source repository and run parity + CPU memory/latency benchmark
git clone {{GITHUB_REPO_URL}} potato-rag-src
cd potato-rag-src/rust/dq_embedder_rs
cargo run --release -- \
  --gguf /path/to/{{GGUF_FILENAME}} \
  --golden /path/to/parity_golden_vectors.json \
  --threads 4 \
  --bench-iters 10
```

---

## Empirical Evaluation

All retrieval metrics were computed at the **FP32 High-Precision Scoring (HPS)** boundary (`[CLS]` pooling + FP32 L2 normalization + FP32 cosine similarity) on the official **MIRACL `dev`** split, with 1,000-resample Paired Bootstrap 95% confidence intervals against the unquantized `Alibaba-NLP/gte-multilingual-base` FP16 baseline.

### (a) MIRACL 18-Language Dev Judged-Pool Evaluation (FP32 HPS)

Note that naive 0-step post-training quantization (`2_ptq_step0_mse`) degrades retrieval accuracy on both seen (`-0.40%p`) and unseen (`-0.90%p`) languages, whereas `potato-rag` QAT + `FP32MasterState` epoch merging + `G = 32` MSE scale recalibration (`4_qat_merged_recalibrated`) **outperforms the unquantized FP16 baseline**:

| Model Variant | Seen 16 Langs Macro nDCG@10 | Seen Macro MRR@10 | Seen Paired Bootstrap 95% CI | Held-out `de`/`yo` Macro nDCG@10 | Held-out Macro MRR@10 | Held-out Paired Bootstrap 95% CI |
|---|---:|---:|---|---:|---:|---|
| `1_fp16_original` (Base FP16) | `0.8433` | `0.8280` | baseline | `0.8381` | `0.8052` | baseline |
| `2_ptq_step0_mse` (0-Step MSE PTQ) | `0.8387` | `0.8233` | `-0.0040 [-0.0056, -0.0023]` | `0.8284` | `0.7944` | `-0.0090 [-0.0204, +0.0019]` |
| `3_qat_final_epoch` (QAT Epoch 2) | `0.8537` | `0.8396` | `+0.0108 [+0.0091, +0.0126]` | `0.8462` | `0.8195` | `+0.0038 [-0.0067, +0.0143]` |
| **`4_qat_merged_recalibrated` (`potato-rag` v1.0)** | **`0.8537`** | **`0.8392`** | **`+0.0109 [+0.0091, +0.0127]`** | **`0.8457`** | **`0.8190`** | **`+0.0049 [-0.0058, +0.0166]`** |

#### Per-Language Dev Judged-Pool nDCG@10 Breakdown (All 18 Languages)

`de` (German) and `yo` (Yoruba) were strictly sealed from teacher extraction, corpus Z-score statistics, and QAT training batches (`Fail-Loud` config isolation). `potato-rag` surpasses the unquantized FP16 baseline in **17 out of 18 languages** (only `te` is at ceiling saturation `0.9952 → 0.9942`):

| Language | Split Group | `1_fp16_original` | `2_ptq_step0_mse` | `3_qat_final_epoch` | `4_qat_merged_recalibrated` (`potato-rag`) | Delta vs. FP16 |
|---|---|---:|---:|---:|---:|---:|
| `ar` (Arabic) | Seen | `0.8674` | `0.8659` | `0.8799` | **`0.8807`** | `+0.0133` |
| `bn` (Bengali) | Seen | `0.8611` | `0.8498` | `0.8695` | **`0.8725`** | `+0.0114` |
| `en` (English) | Seen | `0.8301` | `0.8311` | `0.8543` | **`0.8550`** | `+0.0249` |
| `es` (Spanish) | Seen | `0.8561` | `0.8512` | `0.8623` | **`0.8598`** | `+0.0037` |
| `fa` (Persian) | Seen | `0.7727` | `0.7635` | `0.7821` | **`0.7825`** | `+0.0098` |
| `fi` (Finnish) | Seen | `0.8956` | `0.8939` | `0.9032` | **`0.9028`** | `+0.0072` |
| `fr` (French) | Seen | `0.7751` | `0.7761` | `0.7758` | **`0.7755`** | `+0.0004` |
| `hi` (Hindi) | Seen | `0.7633` | `0.7573` | `0.7740` | **`0.7690`** | `+0.0057` |
| `id` (Indonesian) | Seen | `0.8300` | `0.8256` | `0.8388` | **`0.8379`** | `+0.0079` |
| `ja` (Japanese) | Seen | `0.8270` | `0.8193` | `0.8460` | **`0.8473`** | `+0.0203` |
| `ko` (Korean) | Seen | `0.7866` | `0.7846` | `0.8017` | **`0.8054`** | `+0.0188` |
| `ru` (Russian) | Seen | `0.8513` | `0.8449` | `0.8604` | **`0.8602`** | `+0.0089` |
| `sw` (Swahili) | Seen | `0.8838` | `0.8865` | `0.9001` | **`0.8981`** | `+0.0143` |
| `te` (Telugu) | Seen | `0.9952` | `0.9938` | `0.9941` | **`0.9942`** | `-0.0010` |
| `th` (Thai) | Seen | `0.8802` | `0.8712` | `0.8919` | **`0.8932`** | `+0.0130` |
| `zh` (Chinese) | Seen | `0.8178` | `0.8048` | `0.8256` | **`0.8261`** | `+0.0083` |
| `de` (German) | **Held-out (Unseen)** | `0.7878` | `0.7797` | `0.7861` | **`0.7893`** | `+0.0015` |
| `yo` (Yoruba) | **Held-out (Unseen)** | `0.8883` | `0.8772` | `0.9064` | **`0.9021`** | `+0.0138` |

### (b) Multi-Script Full-Corpus Retrieval (4,186,354 Total Passages, Top-100 Streaming FP32 HPS)

End-to-end exhaustive retrieval across **4,186,354 unjudged + judged Wikipedia passages** spanning four distinct writing systems (Hangul, Arabic, Devanagari, Latin):

| Language | Corpus Passages | `1_fp16_original` nDCG@10 | `potato-rag` v1.0 nDCG@10 | nDCG@10 Gain | `1_fp16_original` MRR@10 | `potato-rag` v1.0 MRR@10 | Paired Bootstrap 95% CI (nDCG@10) |
|---|---:|---:|---:|---:|---:|---:|---|
| `ko` (Korean) | `1,486,752` | `0.6277` | **`0.6405`** | **`+1.28%p`** | `0.7043` | `0.7020` | `+0.0128 [-0.0110, +0.0370]` |
| `ar` (Arabic) | `2,061,414` | `0.7149` | **`0.7199`** | **`+0.50%p`** | `0.7508` | `0.7487` | `+0.0050 [-0.0008, +0.0111]` |
| `hi` (Hindi) | `506,264` | `0.5174` | **`0.5350`** | **`+1.76%p`** | `0.5515` | `0.5664` | **`+0.0176 [+0.0004, +0.0349]`** (significant) |
| `sw` (Swahili) | `131,924` | `0.6967` | **`0.7056`** | **`+0.89%p`** | `0.7315` | `0.7359` | `+0.0089 [-0.0036, +0.0223]` |
| **Macro Mean / Total** | **`4,186,354`** | **`0.6392`** | **`0.6503`** | **`+1.11%p`** | **`0.6845`** | **`0.6883`** | — |

### (c) Mixed K-Quant Architecture & QAT Distillation Recipe

`potato-rag` enforces `G = 32` group-scale Learned Step Size Quantization (LSQ) over `QK_K = 256` superblock-aligned dimensions (`hidden_size = 768 = 3 × 256`, `intermediate_size = 3072 = 12 × 256`), mapped losslessly into standard GGML `BlockQ4K` (`144 B`) and `BlockQ3K` (`110 B`) structures (`136` total GGUF tensors, reconstruction cosine `min = 0.999886`, `mean = 0.999955`):

| Backbone Component | Layers | Quantization Scheme | GGUF Tensor Count | GGUF Payload Size | Design Rationale |
|---|---|---|---:|---:|---|
| Word Embedding Table (`250,048 × 768`) | — | **`Q4_K`** (`[-8, 7]` LSQ) | `1` | `108.02 MiB` (`Q4_K` total `129.59 MiB`) | Preserves rare multilingual subword geometry (`weight_decay = 0.0`) |
| Multi-Head Self-Attention (`qkv`, `o`) | Layers `0–11` (all) | **`Q4_K`** (`[-8, 7]` LSQ) | `24` | (included in `Q4_K` total) | Protects RoPE (`theta = 160,000`) token interaction fidelity across all depths |
| Early GEGLU FFN (`up_gate`, `down`) | Layers `0–2` | **`Q4_K`** (`[-8, 7]` LSQ) | `6` | (included in `Q4_K` total) | Protects early cross-script feature extraction |
| Late GEGLU FFN (`up_gate`, `down`) | Layers `3–11` | **`Q3_K`** (`[-4, 3]` LSQ) | `18` | `26.10 MiB` (`27,371,520 B`) | Aggressive 3-bit compression where FFN redundancy is highest |
| `token_type_embeddings`, all `LayerNorm`s & Linear Biases | All | **`FP32`** (Unquantized) | `87` | `0.33 MiB` (`340,992 B`) | Prevents Post-LayerNorm representation collapse |

**Training & Verification Pipeline Summary:**
- **Formal Invariant Verification First:** Core quantization bounds, Z-score alignment degeneracy guards, multi-positive false-negative masking (`positives_never_masked`), diagonal-free `QUARTO`, and `FP32MasterState`-only merging were specified and proved without `sorry` or custom `axiom`s in pure Mathlib-free **Lean 4** (`formal/`), cross-checked against Python via differential oracle tests.
- **Offline Dual-Teacher Score Alignment:** Sequential 2-pass extraction from `Qwen/Qwen3-Embedding-4B` (dense cosine) and `BAAI/bge-m3` (`0.4 * dense + 0.2 * sparse + 0.4 * colbert`), aligned via corpus-wide streaming Welford Z-score statistics rather than noisy per-query Min-Max scaling.
- **4-Term FP32 HPS Loss:** `0.6 * SD-KL (tau=0.05)` + `0.4 * Multi-Positive Masked InfoNCE (tau=0.05, margin=+0.1)` + `1.0 * QUARTO` (query-length-adaptive two-sided off-diagonal isotropy regularization) + `0.5 * L_AD` (frozen single late-layer `layer 9` self-teacher attention relation KL).
- **`FP32MasterState` Merging & MSE Scale Recalibration:** Checkpoints are merged strictly in FP32 master weight space (`epochs = 2`, `1,270` steps on `MIRACL` 16 languages, single-language batches with multinomial `alpha = 0.5` and `GradCache` effective batch size `64`), followed immediately by a 61-point `[0.45, 1.15] × s_minmax` MSE-optimal `G = 32` block scale recalibration.

---

## Limitations & Roadmap (Transparent Disclosure)

1. **Custom GGUF Architecture Key (`dq_gte_multilingual`) — Not Yet a `llama.cpp` / `Ollama` Drop-In:**
   `{{GGUF_FILENAME}}` strictly follows the **GGUF v3** binary container specification (`32`-byte tensor alignment, standard GGML `BlockQ4K` / `BlockQ3K` / `F32` tensor layouts). However, because it declares `general.architecture = "dq_gte_multilingual"` to capture `gte-multilingual-base`'s exact NeOX RoPE, `[up; gate]` GEGLU FFN, and Post-LayerNorm wiring, it **cannot** currently be loaded directly by unmodified `llama.cpp` or `Ollama` binaries. Use the bundled zero-dependency Rust engine (`dq-embedder-rs`) for GGUF v3 execution, or `transformers` / `sentence-transformers` with the included `model.safetensors`.
2. **`dq-embedder-rs` v1.0 Is a Zero-Crate Scalar Reference Engine (SIMD/GEMM Planned for v1.1):**
   `dq-embedder-rs` v1.0 intentionally uses **zero external crates** (`Cargo.toml` `[dependencies]` empty) and `#![deny(unsafe_code)]` with multi-threaded (`std::thread::scope`) scalar fused dequant-dot kernels. Version 1.0 prioritizes memory efficiency (`160.61 MiB` `VmRSS`, `175.29 ms` cold start), memory safety, and exact numerical parity (`0.999758` mean cosine; measured scalar CPU latency on 14 threads: `202.90 ms` at `batch=1, seq_len=32` and `805.72 ms` at `batch=1, seq_len=128`). Hardware SIMD (`AVX2`/`AVX-512`/`NEON`) and tiled GEMM batch acceleration are scheduled for **v1.1**.
3. **Training Domain & Sequence Length Scope:**
   QAT distillation was conducted exclusively on the Apache-2.0 **MIRACL** Wikipedia retrieval corpus across 16 languages at `max_seq_length = 512`, with zero-forgetting transfer verified on 2 sealed unseen languages (`de`, `yo`). Specialized vertical domains (code, legal, clinical) and full `8,192`-token long-context retrieval intervals have not yet been re-benchmarked under QAT and remain future work.

---

## License & Attribution

- **Model Weights & Code License:** Released under the **[Apache License 2.0](LICENSE)**.
- **Upstream Attributions:**
  - Base student model: [`Alibaba-NLP/gte-multilingual-base`](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) (Apache-2.0)
  - Training & evaluation dataset: [`miracl/miracl`](https://huggingface.co/datasets/miracl/miracl) and [`miracl/miracl-corpus`](https://huggingface.co/datasets/miracl/miracl-corpus) (Apache-2.0)
  - Offline teacher models used during training signal extraction: [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) (Apache-2.0) and [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT)

## Citation

If you use `potato-rag`, `dq-embedder-rs`, or the mixed K-Quant QAT distillation recipe, please cite `potato-rag` alongside the upstream base model, teachers, and dataset:

```bibtex
@misc{potatorag2026,
  title        = {potato-rag: Mixed K-Quant (Q4_K/Q3_K) Dual-Teacher Distilled Multilingual Embeddings for Low-Memory CPU RAG},
  author       = {potato-rag Contributors},
  year         = {2026},
  howpublished = {https://huggingface.co/{{HF_REPO_ID}}},
  note         = {Source code and pure Lean 4 / pure std Rust implementation: {{GITHUB_REPO_URL}}}
}

@inproceedings{zhang2024mgte,
  title     = {mGTE: Generalized Long-Context Text Representation and Reranking Models for Multilingual Text Retrieval},
  author    = {Xin Zhang and Yanzhao Zhang and Dingkun Long and Wen Xie and Ziqi Dai and Jialong Tang and Huan Lin and Baosong Yang and Pengjun Xie and Fei Huang and Meishan Zhang and Wenjie Li and Min Zhang},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track},
  year      = {2024}
}

@article{zhang2023miracl,
  title   = {MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse Languages},
  author  = {Xinyu Zhang and Nandan Thakur and Odunayo Ogundepo and Ehsan Kamalloo and David Alfonso-Hermelo and Xiaoguang Li and Qun Liu and Mehdi Rezagholizadeh and Jimmy Lin},
  journal = {Transactions of the Association for Computational Linguistics},
  volume  = {11},
  pages   = {1114--1131},
  year    = {2023}
}

@article{zhang2025qwen3embedding,
  title   = {Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models},
  author  = {Yanzhao Zhang and Mingxin Li and Dingkun Long and Xin Zhang and Huan Lin and Baosong Yang and Pengjun Xie and An Yang and Dayiheng Liu and Junyang Lin and Fei Huang and Jingren Zhou},
  journal = {arXiv preprint arXiv:2506.05176},
  year    = {2025}
}

@inproceedings{chen2024bgem3,
  title     = {M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation},
  author    = {Jianlv Chen and Shitao Xiao and Peitian Zhang and Kun Luo and Defu Lian and Zheng Liu},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2024},
  year      = {2024}
}
```
