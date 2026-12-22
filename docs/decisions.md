# DQ-embedder 설계 정본 (Architecture & Design Decisions)

이 문서는 `DQ-embedder` 프로젝트의 확정 설계 결정(`D-001` ~ `D-009`)과 단계별 검증 실측 기록을 관리하는 단일 정본(Single Source of Truth)이다.
모든 `.agents/rules/` 규율 문서, `formal/` 순수 Lean 4 명세 및 `dq_oracle` JSON Reference Oracle, 그리고 후속 Python 구현은 본 문서를 기준으로 동기화한다.

---

## D-001: 학생·교사 모델 및 학습 트랙 고정

- **학생 모델(Student):** `Alibaba-NLP/gte-multilingual-base`로 고정한다.
  - 구조 제원: Transformer 12층(`num_layers = 12`), 은닉 차원 `hidden_size = 768`, FFN 중간 차원 `intermediate_size = 3072`, `CLS` 토큰 풀링 후 L2 정규화.
- **오프라인 2교사(Offline Dual Teachers):** 아래 두 모델을 오프라인 추출 교사로 고정한다.
  1. `Qwen3-Embedding-4B` (밀집 임베딩 유사도 점수)
  2. `BGE-M3` (Dense · Sparse · ColBERT 하이브리드 순위 점수)
- **제외 트랙:** 트랙 B(`BitNet` 계열 아키텍처 전환) 및 트랙 C(동결 자기 교사 단독 1에폭 `Tail-Patch Q4_K` MVP)는 범위에서 제외한다.

---

## D-002: 순수 Lean 4 선행 명세 및 정본 연동 계약

- **선행 형식 명세:** Python 학습·추출 코드를 작성하기 전에 `formal/` 디렉토리의 **Mathlib 없는 순수 Lean 4 프로젝트**로 알고리즘 밑그림, 수준 B 핵심 불변식 증명(`sorry` 및 임의 `axiom` 금지), 그리고 실행 가능한 JSON Reference Oracle(`dq_oracle` → `tests/fixtures/oracle_snapshot.json`)을 먼저 고정한다.
- **정본 불일치 시 정지점(STOP):** 후속 Python 구현 또는 단위 테스트 작성 중 `formal/`의 Lean 4 명세(타입 제약, 불변식, `dq_oracle` 기준 출력)와 어긋나는 동작·수식·경계 조건이 발견되면 Python 코드를 임의로 우회 수정하지 않고 즉시 **정지점(STOP)**에서 멈춰 사용자에게 보고한다.

---

## D-003: 혼합 K-Quant 양자화 정책 (`Q4_K` / `Q3_K` / `Q2_K` / `FP32`)

- **지원 스킴 명세:**
  - `Q4_K` (LSQ): 부호 있는 4비트 정수 격자 `[-8, 7]` 기반 Learned Step Size Quantization.
  - `Q3_K` (LSQ): 부호 있는 3비트 정수 격자 `[-4, 3]` 기반 Learned Step Size Quantization.
  - `Q2_K` (SEQ): 영점 제외 대칭 4준위 신축 격자(`{-1, -1/3, +1/3, +1} * alpha`, 인덱스 `[0, 3]`) 기반 Stretched Elastic Quantization.
  - `FP32`: 비양자화 32비트 부동소수점.
- **블록·슈퍼블록 정렬 규약:**
  - 서브블록(그룹) 스케일 단위: **32원소 그룹 스케일** (`subblockSize = 32`).
  - 슈퍼블록 차원 정렬: 양자화 대상 차원은 반드시 **`dim % 256 == 0`** (`superblockSize = 256`)을 만족해야 한다. 학생 모델의 `hidden = 768` (`3 * 256`) 및 `FFN = 3072` (`12 * 256`)는 이를 충족하며, `256 % 32 == 0`이므로 모든 슈퍼블록 정렬 차원은 32원소 그룹 스케일로 정확히 분할된다.
- **기본 레이어 양자화 프로필 (`layerSchemePolicy`):**
  - 어휘 임베딩 테이블(`Embedding`): `Q4_K`
  - 초반 25% 레이어(`0~2층`) 선형 투영 및 전체 레이어(`0~11층`) 어텐션(`Attention`) 투영: `Q4_K` (LSQ)
  - 후반부 레이어(`3~11층`) FFN 투영: `Q3_K` (LSQ) (`Q2_K`(SEQ)는 공격적 압축 실험 스킴으로 명세하되 기본 프로필은 `Q3_K` 고정)
  - 모든 정규화 레이어(`LayerNorm` / `RMSNorm`): **항상 `FP32`**
- **역전파 기울기 추정(STE):** 표준 LSQ / SEQ Straight-Through Estimator를 사용한다. 입력이 클리핑 구간(`[qMin * step, qMax * step]` 또는 `[-alpha, +alpha]`) 내부에 있을 때만 기울기 마스크(`steMask = true`)를 통과시키고 구간 밖에서는 차단한다. 반올림 규약은 IEEE-754 / PyTorch `torch.round`와 동일한 `roundHalfToEven`으로 통일한다.

---

## D-004: 외부 2교사 3항 증류 손실 및 FP32 HPS 경계

- **Phase 0 손실 구성:** 외부 2교사 전용 **3항 결합 손실(`SD-KL` + `Masked InfoNCE` + `GOR`)**로 고정한다. Phase 0에서는 동결 자기 교사 증류(`Self-KD`)를 제외한다.
- **FP32 고정밀 채점 경계(HPS, `FP32Score`):** 순전파가 저비트 가짜 양자화 및 BF16/FP16으로 실행되더라도, 최종 `CLS` 풀링 L2 정규화, 코사인 유사도 계산, 교사 점수 결합, 거짓 음성 마스킹, 그리고 3항 손실 계산은 반드시 **FP32 정밀도(`FP32Score` 경계)**에서 수행한다.
- **교사 점수 정규화 및 결합 (`combineTeacherScores`):**
  - 각 질의의 후보군(`K <= 16`) 내부에서 두 교사(`Qwen3-Embedding-4B`, `BGE-M3`)의 점수 벡터 $s$를 각각 `[0, 1]` 구간으로 Min-Max 정규화한다: $\mathrm{span} = \max(s) - \min(s)$에 대해 $\mathrm{span} \le 10^{-12}$인 퇴화 상수 구간에서는 모든 원소를 `0.0`으로 반환해 `0/0`(`NaN`)을 방지하고, 그 외에는 $(s_k - \min(s)) / \mathrm{span}$을 사용한다.
  - 정규화된 두 교사 점수를 $\tilde{s}^{(T)} = w_{\mathrm{qwen}} \hat{s}^{(\mathrm{qwen})} + w_{\mathrm{bge}} \hat{s}^{(\mathrm{bge})}$로 가중 결합한다. 기본 결합 가중치는 **`0.5 : 0.5`**(`w_qwen = 0.5`, `w_bge = 0.5`)이다.
- **거짓 음성 마스킹 (`falseNegativeMask`):**
  - 통합 교사 점수 기준으로 정답(`posIdx`) 점수 대비 **`+0.1` 마진 이상**(`cand_score >= pos_score + 0.1`)인 음성 후보(`candIdx != posIdx`)를 거짓 음성(`true`)으로 마스킹하여 `Masked InfoNCE` 분모에서 제외한다.
  - 정답 인덱스(`posIdx`)는 어떤 점수 분포에서도 절대 마스킹되지 않는다(`positive_never_masked`).
- **3항 손실 세부 정의 및 기본 결합 가중치 (`totalDistillLoss`):**
  1. **`SD-KL` (`tau_kd = 0.05`):** 통합 교사 점수 분포 $P_T = \mathrm{softmax}(s^{(T)} / \tau_{\mathrm{kd}})$와 학생 점수 분포 $P_S = \mathrm{softmax}(s^{(S)} / \tau_{\mathrm{kd}})$ 사이의 KL 발산 $L_{\mathrm{SD\text{-}KL}} = \sum_k P_T(k)(\log P_T(k) - \log P_S(k))$ (수치 안정성을 위해 max-shift `logSumExp` 사용).
  2. **`Masked InfoNCE` (`tau_s = 0.05`):** 거짓 음성으로 마스킹되지 않은 활성 후보 집합 $\mathcal{A} = \{k \mid \neg \mathrm{mask}[k]\}$에 대해 $L_{\mathrm{MaskedInfoNCE}} = -\left((s^{(S)}_{\mathrm{pos}} / \tau_s) - \log \sum_{k \in \mathcal{A}} \exp(s^{(S)}_k / \tau_s)\right)$.
  3. **`GOR` (Global Orthogonal Regularization):** 배치 내 정규화 임베딩 간 코사인 유사도 행렬에서 **대각 원소(`i == j`)를 엄격히 제외**(`gor_excludes_diagonal`)한 비대각 쌍 집합 $P = \{(i, j) \mid i \neq j\}$의 제곱 유사도 평균 $L_{\mathrm{GOR}} = \frac{1}{|P|} \sum_{(i, j) \in P} s_{ij}^2$ ($|P| = 0$, 즉 단일 샘플 이하일 때는 `0.0`).
  4. **총 증류 손실 결합:** $L_{\mathrm{total}} = w_{\mathrm{sd\_kl}} L_{\mathrm{SD\text{-}KL}} + w_{\mathrm{infonce}} L_{\mathrm{MaskedInfoNCE}} + w_{\mathrm{gor}} L_{\mathrm{GOR}}$로 결합하며, 기본 가중치는 **`w_sd_kl = 1.0`, `w_infonce = 1.0`, `w_gor = 0.1`**로 고정한다(`formal/DqEmbedder/Loss.lean`, `formal/Main.lean` 정본 기준).

---

## D-005: `MIRACL` 단일 화이트리스트 · 사전 Prep · 2교사 샤드 규약

- **단일 데이터셋 화이트리스트:** 허용 데이터셋은 **`MIRACL` 단일 화이트리스트**로 고정한다(`isAllowedDataset .miracl = true`). `mMARCO` 등 기타 데이터셋은 설정 검증 단계에서 즉시 거부한다(`mmarco_rejected`).
- **1회 사전 Prep 파이프라인:**
  - `miracl/miracl`의 `topics` 및 `qrels`는 크기가 상한선 아래로 보장된 질의·정답 매핑 메타데이터로서 1회 Prep 단계에서 일괄 로드한다.
  - 대규모 본문 코퍼스인 `miracl/miracl-corpus`는 메모리에 일괄 적재하지 않고 언어별 스트리밍 필터로 순회하여 학습·추출용 정규화 JSONL을 사전 생성한다.
- **단일 언어 배치 및 결정론적 샤딩:**
  - 모든 미니배치는 단일 언어 레코드로만 구성한다(`SingleLangBatch`, `batch_is_monolingual`). 언어 간 샘플링 비율은 다항 분포 평활화 계수 **`alpha = 0.5`**를 따른다.
  - 샤드 배정은 내장 `hash()` 대신 **`hashlib.sha256`** 다이제스트 기반 결정론적 모듈러 연산(`deterministicShardIndex`, `0 <= idx < num_shards`)을 사용한다.
- **2교사 오프라인 샤드 포맷 (`TeacherShardRecord`):**
  - **JSONL 매니페스트 + `.safetensors` 텐서 파일** 분리 저장 구조를 사용한다.
  - 저장 항목: 질의/문서 ID, 언어 코드, FP16 L2 정규화 임베딩 벡터(`.safetensors`), 상위 **`K = 16`** 후보에 대한 두 교사(`Qwen3-Embedding-4B`, `BGE-M3`) 각각의 **FP32 점수**.
  - **원시 어텐션 맵(raw attention maps)의 디스크 저장은 절대 금지**한다.

---

## D-006: 원자적 체크포인트 · 스트리밍 재개 · `FP32MasterState` 전용 병합

- **체크포인트 필수 상태 (`FP32MasterState`):**
  - 학생 FP32 마스터 가중치 및 학습 가능한 양자화 스케일 파라미터
  - 옵티마이저 상태 및 학습률 스케줄러 상태
  - RNG 시드 상태
  - 스트리밍 커서 `StreamCursor = (step, epoch, shard_id, record_offset)`
- **원자적 교체 (`tempfile` + `os.replace`):**
  - 체크포인트는 반드시 임시 파일/디렉토리(`tempfile`)에 기록을 완료한 뒤 `os.replace`로 커밋 포인터를 원자적 교체한다.
  - 저장 도중 중단·실패가 발생해도 직전 커밋된 정상 체크포인트는 보존되어야 하며(`failed_save_preserves_committed`), 재개 시 커서 `(step, epoch, shard_id, record_offset)`가 정확히 복원되어야 한다(`resume_restores_cursor`).
- **병합 타입 분리 강제:**
  - 학습용 `FP32MasterState`와 양자화 내보내기용 `QuantizedExportState`를 별도 타입으로 엄격히 분리한다.
  - 체크포인트 병합(`mergeMasterStates`)은 오직 **`FP32MasterState` 타입 간에만 허용**하며 저비트 양자화 상태 병합을 원천 차단한다.

---

## D-007: 외부 패키지 의존성 최소·단계별 승인 정책

- 외부 Python 패키지는 사전 일괄 설치하지 않으며(Phase 0-A 외부 의존성 **0개**), 구현 단계에서 실제로 필요한 시점마다 **사용자 명시 승인 후 하나씩** 추가한다.

---

## D-008: Phase 1 CJK 시범 범위 및 실행 인프라

- **대상 언어:** MIRACL `["ko", "ja", "zh"]` 3개 언어로 CJK 시범 범위를 고정한다(Train **5,657질의** / Dev **1,466질의**; CJK 시범 검증 성공 후 GCP 환경에서 다국어로 확장).
- **영구 저장소 루트:** Google Drive 마운트 경로 `/content/drive/MyDrive/analytics/dq` 아래에 산출물 디렉토리(`data/miracl_prep/`, `shards/`, `checkpoints/`, `logs/`)를 단일 관리한다.
- **GPU 및 정밀도:** `fp16` 혼합 정밀도를 기본으로 사용한다(Colab Pro **T4** 우선 시도 → VRAM OOM 또는 처리량 부족 시 **L4** 전환; 단, `D-003`·`D-004`·`D-006`에 따라 FP32 마스터 가중치, 옵티마이저 상태, 정규화 레이어, 그리고 HPS 채점·손실 경계는 모두 **FP32**를 유지한다).
- **BGE-M3 추출 방식:** 의존성 충돌 방지를 위해 `FlagEmbedding` 패키지를 설치하지 않고, `transformers` + `torch`만으로 `BAAI/bge-m3` 본체와 `sparse_linear.pt`·`colbert_linear.pt` 가중치를 직접 로드해 하이브리드 점수(`0.4 * dense + 0.2 * sparse + 0.4 * colbert`)를 계산한다.

---

## D-009: Phase 1-B 오프라인 2교사 추출 규약

- **추출 대상:** `train` 스플릿(`ko`, `ja`, `zh` 총 **5,657질의**)만 오프라인 교사 샤드로 추출한다(`dev` 스플릿 1,466질의는 평가 전용으로 분리 유지).
- **2-Pass 순차 추출 (동시 상주 금지):**
  1. **Pass 1 (`BAAI/bge-m3` 단독):** `BAAI/bge-m3`만 GPU에 로드해 후보군 하이브리드 점수(`bge_scores_fp32`)를 계산하고 중간 캐시에 원자적 저장한 뒤, 모델 참조 해제·`gc.collect()`·`torch.cuda.empty_cache()`·`torch.cuda.reset_peak_memory_stats()`로 VRAM을 완전 회수한다.
  2. **Pass 2 (`Qwen/Qwen3-Embedding-4B` 단독):** `Qwen/Qwen3-Embedding-4B`만 단독 로드해 후보군 유사도 점수(`qwen_scores_fp32`)와 FP16 정규화 문서 벡터(`qwen_doc_vecs_fp16`)를 산출하고 Pass 1 캐시와 결합해 최종 2교사 샤드(JSONL 매니페스트 + `.safetensors`)로 원자적 저장한다. 두 교사 모델의 GPU 동시 상주는 절대 금지한다.
- **문서 포맷 통일:** `title`이 비어 있지 않으면 `f"{title}\n{text}"`, 비어 있으면 `text`를 사용한다.
- **`BAAI/bge-m3` (`FlagEmbedding` 미설치 직접 추출):** `AutoModel` 백본 출력 위에 `sparse_linear.pt`(`Linear(hidden, 1)`, ReLU 활성화, `cls`/`eos`/`pad`/`unk` 및 패딩 제외 토큰별 최대 가중치 어휘 내적)와 `colbert_linear.pt`(`Linear(hidden, hidden)`, `CLS` 제외 토큰 L2 정규화 후 MaxSim 평균)를 직접 결합하며, 최종 점수 결합(`0.4 * dense + 0.2 * sparse + 0.4 * colbert`)은 반드시 **FP32 HPS** 경계에서 수행한다.
- **`Qwen/Qwen3-Embedding-4B` 추출 규약:** 토크나이저 `padding_side="left"` 및 `last_token_pool`을 사용한다. 질의에는 `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{query}` 프롬프트를 적용하고 문서에는 지시어를 붙이지 않으며, **FP32 HPS**에서 L2 정규화 및 코사인 유사도(`qwen_scores_fp32`)를 계산한 뒤 문서 벡터만 FP16(`qwen_doc_vecs_fp16`)으로 저장한다.
- **후보 선택 규칙 (`K <= 16`):** 질의당 주석 문서가 `K`개를 초과하면 양성(positive) 문서를 최우선 보존한 뒤 남은 슬롯을 음성(negative) 문서로 결정론적 순서로 채운다. 주석 문서가 `K`개 미만이면 더미 패딩 없이 실제 주석 문서(`1 <= num_candidates < K`)만 유효 후보로 유지한다.

---

## 검증 실측 기록 (Verification Records)

### Phase 0 CPU 전체 단위·차분 검증 실측 결과

- **실측 환경:** Google Colab CPU (`Linux-6.6.159+-x86_64`, Python `3.13.18`, `torch 2.14.1+cpu`, `safetensors 0.8.0`, `pytest 9.2.0`, `cuda_available: False`)
- **실행 명령 및 결과:** `pytest -v -m "not gpu and not external"` → **`37 passed in 13.12s`** (유료 GPU 비용 **USD 0**)

### Phase 1-A Colab CPU MIRACL CJK 전처리 실측 결과

- **회귀 테스트:** `pytest -v -m "not gpu and not external"` → **`45 passed in 9.70s`** (Google Colab CPU, Python `3.13.18`, `pytest 9.2.0`, 유료 GPU 비용 **USD 0**)
- **전처리 산출물 (`/content/drive/MyDrive/analytics/dq/data/miracl_prep/prep_manifest.json`):**
  - **Train:** 총 **5,657질의** (`ko 868`, `ja 3,477`, `zh 1,312`)
  - **Dev:** 총 **1,466질의** (`ko 213`, `ja 860`, `zh 393`)
  - **무결성 및 용량:** 전 언어·스플릿 `missing_doc_count = 0`, 정규화 JSONL 총 용량 **`55.411 MB`**
