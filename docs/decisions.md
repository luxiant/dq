# DQ-embedder 설계 정본 (Architecture & Design Decisions)

이 문서는 `DQ-embedder` 프로젝트의 확정 설계 결정(`D-001` ~ `D-012`)과 단계별 검증 실측 기록을 관리하는 단일 정본(Single Source of Truth)이다.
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
- **`D-010` 갱신 연결 (초기화 및 스케일 업데이트 안정화):** Phase 1-C(`D-010`)부터는 `G = 32` 블록 스케일 초기화에서 고전 LSQ Absmean 초기화를 폐기하고 **`[0.45, 1.15] × s_minmax` 61점 격자 탐색 기반 MSE-Optimal 초기화**(최소 하한 `1e-7` 보장)를 적용하며, 옵티마이저 스텝마다 스케일 파라미터에 **`±10%` 상대 변화율 클램핑** 및 **`s >= 1e-7`** 하한을 강제한다.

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
  4. **총 증류 손실 결합:** $L_{\mathrm{total}} = w_{\mathrm{sd\_kl}} L_{\mathrm{SD\text{-}KL}} + w_{\mathrm{infonce}} L_{\mathrm{MaskedInfoNCE}} + w_{\mathrm{gor}} L_{\mathrm{GOR}}$로 결합하며, 기본 가중치는 **`w_sd_kl = 1.0`, `w_infonce = 1.0`, `w_gor = 0.1`**로 고정한다(`formal/DqEmbedder/Loss.lean`, `formal/Main.lean` Phase 0 초기 기준).
- **`D-010` 갱신 연결 (Phase 1-C 검증 레시피 전환):** FP32 HPS 경계와 온도(`τ_KD = τ_NCE = 0.05`)는 그대로 유지하되, Phase 1-C(`D-010`)부터는 아래 항목으로 갱신·대체한다.
  1. **교사 점수 결합:** 평탄 쿼리 잡음 증폭과 쿼리 간 마진 왜곡을 유발하는 쿼리별 Min-Max `[0, 1]` 정규화를 **폐기**하고, 48개 샤드 전역 통계 $(\mu_Q, \sigma_Q)$·$(\mu_B, \sigma_B)$ 기반 **코퍼스 단위 Z-점수 정렬**(`alignTeacherScoresZScore`)로 전환한다.
  2. **대조 및 확산 정규화:** 단일 정답 `Masked InfoNCE`를 알려진 정답 집합 $P^+$ 전체를 분자에 합산하고 분모 네거티브에서 제외하는 **다중 정답 `MP-NCE`**(`positives_never_masked`)로 확장하며, 단일 축 `GOR`를 쿼리 길이 적응 가중치 기반 **양측 확산 정규화 `QUARTO`**로 확장한다.
  3. **4항 결합 증류 손실 및 단일 레이어 자기 교사 예외:** Phase 0에서 제외했던 전체 레이어 `Self-KD` 대신, 2단계 QAT에서 **동결 FP16 자기 교사 단일 후반 레이어(`layer 9`, `detach()` 필수) 어텐션 관계 KL (`L_AD`)**만 선택적으로 추가해 **4항 결합 손실(`w_sd = 0.6`, `w_nce = 0.4`, `w_quarto = 1.0`, `w_ad`)**을 정본으로 사용한다(T4 VRAM 부족 시 `w_ad = 0.0` 폴백 허용).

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
- **`D-010` 갱신 연결 (병합 후 MSE 스케일 재보정):** Phase 1-C(`D-010`)에서는 `FP32MasterState` 가중치 평균 병합 직후 병합된 FP32 마스터 가중치 분포에 맞춰 `G = 32` 블록별 **MSE-Optimal 스케일 재보정**(`recalibrateMergedMasterScales` / `merge_and_recalibrate_master_states`)을 수행해 선형 평균된 스케일의 격자 불일치 오차를 제거한다.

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

## D-010: Phase 1-C 검증 레시피 정본 (코퍼스 Z-정렬 · 4항 손실 · MSE 초기화 · 4그룹 최적화 · T4 안전장치)

Phase 1-C 학생 혼합 K-Quant QAT 학습 및 평가는 `D-003`·`D-004`·`D-006`을 아래 검증 레시피로 갱신·확장한 단일 정본을 따른다.

- **코퍼스 단위 Z-점수 교사 정렬 (`alignTeacherScoresZScore`):**
  - 쿼리별 Min-Max `[0, 1]` 정규화를 폐기하고, 48개 추출 샤드를 스트리밍(Welford / 1-pass 통계, 전체 리스트 적재 금지)으로 순회해 얻은 전역 평균·표준편차 $(\mu_Q, \sigma_Q)$, $(\mu_B, \sigma_B)$를 사용해 `BGE-M3` 점수를 `Qwen3-Embedding-4B` 점수 분포에 정렬한다:
    $$t_i = w_Q s_{Q,i} + w_B \left(\mu_Q + \frac{\sigma_Q}{\sigma_B}(s_{B,i} - \mu_B)\right)$$
  - 기본 결합 가중치는 **`w_Q = 0.5`, `w_B = 0.5`**이며, 퇴화 조건 **`sigma_B <= 1e-12`**에서는 Z-스케일 비율 항(`(sigma_Q / sigma_B) * (s_B - mu_B)`)을 **`0.0`**으로 처리해 `0/0` `NaN`을 원천 차단한다.
- **4항 결합 증류 손실 (`τ_KD = τ_NCE = 0.05`, FP32 HPS 강제):**
  1. **`SD-KL` (`w_sd = 0.6`):** 코퍼스 Z-정렬된 통합 교사 점수 분포와 학생 유사도 점수 분포 간 KL 발산(`tau_kd = 0.05`).
  2. **다중 정답 InfoNCE `MP-NCE` (`w_nce = 0.4`, `tau_nce = 0.05`):**
     - 질의의 알려진 정답 인덱스 집합 $P^+$ 전체를 분자에 합산($\sum_{p \in P^+} \exp(s_p / \tau_{\mathrm{NCE}})$)하고 분모의 네거티브 집합에서는 $P^+$를 제외한다.
     - 거짓 음성 마스킹(`falseNegativeMaskMultiPos`)은 비정답 후보($k \notin P^+$) 중 **`t_aligned(k) > max_{p ∈ P+} t_aligned(p) + 0.1`**인 후보만 마스킹(`true`)하며, $P^+$에 속한 모든 다중 정답 형제 인덱스는 절대 마스킹하지 않는다(`positives_never_masked`).
     - 활성 네거티브 집합 $\mathcal{N}_{\mathrm{active}} = \{k \notin P^+ \mid \neg \mathrm{mask}[k]\}$에 대해 $L_{\mathrm{MP\text{-}NCE}} = -\log \frac{\sum_{p \in P^+} \exp(s_p / \tau_{\mathrm{NCE}})}{\sum_{p \in P^+} \exp(s_p / \tau_{\mathrm{NCE}}) + \sum_{n \in \mathcal{N}_{\mathrm{active}}} \exp(s_n / \tau_{\mathrm{NCE}})}$로 계산한다.
  3. **양측 확산 정규화 `QUARTO` (`w_quarto = 1.0`):**
     - 쿼리 토큰 길이 $l_i$에 대한 길이 적응 가중치 $w_i = \mathrm{clamp}\!\left(\frac{\log_{10}(r)}{\log_{10}(\max(l_i, 2))},\, 0.25,\, 4.0\right)$ (`r = 64.0`)의 배치 평균 $\bar{w}$를 구한다.
     - 대각 원소(`i == j`)를 엄격히 배제한(`gor_excludes_diagonal`) 배치 내 쿼리 유사도 행렬 $S_Q$와 대표 정답 문서 유사도 행렬 $S_{D^+}$ 양측 비대각 제곱 코사인 평균에 $\bar{w}$를 적용한다: $L_{\mathrm{QUARTO}} = \bar{w} \cdot \frac{1}{2}\left(L_{\mathrm{GOR}}(S_Q) + L_{\mathrm{GOR}}(S_{D^+})\right)$.
  4. **단일 후반 레이어 어텐션 관계 KL `L_AD` (`w_ad = λ_a`):**
     - 12층 `gte-multilingual-base` 기준 **0-indexed `layer 9`** 단일 후반 레이어에서 **동결 FP16 자기 교사** 어텐션 확률 분포(`detach()` 필수)와 학생 어텐션 확률 분포 간 KL 발산을 **FP32 HPS**에서 계산한다(디스크에 원시 어텐션 맵 저장 금지는 `D-005` 그대로 유지).
     - 가중치 `λ_a`는 10스텝 드라이런에서 `L_AD` 그래디언트 노름이 `L_SD` 그래디언트 노름의 **10~20% 대역**이 되도록 보정하며, Colab T4 VRAM 여유가 부족할 경우 **`w_ad = 0.0`** 폴백을 허용한다.
  5. **총 손실 결합:** $L_{\mathrm{total}} = 0.6 L_{\mathrm{SD\text{-}KL}} + 0.4 L_{\mathrm{MP\text{-}NCE}} + 1.0 L_{\mathrm{QUARTO}} + w_{\mathrm{ad}} L_{\mathrm{AD}}$.
- **초기화 · 4그룹 최적화 · 배치 스케줄:**
  - **`G = 32` 블록별 MSE-Optimal 초기화 (`selectMseOptimalScale`):** 고전 LSQ Absmean 초기화를 폐기하고, 각 32원소 서브블록의 `s_minmax`(`Q4_K`: `max|w| / 7`, `Q3_K`: `max|w| / 3`, `Q2_K`: `max|w|`) 기준 **`[0.45, 1.15] × s_minmax` 61점 균등 격자 탐색**으로 재구성 MSE를 최소화하는 초기 스케일을 선택한다(최소 `1e-7` 보장).
  - **4그룹 `FP32 AdamW` 정책 (`paramGroupPolicy`):**
    1. Transformer 선형 가중치(`transformerLinear`): `lr = 1.5e-5`, **`weight_decay = 0.01`** (`100 bps`)
    2. 어휘·위치 임베딩(`wordEmbedding`): `lr = 1.0e-5`, **`weight_decay = 0.0`** (`0 bps`, 희소 토큰 비활성 행 영점 붕괴 방지)
    3. 양자화 그룹 스케일(`quantScale`): `lr = 1.5e-5`, **`weight_decay = 0.0`** (`0 bps`) + 옵티마이저 스텝당 **`±10%` 상대 클램핑**(`clampRelativeScaleUpdate`) 및 **`s >= 1e-7`** 하한 강제
    4. 정규화 레이어 및 모든 바이어스(`normAndBias`): `lr = 1.5e-5`, **`weight_decay = 0.0`** (`0 bps`)
  - **학습 스케줄 및 `GradCache`:** Cosine 감쇠 + 전체 스텝의 **5~10% 선형 웜업**, 총 **3에폭**; `GradCache` 마이크로배치 `q = 4` × `8` 청크 = **유효 배치 크기 `32`**(단일 언어 배치, 다항 샘플링 `α = 0.5`).
- **T4 FP16 수치·메모리 안전장치:**
  - `GradScaler(init_scale=8192.0, growth_interval=2000)`를 사용하며, 매 업데이트마다 `scaler.unscale_(optimizer)` → `clip_grad_norm_(1.0)` → `scaler.step(optimizer)` → `scaler.update()` 순서를 엄수한다.
  - 오버플로우로 옵티마이저 스텝이 스킵되어 **`scale_after < scale_before`**가 된 경우 해당 스텝에서는 학습률 스케줄러를 절대 전진시키지 않고 동결한다(`skipped_step_freezes_scheduler`).
  - 메모리 절감을 위해 `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`를 활성화하고, 학생 토크나이저는 반드시 **`padding_side = "right"`** + 위치 `0` **`[CLS]` 풀링**을 강제한다.
- **체크포인트 병합 재보정 및 평가 규약:**
  - **`FP32MasterState` 병합 + MSE 재보정:** 체크포인트 병합은 `FP32MasterState` 평균 병합 직후 병합된 FP32 마스터 가중치에 대해 `G = 32` **MSE-Optimal 스케일 재보정**(`recalibrateMergedMasterScales`)을 필수 적용한다.
  - **평가기:** FP32 HPS 고정 배치 추론으로 `dev_{ko,ja,zh}` Judged-Pool 지표를 주기 측정하고, 최종 Go/No-Go 게이트는 `ko` Full-Corpus 검색 평가로 판정한다.

---

## D-011: Phase 2 MIRACL 16개 언어 확장, `de`/`yo` 봉인 평가, L4 BF16 및 평가 가속

Phase 1-C CJK 시범 학습 및 `ko` Full-Corpus Go 판정을 바탕으로, Phase 2 다국어 확장 파이프라인을 아래와 같이 확정한다.

- **학습 및 봉인 평가 언어 분리 (Fail-Loud 격리):**
  - **학습 언어 16개 (`languages`):** `ar, bn, en, es, fa, fi, fr, hi, id, ja, ko, ru, sw, te, th, zh` (`train` + `dev` 스플릿).
  - **봉인 미학습 평가 언어 2개 (`heldout_eval_languages`, `dev` 전용):** `de`, `yo` (MIRACL에 `train` 스플릿이 없는 미학습 평가 언어).
  - `languages`와 `heldout_eval_languages` 사이에 교집합이 존재하면 설정 로드 즉시 `ValueError`로 Fail-Loud 차단하며, `de`/`yo`는 오프라인 2교사 추출(`teacher_extract`), 코퍼스 Z-점수 통계(`compute_corpus_score_stats`), QAT 학습 배치 구성에서 완벽히 차단·제외한다.
- **기존 CJK 산출물 무손실 재사용 및 증분 커밋:**
  - 기존 Phase 1-A CJK(`ko`, `ja`, `zh`) 정규화 JSONL과 Phase 1-B 48개 교사 샤드를 그대로 재사용하고, 신규 13개 학습 언어(`train`+`dev`)와 봉인 2개 언어(`de`, `yo` `dev`-only)만 증분 전처리·추출한다.
  - 전처리(`miracl_fetch`)는 언어 완료마다 `prep_manifest.json`을 원자적으로 증분 커밋하여 `en`(66개 분할) 등 대용량 언어 처리 중 세션 중단 시에도 기완료 언어를 보존·스킵한다.
  - 오프라인 추출(`teacher_extract`)은 기존 완료된 CJK 48개 샤드를 체크섬 대조 후 재계산 없이 스킵하되, `extract_manifest.json`에는 스킵된 기존 샤드와 새로 추출된 13개 언어 샤드가 모두 합쳐져 원자적으로 기록되도록 보장한다.
- **L4 네이티브 BF16 학습 및 체크포인트 격리:**
  - NVIDIA L4 네이티브 `amp_dtype = "bf16"`을 사용한다(`GradScaler(enabled=False)` 비활성; 단, `D-003`·`D-004`·`D-006`·`D-010`에 따라 최종 채점·4항 손실 HPS 경계, 정규화 레이어, 양자화 스케일, FP32 마스터 가중치 및 옵티마이저 상태는 모두 **FP32**를 유지한다).
  - Phase 1 CJK 체크포인트에서 이어 학습하지 않고 원본 `Alibaba-NLP/gte-multilingual-base` FP 가중치에서 신규 시작하며, 체크포인트 디렉토리는 `/content/drive/MyDrive/analytics/dq/checkpoints_phase2` 및 접두사 `checkpoint_prefix = "phase2c"`로 격리해 Phase 1 산출물을 보호한다.
- **Phase 2 배치 및 학습 스케줄:**
  - `effective_batch_size = 64` (`GradCache` `micro_batch_size = 2 × 32` 청크, 단일 언어 배치, 다항 샘플링 `alpha = 0.5`).
  - 기본 `epochs = 2` (10스텝 드라이런 실측 시간·예산에 따라 3에폭 상향 가능), `merge_last_k_epochs = 2`, `save_every_steps = 100`, `lambda_ad = 0.5` (드라이런 Gate 3 그래디언트 비율 재검증).
- **Judged-Pool 분리 리포트 및 Full-Corpus 평가 가속:**
  - Judged-Pool 평가는 `seen_languages`(16개 학습 언어)와 `heldout_eval_languages`(`de`, `yo`) 각각의 Macro nDCG@10·MRR@10 및 기준선 대비 Paired Bootstrap 95% CI를 분리 산출·표기한다.
  - Full-Corpus 평가 범위는 3,289만 패시지 `en`을 제외하고 다문자 대표 4개 언어 **`ko, ar, hi, sw`**에 대해 **`1_fp16_original` vs. `4_qat_merged_recalibrated` 2종**만 비교 평가한다.
  - 평가 가속 패치(FP32 HPS 불변 유지):
    1. `eval()` 추론 전용 가짜 양자화 가중치 캐싱 컨텍스트(`cached_eval_quantization(model)`)로 매 배치 `G = 32` 블록 양자화 반복을 제거하고 컨텍스트 종료(`finally`) 시 캐시를 즉시 해제한다.
    2. 고정 배치 크기 `full_corpus_eval_batch_size = 128`과 스트리밍 청크(4,096~8,192 패시지) 내부 텍스트 길이 순 정렬 인코딩 → 원래 문서 ID 역매핑으로 패딩 연산 낭비를 줄인다(최종 `[CLS]` L2 정규화 및 코사인 유사도는 `torch.float32` HPS 엄수).
    3. 언어당 원시 `docs-*.jsonl.gz` 분할을 **1회만 다운로드·로컬 캐싱**해 평가 대상 모델들이 공유 재사용한 뒤 해당 언어 평가 완료 즉시 삭제하며, 언어 1개가 끝날 때마다 중간 평가 리포트를 Google Drive에 원자적 저장해 재실행 시 완료 언어 자동 스킵을 지원한다.
- **A100 드라이런 실측 및 L4(22.03 GB) VRAM 최적화 조정:**
  - 초기 `micro_batch_size = 4`, `eval_batch_size = 64` 조건의 A100 10스텝 BF16 드라이런에서 6대 합격 게이트 전원 통과 및 `lambda_ad = 0.5` 적중을 확인했으나, `peak_vram_mb = 23,515.46 MB`로 실측되어 L4(`22.03 GB`) 한계를 소폭 초과했다.
  - L4 적합성 확보와 야간 무인 평가 OOM 방지를 위해 `effective_batch_size = 64`·`epochs = 2`·`amp_dtype = "bf16"`·`lambda_ad = 0.5`는 유지한 채 `micro_batch_size = 2`, `eval_batch_size = 32`, `full_corpus_eval_batch_size = 128`로 하향 조정하고, `expandable_segments:True` 및 평가·학습 전환 경계 CUDA 캐시 정리를 적용한다.

---

## D-012: Phase 3 표준 GGUF v3 `Q4_K`/`Q3_K` 익스포트 및 외부 크레이트 0개 경량 순수 `std` Rust 추론기

Phase 2-C 다국어 18개 언어 Go 판정 산출물(`checkpoints_phase2/phase2c_merged_recalibrated.pt`)을 배포·검증하기 위한 Phase 3 익스포트 포맷 및 로컬 CPU 추론 엔진 규약을 아래와 같이 확정한다.

- **`candle` / `llama.cpp` 100% 호환 표준 GGUF v3 포맷:**
  - 바이너리 컨테이너는 표준 GGUF v3(`magic = "GGUF"`, `version = 3`, `general.alignment = 32` 바이트 정렬, GGML 역순 차원 `[ne0, ne1] = [in_features, out_features]`)를 엄수하며, 텐서 타입은 표준 GGML 코드(`GGML_TYPE_F32 = 0`, `GGML_TYPE_Q3_K = 11`, `GGML_TYPE_Q4_K = 12`)만 사용한다.
  - `D-003`·`D-010`의 `G = 32` 대칭 LSQ 격자를 표준 GGML K-Quant 슈퍼블록(`QK_K = 256`)으로 무손실 구조 매핑한다:
    - **`BlockQ4K` (`144B`):** `d(f16, 2B)` + `dmin(f16, 2B)` + `scales([u8; 12])` + `qs([u8; 128])`. 대칭 정수 코드 `q_sym ∈ [-8, 7]`을 `q_u4 = q_sym + 8 ∈ [0, 15]`로 평행 이동하고 `d = max(s_b) / 63`, `dmin = 8 * d`, `sc = m = round(s_b / d)`로 패킹해 역양자화 시 `d * sc * q_u4 - dmin * m = (d * sc) * (q_u4 - 8)` 대칭 격자를 복원한다.
    - **`BlockQ3K` (`110B`):** `hmask([u8; 32])` + `qs([u8; 64])` + `scales([u8; 12])` + `d(f16, 2B)`. `G = 32` 블록 스케일을 인접한 16-원소 서브블록 쌍(`2g`, `2g + 1`)에 동일 매핑하고 `d = max(s_b) / 31`, `sc_signed = round(s_b / d) ∈ [0, 31]` (`+32` 오프셋 6비트 패킹), `q_u3 = q_sym + 4 ∈ [0, 7]` (`2`비트 `qs` + `1`비트 `hmask`)로 패킹한다.
    - 보조 임베딩(`token_type_embeddings`), 모든 `LayerNorm` 가중치·바이어스, 선형 투영 바이어스는 비양자화 `GGML_TYPE_F32`로 보존하며, 익스포트 시 모든 양자화 텐서의 패킹 후 역양자화 복원 코사인 유사도(`>= 0.9995`)를 자동 검증하고 미분류·누락 텐서 발견 시 즉시 Fail-Loud 차단한다.
- **외부 크레이트 0개 순수 `std` Rust 추론·패리티·벤치마크 엔진 (`rust/dq_embedder_rs`):**
  - `candle` 등 대형 ML 의존성의 빌드 무게를 피하기 위해 기본 Rust 추론기(`Cargo.toml`의 `[dependencies]` 완전 공백)는 **순수 `std`만** 사용해 구현한다.
  - `std::thread::scope` 기반 출력 행 분할 멀티스레드 직접 역양자화-내적(fused dequant-dot) 행렬곱과 **FP32 HPS** 순전파(Q4_K 단어 임베딩 룩업 + F32 `token_type_embeddings` + `LayerNorm` + 12층 RoPE Multi-Head Self-Attention + GEGLU FFN + Post-LayerNorm + `[CLS]` 풀링 + FP32 L2 정규화)로 18개 언어 골든 벡터(`parity_golden_vectors.json`) 수치 패리티 및 로컬 CPU 지연 시간·처리량·`VmRSS`/`VmHWM` 메모리 벤치마크를 먼저 완료하며, 필요 시 후속 단계에서 별도 피처로 선택적 `candle` 교차 검증을 분리 수행한다.
- **Phase 3-B / 3-C 실측 요약 및 `potato-rag` v1.0 오픈소스 공개 결정:**
  - **Phase 3-B (무료 Colab CPU GGUF v3 익스포트):** `phase2c_merged_recalibrated.pt`로부터 **`156.03 MiB`** (`163,611,552 B`, 원본 FP16 `611 MB` 대비 **74.5% 절감**, SHA256 `5a167046ac2ba0e283007ab677e4801e25aef1590cf1933f4f7fd77984efa7aa`) 표준 GGUF v3 단일 파일(`136`개 텐서: `Q4_K` 31개, `Q3_K` 18개, `F32` 87개; 양자화 텐서 49개 복원 코사인 최소 `0.999886` / 평균 `0.999955`) 및 18개 언어 24문장 골든 벡터 추출 완료.
  - **Phase 3-C (로컬 CPU 순수 `std` Rust `dq-embedder-rs` 검증):** 콜드 스타트 **`175.29 ms`**, 상주 메모리 **`VmRSS = 160.61 MiB`** (`VmHWM = 532.75 MiB`), 18개 언어 24문장 PyTorch↔Rust 코사인 유사도 평균 **`0.999758`** / 최소 **`0.999564`** (최대 절대 오차 `0.004405`), 14스레드 스칼라 참조 추론 `batch=1, seq=32` 평균 `202.90 ms` (`seq=128` 평균 `805.72 ms`) 실측 완료.
  - **`potato-rag` v1.0 공개 패키징:** Apache-2.0 라이선스 하에 표준 GGUF v3(`potato-rag-q4k-q3k.gguf`)와 동일한 QAT 양자화 격자로 이산화된 네이티브 `transformers >= 5.18` `GteModel` FP16 `model.safetensors`(`trust_remote_code=False` 및 `sentence-transformers` CLS+Normalize 메타데이터 포함, 재로드 패리티 `>= 0.999` 강제)를 단일 Hugging Face 저장소에 동시 배포한다. `dq-embedder-rs`의 SIMD(`AVX2`/`AVX-512`/`NEON`) 및 타일 GEMM 처리량 최적화는 메모리·패리티 기준선이 고정된 이후인 **v1.1** 로드맵으로 연기한다.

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

### Phase 1-B Colab T4 오프라인 2교사 전체 추출 실측 결과

- **실행 환경 및 조건:** Google Colab `Tesla T4` (`14.56 GB` VRAM), `torch 2.14.1+cu130`, `transformers 5.24.1`, `safetensors 0.8.0`, `amp_dtype = fp16`, `max_seq_length = 512`, `bge_batch_size = 16`, `qwen_batch_size = 8`
- **CPU 회귀 테스트:** `pytest -v -m "not gpu and not external"` → **`55 passed in 23.66s`**
- **100질의 드라이런 실측:**
  - Pass 1 (`BAAI/bge-m3` 단독): 피크 VRAM **`1,390.18 MB`** / 소요 시간 **`74.74s`**
  - Pass 2 (`Qwen/Qwen3-Embedding-4B` 단독): 피크 VRAM **`9,215.79 MB`** / 소요 시간 **`317.99s`** (VRAM 여유율 **`38.20%`**, `NaN`/`Inf` **`0`건**)
- **5,657질의 전체 추출 실측 (`ko 868`, `ja 3,477`, `zh 1,312`, 총 `59,947` 패시지, `48`개 샤드, 총 `297.07 MB`):**
  - Pass 1 (`BAAI/bge-m3` 단독): **`1,016.21s`**, 피크 VRAM **`1,417.73 MB`**
  - Pass 2 (`Qwen/Qwen3-Embedding-4B` 단독): **`10,835.13s`**, 피크 VRAM **`9,224.79 MB`** (VRAM 여유율 **`38.14%`**)
  - 총 소요 시간 및 무결성: **`197.52`분**, `has_zero_non_finite = true`
- **영구 산출물 경로:**
  - 매니페스트: `/content/drive/MyDrive/analytics/dq/shards/extract_manifest.json`
  - 실측 리포트: `/content/drive/MyDrive/analytics/dq/logs/phase1b_full_extract_report.json`

### Phase 1-C Colab L4 혼합 K-Quant QAT 본 학습 및 FP32 HPS 최종 평가 실측 결과

- **본 학습 실측 (NVIDIA L4 `22.03 GB` VRAM, `amp_dtype = fp16`, `lambda_ad = 0.5`):**
  - **완주 지표:** 3에폭 총 **534스텝** 완주, 총 소요 시간 **`7,693.01s`** (`2.14`시간), 스킵 스텝 **`0`건**, `final_grad_scaler_scale = 8192.0`.
  - **체크포인트 산출물 (`/content/drive/MyDrive/analytics/dq/checkpoints/`):** `phase1c_epoch_1.pt`, `phase1c_epoch_2.pt`, `phase1c_epoch_3.pt` 및 후반 에폭 `FP32MasterState` 병합 + `G = 32` MSE 스케일 재보정 체크포인트 `phase1c_merged_recalibrated.pt`.
- **최종 FP32 HPS 4종 비교 실측 결과 (Go 판정):**
  - **MIRACL CJK Dev Judged-Pool (총 1,466질의: `ko 213`, `ja 860`, `zh 393`):**
    1. `1_fp16_original` (기준선): Macro nDCG@10 **`0.8096`** (`ko 0.7866` / `ja 0.8261` / `zh 0.8161`), Macro MRR@10 **`0.7947`**
    2. `2_ptq_step0_mse` (0-step MSE 초기화 PTQ): Macro nDCG@10 **`0.8025`** (Paired Bootstrap 95% CI: `-0.0077 [-0.0134, -0.0018]`)
    3. `3_qat_final_epoch` (3에폭 최종 QAT): Macro nDCG@10 **`0.8263`** (Paired Bootstrap 95% CI: `+0.0182 [+0.0122, +0.0240]`)
    4. **`4_qat_merged_recalibrated` (`FP32MasterState` 병합 + MSE 재보정): Macro nDCG@10 `0.8289`** (`ko 0.8029` / `ja 0.8480` / `zh 0.8357`), Macro MRR@10 **`0.8146`**, Paired Bootstrap 95% CI **`+0.0204 [+0.0141, +0.0267]`**
  - **`ko` Full-Corpus 검색 평가 (1,486,752 패시지, 213질의, Top-100 Streaming FP32 HPS):**
    1. `1_fp16_original`: nDCG@10 **`0.6277`**, MRR@10 **`0.7047`**
    2. `2_ptq_step0_mse`: nDCG@10 **`0.6125`**, MRR@10 **`0.6951`**
    3. `3_qat_final_epoch`: nDCG@10 **`0.6374`**, MRR@10 **`0.6950`**
    4. **`4_qat_merged_recalibrated`: nDCG@10 `0.6399`** (원본 FP16 대비 **`+0.0122`** 향상), MRR@10 **`0.6962`**

### Phase 2-C Colab L4 BF16 16개 언어 본 학습 및 18개 언어 FP32 HPS 최종 평가 실측 결과 (Go 판정)

- **L4 10스텝 BF16 드라이런 실측 (NVIDIA L4 `22.03 GB` VRAM, `amp_dtype = bf16`, `micro_batch_size = 2`, `eval_batch_size = 32`, `full_corpus_eval_batch_size = 128`):**
  - **6대 합격 게이트:** 전원 통과 (`all_gates_passed = true`)
  - **메모리 및 기울기 보정:** 피크 VRAM **`11,746.37 MB`** (VRAM 여유율 **`47.94%`**), `lambda_ad = 0.5` (`grad_ad / grad_sd = 14.31%`), 체크포인트 재개 다음 스텝 손실 차 **`0.0`**.
- **L4 BF16 본 학습 실측 (16개 학습 언어, `effective_batch_size = 64`, `epochs = 2`, `lambda_ad = 0.5`):**
  - **완주 지표:** 16개 언어 2에폭 **1,270스텝** 무중단 완주, 총 소요 시간 **`56,836.39s`** (`15h 47m 16s`), 스킵 스텝 **`0`건**.
  - **손실 수렴 추이:** `QUARTO` **`0.4407 → 0.0098`**, `L_AD` **`0.0738 → 0.0344`**.
  - **최종 병합·재보정 체크포인트:** `checkpoints_phase2/phase2c_merged_recalibrated.pt`.
- **최종 FP32 HPS 18개 언어 Judged-Pool 4종 비교 실측 결과 (Go 판정):**
  - **Seen 16개 학습 언어 (`ar, bn, en, es, fa, fi, fr, hi, id, ja, ko, ru, sw, te, th, zh`):**
    1. `1_fp16_original` (기준선): Macro nDCG@10 **`0.8433`** (Macro MRR@10 **`0.8280`**)
    2. `2_ptq_step0_mse`: Macro nDCG@10 **`0.8387`** (Paired Bootstrap 95% CI: `-0.0040 [-0.0056, -0.0023]`)
    3. `3_qat_final_epoch`: Macro nDCG@10 **`0.8537`** (Paired Bootstrap 95% CI: `+0.0108 [+0.0091, +0.0126]`)
    4. **`4_qat_merged_recalibrated`: Macro nDCG@10 `0.8537`** (Macro MRR@10 **`0.8392`**, Paired Bootstrap 95% CI **`+0.0109 [+0.0091, +0.0127]`** 통계적 유의 향상)
  - **Held-out 봉인 2개 미학습 언어 (`de`, `yo`):**
    1. `1_fp16_original` (기준선): Macro nDCG@10 **`0.8381`** (Macro MRR@10 **`0.8052`**)
    2. `2_ptq_step0_mse`: Macro nDCG@10 **`0.8284`**
    3. `3_qat_final_epoch`: Macro nDCG@10 **`0.8462`**
    4. **`4_qat_merged_recalibrated`: Macro nDCG@10 `0.8457`** (Macro MRR@10 **`0.8190`**, Paired Bootstrap 95% CI **`+0.0049 [-0.0058, +0.0166]`**, 망각 **`0`**; `de` **`0.7878 → 0.7893`**, `yo` **`0.8883 → 0.9021`**)
  - **언어별 종합:** 전체 18개 언어 중 **17개 언어에서 원본 FP16 기준선 상회** (`te`만 `0.9952 → 0.9942`로 천장 포화 구간 유지).
- **4개 다문자 언어 Full-Corpus 전수 검색 평가 (총 `4,186,354`문서, Top-100 Streaming FP32 HPS, 총 소요 시간 `3h 59m 35s`, `1_fp16_original` → `4_qat_merged_recalibrated`):**
  - `ko` (`1,486,752`문서): nDCG@10 **`0.6277 → 0.6405`** (**`+1.28%p`**)
  - `ar` (`2,061,414`문서): nDCG@10 **`0.7149 → 0.7199`** (**`+0.50%p`**)
  - `hi` (`506,264`문서): nDCG@10 **`0.5174 → 0.5350`** (**`+1.76%p`**, Paired Bootstrap 95% CI **`[+0.0004, +0.0349]`** 통계적 유의 향상)
  - `sw` (`131,924`문서): nDCG@10 **`0.6967 → 0.7056`** (**`+0.89%p`**)
