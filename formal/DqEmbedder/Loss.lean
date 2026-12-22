namespace DqEmbedder

/-- FP32 고정밀 채점(HPS) 경계 래퍼 타입 (D-004).
    저비트/반정밀 텐서가 명시적 승격 없이 유사도 및 손실 계산에 유입되는 것을 타입 수준에서 구분한다. -/
structure FP32Score where
  val : Float
  deriving Repr

namespace FP32Score

def promote (x : Float) : FP32Score := ⟨x⟩

end FP32Score

/-- 후보군 내 점수를 [0, 1] 구간으로 Min-Max 정규화한다(퇴화 상수 구간은 0.0 반환). -/
def minMaxNormalizeScores (scores : List FP32Score) : List FP32Score :=
  match scores with
  | [] => []
  | s0 :: rest =>
    let minVal := rest.foldl (fun acc s => if s.val < acc then s.val else acc) s0.val
    let maxVal := rest.foldl (fun acc s => if acc < s.val then s.val else acc) s0.val
    let span := maxVal - minVal
    if span ≤ 1.0e-12 then
      scores.map (fun _ => ⟨0.0⟩)
    else
      scores.map (fun s => ⟨(s.val - minVal) / span⟩)

/-- 두 오프라인 교사(Qwen3-Embedding-4B, BGE-M3) 점수를 후보군 내 정규화 후 가중 결합한다 (Phase 0 보존용, D-004). -/
def combineTeacherScores
    (qwen3Scores bgeM3Scores : List FP32Score)
    (wQwen3 : FP32Score := ⟨0.5⟩)
    (wBgeM3 : FP32Score := ⟨0.5⟩) : List FP32Score :=
  let normQwen3 := minMaxNormalizeScores qwen3Scores
  let normBgeM3 := minMaxNormalizeScores bgeM3Scores
  List.zipWith (fun q b => ⟨wQwen3.val * q.val + wBgeM3.val * b.val⟩) normQwen3 normBgeM3

/-- 48개 샤드 전역 통계(muQ, sigmaQ, muB, sigmaB)를 이용한 코퍼스 단위 Z-점수 교사 정렬 결합 (D-010).
    t_i = wQ * s_Q + wB * (muQ + (sigmaQ / sigmaB) * (s_B - muB)).
    퇴화 조건 sigmaB <= 1e-12 에서는 Z-스케일 비율 항을 0.0으로 처리해 NaN을 방지한다. -/
def alignTeacherScoresZScore
    (qwenScores bgeScores : List FP32Score)
    (muQ sigmaQ muB sigmaB : FP32Score)
    (wQ : FP32Score := ⟨0.5⟩)
    (wB : FP32Score := ⟨0.5⟩) : List FP32Score :=
  let zScale := if sigmaB.val ≤ 1.0e-12 then 0.0 else sigmaQ.val / sigmaB.val
  List.zipWith
    (fun q b =>
      let bAligned := muQ.val + zScale * (b.val - muB.val)
      ⟨wQ.val * q.val + wB.val * bAligned⟩)
    qwenScores bgeScores

/-- 단일 후보 인덱스에 대한 거짓 음성 판정: 정답 인덱스는 제외하고 posScore + margin 이상인 음성만 마스킹한다 (D-004). -/
def isFalseNegative (posIdx candIdx : Nat) (posScore candScore margin : FP32Score) : Bool :=
  if candIdx = posIdx then
    false
  else
    posScore.val + margin.val ≤ candScore.val

def falseNegativeMaskAux (posIdx : Nat) (posScore margin : FP32Score) :
    Nat → List FP32Score → List Bool
  | _, [] => []
  | idx, s :: rest =>
    isFalseNegative posIdx idx posScore s margin ::
      falseNegativeMaskAux posIdx posScore margin (idx + 1) rest

/-- 통합 교사 점수 기준 거짓 음성 마스크 벡터 생성 (기본 마진 +0.1, D-004). -/
def falseNegativeMask
    (combinedTeacherScores : List FP32Score)
    (posIdx : Nat)
    (margin : FP32Score := ⟨0.1⟩) : List Bool :=
  let posScore := combinedTeacherScores.getD posIdx ⟨0.0⟩
  falseNegativeMaskAux posIdx posScore margin 0 combinedTeacherScores

theorem falseNegativeMaskAux_getElem?
    (posIdx : Nat) (posScore margin : FP32Score) :
    ∀ (startIdx k : Nat) (xs : List FP32Score),
      k < xs.length →
      ∃ s, (falseNegativeMaskAux posIdx posScore margin startIdx xs)[k]? =
        some (isFalseNegative posIdx (startIdx + k) posScore s margin)
  | _, _, [], hLt => by
    simp at hLt
  | startIdx, 0, s :: _, _ => by
    refine ⟨s, ?_⟩
    have hAdd : startIdx + 0 = startIdx := Nat.add_zero startIdx
    rw [hAdd]
    rfl
  | startIdx, k + 1, _ :: rest, hLt => by
    have hRest : k < rest.length := by
      simp at hLt
      omega
    obtain ⟨s, hs⟩ := falseNegativeMaskAux_getElem? posIdx posScore margin (startIdx + 1) k rest hRest
    refine ⟨s, ?_⟩
    have hAssoc : startIdx + 1 + k = startIdx + (k + 1) := by omega
    rw [← hAssoc]
    exact hs

/-- 정답 후보(posIdx)는 어떤 교사 점수나 마진 설정에서도 절대 거짓 음성으로 마스킹되지 않는다 (D-004). -/
theorem positive_never_masked
    (combinedTeacherScores : List FP32Score)
    (posIdx : Nat)
    (margin : FP32Score)
    (hPos : posIdx < combinedTeacherScores.length) :
    (falseNegativeMask combinedTeacherScores posIdx margin)[posIdx]? = some false := by
  unfold falseNegativeMask
  obtain ⟨s, hs⟩ :=
    falseNegativeMaskAux_getElem?
      posIdx (combinedTeacherScores.getD posIdx ⟨0.0⟩) margin 0 posIdx combinedTeacherScores hPos
  rw [Nat.zero_add] at hs
  rw [hs]
  simp [isFalseNegative]

/-- 알려진 다중 정답 집합 P+ 내 최대 통합 교사 점수 max_{p ∈ P+} t_aligned(p) (D-010). -/
def maxPositiveScore (scores : List FP32Score) (posIndices : List Nat) : FP32Score :=
  let posVals := posIndices.filterMap (fun idx => (scores[idx]?).map (·.val))
  match posVals with
  | [] => ⟨0.0⟩
  | v0 :: rest => ⟨rest.foldl (fun acc v => if acc < v then v else acc) v0⟩

/-- 다중 정답 집합(posIndices) 기준 단일 후보 거짓 음성 판정:
    P+에 속한 모든 정답 형제는 보호(false)하고, 비정답 중 maxPosScore + margin 초과만 마스킹한다 (D-010). -/
def isFalseNegativeMultiPos
    (posIndices : List Nat) (candIdx : Nat) (maxPosScore candScore margin : FP32Score) : Bool :=
  if candIdx ∈ posIndices then
    false
  else
    maxPosScore.val + margin.val < candScore.val

def falseNegativeMaskMultiPosAux
    (posIndices : List Nat) (maxPosScore margin : FP32Score) :
    Nat → List FP32Score → List Bool
  | _, [] => []
  | idx, s :: rest =>
    isFalseNegativeMultiPos posIndices idx maxPosScore s margin ::
      falseNegativeMaskMultiPosAux posIndices maxPosScore margin (idx + 1) rest

/-- 다중 정답 집합 P+ 기준 거짓 음성 마스크 벡터 생성 (기본 마진 +0.1, D-010). -/
def falseNegativeMaskMultiPos
    (alignedTeacherScores : List FP32Score)
    (posIndices : List Nat)
    (margin : FP32Score := ⟨0.1⟩) : List Bool :=
  let maxPos := maxPositiveScore alignedTeacherScores posIndices
  falseNegativeMaskMultiPosAux posIndices maxPos margin 0 alignedTeacherScores

theorem falseNegativeMaskMultiPosAux_getElem?
    (posIndices : List Nat) (maxPosScore margin : FP32Score) :
    ∀ (startIdx k : Nat) (xs : List FP32Score),
      k < xs.length →
      ∃ s, (falseNegativeMaskMultiPosAux posIndices maxPosScore margin startIdx xs)[k]? =
        some (isFalseNegativeMultiPos posIndices (startIdx + k) maxPosScore s margin)
  | _, _, [], hLt => by
    simp at hLt
  | startIdx, 0, s :: _, _ => by
    refine ⟨s, ?_⟩
    have hAdd : startIdx + 0 = startIdx := Nat.add_zero startIdx
    rw [hAdd]
    rfl
  | startIdx, k + 1, _ :: rest, hLt => by
    have hRest : k < rest.length := by
      simp at hLt
      omega
    obtain ⟨s, hs⟩ :=
      falseNegativeMaskMultiPosAux_getElem? posIndices maxPosScore margin (startIdx + 1) k rest hRest
    refine ⟨s, ?_⟩
    have hAssoc : startIdx + 1 + k = startIdx + (k + 1) := by omega
    rw [← hAssoc]
    exact hs

/-- 다중 정답 집합(posIndices)에 포함된 어떤 정답 인덱스도 절대 거짓 음성으로 마스킹(true)되지 않는다 (D-010). -/
theorem positives_never_masked
    (alignedTeacherScores : List FP32Score)
    (posIndices : List Nat)
    (posIdx : Nat)
    (margin : FP32Score)
    (hMem : posIdx ∈ posIndices)
    (hBounds : posIdx < alignedTeacherScores.length) :
    (falseNegativeMaskMultiPos alignedTeacherScores posIndices margin)[posIdx]? = some false := by
  unfold falseNegativeMaskMultiPos
  obtain ⟨s, hs⟩ :=
    falseNegativeMaskMultiPosAux_getElem?
      posIndices (maxPositiveScore alignedTeacherScores posIndices) margin 0 posIdx alignedTeacherScores hBounds
  rw [Nat.zero_add] at hs
  rw [hs]
  simp [isFalseNegativeMultiPos, hMem]

/-- 수치적으로 안정적인 max-shift log-sum-exp (FP32). -/
def logSumExp (xs : List Float) : Float :=
  match xs with
  | [] => 0.0
  | x0 :: rest =>
    let maxVal := rest.foldl (fun acc x => if acc < x then x else acc) x0
    let sumExp := (x0 :: rest).foldl (fun acc x => acc + Float.exp (x - maxVal)) 0.0
    maxVal + Float.log sumExp

/-- 1항: 유사도 분포 증류 손실 SD-KL (기본 tau_kd = 0.05, D-004). -/
def sdKlLoss
    (combinedTeacherScores studentScores : List FP32Score)
    (tauKd : FP32Score := ⟨0.05⟩) : FP32Score :=
  if tauKd.val ≤ 0.0 then
    ⟨0.0⟩
  else
    let tLogits := combinedTeacherScores.map (fun s => s.val / tauKd.val)
    let sLogits := studentScores.map (fun s => s.val / tauKd.val)
    let tLse := logSumExp tLogits
    let sLse := logSumExp sLogits
    let tLogProbs := tLogits.map (fun u => u - tLse)
    let sLogProbs := sLogits.map (fun u => u - sLse)
    let klTerms := List.zipWith (fun lpT lpS => Float.exp lpT * (lpT - lpS)) tLogProbs sLogProbs
    ⟨klTerms.foldl (· + ·) 0.0⟩

def activeLogits (studentScores : List FP32Score) (fnMask : List Bool) (tau : Float) : List Float :=
  match studentScores, fnMask with
  | s :: sRest, masked :: mRest =>
    if masked then
      activeLogits sRest mRest tau
    else
      (s.val / tau) :: activeLogits sRest mRest tau
  | _, _ => []

/-- 2항(단일 정답 호환): 거짓 음성 마스킹 대조 손실 Masked InfoNCE (D-004). -/
def maskedInfoNceLoss
    (studentScores : List FP32Score)
    (fnMask : List Bool)
    (posIdx : Nat)
    (tauStudent : FP32Score := ⟨0.05⟩) : FP32Score :=
  if tauStudent.val ≤ 0.0 then
    ⟨0.0⟩
  else
    let posLogit := (studentScores.getD posIdx ⟨0.0⟩).val / tauStudent.val
    let denomLogits := activeLogits studentScores fnMask tauStudent.val
    ⟨-(posLogit - logSumExp denomLogits)⟩

def collectMultiPosLogitsAux
    (posIndices : List Nat) (tau : Float) :
    Nat → List FP32Score → List Bool → List Float × List Float
  | _, [], _ => ([], [])
  | idx, s :: sRest, fnMask =>
    let masked := fnMask.headD false
    let mRest := fnMask.drop 1
    let (posTail, denomTail) := collectMultiPosLogitsAux posIndices tau (idx + 1) sRest mRest
    let logit := s.val / tau
    if idx ∈ posIndices then
      (logit :: posTail, logit :: denomTail)
    else if masked then
      (posTail, denomTail)
    else
      (posTail, logit :: denomTail)

/-- 2항(D-010 정본): 다중 정답 InfoNCE (MP-NCE).
    알려진 정답 집합 P+ 전체를 분자에 합산하고 분모 네거티브에서 P+를 제외하며
    비정답 거짓 음성만 마스킹하여 분모에서 배제한다 (D-010). -/
def maskedMultiPositiveInfoNceLoss
    (studentScores : List FP32Score)
    (fnMask : List Bool)
    (posIndices : List Nat)
    (tauNce : FP32Score := ⟨0.05⟩) : FP32Score :=
  if tauNce.val ≤ 0.0 then
    ⟨0.0⟩
  else
    let (posLogits, denomLogits) := collectMultiPosLogitsAux posIndices tauNce.val 0 studentScores fnMask
    match posLogits with
    | [] => ⟨0.0⟩
    | _ => ⟨-(logSumExp posLogits - logSumExp denomLogits)⟩

/-- GOR 계산용 비대각 유사도 행렬 원소. -/
structure GorPair where
  row : Nat
  col : Nat
  cosineSim : FP32Score
  deriving Repr

def gorRowOffDiag (rowIdx : Nat) : Nat → List FP32Score → List GorPair
  | _, [] => []
  | colIdx, s :: rest =>
    let tail := gorRowOffDiag rowIdx (colIdx + 1) rest
    if rowIdx = colIdx then
      tail
    else
      { row := rowIdx, col := colIdx, cosineSim := s } :: tail

def gorMatrixOffDiagAux : Nat → List (List FP32Score) → List GorPair
  | _, [] => []
  | rowIdx, row :: rest =>
    gorRowOffDiag rowIdx 0 row ++ gorMatrixOffDiagAux (rowIdx + 1) rest

/-- 유사도 행렬에서 대각 원소(row == col)를 제거한 비대각 쌍 목록 추출 (D-004). -/
def gorOffDiagonalPairs (simMatrix : List (List FP32Score)) : List GorPair :=
  gorMatrixOffDiagAux 0 simMatrix

theorem gorRowOffDiag_ne (rowIdx : Nat) :
    ∀ (colIdx : Nat) (row : List FP32Score) (p : GorPair),
      p ∈ gorRowOffDiag rowIdx colIdx row → p.row ≠ p.col
  | _, [], _, hMem => by
    cases hMem
  | colIdx, s :: rest, p, hMem => by
    unfold gorRowOffDiag at hMem
    split at hMem
    · exact gorRowOffDiag_ne rowIdx (colIdx + 1) rest p hMem
    · rename_i hNe
      cases hMem with
      | head => exact hNe
      | tail _ hTail => exact gorRowOffDiag_ne rowIdx (colIdx + 1) rest p hTail

theorem gorMatrixOffDiagAux_ne :
    ∀ (rowIdx : Nat) (rows : List (List FP32Score)) (p : GorPair),
      p ∈ gorMatrixOffDiagAux rowIdx rows → p.row ≠ p.col
  | _, [], _, hMem => by
    cases hMem
  | rowIdx, row :: rest, p, hMem => by
    unfold gorMatrixOffDiagAux at hMem
    cases List.mem_append.mp hMem with
    | inl hRow => exact gorRowOffDiag_ne rowIdx 0 row p hRow
    | inr hRest => exact gorMatrixOffDiagAux_ne (rowIdx + 1) rest p hRest

/-- GOR 계산에 포함되는 모든 유사도 쌍은 대각 원소(자기 자신과의 내적)를 엄격히 배제한다 (D-004). -/
theorem gor_excludes_diagonal
    (simMatrix : List (List FP32Score))
    (p : GorPair)
    (hMem : p ∈ gorOffDiagonalPairs simMatrix) :
    p.row ≠ p.col :=
  gorMatrixOffDiagAux_ne 0 simMatrix p hMem

/-- 3항(단일 행렬 기본형): 전역 직교 정규화 손실 GOR (비대각 제곱 코사인 유사도 평균, D-004). -/
def gorLoss (simMatrix : List (List FP32Score)) : FP32Score :=
  let pairs := gorOffDiagonalPairs simMatrix
  match pairs.length with
  | 0 => ⟨0.0⟩
  | count =>
    let sqSum := pairs.foldl (fun acc p => acc + p.cosineSim.val * p.cosineSim.val) 0.0
    ⟨sqSum / Float.ofNat count⟩

/-- QUARTO 쿼리 길이 적응 가중치 w_i = clamp(log10(r) / log10(max(l_i, 2)), 0.25, 4.0) (D-010). -/
def quartoQueryWeight
    (queryLen : Nat)
    (refLength : Float := 64.0)
    (minWeight : Float := 0.25)
    (maxWeight : Float := 4.0) : Float :=
  if refLength ≤ 1.0 then
    1.0
  else
    let safeLen : Nat := if queryLen < 2 then 2 else queryLen
    let raw := Float.log10 refLength / Float.log10 (Float.ofNat safeLen)
    if raw < minWeight then minWeight
    else if maxWeight < raw then maxWeight
    else raw

/-- 3항(D-010 정본): QUARTO 양측 확산 정규화 손실.
    쿼리 길이 적응 가중치 배치 평균 w_bar를 대각이 배제된 쿼리+정답 문서 양측 비대각 제곱 코사인 평균에 적용한다. -/
def quartoSpreadOutLoss
    (queryLengths : List Nat)
    (querySimMatrix docSimMatrix : List (List FP32Score))
    (refLength : Float := 64.0) : FP32Score :=
  match queryLengths with
  | [] => ⟨0.0⟩
  | _ =>
    let weights := queryLengths.map (fun l => quartoQueryWeight l refLength)
    let wBar := weights.foldl (· + ·) 0.0 / Float.ofNat weights.length
    let qGor := (gorLoss querySimMatrix).val
    let dGor := (gorLoss docSimMatrix).val
    ⟨wBar * 0.5 * (qGor + dGor)⟩

def attentionRowKl (teacherRow studentRow : List FP32Score) (eps : Float := 1.0e-12) : Float :=
  let tClamped := teacherRow.map (fun p => if p.val < 0.0 then 0.0 else p.val)
  let sClamped := studentRow.map (fun p => if p.val < 0.0 then 0.0 else p.val)
  let tSum := tClamped.foldl (· + ·) 0.0
  let sSum := sClamped.foldl (· + ·) 0.0
  if tSum ≤ eps || sSum ≤ eps then
    0.0
  else
    let terms := List.zipWith
      (fun tVal sVal =>
        let pT := tVal / tSum
        let rawPs := sVal / sSum
        let pS := if rawPs < eps then eps else rawPs
        if pT ≤ eps then 0.0 else pT * (Float.log pT - Float.log pS))
      tClamped sClamped
    terms.foldl (· + ·) 0.0

/-- 4항(D-010 정본): 동결 FP16 자기 교사 단일 후반 레이어(layer 9) 어텐션 관계 분포 KL 발산 (FP32 HPS). -/
def attentionRelationKlLoss
    (teacherAttnRows studentAttnRows : List (List FP32Score))
    (eps : Float := 1.0e-12) : FP32Score :=
  let rowKls := List.zipWith (fun tRow sRow => attentionRowKl tRow sRow eps) teacherAttnRows studentAttnRows
  match rowKls.length with
  | 0 => ⟨0.0⟩
  | count => ⟨rowKls.foldl (· + ·) 0.0 / Float.ofNat count⟩

/-- Phase 1-C 4항 결합 증류 손실 (기본 w_sd = 0.6, w_nce = 0.4, w_quarto = 1.0, w_ad, D-010). -/
def totalDistillLoss
    (sdKl mpNce quarto attnKl : FP32Score)
    (wSd : FP32Score := ⟨0.6⟩)
    (wNce : FP32Score := ⟨0.4⟩)
    (wQuarto : FP32Score := ⟨1.0⟩)
    (wAd : FP32Score := ⟨0.0⟩) : FP32Score :=
  ⟨wSd.val * sdKl.val + wNce.val * mpNce.val + wQuarto.val * quarto.val + wAd.val * attnKl.val⟩

end DqEmbedder
