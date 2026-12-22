import DqEmbedder.Config

namespace DqEmbedder

/-- 기본 혼합 K-Quant 레이어 양자화 정책 (D-003).
    - 정규화 레이어: 항상 FP32
    - 임베딩: Q4_K
    - 전체 레이어 어텐션 및 초반 25%(0~2층) FFN: Q4_K (LSQ)
    - 후반부(3~11층) FFN: Q3_K (LSQ) -/
def layerSchemePolicy (role : LayerRole) (layerIdx : Nat) : QuantScheme :=
  match role with
  | .norm => .fp32
  | .embedding => .q4_k
  | .attention => .q4_k
  | .ffn => if layerIdx < earlyLayerCutoff then .q4_k else .q3_k

theorem norm_always_fp32 (layerIdx : Nat) :
    layerSchemePolicy .norm layerIdx = .fp32 :=
  rfl

theorem attention_uses_q4k (layerIdx : Nat) :
    layerSchemePolicy .attention layerIdx = .q4_k :=
  rfl

theorem early_layers_use_q4k
    (role : LayerRole) (layerIdx : Nat)
    (hNonNorm : role ≠ .norm) (hEarly : layerIdx < earlyLayerCutoff) :
    layerSchemePolicy role layerIdx = .q4_k := by
  cases role with
  | norm => exact False.elim (hNonNorm rfl)
  | embedding => rfl
  | attention => rfl
  | ffn => simp [layerSchemePolicy, hEarly]

/-- 부호 있는 LSQ 정수 격자 경계 [qMin, qMax] (D-003). -/
def lsqBounds : QuantScheme → Int × Int
  | .q4_k => (-8, 7)
  | .q3_k => (-4, 3)
  | .q2_k => (-2, 1)
  | .fp32 => (0, 0)

theorem lsqBounds_ordered (scheme : QuantScheme) :
    (lsqBounds scheme).1 ≤ (lsqBounds scheme).2 := by
  cases scheme <;> decide

/-- 정수 격자 클리핑 함수. -/
def clipInt (x qMin qMax : Int) : Int :=
  if x < qMin then qMin
  else if qMax < x then qMax
  else x

theorem clipInt_in_bounds (x qMin qMax : Int) (hBound : qMin ≤ qMax) :
    qMin ≤ clipInt x qMin qMax ∧ clipInt x qMin qMax ≤ qMax := by
  unfold clipInt
  split
  · omega
  · split
    · omega
    · omega

/-- 유한 구간 [lowGuard, highGuard] 내의 Float에 대한 IEEE-754 / PyTorch 호환 round-half-to-even. -/
def roundHalfToEvenBounded (x : Float) (lowGuard highGuard : Int) : Int :=
  if !x.isFinite then
    0
  else if x ≤ Float.ofInt lowGuard then
    lowGuard
  else if Float.ofInt highGuard ≤ x then
    highGuard
  else
    let fl := Float.floor x
    let flInt : Int :=
      if 0.0 ≤ fl then
        Int.ofNat fl.toUInt64.toNat
      else
        -Int.ofNat (-fl).toUInt64.toNat
    let diff := x - fl
    if diff < 0.5 then
      flInt
    else if 0.5 < diff then
      flInt + 1
    else if flInt % 2 == 0 then
      flInt
    else
      flInt + 1

/-- 표준 Straight-Through Estimator 클리핑 범위 마스크 (D-003). -/
def steMask (x lower upper : Float) : Bool :=
  lower ≤ x && x ≤ upper

/-- Q4_K / Q3_K 학습 가능 스텝 사이즈 기반 LSQ 가짜 양자화 (D-003). -/
def fakeQuantLSQ (scheme : QuantScheme) (x step : Float) : Float :=
  match scheme with
  | .fp32 => x
  | _ =>
    if step ≤ 0.0 then
      x
    else
      let (qMin, qMax) := lsqBounds scheme
      let scaled := x / step
      let rounded := roundHalfToEvenBounded scaled (qMin - 1) (qMax + 1)
      let q := clipInt rounded qMin qMax
      Float.ofInt q * step

/-- LSQ 스킴에 대응하는 STE 기울기 통과 마스크. -/
def steMaskLSQ (scheme : QuantScheme) (x step : Float) : Bool :=
  match scheme with
  | .fp32 => true
  | _ =>
    if step ≤ 0.0 then
      false
    else
      let (qMin, qMax) := lsqBounds scheme
      steMask x (Float.ofInt qMin * step) (Float.ofInt qMax * step)

/-- Q2_K 용 2비트 Stretched Elastic Quantization (SEQ): {-1, -1/3, +1/3, +1} * alpha (D-003). -/
def fakeQuantSEQ (x alpha : Float) : Float :=
  if alpha ≤ 0.0 then
    0.0
  else
    let clipped := if x < -alpha then -alpha else if alpha < x then alpha else x
    let norm01 := (clipped / alpha + 1.0) * 0.5
    let idx := clipInt (roundHalfToEvenBounded (3.0 * norm01) (-1) 4) 0 3
    let level := (2.0 * Float.ofInt idx) / 3.0 - 1.0
    alpha * level

/-- SEQ 스킴에 대응하는 STE 기울기 통과 마스크 [-alpha, +alpha]. -/
def steMaskSEQ (x alpha : Float) : Bool :=
  if alpha ≤ 0.0 then
    false
  else
    steMask x (-alpha) alpha

def quantScaleFloor : Float := 1.0e-7
def mseMinRatio : Float := 0.45
def mseMaxRatio : Float := 1.15
def mseGridPoints : Nat := 61

/-- 스킴별 단일 원소 가짜 양자화 디스패처 (D-003, D-010). -/
def fakeQuantElem (scheme : QuantScheme) (x scale : Float) : Float :=
  match scheme with
  | .fp32 => x
  | .q2_k => fakeQuantSEQ x scale
  | .q4_k => fakeQuantLSQ .q4_k x scale
  | .q3_k => fakeQuantLSQ .q3_k x scale

/-- G=32 블록의 대칭 최대절댓값 기반 기준 스케일 s_minmax (최소 1e-7 보장, D-010). -/
def blockMinmaxScale
    (scheme : QuantScheme)
    (blockWeights : List Float)
    (minScale : Float := quantScaleFloor) : Float :=
  let maxAbs := blockWeights.foldl
    (fun acc w =>
      let absW := if w < 0.0 then -w else w
      if acc < absW then absW else acc)
    0.0
  let denom : Float :=
    match scheme with
    | .q4_k => 7.0
    | .q3_k => 3.0
    | .q2_k => 1.0
    | .fp32 => 1.0
  let raw := maxAbs / denom
  if raw < minScale then minScale else raw

/-- 주어진 스케일에서의 블록 평균 제곱 양자화 오차(MSE). -/
def blockQuantMse (scheme : QuantScheme) (blockWeights : List Float) (scale : Float) : Float :=
  match blockWeights.length with
  | 0 => 0.0
  | count =>
    let sqErrSum := blockWeights.foldl
      (fun acc w =>
        let diff := fakeQuantElem scheme w scale - w
        acc + diff * diff)
      0.0
    sqErrSum / Float.ofNat count

/-- G=32 블록별 [0.45, 1.15] × s_minmax 61점 균등 격자 탐색 MSE-Optimal 스케일 선택 (최소 1e-7 보장, D-010). -/
def selectMseOptimalScale
    (scheme : QuantScheme)
    (blockWeights : List Float)
    (numGrid : Nat := mseGridPoints)
    (minRatio : Float := mseMinRatio)
    (maxRatio : Float := mseMaxRatio)
    (minScale : Float := quantScaleFloor) : Float :=
  match scheme with
  | .fp32 => 1.0
  | _ =>
    let sMinmax := blockMinmaxScale scheme blockWeights minScale
    let gridCount := if numGrid == 0 then 1 else numGrid
    let steps := if gridCount ≤ 1 then 1 else gridCount - 1
    let candidates := (List.range gridCount).map (fun k =>
      let ratio :=
        if gridCount ≤ 1 then minRatio
        else minRatio + ((maxRatio - minRatio) * Float.ofNat k) / Float.ofNat steps
      let rawScale := ratio * sMinmax
      let scale := if rawScale < minScale then minScale else rawScale
      (scale, blockQuantMse scheme blockWeights scale))
    match candidates with
    | [] => minScale
    | first :: rest =>
      (rest.foldl (fun best cur => if cur.2 < best.2 then cur else best) first).1

/-- 옵티마이저 스텝당 양자화 스케일의 ±10% 상대 변화율 클램핑 및 최소 1e-7 하한 강제 (D-010). -/
def clampRelativeScaleUpdate
    (prevScale updatedScale : Float)
    (maxRelDelta : Float := 0.10)
    (minScale : Float := quantScaleFloor) : Float :=
  let safePrev := if prevScale < minScale then minScale else prevScale
  let rawLower := (1.0 - maxRelDelta) * safePrev
  let lower := if rawLower < minScale then minScale else rawLower
  let rawUpper := (1.0 + maxRelDelta) * safePrev
  let upper := if rawUpper < lower then lower else rawUpper
  if updatedScale < lower then lower
  else if upper < updatedScale then upper
  else updatedScale

/-- 고정소수점 정수 단위에서 ±10% (90%~110%) 상대 변화율 및 최소 하한(minFloor)을 강제하는 스케일 클램핑 (D-010). -/
def clampScaleInt (prevScale updatedScale minFloor : Int) : Int :=
  let lowerRel := (9 * prevScale + 9) / 10
  let lower := if lowerRel < minFloor then minFloor else lowerRel
  let upper := (11 * prevScale) / 10
  clipInt updatedScale lower upper

/-- 이전 스케일이 최소 하한 이상(0 ≤ minFloor ≤ prevScale)이면 클램핑된 스케일은 항상
    최소 하한(minFloor ≤ c)과 ±10% 상대 경계(9 * prev ≤ 10 * c ≤ 11 * prev)를 동시에 만족한다 (D-010). -/
theorem clamp_scale_within_relative_bounds
    (prevScale updatedScale minFloor : Int)
    (hFloorNonNeg : 0 ≤ minFloor)
    (hPrevGeFloor : minFloor ≤ prevScale) :
    let c := clampScaleInt prevScale updatedScale minFloor
    minFloor ≤ c ∧ 9 * prevScale ≤ 10 * c ∧ 10 * c ≤ 11 * prevScale := by
  dsimp only [clampScaleInt]
  have hLowerRelLePrev : (9 * prevScale + 9) / 10 ≤ prevScale := by omega
  have hPrevLeUpper : prevScale ≤ (11 * prevScale) / 10 := by omega
  have hBound :
      (if (9 * prevScale + 9) / 10 < minFloor then minFloor else (9 * prevScale + 9) / 10) ≤
        (11 * prevScale) / 10 := by
    split <;> omega
  have hFloorLeLower :
      minFloor ≤
        (if (9 * prevScale + 9) / 10 < minFloor then minFloor else (9 * prevScale + 9) / 10) := by
    split <;> omega
  have hRelLeLower :
      9 * prevScale ≤
        10 * (if (9 * prevScale + 9) / 10 < minFloor then minFloor else (9 * prevScale + 9) / 10) := by
    split <;> omega
  have ⟨hGeLower, hLeUpper⟩ :=
    clipInt_in_bounds
      updatedScale
      (if (9 * prevScale + 9) / 10 < minFloor then minFloor else (9 * prevScale + 9) / 10)
      ((11 * prevScale) / 10)
      hBound
  omega

end DqEmbedder
