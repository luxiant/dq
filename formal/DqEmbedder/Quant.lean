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

end DqEmbedder
