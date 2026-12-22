namespace DqEmbedder

/-- Phase 1-C 4그룹 FP32 AdamW 파라미터 분류 (D-010). -/
inductive ParamGroupKind where
  | transformerLinear
  | wordEmbedding
  | quantScale
  | normAndBias
  deriving Repr, DecidableEq, BEq

namespace ParamGroupKind

def toString : ParamGroupKind → String
  | .transformerLinear => "transformer_linear"
  | .wordEmbedding => "word_embedding"
  | .quantScale => "quant_scale"
  | .normAndBias => "norm_and_bias"

instance : ToString ParamGroupKind := ⟨toString⟩

end ParamGroupKind

/-- 파라미터 그룹별 학습률 및 정수 basis-point(1 bps = 0.0001) 가중치 감쇠 정책 (D-010). -/
structure ParamGroupPolicy where
  lr : Float
  wdBps : Nat
  deriving Repr

def ParamGroupPolicy.weightDecayFloat (policy : ParamGroupPolicy) : Float :=
  Float.ofNat policy.wdBps / 10000.0

/-- D-010 4그룹 FP32 AdamW 단일 정본 정책:
    - 선형 투영 가중치: lr = 1.5e-5, WD = 0.01 (100 bps)
    - 어휘·위치 임베딩: lr = 1.0e-5, WD = 0.0 (0 bps)
    - 양자화 그룹 스케일: lr = 1.5e-5, WD = 0.0 (0 bps)
    - 정규화 레이어 및 바이어스: lr = 1.5e-5, WD = 0.0 (0 bps) -/
def paramGroupPolicy : ParamGroupKind → ParamGroupPolicy
  | .transformerLinear => { lr := 1.5e-5, wdBps := 100 }
  | .wordEmbedding => { lr := 1.0e-5, wdBps := 0 }
  | .quantScale => { lr := 1.5e-5, wdBps := 0 }
  | .normAndBias => { lr := 1.5e-5, wdBps := 0 }

theorem embedding_weight_decay_is_zero :
    (paramGroupPolicy .wordEmbedding).wdBps = 0 :=
  rfl

theorem quant_scale_weight_decay_is_zero :
    (paramGroupPolicy .quantScale).wdBps = 0 :=
  rfl

theorem norm_and_bias_weight_decay_is_zero :
    (paramGroupPolicy .normAndBias).wdBps = 0 :=
  rfl

/-- FP16 GradScaler 업데이트 전후 스케일을 비교해 옵티마이저 스텝이 실제로 수행되었을 때만
    학습률 스케줄러를 전진시킨다 (D-010). -/
def shouldAdvanceScheduler (scaleBefore scaleAfter : Nat) : Bool :=
  scaleBefore <= scaleAfter

/-- 오버플로우로 GradScaler 스케일이 축소(scaleAfter < scaleBefore, 옵티마이저 스텝 스킵)되면
    학습률 스케줄러는 절대 전진하지 않고 동결된다 (D-010). -/
theorem skipped_step_freezes_scheduler
    (scaleBefore scaleAfter : Nat)
    (hSkipped : scaleAfter < scaleBefore) :
    shouldAdvanceScheduler scaleBefore scaleAfter = false := by
  unfold shouldAdvanceScheduler
  rw [decide_eq_false_iff_not]
  omega

/-- 선형 웜업 + 코사인 감쇠 학습률 배율 [0.0, 1.0] (D-010). -/
def cosineWarmupLrMultiplier (step warmupSteps totalSteps : Nat) : Float :=
  if totalSteps == 0 then
    0.0
  else if 0 < warmupSteps && step < warmupSteps then
    Float.ofNat step / Float.ofNat warmupSteps
  else if totalSteps ≤ step then
    0.0
  else if totalSteps ≤ warmupSteps then
    1.0
  else
    let pi : Float := 3.14159265358979323846
    let progress := Float.ofNat (step - warmupSteps) / Float.ofNat (totalSteps - warmupSteps)
    let raw := 0.5 * (1.0 + Float.cos (pi * progress))
    if raw < 0.0 then 0.0 else if 1.0 < raw then 1.0 else raw

end DqEmbedder
