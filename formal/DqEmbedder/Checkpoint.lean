import DqEmbedder.Config
import DqEmbedder.Quant

namespace DqEmbedder

/-- 스트리밍 학습 재개용 커서 (step, epoch, shard_id, record_offset) (D-006). -/
structure StreamCursor where
  step : Nat
  epoch : Nat
  shardId : Nat
  recordOffset : Nat
  deriving Repr, DecidableEq, BEq

/-- 학습·재개·병합에 사용되는 FP32 마스터 체크포인트 상태 (D-006). -/
structure FP32MasterState where
  masterWeights : List Float
  quantScales : List Float
  optimizerMoment1 : List Float
  optimizerMoment2 : List Float
  schedulerLr : Float
  rngSeedState : UInt64
  cursor : StreamCursor
  deriving Repr

/-- 추론 배포용 저비트 양자화 내보내기 상태 (FP32MasterState와 타입 분리, D-006). -/
structure QuantizedExportState where
  scheme : QuantScheme
  packedQuants : List Int
  subblockScales : List Float
  exportedFromStep : Nat
  deriving Repr

/-- tempfile 스테이징과 os.replace 원자적 커밋을 모델링한 체크포인트 저장소 (D-006). -/
structure AtomicStore where
  committed : Option FP32MasterState
  tempStaging : Option FP32MasterState
  deriving Repr

def stageTemp (store : AtomicStore) (candidate : FP32MasterState) : AtomicStore :=
  { store with tempStaging := some candidate }

def replaceCommitted (store : AtomicStore) : AtomicStore :=
  match store.tempStaging with
  | some candidate => { committed := some candidate, tempStaging := none }
  | none => store

/-- tempfile 기록 완료 후 os.replace로 커밋 포인터를 원자적 교체한다 (D-006). -/
def saveAtomic (store : AtomicStore) (nextState : FP32MasterState) : AtomicStore :=
  replaceCommitted (stageTemp store nextState)

/-- 임시 파일 기록 도중 세션 중단·오류로 커밋 전에 저장이 취소된 경우를 모델링한다 (D-006). -/
def abortSave (store : AtomicStore) (inFlightState : FP32MasterState) : AtomicStore :=
  { (stageTemp store inFlightState) with tempStaging := none }

/-- 커밋된 최신 정상 체크포인트로부터 학습 상태를 복원한다 (D-006). -/
def resume (store : AtomicStore) : Option FP32MasterState :=
  store.committed

/-- FP32MasterState 타입에 대해서만 허용되는 마스터 가중치 공간 병합 (D-006). -/
def mergeMasterStates
    (stateA stateB : FP32MasterState)
    (alpha : Float := 0.5) : FP32MasterState :=
  let blend := fun a b => alpha * a + (1.0 - alpha) * b
  { masterWeights := List.zipWith blend stateA.masterWeights stateB.masterWeights
  , quantScales := List.zipWith blend stateA.quantScales stateB.quantScales
  , optimizerMoment1 := List.zipWith blend stateA.optimizerMoment1 stateB.optimizerMoment1
  , optimizerMoment2 := List.zipWith blend stateA.optimizerMoment2 stateB.optimizerMoment2
  , schedulerLr := blend stateA.schedulerLr stateB.schedulerLr
  , rngSeedState := stateA.rngSeedState
  , cursor := if stateB.cursor.step ≤ stateA.cursor.step then stateA.cursor else stateB.cursor
  }

/-- 저장 도중 실패가 발생해도 직전 커밋된 정상 체크포인트는 손상 없이 보존된다 (D-006). -/
theorem failed_save_preserves_committed
    (store : AtomicStore)
    (inFlightState : FP32MasterState) :
    (abortSave store inFlightState).committed = store.committed :=
  rfl

/-- 원자적 저장 완료 후 재개하면 저장 시점의 스트리밍 커서가 정확히 복원된다 (D-006). -/
theorem resume_restores_cursor
    (store : AtomicStore)
    (savedState : FP32MasterState) :
    (resume (saveAtomic store savedState)).map (·.cursor) = some savedState.cursor :=
  rfl

def splitIntoBlocksAux (blockSize : Nat) : Nat → List Float → List (List Float)
  | 0, _ => []
  | _, [] => []
  | fuel + 1, xs =>
    if blockSize == 0 then
      [xs]
    else
      xs.take blockSize :: splitIntoBlocksAux blockSize fuel (xs.drop blockSize)

def splitIntoBlocks (blockSize : Nat) (xs : List Float) : List (List Float) :=
  splitIntoBlocksAux blockSize xs.length xs

/-- 병합된 FP32MasterState의 마스터 가중치로부터 G=32 블록별 MSE-Optimal 스케일을 재보정한다 (D-006, D-010). -/
def recalibrateMergedMasterScales
    (mergedState : FP32MasterState)
    (scheme : QuantScheme := .q4_k)
    (blockSize : Nat := subblockSize) : FP32MasterState :=
  let blocks := splitIntoBlocks blockSize mergedState.masterWeights
  let recalibratedScales := blocks.map (fun blk => selectMseOptimalScale scheme blk)
  { mergedState with quantScales := recalibratedScales }

/-- FP32MasterState 선형 평균 병합 직후 G=32 MSE-Optimal 스케일 재보정을 수행한다 (D-006, D-010). -/
def mergeAndRecalibrateMasterStates
    (stateA stateB : FP32MasterState)
    (scheme : QuantScheme := .q4_k)
    (alpha : Float := 0.5)
    (blockSize : Nat := subblockSize) : FP32MasterState :=
  recalibrateMergedMasterScales (mergeMasterStates stateA stateB alpha) scheme blockSize

end DqEmbedder
