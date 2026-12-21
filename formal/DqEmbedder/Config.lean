namespace DqEmbedder

/-- 데이터셋 식별자 (D-005). -/
inductive DatasetId where
  | miracl
  | mmarco
  | mldr
  | mrTydi
  | custom (name : String)
  deriving Repr, DecidableEq, BEq

/-- Phase 0 단일 데이터셋 화이트리스트 검증: MIRACL만 허용하고 mMARCO 등은 차단한다 (D-005). -/
def isAllowedDataset : DatasetId → Bool
  | .miracl => true
  | _ => false

theorem miracl_allowed : isAllowedDataset .miracl = true :=
  rfl

theorem mmarco_rejected : isAllowedDataset .mmarco = false :=
  rfl

theorem allowed_iff_miracl (d : DatasetId) :
    isAllowedDataset d = true ↔ d = .miracl := by
  cases d <;> simp [isAllowedDataset]

/-- 혼합 K-Quant 양자화 스킴 명세 (D-003). -/
inductive QuantScheme where
  | fp32
  | q4_k
  | q3_k
  | q2_k
  deriving Repr, DecidableEq, BEq

namespace QuantScheme

def toString : QuantScheme → String
  | .fp32 => "FP32"
  | .q4_k => "Q4_K"
  | .q3_k => "Q3_K"
  | .q2_k => "Q2_K"

instance : ToString QuantScheme := ⟨toString⟩

end QuantScheme

/-- 학생 모델(gte-multilingual-base, 12층) 내부 레이어 역할 구분 (D-001, D-003). -/
inductive LayerRole where
  | embedding
  | attention
  | ffn
  | norm
  deriving Repr, DecidableEq, BEq

def subblockSize : Nat := 32
def superblockSize : Nat := 256
def studentNumLayers : Nat := 12
def earlyLayerCutoff : Nat := 3

/-- 256원소 슈퍼블록 정렬이 강제된 양자화 차원 타입 (D-003). -/
structure SuperblockDim where
  dim : Nat
  pos : 0 < dim
  aligned : dim % superblockSize = 0
  deriving Repr, DecidableEq

/-- 모든 슈퍼블록 정렬 차원(dim % 256 == 0)은 32원소 서브블록 그룹 스케일로 정확히 분할된다 (D-003). -/
theorem superblock_divisible_by_subblock (d : SuperblockDim) :
    d.dim % subblockSize = 0 := by
  have hAligned : d.dim % 256 = 0 := d.aligned
  show d.dim % 32 = 0
  omega

def studentHiddenDim : SuperblockDim :=
  { dim := 768, pos := by decide, aligned := by decide }

def studentFfnDim : SuperblockDim :=
  { dim := 3072, pos := by decide, aligned := by decide }

end DqEmbedder
