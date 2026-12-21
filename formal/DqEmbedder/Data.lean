import DqEmbedder.Config
import DqEmbedder.Loss

namespace DqEmbedder

def multinomialSamplingAlpha : Float := 0.5
def topKCandidates : Nat := 16

/-- 사전 Prep을 거친 MIRACL 정규화 스트리밍 레코드 (D-005). -/
structure MiraclRecord where
  queryId : String
  lang : String
  queryText : String
  posDocId : String
  candidateDocIds : List String
  dataset : DatasetId := .miracl
  allowed : isAllowedDataset dataset = true

/-- 단일 언어 레코드로만 구성된 미니배치 타입 (D-005). -/
structure SingleLangBatch where
  lang : String
  records : List MiraclRecord
  nonEmpty : records ≠ []
  monolingual : ∀ r ∈ records, r.lang = lang

/-- SingleLangBatch 내부의 임의 두 레코드는 항상 동일한 언어 코드를 갖는다 (D-005). -/
theorem batch_is_monolingual
    (batch : SingleLangBatch)
    (r₁ r₂ : MiraclRecord)
    (h₁ : r₁ ∈ batch.records)
    (h₂ : r₂ ∈ batch.records) :
    r₁.lang = r₂.lang := by
  rw [batch.monolingual r₁ h₁, batch.monolingual r₂ h₂]

/-- 2교사 오프라인 샤드 레코드: JSONL 매니페스트 + .safetensors 분리 구조 (원시 어텐션 맵 저장 금지, D-005). -/
structure TeacherShardRecord where
  queryId : String
  lang : String
  posDocId : String
  topKDocIds : List String
  safetensorsFp16VecKey : String
  qwen3Fp32Scores : List FP32Score
  bgeM3Fp32Scores : List FP32Score
  topKBounded : topKDocIds.length ≤ topKCandidates
  qwen3LenAligned : qwen3Fp32Scores.length = topKDocIds.length
  bgeM3LenAligned : bgeM3Fp32Scores.length = topKDocIds.length

/-- SHA-256 다이제스트 정수를 이용한 결정론적 샤드 인덱스 배정 (D-005). -/
def deterministicShardIndex (sha256DigestNat : Nat) (numShards : Nat) : Nat :=
  sha256DigestNat % numShards

theorem shard_index_in_range
    (sha256DigestNat numShards : Nat)
    (hPos : 0 < numShards) :
    deterministicShardIndex sha256DigestNat numShards < numShards := by
  unfold deterministicShardIndex
  exact Nat.mod_lt sha256DigestNat hPos

end DqEmbedder
