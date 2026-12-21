import DqEmbedder

open DqEmbedder

inductive JsonVal where
  | null
  | bool (b : Bool)
  | int (n : Int)
  | nat (n : Nat)
  | float (x : Float)
  | str (s : String)
  | arr (items : List JsonVal)
  | obj (fields : List (String × JsonVal))

def escapeJsonChar (c : Char) : String :=
  if c == '"' then "\\\""
  else if c == '\\' then "\\\\"
  else if c == '\n' then "\\n"
  else if c == '\r' then "\\r"
  else if c == '\t' then "\\t"
  else String.singleton c

def escapeJsonString (s : String) : String :=
  s.toList.foldl (fun acc c => acc ++ escapeJsonChar c) ""

def formatJsonFloat (x : Float) : String :=
  if !x.isFinite then
    "null"
  else
    let rendered := x.toString
    if rendered == "-0.000000" then "0.000000" else rendered

def indentSpaces (level : Nat) : String :=
  String.ofList (List.replicate (level * 2) ' ')

mutual

def renderJson (level : Nat) : JsonVal → String
  | .null => "null"
  | .bool b => if b then "true" else "false"
  | .int n => toString n
  | .nat n => toString n
  | .float x => formatJsonFloat x
  | .str s => "\"" ++ escapeJsonString s ++ "\""
  | .arr [] => "[]"
  | .arr items =>
    let inner := renderJsonArray (level + 1) items
    "[\n" ++ inner ++ "\n" ++ indentSpaces level ++ "]"
  | .obj [] => "{}"
  | .obj fields =>
    let inner := renderJsonFields (level + 1) fields
    "{\n" ++ inner ++ "\n" ++ indentSpaces level ++ "}"

def renderJsonArray (level : Nat) : List JsonVal → String
  | [] => ""
  | [item] => indentSpaces level ++ renderJson level item
  | item :: rest =>
    indentSpaces level ++ renderJson level item ++ ",\n" ++ renderJsonArray level rest

def renderJsonFields (level : Nat) : List (String × JsonVal) → String
  | [] => ""
  | [(k, v)] =>
    indentSpaces level ++ "\"" ++ escapeJsonString k ++ "\": " ++ renderJson level v
  | (k, v) :: rest =>
    indentSpaces level ++ "\"" ++ escapeJsonString k ++ "\": " ++ renderJson level v ++
      ",\n" ++ renderJsonFields level rest

end

def cursorToJson (c : StreamCursor) : JsonVal :=
  .obj [
    ("step", .nat c.step),
    ("epoch", .nat c.epoch),
    ("shard_id", .nat c.shardId),
    ("record_offset", .nat c.recordOffset)
  ]

def buildOracleReport : JsonVal :=
  -- 1. 합성 양자화 입력 및 파라미터 (D-003)
  let sampleWeights : List Float := [-1.35, -0.60, -0.15, 0.0, 0.20, 0.55, 1.05, 1.40]
  let lsqStep : Float := 0.15
  let seqAlpha : Float := 0.90

  let q4kVals := sampleWeights.map (fakeQuantLSQ .q4_k · lsqStep)
  let q4kSte := sampleWeights.map (steMaskLSQ .q4_k · lsqStep)
  let q3kVals := sampleWeights.map (fakeQuantLSQ .q3_k · lsqStep)
  let q3kSte := sampleWeights.map (steMaskLSQ .q3_k · lsqStep)
  let q2kVals := sampleWeights.map (fakeQuantSEQ · seqAlpha)
  let q2kSte := sampleWeights.map (steMaskSEQ · seqAlpha)

  let (q4Min, q4Max) := lsqBounds .q4_k
  let (q3Min, q3Max) := lsqBounds .q3_k

  -- 2. 합성 2교사 증류 손실 테스트 케이스 (D-004)
  -- 후보 5개: index 0 = 정답(positive), index 1 = 거짓 음성(통합 점수가 pos + 0.1 이상), index 2 = 하드 네거티브, index 3..4 = 이지 네거티브
  let posIdx : Nat := 0
  let qwen3Raw : List FP32Score := [⟨0.78⟩, ⟨0.90⟩, ⟨0.76⟩, ⟨0.42⟩, ⟨0.30⟩]
  let bgeM3Raw : List FP32Score := [⟨18.0⟩, ⟨22.0⟩, ⟨17.5⟩, ⟨8.0⟩, ⟨6.0⟩]
  let studentScores : List FP32Score := [⟨0.74⟩, ⟨0.81⟩, ⟨0.69⟩, ⟨0.35⟩, ⟨0.22⟩]

  let combinedTeacher := combineTeacherScores qwen3Raw bgeM3Raw ⟨0.5⟩ ⟨0.5⟩
  let fnMask := falseNegativeMask combinedTeacher posIdx ⟨0.1⟩
  let sdKl := sdKlLoss combinedTeacher studentScores ⟨0.05⟩
  let maskedInfoNce := maskedInfoNceLoss studentScores fnMask posIdx ⟨0.05⟩

  -- 3x3 정규화 임베딩 코사인 유사도 행렬 (대각 = 1.0은 GOR에서 자동 배제)
  let simMatrix : List (List FP32Score) := [
    [⟨1.00⟩, ⟨0.25⟩, ⟨-0.10⟩],
    [⟨0.25⟩, ⟨1.00⟩, ⟨0.15⟩],
    [⟨-0.10⟩, ⟨0.15⟩, ⟨1.00⟩]
  ]
  let gor := gorLoss simMatrix
  let totalLoss := totalDistillLoss sdKl maskedInfoNce gor ⟨1.0⟩ ⟨1.0⟩ ⟨0.1⟩

  -- 3. 원자적 체크포인트 저장·실패·재개·FP32 병합 테스트 케이스 (D-006)
  let stateStep100 : FP32MasterState := {
    masterWeights := [0.20, -0.40, 0.80]
    quantScales := [0.15, 0.10]
    optimizerMoment1 := [0.01, -0.02, 0.03]
    optimizerMoment2 := [0.001, 0.002, 0.003]
    schedulerLr := 0.0001
    rngSeedState := 42
    cursor := { step := 100, epoch := 0, shardId := 2, recordOffset := 480 }
  }
  let abortedStep101 : FP32MasterState := {
    stateStep100 with
    masterWeights := [9.99, 9.99, 9.99]
    cursor := { step := 101, epoch := 0, shardId := 2, recordOffset := 512 }
  }
  let stateStep150 : FP32MasterState := {
    masterWeights := [0.30, -0.20, 0.60]
    quantScales := [0.13, 0.09]
    optimizerMoment1 := [0.02, -0.01, 0.04]
    optimizerMoment2 := [0.002, 0.002, 0.004]
    schedulerLr := 0.00005
    rngSeedState := 42
    cursor := { step := 150, epoch := 0, shardId := 3, recordOffset := 128 }
  }

  let emptyStore : AtomicStore := { committed := none, tempStaging := none }
  let storeCommitted100 := saveAtomic emptyStore stateStep100
  let storeAfterFailed101 := abortSave storeCommitted100 abortedStep101
  let resumedAfterFailure := (resume storeAfterFailed101).map (·.cursor)
  let storeCommitted150 := saveAtomic storeAfterFailed101 stateStep150
  let resumedAfterCommit150 := (resume storeCommitted150).map (·.cursor)
  let mergedMaster := mergeMasterStates stateStep100 stateStep150 0.5

  .obj [
    ("schema_version", .str "0.1.0-phase0a"),
    ("decisions", .arr [
      .str "D-001", .str "D-002", .str "D-003", .str "D-004",
      .str "D-005", .str "D-006", .str "D-007"
    ]),
    ("config", .obj [
      ("miracl_allowed", .bool (isAllowedDataset .miracl)),
      ("mmarco_allowed", .bool (isAllowedDataset .mmarco)),
      ("student_num_layers", .nat studentNumLayers),
      ("student_hidden_dim", .nat studentHiddenDim.dim),
      ("student_ffn_dim", .nat studentFfnDim.dim),
      ("subblock_size", .nat subblockSize),
      ("superblock_size", .nat superblockSize),
      ("layer_policy_examples", .obj [
        ("embedding", .str (toString (layerSchemePolicy .embedding 0))),
        ("attention_layer_0", .str (toString (layerSchemePolicy .attention 0))),
        ("attention_layer_9", .str (toString (layerSchemePolicy .attention 9))),
        ("ffn_layer_1", .str (toString (layerSchemePolicy .ffn 1))),
        ("ffn_layer_7", .str (toString (layerSchemePolicy .ffn 7))),
        ("norm_layer_4", .str (toString (layerSchemePolicy .norm 4)))
      ])
    ]),
    ("quantization", .obj [
      ("inputs", .arr (sampleWeights.map .float)),
      ("lsq_step", .float lsqStep),
      ("seq_alpha", .float seqAlpha),
      ("q4_k", .obj [
        ("bounds", .arr [.int q4Min, .int q4Max]),
        ("outputs", .arr (q4kVals.map .float)),
        ("ste_mask", .arr (q4kSte.map .bool))
      ]),
      ("q3_k", .obj [
        ("bounds", .arr [.int q3Min, .int q3Max]),
        ("outputs", .arr (q3kVals.map .float)),
        ("ste_mask", .arr (q3kSte.map .bool))
      ]),
      ("q2_k", .obj [
        ("scheme", .str "SEQ"),
        ("outputs", .arr (q2kVals.map .float)),
        ("ste_mask", .arr (q2kSte.map .bool))
      ])
    ]),
    ("distillation_loss", .obj [
      ("pos_idx", .nat posIdx),
      ("tau_kd", .float 0.05),
      ("false_negative_margin", .float 0.1),
      ("qwen3_raw_scores", .arr (qwen3Raw.map (fun s => .float s.val))),
      ("bgem3_raw_scores", .arr (bgeM3Raw.map (fun s => .float s.val))),
      ("combined_teacher_scores", .arr (combinedTeacher.map (fun s => .float s.val))),
      ("student_scores", .arr (studentScores.map (fun s => .float s.val))),
      ("false_negative_mask", .arr (fnMask.map .bool)),
      ("gor_off_diagonal_pair_count", .nat (gorOffDiagonalPairs simMatrix).length),
      ("sd_kl_loss", .float sdKl.val),
      ("masked_infonce_loss", .float maskedInfoNce.val),
      ("gor_loss", .float gor.val),
      ("total_distill_loss", .float totalLoss.val)
    ]),
    ("sharding", .obj [
      ("multinomial_alpha", .float multinomialSamplingAlpha),
      ("top_k_candidates", .nat topKCandidates),
      ("sample_sha256_prefix_nat", .nat 9876543210123),
      ("num_shards", .nat 8),
      ("assigned_shard_id", .nat (deterministicShardIndex 9876543210123 8))
    ]),
    ("checkpoint", .obj [
      ("resumed_cursor_after_failed_save", match resumedAfterFailure with
        | some c => cursorToJson c
        | none => .null),
      ("resumed_cursor_after_atomic_commit", match resumedAfterCommit150 with
        | some c => cursorToJson c
        | none => .null),
      ("merged_master_weights_alpha_0_5", .arr (mergedMaster.masterWeights.map .float)),
      ("merged_quant_scales_alpha_0_5", .arr (mergedMaster.quantScales.map .float)),
      ("merged_cursor", cursorToJson mergedMaster.cursor)
    ])
  ]

def main : IO Unit := do
  IO.println (renderJson 0 buildOracleReport)
