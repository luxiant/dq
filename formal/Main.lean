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
    let absX := Float.abs x
    if 0.0 < absX && absX < 1.0e-9 then
      (x * 1.0e12).toString ++ "e-12"
    else if 0.0 < absX && absX < 1.0e-3 then
      (x * 1.0e6).toString ++ "e-6"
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

def paramGroupToJson (kind : ParamGroupKind) : JsonVal :=
  let policy := paramGroupPolicy kind
  .obj [
    ("group", .str (toString kind)),
    ("lr", .float policy.lr),
    ("wd_bps", .nat policy.wdBps),
    ("weight_decay", .float policy.weightDecayFloat)
  ]

def multiBlockMse (scheme : QuantScheme) (weights scales : List Float) (blockSize : Nat) : Float :=
  let blocks := splitIntoBlocks blockSize weights
  let blockErrs := List.zipWith (fun blk sc => blockQuantMse scheme blk sc) blocks scales
  match blockErrs.length with
  | 0 => 0.0
  | count => blockErrs.foldl (· + ·) 0.0 / Float.ofNat count

def buildOracleReport : JsonVal :=
  -- 1. 합성 양자화 입력, G=32 MSE-Optimal 초기화, ±10% 상대 클램핑 (D-003, D-010)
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

  -- 꼬리 이상치(outlier)를 포함한 G=32 블록: MSE-Optimal 격자 탐색이 단순 s_minmax/Absmean 대비 오차를 크게 줄임
  let sampleBlock32 : List Float := [
    -1.40, -0.24, -0.21, -0.19, -0.17, -0.15, -0.14, -0.12,
    -0.11, -0.09, -0.08, -0.06, -0.05, -0.03, -0.02, -0.01,
     0.01,  0.02,  0.04,  0.05,  0.07,  0.08,  0.10,  0.11,
     0.13,  0.15,  0.16,  0.18,  0.20,  0.22,  0.25,  1.33
  ]
  let mseScaleQ4 := selectMseOptimalScale .q4_k sampleBlock32
  let mseScaleQ3 := selectMseOptimalScale .q3_k sampleBlock32
  let mseScaleQ2 := selectMseOptimalScale .q2_k sampleBlock32
  let zeroBlock32 := List.replicate 32 0.0
  let zeroBlockScaleQ4 := selectMseOptimalScale .q4_k zeroBlock32

  let clampCases : List (Float × Float) := [
    (0.10, 0.15),
    (0.10, 0.05),
    (0.10, 0.104),
    (1.0e-7, 2.0e-8)
  ]

  -- 2. 코퍼스 단위 Z-점수 정렬, 다중 정답(posIndices = [0, 1]) 마스킹, MP-NCE, QUARTO, L_AD, 4항 손실 (D-010)
  -- 후보 6개:
  --   index 0, 1 = 다중 정답 형제(P+, index 1 점수가 index 0보다 0.1 이상 높아도 형제 보호로 절대 마스킹되지 않음)
  --   index 2 = 거짓 음성(비정답 중 max_{p ∈ P+} t_aligned(p) + 0.1 초과 -> true)
  --   index 3 = 하드 네거티브(마진 이하 -> false)
  --   index 4, 5 = 이지 네거티브(-> false)
  let posIndices : List Nat := [0, 1]
  let muQ : FP32Score := ⟨0.55⟩
  let sigmaQ : FP32Score := ⟨0.18⟩
  let muB : FP32Score := ⟨12.0⟩
  let sigmaB : FP32Score := ⟨4.5⟩
  let wQ : FP32Score := ⟨0.5⟩
  let wB : FP32Score := ⟨0.5⟩

  let qwen3Raw : List FP32Score := [⟨0.72⟩, ⟨0.86⟩, ⟨0.98⟩, ⟨0.80⟩, ⟨0.42⟩, ⟨0.25⟩]
  let bgeM3Raw : List FP32Score := [⟨16.5⟩, ⟨20.0⟩, ⟨23.0⟩, ⟨18.0⟩, ⟨8.5⟩, ⟨5.0⟩]
  let studentScores : List FP32Score := [⟨0.70⟩, ⟨0.82⟩, ⟨0.88⟩, ⟨0.74⟩, ⟨0.36⟩, ⟨0.19⟩]

  let alignedTeacher := alignTeacherScoresZScore qwen3Raw bgeM3Raw muQ sigmaQ muB sigmaB wQ wB
  let degenerateAligned := alignTeacherScoresZScore qwen3Raw bgeM3Raw muQ sigmaQ muB ⟨0.0⟩ wQ wB
  let fnMaskMulti := falseNegativeMaskMultiPos alignedTeacher posIndices ⟨0.1⟩
  let sdKl := sdKlLoss alignedTeacher studentScores ⟨0.05⟩
  let mpNce := maskedMultiPositiveInfoNceLoss studentScores fnMaskMulti posIndices ⟨0.05⟩

  -- QUARTO 양측 확산 정규화 (쿼리 길이 [8, 64, 256], 기준 길이 r = 64.0)
  let queryLengths : List Nat := [8, 64, 256]
  let quartoRefLen : Float := 64.0
  let quartoWeights := queryLengths.map (fun l => quartoQueryWeight l quartoRefLen)
  let querySimMatrix : List (List FP32Score) := [
    [⟨1.00⟩, ⟨0.25⟩, ⟨-0.10⟩],
    [⟨0.25⟩, ⟨1.00⟩, ⟨0.15⟩],
    [⟨-0.10⟩, ⟨0.15⟩, ⟨1.00⟩]
  ]
  let docSimMatrix : List (List FP32Score) := [
    [⟨1.00⟩, ⟨0.18⟩, ⟨-0.05⟩],
    [⟨0.18⟩, ⟨1.00⟩, ⟨0.22⟩],
    [⟨-0.05⟩, ⟨0.22⟩, ⟨1.00⟩]
  ]
  let quarto := quartoSpreadOutLoss queryLengths querySimMatrix docSimMatrix quartoRefLen

  -- L_AD: 동결 FP16 자기 교사 단일 후반 레이어(layer 9) 어텐션 확률 분포 KL (FP32 HPS)
  let teacherAttnRows : List (List FP32Score) := [
    [⟨0.70⟩, ⟨0.20⟩, ⟨0.10⟩],
    [⟨0.15⟩, ⟨0.75⟩, ⟨0.10⟩]
  ]
  let studentAttnRows : List (List FP32Score) := [
    [⟨0.60⟩, ⟨0.25⟩, ⟨0.15⟩],
    [⟨0.20⟩, ⟨0.65⟩, ⟨0.15⟩]
  ]
  let attnKl := attentionRelationKlLoss teacherAttnRows studentAttnRows

  let wSd : FP32Score := ⟨0.6⟩
  let wNce : FP32Score := ⟨0.4⟩
  let wQuarto : FP32Score := ⟨1.0⟩
  let wAd : FP32Score := ⟨0.15⟩
  let totalLoss := totalDistillLoss sdKl mpNce quarto attnKl wSd wNce wQuarto wAd

  -- 3. 4그룹 FP32 AdamW 정책, GradScaler 스킵 동결 가드, Cosine+Warmup 배율 (D-010)
  let groupKinds : List ParamGroupKind := [
    .transformerLinear, .wordEmbedding, .quantScale, .normAndBias
  ]
  let scheduleSteps : List Nat := [0, 5, 10, 55, 100]

  -- 4. 원자적 체크포인트 저장·실패·재개·FP32 병합 + G=32 MSE 스케일 재보정 (D-006, D-010)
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

  -- 256원소(8 × G=32 서브블록) 슈퍼블록 정렬 마스터 가중치 병합 후 MSE 스케일 재보정 케이스
  let weights256A : List Float := (List.range 8).foldl
    (fun acc blkIdx =>
      let factor := 1.0 + 0.15 * Float.ofNat blkIdx
      acc ++ sampleBlock32.map (fun w => factor * w))
    []
  let weights256B : List Float := (List.range 8).foldl
    (fun acc blkIdx =>
      let factor := 0.6 - 0.05 * Float.ofNat blkIdx
      acc ++ sampleBlock32.map (fun w => -0.5 * factor * w))
    []
  let state256A : FP32MasterState := {
    masterWeights := weights256A
    quantScales := (List.range 8).map (fun blkIdx => 0.22 + 0.02 * Float.ofNat blkIdx)
    optimizerMoment1 := []
    optimizerMoment2 := []
    schedulerLr := 1.5e-5
    rngSeedState := 42
    cursor := { step := 200, epoch := 1, shardId := 4, recordOffset := 64 }
  }
  let state256B : FP32MasterState := {
    masterWeights := weights256B
    quantScales := (List.range 8).map (fun blkIdx => 0.18 + 0.01 * Float.ofNat blkIdx)
    optimizerMoment1 := []
    optimizerMoment2 := []
    schedulerLr := 1.0e-5
    rngSeedState := 42
    cursor := { step := 300, epoch := 2, shardId := 7, recordOffset := 192 }
  }
  let merged256Raw := mergeMasterStates state256A state256B 0.5
  let merged256Recal := mergeAndRecalibrateMasterStates state256A state256B .q4_k 0.5 subblockSize
  let mseBeforeRecal := multiBlockMse .q4_k merged256Raw.masterWeights merged256Raw.quantScales subblockSize
  let mseAfterRecal := multiBlockMse .q4_k merged256Recal.masterWeights merged256Recal.quantScales subblockSize

  .obj [
    ("schema_version", .str "0.2.0-phase1c1"),
    ("decisions", .arr [
      .str "D-001", .str "D-002", .str "D-003", .str "D-004", .str "D-005",
      .str "D-006", .str "D-007", .str "D-008", .str "D-009", .str "D-010"
    ]),
    ("config", .obj [
      ("miracl_allowed", .bool (isAllowedDataset .miracl)),
      ("mmarco_allowed", .bool (isAllowedDataset .mmarco)),
      ("student_num_layers", .nat studentNumLayers),
      ("student_hidden_dim", .nat studentHiddenDim.dim),
      ("student_ffn_dim", .nat studentFfnDim.dim),
      ("subblock_size", .nat subblockSize),
      ("superblock_size", .nat superblockSize),
      ("self_teacher_layer_index", .nat 9),
      ("quarto_ref_length", .float quartoRefLen),
      ("mse_grid_points", .nat mseGridPoints),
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
      ]),
      ("mse_optimal_scale", .obj [
        ("block_32", .arr (sampleBlock32.map .float)),
        ("q4_k_scale", .float mseScaleQ4),
        ("q4_k_mse", .float (blockQuantMse .q4_k sampleBlock32 mseScaleQ4)),
        ("q3_k_scale", .float mseScaleQ3),
        ("q3_k_mse", .float (blockQuantMse .q3_k sampleBlock32 mseScaleQ3)),
        ("q2_k_scale", .float mseScaleQ2),
        ("q2_k_mse", .float (blockQuantMse .q2_k sampleBlock32 mseScaleQ2)),
        ("zero_block_q4_k_scale", .float zeroBlockScaleQ4)
      ]),
      ("relative_scale_clamp", .arr (clampCases.map (fun (prevS, updS) =>
        .obj [
          ("prev_scale", .float prevS),
          ("updated_scale", .float updS),
          ("clamped_scale", .float (clampRelativeScaleUpdate prevS updS))
        ])))
    ]),
    ("distillation_loss", .obj [
      ("pos_indices", .arr (posIndices.map .nat)),
      ("tau_kd", .float 0.05),
      ("tau_nce", .float 0.05),
      ("false_negative_margin", .float 0.1),
      ("corpus_stats", .obj [
        ("mu_qwen", .float muQ.val),
        ("sigma_qwen", .float sigmaQ.val),
        ("mu_bge", .float muB.val),
        ("sigma_bge", .float sigmaB.val),
        ("w_qwen", .float wQ.val),
        ("w_bge", .float wB.val)
      ]),
      ("qwen3_raw_scores", .arr (qwen3Raw.map (fun s => .float s.val))),
      ("bgem3_raw_scores", .arr (bgeM3Raw.map (fun s => .float s.val))),
      ("aligned_teacher_scores", .arr (alignedTeacher.map (fun s => .float s.val))),
      ("degenerate_sigma_b_aligned_scores", .arr (degenerateAligned.map (fun s => .float s.val))),
      ("student_scores", .arr (studentScores.map (fun s => .float s.val))),
      ("false_negative_mask", .arr (fnMaskMulti.map .bool)),
      ("quarto", .obj [
        ("ref_length", .float quartoRefLen),
        ("query_lengths", .arr (queryLengths.map .nat)),
        ("query_weights", .arr (quartoWeights.map .float)),
        ("query_sim_matrix", .arr (querySimMatrix.map (fun row => .arr (row.map (fun s => .float s.val))))),
        ("doc_sim_matrix", .arr (docSimMatrix.map (fun row => .arr (row.map (fun s => .float s.val))))),
        ("gor_off_diagonal_pair_count", .nat (gorOffDiagonalPairs querySimMatrix).length),
        ("quarto_loss", .float quarto.val)
      ]),
      ("attention_relation_kl", .obj [
        ("teacher_attn_rows", .arr (teacherAttnRows.map (fun row => .arr (row.map (fun s => .float s.val))))),
        ("student_attn_rows", .arr (studentAttnRows.map (fun row => .arr (row.map (fun s => .float s.val))))),
        ("attention_kl_loss", .float attnKl.val)
      ]),
      ("weights", .obj [
        ("w_sd", .float wSd.val),
        ("w_nce", .float wNce.val),
        ("w_quarto", .float wQuarto.val),
        ("w_ad", .float wAd.val)
      ]),
      ("sd_kl_loss", .float sdKl.val),
      ("mp_nce_loss", .float mpNce.val),
      ("quarto_loss", .float quarto.val),
      ("attention_kl_loss", .float attnKl.val),
      ("total_distill_loss", .float totalLoss.val)
    ]),
    ("schedule", .obj [
      ("param_groups", .arr (groupKinds.map paramGroupToJson)),
      ("scheduler_advance_cases", .arr [
        .obj [
          ("label", .str "normal_step"),
          ("scale_before", .nat 8192),
          ("scale_after", .nat 8192),
          ("should_advance", .bool (shouldAdvanceScheduler 8192 8192))
        ],
        .obj [
          ("label", .str "growth_step"),
          ("scale_before", .nat 8192),
          ("scale_after", .nat 16384),
          ("should_advance", .bool (shouldAdvanceScheduler 8192 16384))
        ],
        .obj [
          ("label", .str "skipped_overflow_step"),
          ("scale_before", .nat 8192),
          ("scale_after", .nat 4096),
          ("should_advance", .bool (shouldAdvanceScheduler 8192 4096))
        ]
      ]),
      ("cosine_warmup", .obj [
        ("warmup_steps", .nat 10),
        ("total_steps", .nat 100),
        ("samples", .arr (scheduleSteps.map (fun st =>
          .obj [
            ("step", .nat st),
            ("lr_multiplier", .float (cosineWarmupLrMultiplier st 10 100))
          ])))
      ])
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
      ("merged_cursor", cursorToJson mergedMaster.cursor),
      ("recalibration_256", .obj [
        ("scheme", .str "Q4_K"),
        ("alpha", .float 0.5),
        ("weights_a", .arr (state256A.masterWeights.map .float)),
        ("scales_a", .arr (state256A.quantScales.map .float)),
        ("weights_b", .arr (state256B.masterWeights.map .float)),
        ("scales_b", .arr (state256B.quantScales.map .float)),
        ("merged_weights", .arr (merged256Recal.masterWeights.map .float)),
        ("averaged_scales", .arr (merged256Raw.quantScales.map .float)),
        ("recalibrated_scales", .arr (merged256Recal.quantScales.map .float)),
        ("mse_before_recalibration", .float mseBeforeRecal),
        ("mse_after_recalibration", .float mseAfterRecal),
        ("merged_cursor", cursorToJson merged256Recal.cursor)
      ])
    ])
  ]

def main : IO Unit := do
  IO.println (renderJson 0 buildOracleReport)
