//! `gte-multilingual-base` (`dq_gte_multilingual`) 전체 인코더 FP32 HPS 순전파 엔진 (외부 크레이트 0개).

use std::f64::consts::PI;

use crate::gguf::{GgmlType, GgufFile};
use crate::kquant::{dequantize_row_into, quantized_linear_forward};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationKind {
    GeluExact,
    GeluTanh,
    Silu,
    Relu,
}

impl ActivationKind {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim() {
            "gelu" => Ok(Self::GeluExact),
            "gelu_new" | "gelu_pytorch_tanh" => Ok(Self::GeluTanh),
            "silu" | "swish" => Ok(Self::Silu),
            "relu" => Ok(Self::Relu),
            other => Err(format!("Unsupported gte.hidden_act: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerNormPlacement {
    Post,
    Pre,
}

impl LayerNormPlacement {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim() {
            "post" => Ok(Self::Post),
            "pre" => Ok(Self::Pre),
            other => Err(format!("Unsupported gte.layer_norm_type: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    NeoxHalfSplit,
    Interleaved,
}

impl RopeStyle {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim() {
            "neox" | "half_split" | "rotate_half" => Ok(Self::NeoxHalfSplit),
            "interleaved" | "gptj" => Ok(Self::Interleaved),
            other => Err(format!("Unsupported gte.rope_style: {other}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GteConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scaling_type: String,
    pub rope_scaling_factor: f32,
    pub rope_style: RopeStyle,
    pub has_rope: bool,
    pub hidden_act: ActivationKind,
    pub layer_norm_type: LayerNormPlacement,
    pub pack_qkv: bool,
    pub pack_up_gate: bool,
    pub has_token_type_embeddings: bool,
    pub normalize_eps: f32,
}

struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNormWeights {
    fn apply_in_place(&self, row: &mut [f32]) {
        let n = row.len();
        let inv_n = 1.0_f64 / (n as f64);
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
        let var = row
            .iter()
            .map(|&v| {
                let d = (v as f64) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        let inv_std = (1.0_f64 / (var + (self.eps as f64)).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for i in 0..n {
            row[i] = ((row[i] - mean_f32) * inv_std) * self.weight[i] + self.bias[i];
        }
    }
}

struct QuantizedMatrixRef {
    ggml_type: GgmlType,
    offset_in_file: usize,
    byte_size: usize,
    out_features: usize,
    in_features: usize,
    bias: Option<Vec<f32>>,
}

enum QkvProj {
    Packed(QuantizedMatrixRef),
    Split {
        q: QuantizedMatrixRef,
        k: QuantizedMatrixRef,
        v: QuantizedMatrixRef,
    },
}

enum UpGateProj {
    Packed(QuantizedMatrixRef),
    Split {
        up: QuantizedMatrixRef,
        gate: QuantizedMatrixRef,
    },
}

struct EncoderLayer {
    qkv: QkvProj,
    o_proj: QuantizedMatrixRef,
    attn_ln: LayerNormWeights,
    up_gate: UpGateProj,
    down_proj: QuantizedMatrixRef,
    mlp_ln: LayerNormWeights,
}

#[derive(Debug, Clone)]
pub struct ForwardDebugTrace {
    pub embedding_output_cls_first8: Vec<f32>,
    pub layer0_output_cls_first8: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct SequenceInput<'a> {
    pub input_ids: &'a [u32],
    pub attention_mask: &'a [u8],
    pub token_type_ids: Option<&'a [u32]>,
}

pub struct DqGteModel {
    pub config: GteConfig,
    gguf: GgufFile,
    word_embeddings: QuantizedMatrixRef,
    token_type_embeddings: Option<Vec<f32>>,
    emb_ln: LayerNormWeights,
    layers: Vec<EncoderLayer>,
    rope_inv_freq: Vec<f32>,
}

/// FP64 양수 급수(`|x| <= 2.5`) 및 역방향 연분수(`|x| > 2.5`)로 IEEE-754 `f32` 정밀도 한계까지 정확한 `erf`.
#[inline]
pub fn erf_exact_f32(x: f32) -> f32 {
    let z = x as f64;
    if !z.is_finite() {
        if z.is_nan() {
            return f32::NAN;
        }
        return if z.is_sign_positive() { 1.0 } else { -1.0 };
    }
    let sign = if z < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let az = z.abs();
    if az >= 10.0 {
        return sign as f32;
    }
    let inv_sqrt_pi = 1.0_f64 / PI.sqrt();
    let mag = if az <= 2.5 {
        let two_z2 = 2.0_f64 * az * az;
        let mut term = az;
        let mut sum = az;
        for n in 1..=36 {
            term *= two_z2 / ((2 * n + 1) as f64);
            sum += term;
        }
        2.0_f64 * inv_sqrt_pi * (-az * az).exp() * sum
    } else {
        let mut cf = 0.0_f64;
        for k in (1..=26).rev() {
            cf = (0.5_f64 * (k as f64)) / (az + cf);
        }
        let erfc = (-az * az).exp() * inv_sqrt_pi / (az + cf);
        1.0_f64 - erfc
    };
    (sign * mag) as f32
}

#[inline]
pub fn apply_activation(x: f32, kind: ActivationKind) -> f32 {
    match kind {
        ActivationKind::GeluExact => {
            const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
            0.5_f32 * x * (1.0_f32 + erf_exact_f32(x * FRAC_1_SQRT_2))
        }
        ActivationKind::GeluTanh => {
            // sqrt(2 / pi) = 0.7978845608028654
            let inner = 0.797_884_6_f32 * (x + 0.044_715_f32 * x * x * x);
            0.5_f32 * x * (1.0_f32 + inner.tanh())
        }
        ActivationKind::Silu => {
            if x >= 0.0 {
                x / (1.0_f32 + (-x).exp())
            } else {
                let ex = x.exp();
                (x * ex) / (1.0_f32 + ex)
            }
        }
        ActivationKind::Relu => x.max(0.0_f32),
    }
}

impl DqGteModel {
    pub fn from_gguf(gguf: GgufFile) -> Result<Self, String> {
        let arch = gguf.require_meta("general.architecture")?.as_str()?;
        if arch != "dq_gte_multilingual" {
            return Err(format!(
                "Unsupported general.architecture={arch:?}; expected \"dq_gte_multilingual\""
            ));
        }

        let vocab_size = gguf.require_meta("gte.vocab_size")?.as_usize()?;
        let hidden_size = gguf.require_meta("gte.hidden_size")?.as_usize()?;
        let num_hidden_layers = gguf.require_meta("gte.num_hidden_layers")?.as_usize()?;
        let num_attention_heads = gguf.require_meta("gte.num_attention_heads")?.as_usize()?;
        let intermediate_size = gguf.require_meta("gte.intermediate_size")?.as_usize()?;
        let max_position_embeddings =
            gguf.meta_usize_or("gte.max_position_embeddings", 8192)?;
        let type_vocab_size = gguf.meta_usize_or("gte.type_vocab_size", 0)?;
        let layer_norm_eps = gguf.meta_f32_or("gte.layer_norm_eps", 1.0e-12)?;
        let rope_theta = gguf.meta_f32_or("gte.rope_theta", 160_000.0)?;
        let rope_scaling_type = gguf
            .meta_str_or("gte.rope_scaling_type", "none")?
            .to_string();
        let rope_scaling_factor = gguf.meta_f32_or("gte.rope_scaling_factor", 1.0)?;
        let rope_style = RopeStyle::from_name(gguf.meta_str_or("gte.rope_style", "neox")?)?;
        let has_rope = gguf.meta_bool_or("gte.has_rope", true)?;
        let hidden_act = ActivationKind::from_name(gguf.meta_str_or("gte.hidden_act", "gelu")?)?;
        let layer_norm_type =
            LayerNormPlacement::from_name(gguf.meta_str_or("gte.layer_norm_type", "post")?)?;
        let pack_qkv = gguf.meta_bool_or("gte.pack_qkv", true)?;
        let pack_up_gate = gguf.meta_bool_or("gte.pack_up_gate", true)?;
        let has_token_type_embeddings = gguf.meta_bool_or(
            "gte.has_token_type_embeddings",
            gguf.tensors
                .contains_key("embeddings.token_type_embeddings.weight"),
        )?;
        let normalize_eps = gguf.meta_f32_or("gte.normalize_eps", 1.0e-12)?;

        if hidden_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || hidden_size % num_attention_heads != 0
            || (hidden_size / num_attention_heads) % 2 != 0
        {
            return Err(format!(
                "Invalid GTE dimensions: hidden={hidden_size}, layers={num_hidden_layers}, heads={num_attention_heads}"
            ));
        }

        let load_mat = |w_name: &str,
                        b_name: Option<&str>,
                        expected_out: usize,
                        expected_in: usize|
         -> Result<QuantizedMatrixRef, String> {
            let info = gguf.require_tensor(w_name)?;
            if info.dims.as_slice() != [expected_in as u64, expected_out as u64] {
                return Err(format!(
                    "Tensor {w_name} GGML dims {:?} != expected [{expected_in}, {expected_out}]",
                    info.dims
                ));
            }
            let bias = match b_name {
                Some(bn) if gguf.tensors.contains_key(bn) => {
                    Some(gguf.load_f32_vec(bn, expected_out)?)
                }
                _ => None,
            };
            Ok(QuantizedMatrixRef {
                ggml_type: info.ggml_type,
                offset_in_file: gguf.tensor_data_offset + info.offset,
                byte_size: info.byte_size,
                out_features: expected_out,
                in_features: expected_in,
                bias,
            })
        };

        let load_ln = |prefix: &str| -> Result<LayerNormWeights, String> {
            Ok(LayerNormWeights {
                weight: gguf.load_f32_vec(&format!("{prefix}.weight"), hidden_size)?,
                bias: gguf.load_f32_vec(&format!("{prefix}.bias"), hidden_size)?,
                eps: layer_norm_eps,
            })
        };

        let word_embeddings = load_mat(
            "embeddings.word_embeddings.weight",
            None,
            vocab_size,
            hidden_size,
        )?;
        let token_type_embeddings = if has_token_type_embeddings && type_vocab_size > 0 {
            let info = gguf.require_tensor("embeddings.token_type_embeddings.weight")?;
            if info.dims.as_slice() != [hidden_size as u64, type_vocab_size as u64] {
                return Err(format!(
                    "token_type_embeddings dims {:?} != [{hidden_size}, {type_vocab_size}]",
                    info.dims
                ));
            }
            Some(gguf.load_f32_vec(
                "embeddings.token_type_embeddings.weight",
                type_vocab_size * hidden_size,
            )?)
        } else {
            None
        };
        let emb_ln = load_ln("embeddings.LayerNorm")?;

        let mut layers = Vec::with_capacity(num_hidden_layers);
        for i in 0..num_hidden_layers {
            let qkv = if pack_qkv {
                let w = format!("layers.{i}.attn.qkv.weight");
                let b = format!("layers.{i}.attn.qkv.bias");
                QkvProj::Packed(load_mat(&w, Some(&b), 3 * hidden_size, hidden_size)?)
            } else {
                QkvProj::Split {
                    q: load_mat(
                        &format!("layers.{i}.attn.q.weight"),
                        Some(&format!("layers.{i}.attn.q.bias")),
                        hidden_size,
                        hidden_size,
                    )?,
                    k: load_mat(
                        &format!("layers.{i}.attn.k.weight"),
                        Some(&format!("layers.{i}.attn.k.bias")),
                        hidden_size,
                        hidden_size,
                    )?,
                    v: load_mat(
                        &format!("layers.{i}.attn.v.weight"),
                        Some(&format!("layers.{i}.attn.v.bias")),
                        hidden_size,
                        hidden_size,
                    )?,
                }
            };

            let o_proj = load_mat(
                &format!("layers.{i}.attn.o.weight"),
                Some(&format!("layers.{i}.attn.o.bias")),
                hidden_size,
                hidden_size,
            )?;
            let attn_ln = load_ln(&format!("layers.{i}.attn_ln"))?;

            let up_gate = if pack_up_gate {
                UpGateProj::Packed(load_mat(
                    &format!("layers.{i}.mlp.up_gate.weight"),
                    Some(&format!("layers.{i}.mlp.up_gate.bias")),
                    2 * intermediate_size,
                    hidden_size,
                )?)
            } else {
                UpGateProj::Split {
                    up: load_mat(
                        &format!("layers.{i}.mlp.up.weight"),
                        Some(&format!("layers.{i}.mlp.up.bias")),
                        intermediate_size,
                        hidden_size,
                    )?,
                    gate: load_mat(
                        &format!("layers.{i}.mlp.gate.weight"),
                        Some(&format!("layers.{i}.mlp.gate.bias")),
                        intermediate_size,
                        hidden_size,
                    )?,
                }
            };

            let down_proj = load_mat(
                &format!("layers.{i}.mlp.down.weight"),
                Some(&format!("layers.{i}.mlp.down.bias")),
                hidden_size,
                intermediate_size,
            )?;
            let mlp_ln = load_ln(&format!("layers.{i}.mlp_ln"))?;

            layers.push(EncoderLayer {
                qkv,
                o_proj,
                attn_ln,
                up_gate,
                down_proj,
                mlp_ln,
            });
        }

        let head_dim = hidden_size / num_attention_heads;
        let half_head = head_dim / 2;
        let mut effective_theta = rope_theta as f64;
        if rope_scaling_type == "ntk" && rope_scaling_factor > 1.0 && head_dim > 2 {
            effective_theta *=
                (rope_scaling_factor as f64).powf((head_dim as f64) / ((head_dim - 2) as f64));
        }
        let mut rope_inv_freq = Vec::with_capacity(half_head);
        for k in 0..half_head {
            let exp = ((2 * k) as f64) / (head_dim as f64);
            rope_inv_freq.push((1.0_f64 / effective_theta.powf(exp)) as f32);
        }

        let config = GteConfig {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            max_position_embeddings,
            type_vocab_size,
            layer_norm_eps,
            rope_theta,
            rope_scaling_type,
            rope_scaling_factor,
            rope_style,
            has_rope,
            hidden_act,
            layer_norm_type,
            pack_qkv,
            pack_up_gate,
            has_token_type_embeddings,
            normalize_eps,
        };

        Ok(Self {
            config,
            gguf,
            word_embeddings,
            token_type_embeddings,
            emb_ln,
            layers,
            rope_inv_freq,
        })
    }

    pub fn gguf_file(&self) -> &GgufFile {
        &self.gguf
    }

    #[inline]
    fn mat_bytes(&self, mat: &QuantizedMatrixRef) -> &[u8] {
        // Accessing slice via GgufFile::tensor_bytes-equivalent prevalidated offsets
        let info_start = mat.offset_in_file - self.gguf.tensor_data_offset;
        let dummy = crate::gguf::TensorInfo {
            name: String::new(),
            dims: Vec::new(),
            ggml_type: mat.ggml_type,
            offset: info_start,
            byte_size: mat.byte_size,
        };
        self.gguf.tensor_bytes(&dummy)
    }

    fn run_linear(
        &self,
        mat: &QuantizedMatrixRef,
        inputs: &[f32],
        num_tokens: usize,
        outputs: &mut [f32],
        num_threads: usize,
    ) {
        quantized_linear_forward(
            mat.ggml_type,
            self.mat_bytes(mat),
            mat.out_features,
            mat.in_features,
            mat.bias.as_deref(),
            inputs,
            num_tokens,
            outputs,
            num_threads,
        );
    }

    fn apply_rope_in_place(&self, q_or_k: &mut [f32], seq_len: usize) {
        if !self.config.has_rope {
            return;
        }
        let hidden = self.config.hidden_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = hidden / num_heads;
        let half_head = head_dim / 2;
        let linear_scale = if self.config.rope_scaling_type == "linear"
            && self.config.rope_scaling_factor > 0.0
        {
            1.0_f32 / self.config.rope_scaling_factor
        } else {
            1.0_f32
        };

        let mut cos_buf = vec![0.0_f32; half_head];
        let mut sin_buf = vec![0.0_f32; half_head];

        for pos in 0..seq_len {
            let scaled_pos = (pos as f32) * linear_scale;
            for k in 0..half_head {
                let angle = scaled_pos * self.rope_inv_freq[k];
                cos_buf[k] = angle.cos();
                sin_buf[k] = angle.sin();
            }
            let tok = &mut q_or_k[pos * hidden..(pos + 1) * hidden];
            for h in 0..num_heads {
                let head = &mut tok[h * head_dim..(h + 1) * head_dim];
                match self.config.rope_style {
                    RopeStyle::NeoxHalfSplit => {
                        for k in 0..half_head {
                            let c = cos_buf[k];
                            let s = sin_buf[k];
                            let x0 = head[k];
                            let x1 = head[half_head + k];
                            head[k] = x0 * c - x1 * s;
                            head[half_head + k] = x1 * c + x0 * s;
                        }
                    }
                    RopeStyle::Interleaved => {
                        for k in 0..half_head {
                            let c = cos_buf[k];
                            let s = sin_buf[k];
                            let x0 = head[2 * k];
                            let x1 = head[2 * k + 1];
                            head[2 * k] = x0 * c - x1 * s;
                            head[2 * k + 1] = x1 * c + x0 * s;
                        }
                    }
                }
            }
        }
    }

    pub fn encode_single_with_debug(
        &self,
        seq: &SequenceInput<'_>,
        num_threads: usize,
        capture_debug: bool,
    ) -> Result<(Vec<f32>, Option<ForwardDebugTrace>), String> {
        let mut batch_out = self.encode_batch_internal(&[*seq], num_threads, capture_debug)?;
        let emb = batch_out.0.pop().unwrap();
        Ok((emb, batch_out.1))
    }

    pub fn encode_batch(
        &self,
        batch: &[SequenceInput<'_>],
        num_threads: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        Ok(self.encode_batch_internal(batch, num_threads, false)?.0)
    }

    fn encode_batch_internal(
        &self,
        batch: &[SequenceInput<'_>],
        num_threads: usize,
        capture_first_debug: bool,
    ) -> Result<(Vec<Vec<f32>>, Option<ForwardDebugTrace>), String> {
        if batch.is_empty() {
            return Err("Batch must contain at least 1 sequence".to_string());
        }
        let hidden_size = self.config.hidden_size;
        let inter_size = self.config.intermediate_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = hidden_size / num_heads;
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

        let mut seq_offsets = Vec::with_capacity(batch.len() + 1);
        seq_offsets.push(0_usize);
        for (b_idx, seq) in batch.iter().enumerate() {
            if seq.input_ids.is_empty() {
                return Err(format!("Sequence {b_idx} has empty input_ids"));
            }
            if seq.attention_mask.len() != seq.input_ids.len() {
                return Err(format!(
                    "Sequence {b_idx} attention_mask length {} != input_ids length {}",
                    seq.attention_mask.len(),
                    seq.input_ids.len()
                ));
            }
            if let Some(tt) = seq.token_type_ids {
                if tt.len() != seq.input_ids.len() {
                    return Err(format!("Sequence {b_idx} token_type_ids length mismatch"));
                }
            }
            seq_offsets.push(seq_offsets.last().unwrap() + seq.input_ids.len());
        }
        let total_tokens = *seq_offsets.last().unwrap();

        // 1. Embeddings lookup (word_embeddings Q4_K row lookup + F32 token_type_embeddings + LayerNorm)
        let word_bytes = self.mat_bytes(&self.word_embeddings);
        let word_row_stride = word_bytes.len() / self.config.vocab_size;
        let mut hidden = vec![0.0_f32; total_tokens * hidden_size];

        for (b_idx, seq) in batch.iter().enumerate() {
            let tok_base = seq_offsets[b_idx];
            for (pos, &tok_id_u32) in seq.input_ids.iter().enumerate() {
                let tok_id = tok_id_u32 as usize;
                if tok_id >= self.config.vocab_size {
                    return Err(format!(
                        "token_id {tok_id} >= vocab_size {}",
                        self.config.vocab_size
                    ));
                }
                let dst = &mut hidden[(tok_base + pos) * hidden_size..(tok_base + pos + 1) * hidden_size];
                let src_row = &word_bytes[tok_id * word_row_stride..(tok_id + 1) * word_row_stride];
                dequantize_row_into(self.word_embeddings.ggml_type, src_row, dst)?;

                if let Some(ref tt_table) = self.token_type_embeddings {
                    let tt_id = seq
                        .token_type_ids
                        .map_or(0_usize, |tts| tts[pos] as usize);
                    if tt_id >= self.config.type_vocab_size {
                        return Err(format!(
                            "token_type_id {tt_id} >= type_vocab_size {}",
                            self.config.type_vocab_size
                        ));
                    }
                    let tt_row = &tt_table[tt_id * hidden_size..(tt_id + 1) * hidden_size];
                    for d in 0..hidden_size {
                        dst[d] += tt_row[d];
                    }
                }
                self.emb_ln.apply_in_place(dst);
            }
        }

        let emb_first8 = if capture_first_debug {
            Some(hidden[..8.min(hidden_size)].to_vec())
        } else {
            None
        };
        let mut layer0_first8: Option<Vec<f32>> = None;

        // Reusable scratch buffers across all 12 layers (strictly O(total_tokens * max_dim) FP32 HPS)
        let mut norm_buf = vec![0.0_f32; total_tokens * hidden_size];
        let mut qkv_buf = vec![0.0_f32; total_tokens * 3 * hidden_size];
        let mut q_all = vec![0.0_f32; total_tokens * hidden_size];
        let mut k_all = vec![0.0_f32; total_tokens * hidden_size];
        let mut v_all = vec![0.0_f32; total_tokens * hidden_size];
        let mut attn_ctx = vec![0.0_f32; total_tokens * hidden_size];
        let mut proj_out = vec![0.0_f32; total_tokens * hidden_size];
        let mut up_gate_buf = vec![0.0_f32; total_tokens * 2 * inter_size];
        let mut gated_buf = vec![0.0_f32; total_tokens * inter_size];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let attn_input: &[f32] = match self.config.layer_norm_type {
                LayerNormPlacement::Pre => {
                    norm_buf.copy_from_slice(&hidden);
                    for tok in norm_buf.chunks_exact_mut(hidden_size) {
                        layer.attn_ln.apply_in_place(tok);
                    }
                    &norm_buf
                }
                LayerNormPlacement::Post => &hidden,
            };

            // QKV linear projection across all tokens in batch simultaneously
            match &layer.qkv {
                QkvProj::Packed(mat) => {
                    self.run_linear(mat, attn_input, total_tokens, &mut qkv_buf, num_threads);
                    for t in 0..total_tokens {
                        let src = &qkv_buf[t * 3 * hidden_size..(t + 1) * 3 * hidden_size];
                        q_all[t * hidden_size..(t + 1) * hidden_size]
                            .copy_from_slice(&src[0..hidden_size]);
                        k_all[t * hidden_size..(t + 1) * hidden_size]
                            .copy_from_slice(&src[hidden_size..2 * hidden_size]);
                        v_all[t * hidden_size..(t + 1) * hidden_size]
                            .copy_from_slice(&src[2 * hidden_size..3 * hidden_size]);
                    }
                }
                QkvProj::Split { q, k, v } => {
                    self.run_linear(q, attn_input, total_tokens, &mut q_all, num_threads);
                    self.run_linear(k, attn_input, total_tokens, &mut k_all, num_threads);
                    self.run_linear(v, attn_input, total_tokens, &mut v_all, num_threads);
                }
            }

            // Per-sequence RoPE and FP32 HPS Multi-Head Self-Attention
            attn_ctx.fill(0.0_f32);
            for (b_idx, seq) in batch.iter().enumerate() {
                let s_start = seq_offsets[b_idx];
                let s_end = seq_offsets[b_idx + 1];
                let seq_len = s_end - s_start;

                let q_seq = &mut q_all[s_start * hidden_size..s_end * hidden_size];
                let k_seq = &mut k_all[s_start * hidden_size..s_end * hidden_size];
                let v_seq = &v_all[s_start * hidden_size..s_end * hidden_size];
                let ctx_seq = &mut attn_ctx[s_start * hidden_size..s_end * hidden_size];

                self.apply_rope_in_place(q_seq, seq_len);
                self.apply_rope_in_place(k_seq, seq_len);

                let has_any_valid = seq.attention_mask.iter().any(|&m| m > 0);
                let mut scores = vec![0.0_f32; seq_len];

                for q_pos in 0..seq_len {
                    let q_tok = &q_seq[q_pos * hidden_size..(q_pos + 1) * hidden_size];
                    let ctx_tok = &mut ctx_seq[q_pos * hidden_size..(q_pos + 1) * hidden_size];

                    for h in 0..num_heads {
                        let hb = h * head_dim;
                        let q_head = &q_tok[hb..hb + head_dim];

                        let mut max_score = f32::NEG_INFINITY;
                        for k_pos in 0..seq_len {
                            if has_any_valid && seq.attention_mask[k_pos] == 0 {
                                scores[k_pos] = f32::NEG_INFINITY;
                            } else {
                                let k_head =
                                    &k_seq[k_pos * hidden_size + hb..k_pos * hidden_size + hb + head_dim];
                                let mut dot = 0.0_f32;
                                for d in 0..head_dim {
                                    dot += q_head[d] * k_head[d];
                                }
                                let sc = dot * attn_scale;
                                scores[k_pos] = sc;
                                if sc > max_score {
                                    max_score = sc;
                                }
                            }
                        }

                        // FP32 HPS max-shifted softmax
                        let mut sum_exp = 0.0_f32;
                        for sc in scores.iter_mut() {
                            if *sc == f32::NEG_INFINITY {
                                *sc = 0.0_f32;
                            } else {
                                let e = (*sc - max_score).exp();
                                *sc = e;
                                sum_exp += e;
                            }
                        }
                        let inv_sum = 1.0_f32 / sum_exp;
                        let out_head = &mut ctx_tok[hb..hb + head_dim];
                        for (k_pos, &e_val) in scores.iter().enumerate() {
                            if e_val == 0.0_f32 {
                                continue;
                            }
                            let p = e_val * inv_sum;
                            let v_head =
                                &v_seq[k_pos * hidden_size + hb..k_pos * hidden_size + hb + head_dim];
                            for d in 0..head_dim {
                                out_head[d] += p * v_head[d];
                            }
                        }
                    }
                }
            }

            // Attention Output projection + Residual (+ Post-LN or Pre-LN)
            self.run_linear(&layer.o_proj, &attn_ctx, total_tokens, &mut proj_out, num_threads);
            for idx in 0..hidden.len() {
                hidden[idx] += proj_out[idx];
            }
            if self.config.layer_norm_type == LayerNormPlacement::Post {
                for tok in hidden.chunks_exact_mut(hidden_size) {
                    layer.attn_ln.apply_in_place(tok);
                }
            }

            // MLP input (Pre-LN vs Post-LN)
            let mlp_input: &[f32] = match self.config.layer_norm_type {
                LayerNormPlacement::Pre => {
                    norm_buf.copy_from_slice(&hidden);
                    for tok in norm_buf.chunks_exact_mut(hidden_size) {
                        layer.mlp_ln.apply_in_place(tok);
                    }
                    &norm_buf
                }
                LayerNormPlacement::Post => &hidden,
            };

            // GEGLU / Gated FFN: `gated = up * act(gate)` -> `down_proj(gated)`
            match &layer.up_gate {
                UpGateProj::Packed(mat) => {
                    self.run_linear(mat, mlp_input, total_tokens, &mut up_gate_buf, num_threads);
                    for t in 0..total_tokens {
                        let ug = &up_gate_buf[t * 2 * inter_size..(t + 1) * 2 * inter_size];
                        let dst = &mut gated_buf[t * inter_size..(t + 1) * inter_size];
                        for i in 0..inter_size {
                            dst[i] = ug[i] * apply_activation(ug[inter_size + i], self.config.hidden_act);
                        }
                    }
                }
                UpGateProj::Split { up, gate } => {
                    let (up_part, gate_part) = up_gate_buf.split_at_mut(total_tokens * inter_size);
                    self.run_linear(up, mlp_input, total_tokens, up_part, num_threads);
                    self.run_linear(gate, mlp_input, total_tokens, gate_part, num_threads);
                    for idx in 0..(total_tokens * inter_size) {
                        gated_buf[idx] =
                            up_part[idx] * apply_activation(gate_part[idx], self.config.hidden_act);
                    }
                }
            }

            self.run_linear(&layer.down_proj, &gated_buf, total_tokens, &mut proj_out, num_threads);
            for idx in 0..hidden.len() {
                hidden[idx] += proj_out[idx];
            }
            if self.config.layer_norm_type == LayerNormPlacement::Post {
                for tok in hidden.chunks_exact_mut(hidden_size) {
                    layer.mlp_ln.apply_in_place(tok);
                }
            }

            if capture_first_debug && layer_idx == 0 {
                layer0_first8 = Some(hidden[..8.min(hidden_size)].to_vec());
            }
        }

        // Position-0 [CLS] pooling + FP32 HPS L2 normalization (eps = 1e-12)
        let mut results = Vec::with_capacity(batch.len());
        let eps_f64 = self.config.normalize_eps as f64;
        for b_idx in 0..batch.len() {
            let cls_start = seq_offsets[b_idx] * hidden_size;
            let cls_slice = &hidden[cls_start..cls_start + hidden_size];
            let norm_sq: f64 = cls_slice.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let denom = norm_sq.sqrt().max(eps_f64) as f32;
            let mut pooled = Vec::with_capacity(hidden_size);
            for &v in cls_slice {
                let out_v = v / denom;
                if !out_v.is_finite() {
                    return Err("Non-finite value in FP32 HPS normalized CLS embedding".to_string());
                }
                pooled.push(out_v);
            }
            results.push(pooled);
        }

        let trace = match (emb_first8, layer0_first8) {
            (Some(e8), Some(l8)) => Some(ForwardDebugTrace {
                embedding_output_cls_first8: e8,
                layer0_output_cls_first8: l8,
            }),
            _ => None,
        };
        Ok((results, trace))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_exact_matches_reference_values() {
        let cases: &[(f32, f32)] = &[
            (0.0, 0.0),
            (0.5, 0.520_499_9),
            (-0.5, -0.520_499_9),
            (1.0, 0.842_700_8),
            (2.0, 0.995_322_3),
            (2.5, 0.999_593_05),
            (3.0, 0.999_977_9),
            (-3.0, -0.999_977_9),
            (12.0, 1.0),
        ];
        for &(x, expected) in cases {
            let actual = erf_exact_f32(x);
            assert!(
                (actual - expected).abs() <= 1.0e-6,
                "erf({x}) = {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn multithreaded_quantized_linear_matches_single_thread_exact() {
        use crate::kquant::{BLOCK_Q4_K_BYTES, QK_K};

        let out_features = 16;
        let in_features = QK_K;
        let num_tokens = 5;
        let mut weights = vec![0_u8; out_features * BLOCK_Q4_K_BYTES];
        for r in 0..out_features {
            let base = r * BLOCK_Q4_K_BYTES;
            weights[base..base + 2].copy_from_slice(&0x3000_u16.to_le_bytes()); // d = 0.125
            weights[base + 2..base + 4].copy_from_slice(&0x3400_u16.to_le_bytes()); // dmin = 0.25
            for i in 0..12 {
                weights[base + 4 + i] = ((r * 17 + i * 13 + 3) & 0x3F) as u8;
            }
            for i in 0..128 {
                weights[base + 16 + i] = ((r * 31 + i * 7 + 11) & 0xFF) as u8;
            }
        }
        let bias: Vec<f32> = (0..out_features).map(|r| (r as f32) * 0.01 - 0.05).collect();
        let inputs: Vec<f32> = (0..(num_tokens * in_features))
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();

        let mut out_t1 = vec![0.0_f32; num_tokens * out_features];
        let mut out_t4 = vec![0.0_f32; num_tokens * out_features];
        quantized_linear_forward(
            GgmlType::Q4K,
            &weights,
            out_features,
            in_features,
            Some(&bias),
            &inputs,
            num_tokens,
            &mut out_t1,
            1,
        );
        quantized_linear_forward(
            GgmlType::Q4K,
            &weights,
            out_features,
            in_features,
            Some(&bias),
            &inputs,
            num_tokens,
            &mut out_t4,
            4,
        );
        for (a, b) in out_t1.iter().zip(out_t4.iter()) {
            assert!((a - b).abs() <= 1.0e-6, "{a} vs {b}");
        }
    }
}
