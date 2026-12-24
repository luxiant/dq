//! GGML 표준 `BlockQ4K`(144B) · `BlockQ3K`(110B) 비트 언패킹 및 `std::thread::scope` 병렬 행렬곱.

use std::thread;

use crate::gguf::GgmlType;

pub const QK_K: usize = 256;
pub const BLOCK_Q4_K_BYTES: usize = 144;
pub const BLOCK_Q3_K_BYTES: usize = 110;
const TOKEN_TILE: usize = 32;

/// IEEE-754 binary16 리틀엔디언 16비트 정수를 FP32(`f32`)로 정확히 변환한다.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // 0x3380_0000 == 2^-24 in IEEE-754 f32; mant < 1024 multiplies with 0 rounding error.
            let val = (mant as f32) * f32::from_bits(0x3380_0000);
            if sign != 0 {
                -val
            } else {
                val
            }
        }
    } else if exp < 31 {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    }
}

/// `llama.cpp` / `candle`의 `get_scale_min_k4`와 비트 단위로 일치하는 6비트 스케일·min 언패커.
#[inline(always)]
pub fn unpack_q4_k_scales_mins(q: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0_u8; 8];
    let mut mn = [0_u8; 8];
    for j in 0..4 {
        sc[j] = q[j] & 63;
        mn[j] = q[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        mn[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    (sc, mn)
}

/// 단일 144바이트 `BlockQ4K`를 256개 FP32 스칼라로 언패킹한다.
#[inline]
pub fn dequantize_q4_k_block(block: &[u8; BLOCK_Q4_K_BYTES], out: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales_arr: &[u8; 12] = block[4..16].try_into().unwrap();
    let (sc, mn) = unpack_q4_k_scales_mins(scales_arr);
    let qs = &block[16..144];

    for chunk in 0..4 {
        let is = chunk * 2;
        let d1 = d * (sc[is] as f32);
        let m1 = dmin * (mn[is] as f32);
        let d2 = d * (sc[is + 1] as f32);
        let m2 = dmin * (mn[is + 1] as f32);

        let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
        let out_lo = &mut out[chunk * 64..chunk * 64 + 32];
        for l in 0..32 {
            out_lo[l] = d1 * ((q_slice[l] & 0x0F) as f32) - m1;
        }
        let out_hi = &mut out[chunk * 64 + 32..chunk * 64 + 64];
        for l in 0..32 {
            out_hi[l] = d2 * ((q_slice[l] >> 4) as f32) - m2;
        }
    }
}

/// `llama.cpp` / `candle`의 `dequantize_row_q3_K` `aux[4]`와 일치하는 16개 부호 있는 6비트 스케일 복원.
#[inline(always)]
pub fn unpack_q3_k_scales(raw: &[u8; 12]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let aux0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let aux1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let tmp = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);

    let w0 = (aux0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
    let w1 = (aux1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let w2 = ((aux0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let w3 = ((aux1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);

    let mut unpacked = [0_i8; 16];
    for (idx, word) in [w0, w1, w2, w3].into_iter().enumerate() {
        let bytes = word.to_le_bytes();
        unpacked[idx * 4] = (bytes[0] as i8).wrapping_sub(32);
        unpacked[idx * 4 + 1] = (bytes[1] as i8).wrapping_sub(32);
        unpacked[idx * 4 + 2] = (bytes[2] as i8).wrapping_sub(32);
        unpacked[idx * 4 + 3] = (bytes[3] as i8).wrapping_sub(32);
    }
    unpacked
}

/// 단일 110바이트 `BlockQ3K`를 256개 FP32 스칼라로 언패킹한다.
#[inline]
pub fn dequantize_q3_k_block(block: &[u8; BLOCK_Q3_K_BYTES], out: &mut [f32; QK_K]) {
    let hm = &block[0..32];
    let qs = &block[32..96];
    let raw_scales: &[u8; 12] = block[96..108].try_into().unwrap();
    let sc = unpack_q3_k_scales(raw_scales);
    let d_all = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));

    let mut is = 0_usize;
    let mut m_bit = 1_u8;
    let mut out_offset = 0_usize;

    for half in 0..2 {
        let q_half = &qs[half * 32..(half + 1) * 32];
        let mut shift = 0_u32;
        for _j in 0..4 {
            let dl0 = d_all * (sc[is] as f32);
            is += 1;
            let dst0 = &mut out[out_offset..out_offset + 16];
            for l in 0..16 {
                let low2 = ((q_half[l] >> shift) & 3) as i32;
                let sub4 = if (hm[l] & m_bit) != 0 { 0 } else { 4 };
                dst0[l] = dl0 * ((low2 - sub4) as f32);
            }
            out_offset += 16;

            let dl1 = d_all * (sc[is] as f32);
            is += 1;
            let dst1 = &mut out[out_offset..out_offset + 16];
            for l in 0..16 {
                let low2 = ((q_half[16 + l] >> shift) & 3) as i32;
                let sub4 = if (hm[16 + l] & m_bit) != 0 { 0 } else { 4 };
                dst1[l] = dl1 * ((low2 - sub4) as f32);
            }
            out_offset += 16;

            shift += 2;
            m_bit = m_bit.wrapping_shl(1);
        }
    }
}

/// 단일 행(`row_len = num_blocks * 256`)을 역양자화한다 (어휘 임베딩 룩업 전용).
pub fn dequantize_row_into(
    ggml_type: GgmlType,
    row_bytes: &[u8],
    out: &mut [f32],
) -> Result<(), String> {
    let cols = out.len();
    match ggml_type {
        GgmlType::F32 => {
            if row_bytes.len() != cols * 4 {
                return Err("F32 row byte size mismatch".to_string());
            }
            for (dst, chunk) in out.iter_mut().zip(row_bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(())
        }
        GgmlType::F16 => {
            if row_bytes.len() != cols * 2 {
                return Err("F16 row byte size mismatch".to_string());
            }
            for (dst, chunk) in out.iter_mut().zip(row_bytes.chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Ok(())
        }
        GgmlType::Q4K => {
            if cols % QK_K != 0 || row_bytes.len() != (cols / QK_K) * BLOCK_Q4_K_BYTES {
                return Err("Q4_K row byte size mismatch".to_string());
            }
            let mut tmp = [0.0_f32; QK_K];
            for (sb_idx, b_slice) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).enumerate() {
                let block_ref: &[u8; BLOCK_Q4_K_BYTES] = b_slice.try_into().unwrap();
                dequantize_q4_k_block(block_ref, &mut tmp);
                out[sb_idx * QK_K..(sb_idx + 1) * QK_K].copy_from_slice(&tmp);
            }
            Ok(())
        }
        GgmlType::Q3K => {
            if cols % QK_K != 0 || row_bytes.len() != (cols / QK_K) * BLOCK_Q3_K_BYTES {
                return Err("Q3_K row byte size mismatch".to_string());
            }
            let mut tmp = [0.0_f32; QK_K];
            for (sb_idx, b_slice) in row_bytes.chunks_exact(BLOCK_Q3_K_BYTES).enumerate() {
                let block_ref: &[u8; BLOCK_Q3_K_BYTES] = b_slice.try_into().unwrap();
                dequantize_q3_k_block(block_ref, &mut tmp);
                out[sb_idx * QK_K..(sb_idx + 1) * QK_K].copy_from_slice(&tmp);
            }
            Ok(())
        }
    }
}

/// 단일 입력 벡터에 대한 `Q4_K` 직접 역양자화-내적(fused dequant-dot, 고정 32원소 내부 루프).
#[inline]
pub fn fused_dot_q4_k_row(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (sb_idx, b_slice) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([b_slice[0], b_slice[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([b_slice[2], b_slice[3]]));
        let scales_arr: &[u8; 12] = b_slice[4..16].try_into().unwrap();
        let (sc, mn) = unpack_q4_k_scales_mins(scales_arr);
        let qs = &b_slice[16..144];
        let x_sb = &input[sb_idx * QK_K..(sb_idx + 1) * QK_K];

        let mut sb_acc = 0.0_f32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let d1 = d * (sc[is] as f32);
            let m1 = dmin * (mn[is] as f32);
            let d2 = d * (sc[is + 1] as f32);
            let m2 = dmin * (mn[is + 1] as f32);

            let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
            let x_lo = &x_sb[chunk * 64..chunk * 64 + 32];
            let x_hi = &x_sb[chunk * 64 + 32..chunk * 64 + 64];

            let mut acc_lo = 0.0_f32;
            for l in 0..32 {
                acc_lo += (d1 * ((q_slice[l] & 0x0F) as f32) - m1) * x_lo[l];
            }
            let mut acc_hi = 0.0_f32;
            for l in 0..32 {
                acc_hi += (d2 * ((q_slice[l] >> 4) as f32) - m2) * x_hi[l];
            }
            sb_acc += acc_lo + acc_hi;
        }
        total += sb_acc;
    }
    total
}

/// 단일 입력 벡터에 대한 `Q3_K` 직접 역양자화-내적(fused dequant-dot, 고정 16원소 내부 루프).
#[inline]
pub fn fused_dot_q3_k_row(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for (sb_idx, b_slice) in row_bytes.chunks_exact(BLOCK_Q3_K_BYTES).enumerate() {
        let hm = &b_slice[0..32];
        let qs = &b_slice[32..96];
        let raw_scales: &[u8; 12] = b_slice[96..108].try_into().unwrap();
        let sc = unpack_q3_k_scales(raw_scales);
        let d_all = f16_to_f32(u16::from_le_bytes([b_slice[108], b_slice[109]]));
        let x_sb = &input[sb_idx * QK_K..(sb_idx + 1) * QK_K];

        let mut is = 0_usize;
        let mut m_bit = 1_u8;
        let mut x_off = 0_usize;
        let mut sb_acc = 0.0_f32;

        for half in 0..2 {
            let q_half = &qs[half * 32..(half + 1) * 32];
            let mut shift = 0_u32;
            for _j in 0..4 {
                let dl0 = d_all * (sc[is] as f32);
                is += 1;
                let x0 = &x_sb[x_off..x_off + 16];
                let mut acc0 = 0.0_f32;
                for l in 0..16 {
                    let low2 = ((q_half[l] >> shift) & 3) as i32;
                    let sub4 = if (hm[l] & m_bit) != 0 { 0 } else { 4 };
                    acc0 += dl0 * ((low2 - sub4) as f32) * x0[l];
                }
                x_off += 16;

                let dl1 = d_all * (sc[is] as f32);
                is += 1;
                let x1 = &x_sb[x_off..x_off + 16];
                let mut acc1 = 0.0_f32;
                for l in 0..16 {
                    let low2 = ((q_half[16 + l] >> shift) & 3) as i32;
                    let sub4 = if (hm[16 + l] & m_bit) != 0 { 0 } else { 4 };
                    acc1 += dl1 * ((low2 - sub4) as f32) * x1[l];
                }
                x_off += 16;

                sb_acc += acc0 + acc1;
                shift += 2;
                m_bit = m_bit.wrapping_shl(1);
            }
        }
        total += sb_acc;
    }
    total
}

#[inline]
fn dot_f32_row(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (chunk, &xv) in row_bytes.chunks_exact(4).zip(input.iter()) {
        let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        acc += w * xv;
    }
    acc
}

#[inline]
fn dot_f16_row(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (chunk, &xv) in row_bytes.chunks_exact(2).zip(input.iter()) {
        let w = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        acc += w * xv;
    }
    acc
}

#[inline(always)]
fn dot_256_fixed32(weights_256: &[f32; QK_K], x_256: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    for g in 0..8 {
        let w_sub = &weights_256[g * 32..(g + 1) * 32];
        let x_sub = &x_256[g * 32..(g + 1) * 32];
        let mut sub_acc = 0.0_f32;
        for l in 0..32 {
            sub_acc += w_sub[l] * x_sub[l];
        }
        total += sub_acc;
    }
    total
}

fn compute_rows_chunk(
    ggml_type: GgmlType,
    weight_chunk: &[u8],
    row_byte_stride: usize,
    row_start: usize,
    row_count: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    inputs_flat: &[f32],
    num_tokens: usize,
    outputs_transposed: &mut [f32], // shape: [row_count, num_tokens]
) {
    debug_assert_eq!(weight_chunk.len(), row_count * row_byte_stride);
    debug_assert_eq!(outputs_transposed.len(), row_count * num_tokens);
    let _ = out_features;

    if num_tokens == 1 {
        let x = &inputs_flat[..in_features];
        for r_local in 0..row_count {
            let row_bytes = &weight_chunk[r_local * row_byte_stride..(r_local + 1) * row_byte_stride];
            let dot = match ggml_type {
                GgmlType::Q4K => fused_dot_q4_k_row(row_bytes, x),
                GgmlType::Q3K => fused_dot_q3_k_row(row_bytes, x),
                GgmlType::F32 => dot_f32_row(row_bytes, x),
                GgmlType::F16 => dot_f16_row(row_bytes, x),
            };
            let b = bias.map_or(0.0_f32, |bs| bs[row_start + r_local]);
            outputs_transposed[r_local] = dot + b;
        }
        return;
    }

    // Multi-token register-tiled superblock fused dequant-dot:
    // Each 256-element superblock is unpacked once into a 1 KiB L1 stack array and dotted across
    // up to TOKEN_TILE tokens using fixed 32-element SIMD loops, keeping VmRSS strictly zero-overhead.
    for r_local in 0..row_count {
        let b_val = bias.map_or(0.0_f32, |bs| bs[row_start + r_local]);
        let dst_row = &mut outputs_transposed[r_local * num_tokens..(r_local + 1) * num_tokens];
        dst_row.fill(b_val);
    }

    match ggml_type {
        GgmlType::Q4K => {
            let num_sb = in_features / QK_K;
            let mut w_sb = [0.0_f32; QK_K];
            for r_local in 0..row_count {
                let row_bytes =
                    &weight_chunk[r_local * row_byte_stride..(r_local + 1) * row_byte_stride];
                let dst_row =
                    &mut outputs_transposed[r_local * num_tokens..(r_local + 1) * num_tokens];
                for sb in 0..num_sb {
                    let b_slice =
                        &row_bytes[sb * BLOCK_Q4_K_BYTES..(sb + 1) * BLOCK_Q4_K_BYTES];
                    let block_ref: &[u8; BLOCK_Q4_K_BYTES] = b_slice.try_into().unwrap();
                    dequantize_q4_k_block(block_ref, &mut w_sb);
                    let col_off = sb * QK_K;
                    let mut t0 = 0_usize;
                    while t0 < num_tokens {
                        let t_end = (t0 + TOKEN_TILE).min(num_tokens);
                        for t in t0..t_end {
                            let x_sb =
                                &inputs_flat[t * in_features + col_off..t * in_features + col_off + QK_K];
                            dst_row[t] += dot_256_fixed32(&w_sb, x_sb);
                        }
                        t0 = t_end;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            let num_sb = in_features / QK_K;
            let mut w_sb = [0.0_f32; QK_K];
            for r_local in 0..row_count {
                let row_bytes =
                    &weight_chunk[r_local * row_byte_stride..(r_local + 1) * row_byte_stride];
                let dst_row =
                    &mut outputs_transposed[r_local * num_tokens..(r_local + 1) * num_tokens];
                for sb in 0..num_sb {
                    let b_slice =
                        &row_bytes[sb * BLOCK_Q3_K_BYTES..(sb + 1) * BLOCK_Q3_K_BYTES];
                    let block_ref: &[u8; BLOCK_Q3_K_BYTES] = b_slice.try_into().unwrap();
                    dequantize_q3_k_block(block_ref, &mut w_sb);
                    let col_off = sb * QK_K;
                    let mut t0 = 0_usize;
                    while t0 < num_tokens {
                        let t_end = (t0 + TOKEN_TILE).min(num_tokens);
                        for t in t0..t_end {
                            let x_sb =
                                &inputs_flat[t * in_features + col_off..t * in_features + col_off + QK_K];
                            dst_row[t] += dot_256_fixed32(&w_sb, x_sb);
                        }
                        t0 = t_end;
                    }
                }
            }
        }
        GgmlType::F32 => {
            for r_local in 0..row_count {
                let row_bytes =
                    &weight_chunk[r_local * row_byte_stride..(r_local + 1) * row_byte_stride];
                let dst_row =
                    &mut outputs_transposed[r_local * num_tokens..(r_local + 1) * num_tokens];
                for t in 0..num_tokens {
                    let x = &inputs_flat[t * in_features..(t + 1) * in_features];
                    dst_row[t] += dot_f32_row(row_bytes, x);
                }
            }
        }
        GgmlType::F16 => {
            for r_local in 0..row_count {
                let row_bytes =
                    &weight_chunk[r_local * row_byte_stride..(r_local + 1) * row_byte_stride];
                let dst_row =
                    &mut outputs_transposed[r_local * num_tokens..(r_local + 1) * num_tokens];
                for t in 0..num_tokens {
                    let x = &inputs_flat[t * in_features..(t + 1) * in_features];
                    dst_row[t] += dot_f16_row(row_bytes, x);
                }
            }
        }
    }
}

/// `[num_tokens, in_features]` 입력에 대해 양자화 가중치 `[out_features, in_features]` 선형 투영을
/// `std::thread::scope` 출력 행 분할 멀티스레드로 수행해 `[num_tokens, out_features]`에 기록한다.
pub fn quantized_linear_forward(
    ggml_type: GgmlType,
    weight_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    bias: Option<&[f32]>,
    inputs_flat: &[f32],
    num_tokens: usize,
    outputs_flat: &mut [f32],
    num_threads: usize,
) {
    assert_eq!(inputs_flat.len(), num_tokens * in_features);
    assert_eq!(outputs_flat.len(), num_tokens * out_features);
    if num_tokens == 0 || out_features == 0 {
        return;
    }
    let row_byte_stride = weight_bytes.len() / out_features;
    assert_eq!(row_byte_stride * out_features, weight_bytes.len());

    let effective_threads = num_threads.max(1).min(out_features);
    let mut transposed = vec![0.0_f32; out_features * num_tokens];

    if effective_threads == 1 || (out_features * num_tokens < 4096) {
        compute_rows_chunk(
            ggml_type,
            weight_bytes,
            row_byte_stride,
            0,
            out_features,
            in_features,
            out_features,
            bias,
            inputs_flat,
            num_tokens,
            &mut transposed,
        );
    } else {
        let rows_per_thread = (out_features + effective_threads - 1) / effective_threads;
        thread::scope(|scope| {
            let mut rem_weights = weight_bytes;
            let mut rem_out = transposed.as_mut_slice();
            let mut row_cursor = 0_usize;

            while row_cursor < out_features {
                let take_rows = rows_per_thread.min(out_features - row_cursor);
                let (w_head, w_tail) = rem_weights.split_at(take_rows * row_byte_stride);
                let (o_head, o_tail) = rem_out.split_at_mut(take_rows * num_tokens);
                rem_weights = w_tail;
                rem_out = o_tail;
                let start_row = row_cursor;
                row_cursor += take_rows;

                scope.spawn(move || {
                    compute_rows_chunk(
                        ggml_type,
                        w_head,
                        row_byte_stride,
                        start_row,
                        take_rows,
                        in_features,
                        out_features,
                        bias,
                        inputs_flat,
                        num_tokens,
                        o_head,
                    );
                });
            }
        });
    }

    if num_tokens == 1 {
        outputs_flat.copy_from_slice(&transposed);
    } else {
        for r in 0..out_features {
            let src = &transposed[r * num_tokens..(r + 1) * num_tokens];
            for t in 0..num_tokens {
                outputs_flat[t * out_features + r] = src[t];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_to_f32_exact_special_subnormal_and_normal_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0_f32);
        assert!(f16_to_f32(0x8000).is_sign_negative() && f16_to_f32(0x8000) == 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0_f32);
        assert_eq!(f16_to_f32(0xBC00), -1.0_f32);
        assert_eq!(f16_to_f32(0x4000), 2.0_f32);
        assert_eq!(f16_to_f32(0x3800), 0.5_f32);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0_f32);
        // Smallest positive subnormal: 2^-24
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn fused_dot_matches_dequantize_for_q4k_and_q3k() {
        let mut q4_block = [0_u8; BLOCK_Q4_K_BYTES];
        q4_block[0..2].copy_from_slice(&0x3000_u16.to_le_bytes()); // d = 0.125
        q4_block[2..4].copy_from_slice(&0x3C00_u16.to_le_bytes()); // dmin = 1.0
        for i in 0..12 {
            q4_block[4 + i] = ((i * 19 + 7) & 0xFF) as u8;
        }
        for i in 0..128 {
            q4_block[16 + i] = ((i * 37 + 13) & 0xFF) as u8;
        }

        let mut x = [0.0_f32; QK_K];
        for i in 0..QK_K {
            x[i] = ((i as f32) - 120.0) * 0.013;
        }

        let mut deq4 = [0.0_f32; QK_K];
        dequantize_q4_k_block(&q4_block, &mut deq4);
        let ref_dot4: f32 = deq4.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fused4 = fused_dot_q4_k_row(&q4_block, &x);
        assert!(
            (ref_dot4 - fused4).abs() <= 1.0e-5 * ref_dot4.abs().max(1.0),
            "{ref_dot4} vs {fused4}"
        );

        let mut q3_block = [0_u8; BLOCK_Q3_K_BYTES];
        for i in 0..32 {
            q3_block[i] = ((i * 53 + 11) & 0xFF) as u8;
        }
        for i in 0..64 {
            q3_block[32 + i] = ((i * 29 + 5) & 0xFF) as u8;
        }
        for i in 0..12 {
            q3_block[96 + i] = ((i * 41 + 23) & 0xFF) as u8;
        }
        q3_block[108..110].copy_from_slice(&0x2E00_u16.to_le_bytes()); // d = 0.09375

        let mut deq3 = [0.0_f32; QK_K];
        dequantize_q3_k_block(&q3_block, &mut deq3);
        let ref_dot3: f32 = deq3.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fused3 = fused_dot_q3_k_row(&q3_block, &x);
        assert!(
            (ref_dot3 - fused3).abs() <= 1.0e-5 * ref_dot3.abs().max(1.0),
            "{ref_dot3} vs {fused3}"
        );
    }
}
