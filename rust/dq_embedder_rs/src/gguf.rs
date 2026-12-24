//! 표준 GGUF v3 바이너리 파서 (`F32`/`F16`/`Q3_K`/`Q4_K`, 32바이트 정렬 검증, 외부 크레이트 0개).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::kquant::{
    f16_to_f32, BLOCK_Q3_K_BYTES, BLOCK_Q4_K_BYTES, QK_K,
};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION_V3: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q3K = 11,
    Q4K = 12,
}

impl GgmlType {
    pub fn from_u32(code: u32) -> Result<Self, String> {
        match code {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            other => Err(format!("Unsupported GGML tensor type code: {other}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
        }
    }

    pub fn expected_byte_size(self, dims: &[u64]) -> Result<usize, String> {
        if dims.is_empty() {
            return Err("Tensor dims must be non-empty".to_string());
        }
        let mut total_elems: usize = 1;
        for (idx, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(format!("Zero dimension at axis {idx}"));
            }
            let d_usize = usize::try_from(d)
                .map_err(|_| format!("Dimension overflow at axis {idx}: {d}"))?;
            total_elems = total_elems
                .checked_mul(d_usize)
                .ok_or_else(|| "Tensor element count overflow".to_string())?;
        }
        let ne0 = dims[0] as usize;
        match self {
            Self::F32 => total_elems
                .checked_mul(4)
                .ok_or_else(|| "F32 byte size overflow".to_string()),
            Self::F16 => total_elems
                .checked_mul(2)
                .ok_or_else(|| "F16 byte size overflow".to_string()),
            Self::Q3K => {
                if ne0 % QK_K != 0 {
                    return Err(format!(
                        "Q3_K requires ne0 ({ne0}) divisible by {QK_K}"
                    ));
                }
                (total_elems / QK_K)
                    .checked_mul(BLOCK_Q3_K_BYTES)
                    .ok_or_else(|| "Q3_K byte size overflow".to_string())
            }
            Self::Q4K => {
                if ne0 % QK_K != 0 {
                    return Err(format!(
                        "Q4_K requires ne0 ({ne0}) divisible by {QK_K}"
                    ));
                }
                (total_elems / QK_K)
                    .checked_mul(BLOCK_Q4_K_BYTES)
                    .ok_or_else(|| "Q4_K byte size overflow".to_string())
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_usize(&self) -> Result<usize, String> {
        match *self {
            Self::U8(v) => Ok(v as usize),
            Self::U16(v) => Ok(v as usize),
            Self::U32(v) => Ok(v as usize),
            Self::U64(v) => usize::try_from(v).map_err(|_| format!("u64 overflow: {v}")),
            Self::I32(v) if v >= 0 => Ok(v as usize),
            Self::I64(v) if v >= 0 => {
                usize::try_from(v).map_err(|_| format!("i64 overflow: {v}"))
            }
            _ => Err(format!("Expected non-negative integer metadata, got {self:?}")),
        }
    }

    pub fn as_f32(&self) -> Result<f32, String> {
        match *self {
            Self::F32(v) => Ok(v),
            Self::F64(v) => Ok(v as f32),
            Self::U32(v) => Ok(v as f32),
            Self::I32(v) => Ok(v as f32),
            _ => Err(format!("Expected float metadata, got {self:?}")),
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match *self {
            Self::Bool(v) => Ok(v),
            _ => Err(format!("Expected bool metadata, got {self:?}")),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => Err(format!("Expected string metadata, got {self:?}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: usize,
    pub byte_size: usize,
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub tensor_data_offset: usize,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    raw_bytes: Vec<u8>,
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "GGUF cursor position overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "Unexpected EOF at byte {}: needed {} bytes, file length is {}",
                self.pos,
                len,
                self.buf.len()
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len_u64 = self.read_u64()?;
        if len_u64 > 64 * 1024 * 1024 {
            return Err(format!("GGUF string length too large: {len_u64}"));
        }
        let raw = self.read_bytes(len_u64 as usize)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_string())
            .map_err(|e| format!("Invalid UTF-8 in GGUF string: {e}"))
    }

    fn read_metadata_value(&mut self, vtype: u32) -> Result<MetadataValue, String> {
        match vtype {
            0 => Ok(MetadataValue::U8(self.read_u8()?)),
            1 => Ok(MetadataValue::I8(self.read_i8()?)),
            2 => Ok(MetadataValue::U16(self.read_u16()?)),
            3 => Ok(MetadataValue::I16(self.read_i16()?)),
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => {
                let raw = self.read_u8()?;
                match raw {
                    0 => Ok(MetadataValue::Bool(false)),
                    1 => Ok(MetadataValue::Bool(true)),
                    other => Err(format!("Invalid GGUF v3 bool byte {other}; expected 0 or 1")),
                }
            }
            8 => Ok(MetadataValue::Str(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > 10_000_000 {
                    return Err(format!("GGUF metadata array too large: {count}"));
                }
                let mut items = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    items.push(self.read_metadata_value(elem_type)?);
                }
                Ok(MetadataValue::Array(items))
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => Err(format!("Unknown GGUF metadata value type code: {other}")),
        }
    }
}

pub fn align_offset(offset: usize, alignment: usize) -> Result<usize, String> {
    if alignment == 0 || (alignment & (alignment - 1)) != 0 {
        return Err(format!(
            "GGUF alignment must be a positive power of two, got {alignment}"
        ));
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| "GGUF alignment padding overflow".to_string())
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read GGUF file {}: {e}", path.display()))?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(raw_bytes: Vec<u8>) -> Result<Self, String> {
        let mut cur = ByteCursor::new(&raw_bytes);
        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(format!("Invalid GGUF magic bytes: {magic:?}"));
        }
        let version = cur.read_u32()?;
        if version != GGUF_VERSION_V3 {
            return Err(format!(
                "Unsupported GGUF version {version}; expected {GGUF_VERSION_V3}"
            ));
        }

        let tensor_count = cur.read_u64()?;
        let kv_count = cur.read_u64()?;
        if tensor_count > 1_000_000 || kv_count > 1_000_000 {
            return Err(format!(
                "Unreasonable GGUF header counts: tensors={tensor_count}, kv={kv_count}"
            ));
        }

        let mut metadata = HashMap::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            if metadata.contains_key(&key) {
                return Err(format!("Duplicate GGUF metadata key: {key}"));
            }
            let vtype = cur.read_u32()?;
            let val = cur.read_metadata_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(v) => v.as_usize()?,
            None => GGUF_DEFAULT_ALIGNMENT,
        };
        if alignment == 0 || (alignment & (alignment - 1)) != 0 {
            return Err(format!(
                "Invalid general.alignment={alignment}; must be power of two"
            ));
        }

        let mut tensors = HashMap::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            if tensors.contains_key(&name) {
                return Err(format!("Duplicate tensor name in GGUF header: {name}"));
            }
            let n_dims = cur.read_u32()?;
            if n_dims == 0 || n_dims > 8 {
                return Err(format!(
                    "Invalid n_dimensions={n_dims} on tensor {name}"
                ));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let offset_u64 = cur.read_u64()?;
            let offset = usize::try_from(offset_u64)
                .map_err(|_| format!("Tensor {name} offset overflow: {offset_u64}"))?;
            if offset % alignment != 0 {
                return Err(format!(
                    "Tensor {name} offset {offset} is not aligned to {alignment} bytes"
                ));
            }
            let byte_size = ggml_type.expected_byte_size(&dims)?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    byte_size,
                },
            );
        }

        let tensor_data_offset = align_offset(cur.pos, alignment)?;
        for info in tensors.values() {
            let start = tensor_data_offset
                .checked_add(info.offset)
                .ok_or_else(|| format!("Tensor {} start offset overflow", info.name))?;
            let end = start
                .checked_add(info.byte_size)
                .ok_or_else(|| format!("Tensor {} end offset overflow", info.name))?;
            if end > raw_bytes.len() {
                return Err(format!(
                    "Tensor {} slice [{start}..{end}) exceeds GGUF file size {}",
                    info.name,
                    raw_bytes.len()
                ));
            }
        }

        Ok(Self {
            version,
            alignment,
            tensor_data_offset,
            metadata,
            tensors,
            raw_bytes,
        })
    }

    pub fn file_size_bytes(&self) -> usize {
        self.raw_bytes.len()
    }

    pub fn require_meta(&self, key: &str) -> Result<&MetadataValue, String> {
        self.metadata
            .get(key)
            .ok_or_else(|| format!("Missing required GGUF metadata key: {key}"))
    }

    pub fn meta_usize_or(&self, key: &str, default: usize) -> Result<usize, String> {
        match self.metadata.get(key) {
            Some(v) => v.as_usize(),
            None => Ok(default),
        }
    }

    pub fn meta_f32_or(&self, key: &str, default: f32) -> Result<f32, String> {
        match self.metadata.get(key) {
            Some(v) => v.as_f32(),
            None => Ok(default),
        }
    }

    pub fn meta_bool_or(&self, key: &str, default: bool) -> Result<bool, String> {
        match self.metadata.get(key) {
            Some(v) => v.as_bool(),
            None => Ok(default),
        }
    }

    pub fn meta_str_or<'a>(&'a self, key: &str, default: &'a str) -> Result<&'a str, String> {
        match self.metadata.get(key) {
            Some(v) => v.as_str(),
            None => Ok(default),
        }
    }

    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing required GGUF tensor: {name}"))
    }

    pub fn tensor_bytes<'a>(&'a self, info: &TensorInfo) -> &'a [u8] {
        let start = self.tensor_data_offset + info.offset;
        &self.raw_bytes[start..start + info.byte_size]
    }

    pub fn load_f32_vec(&self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let info = self.require_tensor(name)?;
        let raw = self.tensor_bytes(info);
        let out: Vec<f32> = match info.ggml_type {
            GgmlType::F32 => {
                if raw.len() != expected_len * 4 {
                    return Err(format!(
                        "F32 tensor {name} byte size {} != expected {}",
                        raw.len(),
                        expected_len * 4
                    ));
                }
                let mut vals = Vec::with_capacity(expected_len);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(format!("Non-finite value detected in F32 tensor {name}"));
                    }
                    vals.push(v);
                }
                vals
            }
            GgmlType::F16 => {
                if raw.len() != expected_len * 2 {
                    return Err(format!(
                        "F16 tensor {name} byte size {} != expected {}",
                        raw.len(),
                        expected_len * 2
                    ));
                }
                let mut vals = Vec::with_capacity(expected_len);
                for chunk in raw.chunks_exact(2) {
                    let v = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    if !v.is_finite() {
                        return Err(format!("Non-finite value detected in F16 tensor {name}"));
                    }
                    vals.push(v);
                }
                vals
            }
            other => {
                return Err(format!(
                    "Tensor {name} expected F32/F16, found {}",
                    other.name()
                ))
            }
        };
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parse_minimal_gguf_v3_with_32byte_alignment() {
        let mut raw = Vec::new();
        raw.extend_from_slice(GGUF_MAGIC);
        raw.extend_from_slice(&3_u32.to_le_bytes());
        raw.extend_from_slice(&1_u64.to_le_bytes()); // tensor_count = 1
        raw.extend_from_slice(&2_u64.to_le_bytes()); // kv_count = 2

        push_gguf_str(&mut raw, "general.architecture");
        raw.extend_from_slice(&8_u32.to_le_bytes());
        push_gguf_str(&mut raw, "dq_gte_multilingual");

        push_gguf_str(&mut raw, "general.alignment");
        raw.extend_from_slice(&4_u32.to_le_bytes());
        raw.extend_from_slice(&32_u32.to_le_bytes());

        // Tensor 0: 1D F32 of length 4
        push_gguf_str(&mut raw, "test.bias");
        raw.extend_from_slice(&1_u32.to_le_bytes());
        raw.extend_from_slice(&4_u64.to_le_bytes());
        raw.extend_from_slice(&0_u32.to_le_bytes()); // F32
        raw.extend_from_slice(&0_u64.to_le_bytes()); // offset 0

        let aligned = align_offset(raw.len(), 32).unwrap();
        raw.resize(aligned, 0);
        for v in [1.25_f32, -2.5_f32, 0.5_f32, 4.0_f32] {
            raw.extend_from_slice(&v.to_le_bytes());
        }

        let parsed = GgufFile::from_bytes(raw).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.alignment, 32);
        assert_eq!(parsed.tensor_data_offset % 32, 0);
        assert_eq!(
            parsed
                .require_meta("general.architecture")
                .unwrap()
                .as_str()
                .unwrap(),
            "dq_gte_multilingual"
        );
        let loaded = parsed.load_f32_vec("test.bias", 4).unwrap();
        assert_eq!(loaded, vec![1.25, -2.5, 0.5, 4.0]);
    }
}
