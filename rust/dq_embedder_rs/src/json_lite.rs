//! 외부 크레이트 0개 순수 `std` 경량 JSON 파서 및 직렬화기 (`parity_golden_vectors.json` · 리포트 전용).

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn require(&self, key: &str) -> Result<&JsonValue, String> {
        self.get(key)
            .ok_or_else(|| format!("Missing required JSON key: {key:?}"))
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => Err(format!("Expected JSON string, got {self:?}")),
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match *self {
            Self::Number(n) => Ok(n),
            _ => Err(format!("Expected JSON number, got {self:?}")),
        }
    }

    pub fn as_usize(&self) -> Result<usize, String> {
        let n = self.as_f64()?;
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
            return Err(format!("Expected non-negative integer JSON number, got {n}"));
        }
        Ok(n as usize)
    }

    pub fn as_array(&self) -> Result<&[JsonValue], String> {
        match self {
            Self::Array(items) => Ok(items.as_slice()),
            _ => Err(format!("Expected JSON array, got {self:?}")),
        }
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>, String> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_f64()? as f32);
        }
        Ok(out)
    }

    pub fn to_u32_vec(&self) -> Result<Vec<u32>, String> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_usize()? as u32);
        }
        Ok(out)
    }

    pub fn to_u8_vec(&self) -> Result<Vec<u8>, String> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let v = item.as_usize()?;
            if v > 255 {
                return Err(format!("Byte value out of u8 range: {v}"));
            }
            out.push(v as u8);
        }
        Ok(out)
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, String> {
        let b = self
            .peek()
            .ok_or_else(|| format!("Unexpected EOF at JSON byte {}", self.pos))?;
        self.pos += 1;
        Ok(b)
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        let end = self.pos + lit.len();
        if end > self.bytes.len() || &self.bytes[self.pos..end] != lit {
            return Err(format!(
                "Invalid JSON literal at byte {}",
                self.pos
            ));
        }
        self.pos = end;
        Ok(())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(format!("Invalid \\uXXXX hex escape byte {b:#x}")),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let quote = self.next_byte()?;
        if quote != b'"' {
            return Err(format!("Expected '\"' at byte {}", self.pos));
        }
        let mut out = String::new();
        loop {
            let start = self.pos;
            while self.pos < self.bytes.len() {
                let c = self.bytes[self.pos];
                if c == b'"' || c == b'\\' {
                    break;
                }
                if c < 0x20 {
                    return Err(format!("Unescaped control character in JSON string at {}", self.pos));
                }
                self.pos += 1;
            }
            if self.pos > start {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| format!("Invalid UTF-8 in JSON string: {e}"))?;
                out.push_str(chunk);
            }
            let delim = self.next_byte()?;
            if delim == b'"' {
                return Ok(out);
            }
            let esc = self.next_byte()?;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let u1 = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if self.next_byte()? != b'\\' || self.next_byte()? != b'u' {
                            return Err("Expected low UTF-16 surrogate \\uXXXX".to_string());
                        }
                        let u2 = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return Err(format!("Invalid low UTF-16 surrogate: {u2:#x}"));
                        }
                        let codepoint =
                            0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                        let ch = char::from_u32(codepoint)
                            .ok_or_else(|| "Invalid surrogate codepoint".to_string())?;
                        out.push(ch);
                    } else {
                        let ch = char::from_u32(u1 as u32)
                            .ok_or_else(|| format!("Invalid Unicode escape {u1:#x}"))?;
                        out.push(ch);
                    }
                }
                other => return Err(format!("Unknown JSON escape \\{}", other as char)),
            }
        }
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid number UTF-8".to_string())?;
        let val: f64 = s
            .parse()
            .map_err(|e| format!("Invalid JSON number {s:?} at byte {start}: {e}"))?;
        if !val.is_finite() {
            return Err(format!("Non-finite JSON number {s:?}"));
        }
        Ok(val)
    }

    fn parse_array(&mut self) -> Result<Vec<JsonValue>, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => self.skip_ws(),
                b']' => return Ok(items),
                other => {
                    return Err(format!(
                        "Expected ',' or ']' in JSON array, got {:?}",
                        other as char
                    ))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<Vec<(String, JsonValue)>, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(entries);
        }
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err(format!("Expected ':' after object key {key:?}"));
            }
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.next_byte()? {
                b',' => self.skip_ws(),
                b'}' => return Ok(entries),
                other => {
                    return Err(format!(
                        "Expected ',' or '}}' in JSON object, got {:?}",
                        other as char
                    ))
                }
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "Unexpected EOF while parsing JSON value".to_string())?;
        match b {
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b'[' => Ok(JsonValue::Array(self.parse_array()?)),
            b'{' => Ok(JsonValue::Object(self.parse_object()?)),
            b'-' | b'0'..=b'9' => Ok(JsonValue::Number(self.parse_number()?)),
            other => Err(format!(
                "Unexpected character {:?} at JSON byte {}",
                other as char, self.pos
            )),
        }
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = Parser::new(input);
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "Trailing non-whitespace characters at JSON byte {}",
            parser.pos
        ));
    }
    Ok(value)
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_value_pretty(val: &JsonValue, indent: usize, out: &mut String) {
    let pad = " ".repeat(indent);
    let inner_pad = " ".repeat(indent + 2);
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if !n.is_finite() {
                out.push_str("null");
            } else if n.fract() == 0.0 && n.abs() < 1.0e15 {
                out.push_str(&format!("{}", *n as i64));
            } else {
                out.push_str(&format!("{n}"));
            }
        }
        JsonValue::Str(s) => write_escaped_str(out, s),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            let all_scalars = items.iter().all(|it| {
                matches!(
                    it,
                    JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_)
                )
            });
            if all_scalars && items.len() <= 16 {
                out.push('[');
                for (idx, it) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    format_value_pretty(it, 0, out);
                }
                out.push(']');
                return;
            }
            out.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                out.push_str(&inner_pad);
                format_value_pretty(item, indent + 2, out);
                if idx + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&pad);
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (idx, (k, v)) in entries.iter().enumerate() {
                out.push_str(&inner_pad);
                write_escaped_str(out, k);
                out.push_str(": ");
                format_value_pretty(v, indent + 2, out);
                if idx + 1 < entries.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&pad);
            out.push('}');
        }
    }
}

pub fn to_json_pretty(val: &JsonValue) -> String {
    let mut out = String::new();
    format_value_pretty(val, 0, &mut out);
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_nested_json_with_unicode_and_scientific_numbers() {
        let src = r#"{
            "lang": "ko",
            "greeting": "안녕하세요 \uD83D\uDE80",
            "scores": [0.8537, -4.2e-3, 1, 0],
            "passed": true
        }"#;
        let parsed = parse_json(src).unwrap();
        assert_eq!(parsed.require("lang").unwrap().as_str().unwrap(), "ko");
        assert!(parsed
            .require("greeting")
            .unwrap()
            .as_str()
            .unwrap()
            .contains("안녕하세요"));
        let scores = parsed.require("scores").unwrap().to_f32_vec().unwrap();
        assert_eq!(scores.len(), 4);
        let serialized = to_json_pretty(&parsed);
        let reparsed = parse_json(&serialized).unwrap();
        assert_eq!(reparsed.require("lang").unwrap().as_str().unwrap(), "ko");
    }
}
