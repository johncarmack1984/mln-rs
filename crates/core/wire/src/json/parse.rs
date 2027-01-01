// Pure-Rust RFC 8259 recursive-descent JSON parser and streaming scanner.
// Unescaped strings borrow directly from the input text (`Cow::Borrowed`),
// objects keep members in document order (`Vec`), and decimal floats use the
// exact IEEE 754 Clinger fast path with `str::parse::<f64>()` fallback.

use std::borrow::Cow;

use super::{BorrowedValue, JsonError, MAX_DEPTH};

/// Exact powers of ten in IEEE 754 binary64 (`10^0` through `10^22`).
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20,
    1e21, 1e22,
];

/// Largest integer exactly representable in IEEE 754 binary64 (`2^53 - 1`).
const MAX_EXACT_F64_INT: u64 = (1u64 << 53) - 1;

pub(super) fn parse_borrowed(text: &str) -> Result<BorrowedValue<'_>, JsonError> {
    let mut s = Scanner::new(text);
    s.skip_ws();
    let value = s.parse_value(0)?;
    s.expect_eof()?;
    Ok(value)
}

/// Low-level streaming RFC 8259 JSON scanner over a UTF-8 `&str`.
pub struct Scanner<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    #[must_use]
    pub const fn new(text: &'a str) -> Self {
        Self { text, bytes: text.as_bytes(), pos: 0 }
    }

    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    pub const fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    #[cold]
    #[must_use]
    pub fn err(&self, message: &str) -> JsonError {
        JsonError::new(format!("{message} at byte {}", self.pos))
    }

    #[inline]
    #[must_use]
    pub fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    pub fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    pub fn consume(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn expect(&mut self, expected: u8) -> Result<(), JsonError> {
        if self.consume(expected) { Ok(()) } else { Err(self.err("unexpected token")) }
    }

    pub fn consume_literal(&mut self, literal: &[u8]) -> bool {
        if self.bytes.get(self.pos..self.pos + literal.len()) == Some(literal) {
            self.pos += literal.len();
            true
        } else {
            false
        }
    }

    pub fn expect_eof(&mut self) -> Result<(), JsonError> {
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.err("trailing characters"));
        }
        Ok(())
    }

    pub fn parse_value(&mut self, depth: usize) -> Result<BorrowedValue<'a>, JsonError> {
        let Some(b) = self.peek() else {
            return Err(self.err("EOF while parsing a value"));
        };
        match b {
            b'n' => self.parse_literal(b"null", BorrowedValue::Null),
            b't' => self.parse_literal(b"true", BorrowedValue::Bool(true)),
            b'f' => self.parse_literal(b"false", BorrowedValue::Bool(false)),
            b'"' => self.parse_string().map(BorrowedValue::Str),
            b'[' => self.parse_array(depth),
            b'{' => self.parse_object(depth),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err("expected value")),
        }
    }

    /// Validates and skips one JSON value without allocating.
    pub fn skip_value(&mut self, depth: usize) -> Result<(), JsonError> {
        let Some(b) = self.peek() else {
            return Err(self.err("EOF while parsing a value"));
        };
        match b {
            b'n' => {
                if self.consume_literal(b"null") {
                    Ok(())
                } else {
                    Err(self.err("expected literal"))
                }
            }
            b't' => {
                if self.consume_literal(b"true") {
                    Ok(())
                } else {
                    Err(self.err("expected literal"))
                }
            }
            b'f' => {
                if self.consume_literal(b"false") {
                    Ok(())
                } else {
                    Err(self.err("expected literal"))
                }
            }
            b'"' => self.skip_string(),
            b'-' | b'0'..=b'9' => self.parse_f64().map(|_| ()),
            b'[' => {
                if depth >= MAX_DEPTH {
                    return Err(self.err("recursion limit exceeded"));
                }
                self.pos += 1;
                self.skip_ws();
                if self.consume(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume(b',') {
                        self.skip_ws();
                    } else if self.consume(b']') {
                        return Ok(());
                    } else {
                        return Err(self.err("expected `,` or `]`"));
                    }
                }
            }
            b'{' => {
                if depth >= MAX_DEPTH {
                    return Err(self.err("recursion limit exceeded"));
                }
                self.pos += 1;
                self.skip_ws();
                if self.consume(b'}') {
                    return Ok(());
                }
                loop {
                    if self.peek() != Some(b'"') {
                        return Err(self.err("key must be a string"));
                    }
                    self.skip_string()?;
                    self.skip_ws();
                    if !self.consume(b':') {
                        return Err(self.err("expected `:`"));
                    }
                    self.skip_ws();
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume(b',') {
                        self.skip_ws();
                    } else if self.consume(b'}') {
                        return Ok(());
                    } else {
                        return Err(self.err("expected `,` or `}`"));
                    }
                }
            }
            _ => Err(self.err("expected value")),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: BorrowedValue<'a>) -> Result<BorrowedValue<'a>, JsonError> {
        if self.consume_literal(expected) { Ok(value) } else { Err(self.err("expected literal")) }
    }

    fn parse_array(&mut self, depth: usize) -> Result<BorrowedValue<'a>, JsonError> {
        if depth >= MAX_DEPTH {
            return Err(self.err("recursion limit exceeded"));
        }
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(BorrowedValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(BorrowedValue::Array(items));
                }
                _ => return Err(self.err("expected `,` or `]`")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<BorrowedValue<'a>, JsonError> {
        if depth >= MAX_DEPTH {
            return Err(self.err("recursion limit exceeded"));
        }
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(BorrowedValue::Object(entries));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(self.err("key must be a string"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected `:`"));
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.parse_value(depth + 1)?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(BorrowedValue::Object(entries));
                }
                _ => return Err(self.err("expected `,` or `}`")),
            }
        }
    }

    pub fn parse_string(&mut self) -> Result<Cow<'a, str>, JsonError> {
        if !self.consume(b'"') {
            return Err(self.err("expected string"));
        }
        let start = self.pos;
        // Fast scan for an unescaped string.
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let end = self.pos;
                self.pos += 1;
                let s = self.text.get(start..end).ok_or_else(|| self.err("invalid UTF-8"))?;
                return Ok(Cow::Borrowed(s));
            }
            if b == b'\\' {
                return self.parse_escaped_string(start);
            }
            if b < 0x20 {
                return Err(self.err("control character in string"));
            }
            self.pos += 1;
        }
        Err(self.err("EOF while parsing a string"))
    }

    fn skip_string(&mut self) -> Result<(), JsonError> {
        if !self.consume(b'"') {
            return Err(self.err("expected string"));
        }
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                self.pos += 1;
                return Ok(());
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(self.err("EOF while parsing escape"));
                };
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.consume_literal(b"\\u") {
                                return Err(self.err("lone leading surrogate in hex escape"));
                            }
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("unexpected trailing surrogate in hex escape"));
                            }
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("lone trailing surrogate in hex escape"));
                        }
                    }
                    _ => return Err(self.err("invalid escape")),
                }
            } else if b < 0x20 {
                return Err(self.err("control character in string"));
            } else {
                self.pos += 1;
            }
        }
        Err(self.err("EOF while parsing a string"))
    }

    fn parse_escaped_string(&mut self, start: usize) -> Result<Cow<'a, str>, JsonError> {
        let mut out = String::new();
        let mut chunk_start = start;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let slice = self.text.get(chunk_start..self.pos).ok_or_else(|| self.err("invalid UTF-8"))?;
                out.push_str(slice);
                self.pos += 1;
                return Ok(Cow::Owned(out));
            }
            if b == b'\\' {
                let slice = self.text.get(chunk_start..self.pos).ok_or_else(|| self.err("invalid UTF-8"))?;
                out.push_str(slice);
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(self.err("EOF while parsing escape"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            if !self.consume_literal(b"\\u") {
                                return Err(self.err("lone leading surrogate in hex escape"));
                            }
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("unexpected trailing surrogate in hex escape"));
                            }
                            let combined = 0x10000 + ((u32::from(code) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
                            char::from_u32(combined).ok_or_else(|| self.err("invalid unicode scalar"))?
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("lone trailing surrogate in hex escape"));
                        } else {
                            char::from_u32(u32::from(code)).ok_or_else(|| self.err("invalid unicode scalar"))?
                        };
                        out.push(ch);
                    }
                    _ => return Err(self.err("invalid escape")),
                }
                chunk_start = self.pos;
            } else if b < 0x20 {
                return Err(self.err("control character in string"));
            } else {
                self.pos += 1;
            }
        }
        Err(self.err("EOF while parsing a string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(self.err("EOF while parsing hex escape"));
        };
        let mut value = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(self.err("invalid hex digit in escape")),
            };
            value = (value << 4) | digit;
        }
        self.pos += 4;
        Ok(value)
    }

    /// Parses one JSON number directly as `f64` using the exact IEEE 754
    /// Clinger fast path with `str::parse::<f64>()` fallback.
    #[inline]
    pub fn parse_f64(&mut self) -> Result<f64, JsonError> {
        let start = self.pos;
        let negative = self.consume(b'-');
        let mut sig = 0u64;
        let mut sig_exact = true;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                while let Some(b @ b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                    if sig_exact {
                        let next = sig.wrapping_mul(10).wrapping_add(u64::from(b - b'0'));
                        if next <= MAX_EXACT_F64_INT {
                            sig = next;
                        } else {
                            sig_exact = false;
                        }
                    }
                }
            }
            _ => return Err(self.err("invalid number")),
        }

        let mut frac_digits = 0usize;
        if self.consume(b'.') {
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while let Some(b @ b'0'..=b'9') = self.peek() {
                self.pos += 1;
                frac_digits += 1;
                if sig_exact {
                    let next = sig.wrapping_mul(10).wrapping_add(u64::from(b - b'0'));
                    if next <= MAX_EXACT_F64_INT {
                        sig = next;
                    } else {
                        sig_exact = false;
                    }
                }
            }
        }

        let mut has_exp = false;
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if sig_exact
            && !has_exp
            && let Some(&scale) = POW10.get(frac_digits)
        {
            let val = (sig as f64) / scale;
            return Ok(if negative { -val } else { val });
        }

        let slice = self.text.get(start..self.pos).ok_or_else(|| self.err("invalid UTF-8"))?;
        let d: f64 = slice.parse().map_err(|_| self.err("invalid float"))?;
        if !d.is_finite() {
            return Err(self.err("number out of range"));
        }
        Ok(d)
    }

    pub fn parse_number(&mut self) -> Result<BorrowedValue<'a>, JsonError> {
        let start = self.pos;
        let negative = self.consume(b'-');

        let mut int_val = 0u64;
        let mut int_overflow = false;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                while let Some(b @ b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                    if !int_overflow {
                        match int_val.checked_mul(10).and_then(|v| v.checked_add(u64::from(b - b'0'))) {
                            Some(v) => int_val = v,
                            None => int_overflow = true,
                        }
                    }
                }
            }
            _ => return Err(self.err("invalid number")),
        }

        let mut is_float = false;
        let mut sig = int_val;
        let mut sig_exact = !int_overflow && sig <= MAX_EXACT_F64_INT;
        let mut frac_digits = 0usize;
        if self.consume(b'.') {
            is_float = true;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while let Some(b @ b'0'..=b'9') = self.peek() {
                self.pos += 1;
                frac_digits += 1;
                if sig_exact {
                    let next = sig.wrapping_mul(10).wrapping_add(u64::from(b - b'0'));
                    if next <= MAX_EXACT_F64_INT {
                        sig = next;
                    } else {
                        sig_exact = false;
                    }
                }
            }
        }

        let mut has_exp = false;
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            has_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if !is_float && !int_overflow {
            if !negative {
                return Ok(BorrowedValue::Uint(int_val));
            }
            if int_val == 0 {
                // Match serde_json: `-0` parses as signed integer 0.
                return Ok(BorrowedValue::Int(0));
            }
            if let Ok(signed) = i64::try_from(int_val) {
                return Ok(BorrowedValue::Int(-signed));
            }
            if int_val == (i64::MAX as u64) + 1 {
                return Ok(BorrowedValue::Int(i64::MIN));
            }
        }

        if sig_exact
            && !has_exp
            && let Some(&scale) = POW10.get(frac_digits)
        {
            let val = (sig as f64) / scale;
            return Ok(BorrowedValue::Double(if negative { -val } else { val }));
        }

        let slice = self.text.get(start..self.pos).ok_or_else(|| self.err("invalid UTF-8"))?;
        let d: f64 = slice.parse().map_err(|_| self.err("invalid float"))?;
        if !d.is_finite() {
            return Err(self.err("number out of range"));
        }
        Ok(BorrowedValue::Double(d))
    }
}
