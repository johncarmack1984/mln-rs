// Floating-point formatting and parsing helpers for `mln_wire::json`.
//
// On `wasm32` with the `js` feature, decimal formatting and non-Clinger float
// parsing delegate to the host browser's `String` / `parseFloat` / `toPrecision`
// so `core::num::{dec2flt, flt2dec, bignum}` are not linked into Wasm binaries.

use std::fmt;
#[cfg(not(all(target_family = "wasm", feature = "js")))]
use std::fmt::Write as _;

/// Exact powers of ten in IEEE 754 binary64 (`10^0` through `10^22`).
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20,
    1e21, 1e22,
];

/// Largest integer exactly representable in IEEE 754 binary64 (`2^53 - 1`).
const MAX_EXACT_F64_INT: u64 = (1u64 << 53) - 1;

/// Exact IEEE 754 Clinger fast-path significand accumulator shared between
/// the RFC 8259 JSON number parser and `classify_f64_str`.
pub(super) struct ClingerAccum {
    sig: u64,
    exact: bool,
}

impl ClingerAccum {
    #[inline]
    pub(super) const fn new() -> Self {
        Self { sig: 0, exact: true }
    }

    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    #[inline]
    pub(super) const fn from_int(value: u64, overflow: bool) -> Self {
        Self { sig: value, exact: !overflow && value <= MAX_EXACT_F64_INT }
    }

    #[inline]
    pub(super) const fn push_digit(&mut self, digit: u8) {
        if self.exact {
            let next = self.sig.wrapping_mul(10).wrapping_add(digit as u64);
            if next <= MAX_EXACT_F64_INT {
                self.sig = next;
            } else {
                self.exact = false;
            }
        }
    }

    #[inline]
    pub(super) fn finish(self, frac_digits: usize, negative: bool) -> Option<f64> {
        if !self.exact {
            return None;
        }
        if self.sig == 0 {
            return Some(if negative { -0.0 } else { 0.0 });
        }
        let &scale = POW10.get(frac_digits)?;
        let val = (self.sig as f64) / scale;
        Some(if negative { -val } else { val })
    }
}

/// `Display` wrapper for `f64` diagnostics and log fields: delegates directly
/// to native `f64::Display` off Wasm (zero allocation) and to JS `String(x)`
/// on browser Wasm builds.
#[derive(Clone, Copy, Debug)]
pub struct DisplayF64(pub f64);

impl fmt::Display for DisplayF64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(all(target_family = "wasm", feature = "js"))]
        {
            f.write_str(&super::web::js_number_to_string(self.0))
        }
        #[cfg(not(all(target_family = "wasm", feature = "js")))]
        {
            fmt::Display::fmt(&self.0, f)
        }
    }
}

/// `Display` wrapper for `f32` diagnostics and log fields: delegates directly
/// to native `f32::Display` off Wasm (zero allocation) and avoids `f32`
/// widening noise on browser Wasm builds.
#[derive(Clone, Copy, Debug)]
pub struct DisplayF32(pub f32);

impl fmt::Display for DisplayF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(all(target_family = "wasm", feature = "js"))]
        {
            f.write_str(&super::web::js_number_to_string(super::web::f32_to_shortest_f64(self.0)))
        }
        #[cfg(not(all(target_family = "wasm", feature = "js")))]
        {
            fmt::Display::fmt(&self.0, f)
        }
    }
}

/// Formats `value` as a JSON number with `.0` for finite whole floats, or
/// `null` for NaN/infinities.
pub fn write_f64_json(out: &mut String, value: f64) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    let start = out.len();
    #[cfg(all(target_family = "wasm", feature = "js"))]
    {
        if value == 0.0 && value.is_sign_negative() {
            out.push_str("-0.0");
            return;
        }
        out.push_str(&super::web::js_number_to_string(value));
    }
    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    {
        let _ = write!(out, "{value}");
    }
    if !out[start..].bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
        out.push_str(".0");
    }
}

#[cfg(not(all(target_family = "wasm", feature = "js")))]
fn write_finite_f64_js(out: &mut String, value: f64) {
    if value == 0.0 {
        out.push('0');
    } else if (1e-6..1e21).contains(&value.abs()) {
        let _ = write!(out, "{value}");
    } else {
        let start = out.len();
        let _ = write!(out, "{value:e}");
        // Rust writes positive exponents as `1e21`; ECMAScript writes `1e+21`.
        if let Some(rel) = out[start..].find('e') {
            let exp_pos = start + rel + 1;
            if out.as_bytes().get(exp_pos) != Some(&b'-') {
                out.insert(exp_pos, '+');
            }
        }
    }
}

/// Formats `value` as ECMAScript's `Number.prototype.toString()` writes it:
/// shortest round-trip digits (`-0.0` as `"0"`, positional in `[1e-6, 1e21)`,
/// exponent with explicit `+`/`-` outside), and `"NaN"`, `"Infinity"`,
/// `"-Infinity"` for non-finite values.
#[must_use]
pub fn format_f64_js(value: f64) -> String {
    #[cfg(all(target_family = "wasm", feature = "js"))]
    {
        super::web::js_number_to_string(value)
    }
    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    {
        if value.is_finite() {
            let mut out = String::new();
            write_finite_f64_js(&mut out, value);
            out
        } else if value.is_nan() {
            "NaN".into()
        } else if value > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        }
    }
}

/// Formats `value` as ECMAScript's `JSON.stringify` writes a number: shortest
/// round-trip digits (`-0.0` as `"0"`, positional in `[1e-6, 1e21)`, exponent
/// with explicit `+`/`-` outside), or `"null"` for NaN and infinities.
pub fn write_f64_js(out: &mut String, value: f64) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    #[cfg(all(target_family = "wasm", feature = "js"))]
    {
        out.push_str(&super::web::js_number_to_string(value));
    }
    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    {
        write_finite_f64_js(out, value);
    }
}

/// Parses a Rust-grammar floating-point literal (`str::parse::<f64>()`),
/// using an exact IEEE 754 Clinger fast path with JS `parseFloat` fallback on
/// browser Wasm builds.
#[must_use]
pub fn parse_f64(s: &str) -> Option<f64> {
    #[cfg(all(target_family = "wasm", feature = "js"))]
    {
        super::web::parse_f64(s)
    }
    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    {
        s.parse().ok()
    }
}

/// Returns `value` as a short-decimal `f64` that rounds back to `value` as an
/// `f32` (so `0.3_f32` becomes `0.3_f64` rather than `0.30000001192092896`).
#[must_use]
pub fn f32_to_shortest_f64(value: f32) -> f64 {
    #[cfg(all(target_family = "wasm", feature = "js"))]
    {
        super::web::f32_to_shortest_f64(value)
    }
    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    {
        value.to_string().parse().unwrap_or_else(|_| f64::from(value))
    }
}

/// Classification of a string against Rust's `f64::from_str` grammar.
#[cfg(any(test, all(target_family = "wasm", feature = "js")))]
pub(super) enum FloatToken {
    Invalid,
    /// Exact value resolved in pure Rust (special literals or IEEE 754 Clinger fast path).
    Exact(f64),
    /// Valid decimal literal outside the Clinger fast path; delegate to JS `parseFloat`.
    Decimal,
}

/// Classifies `s` according to Rust's `f64::from_str` grammar without
/// allocating or touching `core::num::dec2flt`, resolving special literals and
/// exact IEEE 754 Clinger decimals directly in Wasm.
#[cfg(any(test, all(target_family = "wasm", feature = "js")))]
pub(super) fn classify_f64_str(s: &str) -> FloatToken {
    let b = s.as_bytes();
    let (neg, rest) = match b.first() {
        Some(b'-') => (true, &b[1..]),
        Some(b'+') => (false, &b[1..]),
        Some(_) => (false, b),
        None => return FloatToken::Invalid,
    };
    if rest.eq_ignore_ascii_case(b"inf") || rest.eq_ignore_ascii_case(b"infinity") {
        return FloatToken::Exact(if neg { f64::NEG_INFINITY } else { f64::INFINITY });
    }
    if rest.eq_ignore_ascii_case(b"nan") {
        return FloatToken::Exact(if neg { -f64::NAN } else { f64::NAN });
    }
    let mut i = 0;
    let mut accum = ClingerAccum::new();
    let int_start = i;
    while i < rest.len() && rest[i].is_ascii_digit() {
        accum.push_digit(rest[i] - b'0');
        i += 1;
    }
    let has_int = i > int_start;
    let mut has_frac = false;
    let mut frac_digits = 0usize;
    if i < rest.len() && rest[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < rest.len() && rest[i].is_ascii_digit() {
            frac_digits += 1;
            accum.push_digit(rest[i] - b'0');
            i += 1;
        }
        has_frac = i > frac_start;
    }
    if !has_int && !has_frac {
        return FloatToken::Invalid;
    }
    let mut has_exp = false;
    if i < rest.len() && matches!(rest[i], b'e' | b'E') {
        has_exp = true;
        i += 1;
        if i < rest.len() && matches!(rest[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < rest.len() && rest[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return FloatToken::Invalid;
        }
    }
    if i != rest.len() {
        return FloatToken::Invalid;
    }
    if !has_exp && let Some(val) = accum.finish(frac_digits, neg) {
        return FloatToken::Exact(val);
    }
    FloatToken::Decimal
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_f64_str_matches_rust_from_str_grammar() {
        let valid_decimals = [
            "0",
            "-0",
            "+0",
            "0.0",
            "-0.0",
            ".5",
            "-.5",
            "+.5",
            "5.",
            "-5.",
            "3.141592653589793",
            "-32768.123456789",
            "0.0000000000000000000001",
            "9007199254740991",
            "5.e2",
            "5.E-2",
            "1e+20",
            "1.23e-45",
            "9007199254740992",
            "12345678901234567890.123456789",
            "0.00000000000000000000001",
        ];
        for s in valid_decimals {
            let expected = s.parse::<f64>().expect("valid Rust float literal");
            match classify_f64_str(s) {
                FloatToken::Exact(actual) => assert_eq!(actual.to_bits(), expected.to_bits(), "{s:?}"),
                FloatToken::Decimal => {}
                FloatToken::Invalid => panic!("{s:?} should classify as valid"),
            }
        }

        let specials = [
            ("inf", f64::INFINITY),
            ("+inf", f64::INFINITY),
            ("-inf", f64::NEG_INFINITY),
            ("Infinity", f64::INFINITY),
            ("-INFINITY", f64::NEG_INFINITY),
            ("nan", f64::NAN),
            ("+NaN", f64::NAN),
            ("-nan", -f64::NAN),
        ];
        for (s, expected) in specials {
            match classify_f64_str(s) {
                FloatToken::Exact(v) => {
                    assert_eq!(v.is_nan(), expected.is_nan(), "{s:?}");
                    assert_eq!(v.is_sign_negative(), expected.is_sign_negative(), "{s:?}");
                    if !expected.is_nan() {
                        assert_eq!(v, expected, "{s:?}");
                    }
                }
                _ => panic!("{s:?} should classify as Exact"),
            }
        }

        let invalid = [
            "", " ", " 1", "1 ", ".", "+.", "-.", "e5", "1e", "1e+", "1e-", "1.2.3", "1_000", "0x10", "0b10", "1px",
            "in", "infx", "nana", "NaN()",
        ];
        for s in invalid {
            assert!(matches!(classify_f64_str(s), FloatToken::Invalid), "{s:?} should classify as Invalid");
        }
    }
}
