// Compact pure-Rust JSON serializer for `mln_wire::json::Value` and
// primitive helpers shared with `mln_style`.

use std::fmt::Write as _;

use super::Value;

/// Formats `value` as compact JSON text. Non-finite doubles become `null`,
/// and whole-number `Double` values retain a `.0` suffix (matching
/// `serde_json`).
#[must_use]
pub fn to_string(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value);
    out
}

/// Formats `value` as compact ECMAScript `JSON.stringify(value)` text:
/// doubles use JavaScript number formatting (`to_string_double`) and
/// non-finite doubles become `null`.
#[must_use]
pub fn to_js_string(value: &Value) -> String {
    let mut out = String::new();
    write_js_value(&mut out, value);
    out
}

/// Appends `value` as compact JSON text to `out`.
pub fn write_value(out: &mut String, value: &Value) {
    write_value_with(out, value, write_f64_json);
}

/// Appends `value` as compact ECMAScript JSON text to `out`.
pub fn write_js_value(out: &mut String, value: &Value) {
    write_value_with(out, value, write_f64_js);
}

fn write_value_with(out: &mut String, value: &Value, write_f64: fn(&mut String, f64)) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Uint(u) => {
            let _ = write!(out, "{u}");
        }
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Double(d) => write_f64(out, *d),
        Value::String(s) => write_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value_with(out, item, write_f64);
            }
            out.push(']');
        }
        Value::Object(object) => {
            out.push('{');
            for (i, (key, val)) in object.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(out, key);
                out.push(':');
                write_value_with(out, val, write_f64);
            }
            out.push('}');
        }
    }
}

/// Appends a JSON-quoted and escaped string to `out`.
pub fn write_string(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let escaped = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x0c => "\\f",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x00..=0x1f => {
                out.push_str(&s[start..i]);
                let _ = write!(out, "\\u{b:04x}");
                start = i + 1;
                continue;
            }
            _ => continue,
        };
        out.push_str(&s[start..i]);
        out.push_str(escaped);
        start = i + 1;
    }
    out.push_str(&s[start..]);
    out.push('"');
}

/// Formats `value` as a JSON number with `.0` for finite whole floats, or
/// `null` for NaN/infinities.
pub fn write_f64_json(out: &mut String, value: f64) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    let start = out.len();
    let _ = write!(out, "{value}");
    if !out[start..].bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
        out.push_str(".0");
    }
}

/// Formats `value` as ECMAScript's `JSON.stringify` writes a number: shortest
/// round-trip digits (`-0.0` as `"0"`, positional in `[1e-6, 1e21)`, exponent
/// with explicit `+`/`-` outside), or `"null"` for NaN and infinities.
pub fn write_f64_js(out: &mut String, value: f64) {
    if !value.is_finite() {
        out.push_str("null");
    } else if value == 0.0 {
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
