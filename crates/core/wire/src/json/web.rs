// Browser Wasm JSON parsing bridge and float conversion helpers: decodes UTF-8
// JSON via native `TextDecoder` + `JSON.parse`, and delegates decimal float
// parsing/formatting to JS `parseFloat` / `String` / `toPrecision` so browser
// Wasm modules don't link Rust's `dec2flt` / `flt2dec` lookup tables.

use wasm_bindgen::prelude::*;

use super::{JsonError, Value, parse_wire};

#[wasm_bindgen(module = "/src/json/json_wire.js")]
extern "C" {
    #[wasm_bindgen(catch, js_name = parseJsonBytesToWire)]
    fn parse_json_bytes_to_wire(bytes: &[u8]) -> Result<Vec<u8>, JsValue>;

    #[wasm_bindgen(js_name = f32ToShortestF64)]
    pub(super) fn f32_to_shortest_f64(value: f32) -> f64;
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = parseFloat)]
    fn js_parse_float(s: &str) -> f64;

    #[wasm_bindgen(js_name = String)]
    pub(super) fn js_number_to_string(value: f64) -> String;
}

pub(super) fn parse_bytes(bytes: &[u8]) -> Result<Value, JsonError> {
    let wire = parse_json_bytes_to_wire(bytes).map_err(|err| JsonError::new(js_error_message(&err)))?;
    parse_wire(&wire)
}

pub(super) fn parse_f64(s: &str) -> Option<f64> {
    match super::float::classify_f64_str(s) {
        super::float::FloatToken::Invalid => None,
        super::float::FloatToken::Exact(v) => Some(v),
        super::float::FloatToken::Decimal => Some(js_parse_float(s)),
    }
}

fn js_error_message(err: &JsValue) -> String {
    if let Some(s) = err.as_string() {
        return s;
    }
    if let Some(obj) = err.dyn_ref::<js_sys::Error>() {
        return String::from(obj.message());
    }
    "invalid JSON".to_owned()
}
