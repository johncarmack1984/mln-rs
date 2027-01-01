// Browser Wasm JSON parsing bridge: decodes UTF-8 JSON via native `TextDecoder`
// + `JSON.parse` and encodes directly into `mln_wire::json::Value` bytes via
// the shared `json_wire.js` codec.

use wasm_bindgen::prelude::*;

use super::{JsonError, Value, parse_wire};

#[wasm_bindgen(module = "/src/json/json_wire.js")]
extern "C" {
    #[wasm_bindgen(catch, js_name = parseJsonBytesToWire)]
    fn parse_json_bytes_to_wire(bytes: &[u8]) -> Result<Vec<u8>, JsValue>;
}

pub(super) fn parse_bytes(bytes: &[u8]) -> Result<Value, JsonError> {
    let wire = parse_json_bytes_to_wire(bytes).map_err(|err| JsonError::new(js_error_message(&err)))?;
    parse_wire(&wire)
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
