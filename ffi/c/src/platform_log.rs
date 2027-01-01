//! Last-resort platform error output for caught FFI panics and unattached C
//! helpers that have no map or runtime event handler to report through.

#[cfg(target_family = "wasm")]
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, catch)]
    fn error(message: &str) -> Result<(), wasm_bindgen::JsValue>;
}

/// Writes an unrecoverable FFI error message to stderr (native) or
/// `console.error` (browser Wasm) without panicking.
pub(crate) fn write_error(tag: &str, message: &str) {
    #[cfg(target_family = "wasm")]
    {
        let _ = error(&format!("[{tag}] {message}"));
    }
    #[cfg(not(target_family = "wasm"))]
    {
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), "[ERROR] [{tag}] {message}");
    }
}
