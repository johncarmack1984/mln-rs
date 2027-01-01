use std::io::Write;

/// Compresses `raw` into a zlib stream (`windowBits = MAX_WBITS`) at
/// `Z_DEFAULT_COMPRESSION` (level 6), `memLevel` 8, `Z_DEFAULT_STRATEGY`.
///
/// The compressed bytes (and so their length) can differ from those of
/// another zlib implementation at the same settings.
pub fn compress(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    encoder.write_all(raw).map_err(|_| "failed to deflate".to_owned())?;
    encoder.finish().map_err(|_| "failed to deflate".to_owned())
}

/// Whether `v` is longer than two bytes and starts with a gzip or zlib header
/// (with one of the four usual zlib compression levels).
#[cfg(any(has_cache_database, feature = "pmtiles", test))]
#[must_use]
pub(crate) fn is_compressed(v: &[u8]) -> bool {
    if v.len() > 2 {
        let (byte0, byte1) = (v[0], v[1]);
        if byte0 == 0x1f && byte1 == 0x8b {
            // gzip (rfc1952)
            return true;
        } else if byte0 == 0x78 {
            // zlib (rfc1950)
            return matches!(
                byte1,
                0x01 // 78 01 - No Compression/low
                | 0x5E // 78 5E - Fast Compression
                | 0x9C // 78 9C - Default Compression
                | 0xDA // 78 DA - Best Compression
            );
        }
    }
    false
}

/// Inflates a zlib or gzip stream (zlib's header auto-detection,
/// `MAX_WBITS + 32`). Bytes after the end of the stream are ignored, and a
/// stream that ends early is an error.
#[cfg(any(has_cache_database, all(feature = "pmtiles", not(target_family = "wasm")), test))]
pub(crate) fn decompress(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut inflate = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        // gzip (rfc1952): one member; zlib checks the CRC-32 and size trailer.
        flate2::Decompress::new_gzip(15)
    } else {
        flate2::Decompress::new(true)
    };
    let mut result = Vec::new();
    let mut out = [0u8; 16384];
    loop {
        let consumed = inflate.total_in() as usize;
        let before = inflate.total_out();
        let status = inflate
            .decompress(&raw[consumed.min(raw.len())..], &mut out, flate2::FlushDecompress::None)
            .map_err(|e| e.to_string())?;
        let produced = (inflate.total_out() - before) as usize;
        result.extend_from_slice(&out[..produced]);
        match status {
            flate2::Status::StreamEnd => return Ok(result),
            // zlib's inflate returns Z_BUF_ERROR when no progress is possible.
            flate2::Status::BufError => return Err("decompression error".to_owned()),
            flate2::Status::Ok => {
                if produced == 0 && inflate.total_in() as usize == consumed {
                    return Err("decompression error".to_owned());
                }
            }
        }
    }
}

/// Callback invoked with the inflated bytes or an error message.
#[cfg(feature = "pmtiles")]
pub(crate) type DecompressCallback = Box<dyn FnOnce(Result<Vec<u8>, String>) + Send>;

/// Inflates a gzip or zlib stream and delivers the result to `then` (either
/// inline or asynchronously).
#[cfg(feature = "pmtiles")]
pub(crate) trait Decompressor: Send + Sync {
    fn decompress(&self, raw: &[u8], then: DecompressCallback);
}

/// The platform's default decompressor: inline `flate2`/`zlib-rs` natively,
/// and the browser's `DecompressionStream` on WebAssembly (rejecting trailing
/// bytes after the compressed stream, which matches PMTiles v3 exact byte
/// ranges).
#[cfg(feature = "pmtiles")]
pub(crate) struct PlatformDecompressor;

#[cfg(feature = "pmtiles")]
impl Decompressor for PlatformDecompressor {
    fn decompress(&self, raw: &[u8], then: DecompressCallback) {
        #[cfg(not(target_family = "wasm"))]
        {
            then(decompress(raw));
        }
        #[cfg(target_family = "wasm")]
        {
            let format = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b { "gzip" } else { "deflate" };
            let bytes = (!raw.is_empty()).then(|| js_sys::Uint8Array::from(raw));
            wasm_bindgen_futures::spawn_local(async move {
                let result = match bytes {
                    Some(bytes) => web::decompress_bytes(&bytes, format).await,
                    None => Err("decompression error".to_owned()),
                };
                then(result);
            });
        }
    }
}

#[cfg(all(feature = "pmtiles", target_family = "wasm"))]
mod web {
    use wasm_bindgen::prelude::*;
    use wasm_bindgen_futures::JsFuture;

    #[wasm_bindgen]
    extern "C" {
        type DecompressionStream;

        #[wasm_bindgen(constructor, catch)]
        fn new(format: &str) -> Result<DecompressionStream, JsValue>;

        type ReadableStream;

        #[wasm_bindgen(method, catch, js_name = pipeThrough)]
        fn pipe_through(this: &ReadableStream, transform: &DecompressionStream) -> Result<ReadableStream, JsValue>;

        #[wasm_bindgen(js_name = Response)]
        type StreamResponse;

        #[wasm_bindgen(constructor, catch, js_class = "Response")]
        fn from_bytes(body: &js_sys::Uint8Array) -> Result<StreamResponse, JsValue>;

        #[wasm_bindgen(constructor, catch, js_class = "Response")]
        fn from_stream(body: &ReadableStream) -> Result<StreamResponse, JsValue>;

        #[wasm_bindgen(method, getter, js_class = "Response")]
        fn body(this: &StreamResponse) -> Option<ReadableStream>;

        #[wasm_bindgen(method, catch, js_class = "Response", js_name = arrayBuffer)]
        fn array_buffer(this: &StreamResponse) -> Result<js_sys::Promise, JsValue>;
    }

    fn js_error(err: &JsValue) -> String {
        if let Some(s) = err.as_string()
            && !s.is_empty()
        {
            return s;
        }
        if let Some(err) = err.dyn_ref::<js_sys::Error>() {
            let msg = String::from(err.message());
            if !msg.is_empty() {
                return msg;
            }
            return String::from(err.name());
        }
        "decompression error".to_owned()
    }

    pub(super) async fn decompress_bytes(bytes: &js_sys::Uint8Array, format: &str) -> Result<Vec<u8>, String> {
        let input = StreamResponse::from_bytes(bytes).map_err(|e| js_error(&e))?;
        let stream = input.body().ok_or_else(|| "decompression stream unavailable".to_owned())?;
        let decompressor = DecompressionStream::new(format).map_err(|e| js_error(&e))?;
        let decompressed = stream.pipe_through(&decompressor).map_err(|e| js_error(&e))?;
        let output = StreamResponse::from_stream(&decompressed).map_err(|e| js_error(&e))?;
        let promise = output.array_buffer().map_err(|e| js_error(&e))?;
        let buffer = JsFuture::from(promise).await.map_err(|e| js_error(&e))?;
        Ok(js_sys::Uint8Array::new(&buffer).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// gzip of `raw()` (Python's gzip module, level 6, mtime 0).
    const GZIP: [u8; 56] = [
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xed, 0xc5, 0xc1, 0x11, 0x00, 0x30, 0x04, 0x00,
        0x30, 0xb4, 0xec, 0x3f, 0xb2, 0x39, 0xdc, 0x25, 0x9f, 0x44, 0xd6, 0xfb, 0x3d, 0x21, 0x49, 0x92, 0x24, 0x49,
        0x92, 0x24, 0x49, 0x92, 0x24, 0x49, 0x92, 0x24, 0x49, 0xd2, 0xe5, 0x16, 0xe9, 0x1c, 0xb5, 0x68, 0x10, 0x27,
        0x00, 0x00,
    ];

    fn raw() -> Vec<u8> {
        (0..10_000u32).map(|i| (i % 7) as u8).collect()
    }

    #[test]
    fn zlib_data_decompresses_to_what_was_compressed() {
        let raw = raw();
        let compressed = compress(&raw).unwrap();
        // zlib header for the default compression level.
        assert_eq!(&compressed[..2], &[0x78, 0x9C]);
        assert!(compressed.len() < raw.len());
        assert_eq!(decompress(&compressed).unwrap(), raw);
        assert!(decompress(&compressed[..compressed.len() / 2]).is_err());
        let mut trailing = compressed;
        trailing.extend_from_slice(b"garbage");
        assert_eq!(decompress(&trailing).unwrap(), raw);
        assert!(decompress(&[]).is_err());
        assert!(decompress(b"not compressed").is_err());
        assert_eq!(decompress(&compress(&[]).unwrap()).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn gzip_data_is_told_by_its_magic_bytes() {
        // gzip is detected by its magic bytes.
        assert_eq!(decompress(&GZIP).unwrap(), raw());
        assert!(decompress(&GZIP[..GZIP.len() - 4]).is_err());
        let mut trailing = GZIP.to_vec();
        trailing.extend_from_slice(b"garbage");
        assert_eq!(decompress(&trailing).unwrap(), raw());
        let mut bad_crc = GZIP;
        bad_crc[GZIP.len() - 5] ^= 1;
        assert!(decompress(&bad_crc).is_err());
        let mut bad_size = GZIP;
        bad_size[GZIP.len() - 1] ^= 1;
        assert!(decompress(&bad_size).is_err());
    }
}
