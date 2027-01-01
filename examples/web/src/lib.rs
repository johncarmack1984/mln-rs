//! The browser build of mln-rs: the libraries built for
//! wasm32-unknown-unknown (no atomics) and driven from JavaScript through
//! wasm-bindgen. The page compiles one wasm module and instantiates it on the
//! main thread for the map and in Web Workers for tiles and style previews,
//! each instance with its own memory:
//!
//! - On the page's main thread, `WebMap` (map.rs): an engine context and map
//!   (`mln_engine`) that presents directly to the page's `<canvas>` with the
//!   browser's WebGPU, or its WebGL2 in the `webgl` build. Background fetches
//!   and local pool work run in the slices of `mln_engine::web::pump`, and the
//!   page's animation frames render directly in sync with display `VSync` and
//!   input delivery.
//! - In the Web Worker of the page's style picker, while it is open: a
//!   `WebMap` for each style's preview (`OffscreenCanvas`), with tile workers'
//!   Web Workers of their own.
//! - In each tile worker's Web Worker, `mln_engine::web`'s tile worker side
//!   (`serve_tile_worker`): a `TileWorkerHost`, which runs the tiles' jobs:
//!   layouts, and raster and raster-dem tiles' image decodes. The renderer
//!   sends them only bytes, multiplexed over `Worker.postMessage`. Both sides
//!   make their registry with `registry`.
//! - On the map's thread again, once a style declares font faces: the shaper
//!   module (`ffi/web-shaper`), which shapes and rasterizes them
//!   (`mln_engine::web::shaper`). Maps without font faces never load it.
//!
//! An instance has no threads, so background work runs in the slices of its
//! pump (`mln_engine::web::pump`) when its event loop runs them.
//!
//! web/main.tsx, web/map-runtime.ts, web/preview-worker.ts and
//! web/tile-worker.ts are the page's side.

#![cfg(target_arch = "wasm32")]

#[cfg(feature = "gpu-check")]
mod gpu_check;
mod map;

pub use map::{WebMap, set_preloads};
use wasm_bindgen::prelude::*;

/// Runs when an instance starts, in each Web Worker, before any map
/// exists.
#[wasm_bindgen(start)]
fn start() {
    // The Web Worker's script reads a panic's message from `mlnPanic`.
    mln_engine::web::set_panic_hook();
}

/// Shared `OpeningHoursClock` for tile workers running inside this Web Worker
/// Wasm instance. Updated via [`set_opening_hours_clock`] before the map
/// worker invalidates `org.maplibre.mlnrs.plugin.is-open-now`.
static TILE_WORKER_CLOCK: std::sync::LazyLock<mln_example_common::OpeningHoursClock> = std::sync::LazyLock::new(|| {
    mln_example_common::OpeningHoursClock::new(mln_example_common::DEFAULT_OPENING_HOURS_UNIX_SECONDS)
});

/// Runs tile workers for multiplexed map `session`, until it disconnects.
/// web/tile-worker.ts calls it for each session that a map's Web Worker opens.
#[wasm_bindgen(js_name = mlnWebServeTileWorker)]
pub fn serve_tile_worker(session: u32, data_cache_bytes: Option<u32>) {
    let registry = mln_example_common::registry_with_clock(TILE_WORKER_CLOCK.clone());
    mln_engine::web::tile_worker::serve_with_cache_bytes(session, registry, None, data_cache_bytes);
}

/// Updates this tile worker instance's `OpeningHoursClock` before the map
/// worker invalidates `org.maplibre.mlnrs.plugin.is-open-now`.
#[wasm_bindgen(js_name = mlnWebSetOpeningHoursClock)]
pub fn set_opening_hours_clock(unix_seconds: f64) {
    TILE_WORKER_CLOCK.set_unix_seconds(unix_seconds as i64);
}

/// Panics with `message`. Only check/check.mjs calls it (the page's `panic`
/// parameter), to test that a panic stops the page.
#[cfg(feature = "gpu-check")]
#[wasm_bindgen]
pub fn panic_for_check(message: &str) {
    panic!("{message}");
}

fn js_error(message: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&message.to_string()).into()
}
