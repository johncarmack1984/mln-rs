//! The map engine: the map and camera (`map`, `camera`, `gestures`),
//! renderer and frames (`render`, `draw`), sources (`source`), tiles and
//! workers (`tile`, `tile_store`, `worker`), layers' layouts and buckets
//! (`layer`), placement, queries, text/images, and storage/offline caching.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench;
pub mod camera;
mod context;
pub mod draw;
pub mod exec;
pub mod frame_pacer;
pub mod geo;
pub mod gestures;
pub mod image;
pub mod layer;
#[cfg(any(has_ambient_cache, feature = "pmtiles", feature = "font-face-shaper", test))]
pub(crate) mod lru;
pub mod map;
mod map_mode;
#[cfg(has_cache_database)]
pub mod offline;
pub mod placement;
pub mod plugin;
pub mod query;
mod registry;
pub(crate) mod render;
pub mod resources;
// Each layer type's programs and the engine's, public for the backends'
// tests, which compile them. Not API.
#[doc(hidden)]
pub mod shaders;
pub mod source;
pub mod storage;
pub mod target;
pub mod text;
pub mod tile;
pub mod tile_store;
pub mod video;
#[cfg(target_family = "wasm")]
pub mod web;
pub mod worker;

pub use context::{Context, ContextOptions, Offline, network_mode, network_status, set_network_mode};
pub use map::{FeatureState, FeatureStateSelector, Map, MapOptions, MapTarget};
pub use map_mode::MapMode;
pub use registry::{Registry, RegistryBuilder, register_builtin_projections};
pub use render::events::{
    FontStack, GlyphRange, RenderMode, RendererEvent, RendererEvents, RenderingStats, Repaint, TileOperation,
};
pub use render::renderer::{DrawnFrame, RenderTimings, Renderer, UpdatedFrame};
pub use render::update_parameters::{StillImageId, UpdateId, UpdateParameters};
pub use render::update_slot::{Update, UpdateReader, UpdateSlot};
pub use target::{AcquiredFrame, DiscardFrameError, ReleaseFrameError, RingPlan};

/// What the expansions of the crate's macros and of `#[derive(Wire)]` name,
/// so that a crate that invokes them needn't depend on it.
#[doc(hidden)]
pub mod __private {
    pub use mln_gfx;
    pub use mln_plugin;
    pub use mln_style;
    pub use mln_wire;
}

/// The `tracing` targets of this crate's events. Each names the event that
/// `mln_c` reports it under (`mln_c::logging`).
mod log_target {
    pub(crate) const GENERAL: &str = "mln_engine::general";
    #[cfg_attr(
        not(any(
            test,
            target_os = "macos",
            target_os = "ios",
            target_os = "tvos",
            target_os = "android",
            target_env = "ohos"
        )),
        expect(dead_code, reason = "only platform frame pacer callbacks log crashes")
    )]
    pub(crate) const CRASH: &str = "mln_engine::crash";
    #[cfg_attr(not(has_cache_database), expect(dead_code, reason = "only the database logs"))]
    pub(crate) const DATABASE: &str = "mln_engine::database";
    pub(crate) const HTTP_REQUEST: &str = "mln_engine::http_request";
    pub(crate) const PARSE_TILE: &str = "mln_engine::parse_tile";
    pub(crate) const SPRITE: &str = "mln_engine::sprite";
    pub(crate) const SETUP: &str = "mln_engine::setup";
    pub(crate) const PARSE_STYLE: &str = "mln_engine::parse_style";
    pub(crate) const RENDER: &str = "mln_engine::render";
    pub(crate) const STYLE: &str = "mln_engine::style";
    #[cfg_attr(
        not(any(feature = "system-fonts", target_family = "wasm")),
        expect(dead_code, reason = "only system fonts and browser glyph loading log under this target")
    )]
    pub(crate) const GLYPH: &str = "mln_engine::glyph";
    pub(crate) const TIMING: &str = "mln_engine::timing";
}

// The tests' copy of mln_builtins' source types names this crate as its
// dependents do.
#[cfg(test)]
extern crate self as mln_engine;

#[cfg(test)]
mod tests;
