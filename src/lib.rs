//! A MapLibre map renderer written in Rust.
//!
//! The root re-exports the unified API of `mln_engine` assembled with
//! `mln_builtins`: call [`context`] to create a passive, shared [`Context`]
//! preloaded with the built-in [`registry`], then create single-owner [`Map`]s
//! that drive style loading, camera state, queries, and an attached GPU
//! [`MapTarget`] directly on the caller's thread without an actor thread.
//! [`BuiltinSourcesExt`] adds GeoJSON and image source helpers
//! ([`GeoJsonSourceOptions`], [`parse_geojson`]) on [`Map`].
//!
//! The library crates of <https://github.com/maplibre/mln-rs> are re-exported
//! here under their crate names: `mln_rs::mln_engine`, `mln_rs::mln_style`,
//! `mln_rs::mln_builtins`, and so on. They are published as the `mln-rs-*`
//! packages, which only exist for this crate. The tile worker codec's
//! encoding (`mln_wire`) is internal to mln-rs: [`layer`] re-exports only
//! what a layer type's buckets implement, the `Wire` trait and its derive,
//! with its `Reader` and `Writer`.
//!
//! The library logs through `tracing` and installs no subscriber: install
//! one, such as `tracing-subscriber`'s, to read its events. An event's target
//! is `<crate>::<event>`, where the event says what logged it, as the C API's
//! log events do: `mln_style::parse_style`, `mln_engine::database`,
//! `mln_vulkan::render`. The offline database's errors carry their SQLite or
//! I/O error code in a `code` field. An event is a static message plus named
//! fields, such as `source_id` or `error`, for a subscriber to filter and
//! format. wgpu and naga log through `log`; a
//! subscriber reads their records with `tracing-log`'s `LogTracer`.
//!
//! A crate that adds a custom layer writes a [`mln_plugin::LayerPlugin`] and
//! registers it in the [`RegistryBuilder`](mln_engine::RegistryBuilder) of the
//! map's [`Registry`](mln_engine::Registry) via
//! [`RegistryBuilder::add_layer_plugin`](mln_engine::RegistryBuilder::add_layer_plugin)
//! ([`Context::with_registry`]). Lower-level engine-internal layer and source
//! contracts live in [`layer`] and [`source`].
//!
//! [`context`] registers every built-in layer and source type. An app
//! that draws only some of them, such as a browser build that wants a smaller
//! module, builds its registry from `mln_builtins`' parts instead: the
//! expression functions and projections, and only the layer and source types
//! it uses. Only what it registers is linked in.
//!
//! ```no_run
//! use mln_rs::mln_builtins::{layers, sources::VectorSource};
//! use mln_rs::mln_engine::{RegistryBuilder, register_builtin_projections};
//! use mln_rs::mln_style::expression::functions::register_builtin_functions;
//! use mln_rs::{Context, ContextOptions};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let options = ContextOptions::default();
//! let mut builder = RegistryBuilder::new();
//! register_builtin_functions(builder.functions_mut())?;
//! register_builtin_projections(&mut builder)?;
//! layers::background::register(&mut builder)?;
//! layers::fill::register(&mut builder)?;
//! layers::line::register(&mut builder)?;
//! layers::symbol::register(&mut builder)?;
//! builder.add_source_type::<VectorSource>()?;
//! let context = Context::with_registry(&options, builder.build())?;
//! # drop(context);
//! # Ok(())
//! # }
//! ```
//!
//! In the browser, the tile workers' Web Workers build theirs with the same
//! calls.
//!
//! GeoJSON is [`geojson`] (`mln_style::feature::geojson`) and feature geometry is `geo_types`'.
//! Both are re-exported.
//!
//! The `default-backends` feature enables and re-exports each target's native
//! backends: `mln_mtl` (`metal`) on Apple platforms, `mln_d3d12` (`d3d12`),
//! `mln_vulkan` (`vulkan`), and `mln_gl` (`gl`) on Windows, `mln_vulkan` and
//! `mln_gl` on other native targets, and `mln_gl` (WebGL2) in the browser. On
//! macOS, `vulkan` and `gl` remain opt-in features. The optional `webgpu`
//! feature selects `mln_webgpu` in a browser and `mln_wgpu` natively. Enable
//! it on native targets to share a wgpu device or surface with the map.
//!
//! The Vulkan and D3D12 backends keep what they compile, pipelines and DXIL,
//! in a cache directory of the user's, so that the next process doesn't
//! compile it again. [`mln_gfx::disk_cache::set_directory`] moves the
//! directory or turns the cache off; Android and `OpenHarmony` have none
//! until the app sets one.
//!
//! The `sqlite-cache` feature, on by default, gives a native [`Context`] its
//! cache database: the ambient cache, offline regions and `mbtiles://` sources.
//! An app links one `sqlite3`, so with this feature the app's own `rusqlite`,
//! if it has one, must accept a version that mln-rs accepts too. An app that
//! doesn't need the cache database can turn the feature off and keep the
//! backends it uses:
//!
//! ```sh
//! cargo add mln-rs --no-default-features --features metal,vulkan,d3d12,gl
//! ```
//!
//! Without it, [`ContextOptions::cache_path`] and [`Context::offline`] fail
//! with [`ErrorKind::Unsupported`], as in the browser build, which leaves
//! caching to the browser. Add the `memory-cache` feature to keep an ambient
//! cache in memory instead: [`Context::set_maximum_ambient_cache_size`] and
//! [`Context::run_cache_database_operation`] then work on it. Without either
//! feature they fail with [`ErrorKind::Unsupported`] too. With both features,
//! SQLite is used and `memory-cache` has no effect.
//!
//! ```sh
//! cargo add mln-rs --no-default-features \
//!     --features metal,vulkan,d3d12,gl,memory-cache
//! ```
//!
//! The `mlt` feature, on by default, decodes the tiles of vector sources
//! whose `encoding` is `"mlt"`. An app whose styles have none can turn it off
//! to leave the MLT decoder out of its binary; MLT sources then draw nothing,
//! and the first MLT tile logs a warning.
//! By default the decoder reads v1 layers. The optional `mlt-v2` feature
//! also reads experimental v2 vector layers, including their vertex
//! heights. Without it, the decoder skips v2 layers in mixed tiles.

#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

pub use geo_types;
pub use glam;
pub mod layer;
pub use mln_builtins::{self, BuiltinSourcesExt, Features, GeoJsonSourceOptions, Page, parse_geojson, registry};
pub use mln_style::feature::geojson;
/// Creates a shared [`Context`] populated with the built-in [`registry`].
pub fn context(options: &ContextOptions) -> Result<Context, Error> {
    Context::with_registry(options, registry())
}
/// Empty except on Windows.
#[cfg(feature = "d3d12")]
pub use mln_d3d12;
pub use mln_engine::camera::{
    AxisElasticity, BearingLimit, CameraElasticity, CameraFitArea, CameraFitOptions, CameraFitUpdate, CameraProjection,
    ClipDepthRange, FrameTransform, GlobePanMode, LogicalExtent, NorthDirection, PaddingKeep, PitchLimit, Pole,
    ProjectedLocation, Spring, TileOptions, ViewConverter, ViewportOptions,
};
pub use mln_engine::image::{GpuImage, GpuImageSource, ImageFrame, WeakGpuImage};
pub use mln_engine::map::MapSnapshot;
pub use mln_engine::query::{RenderedQueryGeometry, RenderedQueryOptions, SourceQueryOptions};
pub use mln_engine::resources::{CacheDatabaseOperation, ResourceProvider, ResourceRequest, is_managed_http_header};
pub use mln_engine::storage::network_status::{
    NetworkController, NetworkGuard, NetworkMode, NetworkStatus, Status as NetworkReachability,
};
pub use mln_engine::target::{
    AcquiredFrame, Adapter, BackendRef, BackendType, BorrowedRing, CanvasFormat, ConsumerSync, DemandMode,
    DemandOrigin, DepthStencilFormat, DepthStencilFormats, Device, DeviceOptions, DiscardFrameError, DmaBufFormat,
    DmaBufPlane, ExportKind, ExportKinds, ExportPlan, ExportedImage, ExportedRing, FrameDemand, FrameDepth,
    FrameDisposition, FrameResult, FrameTexture, FrameTextureKind, GlApi, GpuSync, LocalTarget, NativeTexture,
    PowerPreference, ReleaseFrameError, RingPlan, SharedFd, SharedHandle, Surface, SurfaceOverlay, SurfaceType,
    SyncKind, SyncKinds, SyncPlan, physical_size,
};
#[cfg(target_family = "wasm")]
pub use mln_engine::web;
pub use mln_engine::{
    self, Context, ContextOptions, FeatureState, FeatureStateSelector, Map, MapOptions, MapTarget, Offline,
    frame_pacer, network_mode, network_status, set_network_mode, video,
};
pub use mln_gfx;
#[cfg(any(
    all(not(target_vendor = "apple"), any(feature = "gl", feature = "default-backends")),
    all(target_os = "macos", feature = "gl")
))]
pub use mln_gl;
/// Empty except on Apple platforms.
#[cfg(feature = "metal")]
pub use mln_mtl;
pub use mln_plugin;
pub use mln_style;
pub use mln_style::error::{Error, ErrorKind};
/// Available on non-Apple native targets and on macOS with the `vulkan` feature.
#[cfg(any(
    all(
        not(any(target_vendor = "apple", target_family = "wasm")),
        any(feature = "vulkan", feature = "default-backends")
    ),
    all(target_os = "macos", feature = "vulkan")
))]
pub use mln_vulkan;
#[cfg(all(feature = "webgpu", target_family = "wasm"))]
pub use mln_webgpu;
#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
pub use mln_wgpu;
pub mod source;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn context_uses_builtin_registry() {
        let ctx = context(&ContextOptions::default()).expect("context");
        assert!(Arc::ptr_eq(ctx.registry(), &registry()));
    }

    #[test]
    fn facade_exports_ring_target_types() {
        fn assert_types(
            _: fn(&mut Map) -> Result<Option<AcquiredFrame>, Error>,
            _: fn(&Map) -> Option<RingPlan>,
            _: fn(&mut Map, AcquiredFrame, ConsumerSync) -> Result<(), ReleaseFrameError>,
            _: fn(&mut Map, AcquiredFrame) -> Result<(), DiscardFrameError>,
            _: fn(&mut Map, LogicalExtent, BorrowedRing) -> Result<GpuSync, Error>,
            _: fn(&mut Map) -> Result<Option<GpuSync>, Error>,
            _: fn(&mut Map, LogicalExtent) -> Result<(), Error>,
        ) {
        }
        assert_types(
            Map::acquire_frame,
            Map::ring_plan,
            Map::release_frame,
            Map::discard_frame,
            Map::set_ring,
            Map::release_target,
            Map::restore_exported,
        );
    }
}
