//! Layer and expression plugins for visual map debugging:
//!
//! - [`CollisionBoxesPlugin`], `org.maplibre.mlnrs.plugin.collision-boxes`: a layer
//!   without a source that draws the boxes and circles symbol placement
//!   tested for the frame's labels and icons, by whether they placed.
//! - [`TileBoundariesPlugin`], `org.maplibre.mlnrs.plugin.tile-boundaries`: a layer of a
//!   source of any type that draws the edges and ids of the tiles the source
//!   renders.
//! - [`TileDebugColorPlugin`], `org.maplibre.mlnrs.plugin.tile-debug-color`: a
//!   `TILE`-dependent expression function that hashes canonical `(z, x, y)`
//!   into a deterministic per-tile color.
//!
//! Built solely on [`mln_plugin`], they register identically on an
//! in-process `mln_engine::RegistryBuilder` and on a C Plugin ABI host
//! (`mln_plugin_c::RegistryBuilder`).

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    warn(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable,
        clippy::print_stdout,
        clippy::print_stderr,
    )
)]

mod collision_boxes;
mod font;
#[cfg(windows)]
mod hlsl;
mod program;
mod quads;
mod tile_boundaries;
mod tile_debug_color;

pub use collision_boxes::{COLLISION_BOXES_LAYER_TYPE, CollisionBoxesInstance, CollisionBoxesPlugin};
pub use tile_boundaries::{TILE_BOUNDARIES_LAYER_TYPE, TileBoundariesInstance, TileBoundariesPlugin};
pub use tile_debug_color::{TILE_DEBUG_COLOR_EXPRESSION, TileDebugColorPlugin};

/// Registers all debug overlay layers and expressions on `registrar`.
pub fn register<R: mln_plugin::PluginRegistrar>(registrar: &mut R) -> mln_plugin::Result<()> {
    registrar.add_layer_plugin(CollisionBoxesPlugin::new())?;
    registrar.add_layer_plugin(TileBoundariesPlugin::new())?;
    registrar.add_expression_plugin(TileDebugColorPlugin::new())?;
    Ok(())
}
