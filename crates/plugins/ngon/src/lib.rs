//! The `org.maplibre.mlnrs.plugin.ngon` layer plugin: a layer of a geometry source that
//! draws a regular polygon, of 3 to 360 corners, at each of its points.
//!
//! Built solely on [`mln_plugin`], [`NgonPlugin`] registers identically on an
//! in-process `mln_engine::RegistryBuilder` (`add_layer_plugin`) and on a C
//! Plugin ABI host (`mln_plugin_c::RegistryBuilder::register_layer`).

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

#[cfg(feature = "glsl-es")]
mod glsl;
#[cfg(windows)]
mod hlsl;
mod layer;
#[cfg(target_vendor = "apple")]
mod msl;
mod program;
#[cfg(feature = "wgsl")]
mod wgsl;

pub use layer::{LAYER_TYPE, NgonInstance, NgonPlugin, NgonTileResources};

/// Registers [`NgonPlugin`] on `registrar`.
pub fn register<R: mln_plugin::PluginRegistrar>(registrar: &mut R) -> mln_plugin::Result<()> {
    registrar.add_layer_plugin(NgonPlugin::new())
}
