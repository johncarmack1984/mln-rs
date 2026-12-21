//! The `org.maplibre.mlnrs.plugin.location-puck` layer plugin: a layer without a source that
//! draws a device's location at one geographic position, with a puck, its
//! heading arrow and sector, its accuracy circle and a shadow.
//!
//! Built solely on [`mln_plugin`], [`LocationPuckPlugin`] registers identically
//! on an in-process `mln_engine::RegistryBuilder` (`add_layer_plugin`) and on a
//! C Plugin ABI host (`mln_plugin_c::RegistryBuilder::register_layer`).

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

mod anchor;
#[cfg(feature = "glsl-es")]
mod glsl;
#[cfg(windows)]
mod hlsl;
mod layer;
#[cfg(target_vendor = "apple")]
mod msl;
mod parts;
mod program;
mod sprite;
#[cfg(feature = "wgsl")]
mod wgsl;

pub use layer::{LAYER_TYPE, LocationPuckInstance, LocationPuckPlugin};

/// Registers [`LocationPuckPlugin`] on `registrar`.
pub fn register<R: mln_plugin::PluginRegistrar>(registrar: &mut R) -> mln_plugin::Result<()> {
    registrar.add_layer_plugin(LocationPuckPlugin::new())
}
