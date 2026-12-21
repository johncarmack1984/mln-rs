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
//! The `org.maplibre.mlnrs.plugin.gltf` layer plugin for `mln-rs`.
//!
//! Renders binary glTF 2.0 (`.glb`) 3D models at point features of a geometry
//! source using `mln_plugin`'s draw resource decoding, GPU instancing, style
//! directional and ambient lighting, 3D depth volume rendering, terrain standing, and globe
//! projection.

mod glb;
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
mod wire;

pub use layer::{GltfInstance, GltfPlugin, GltfTileResources, LAYER_TYPE};

/// Registers [`GltfPlugin`] on `registrar`.
pub fn register<R: mln_plugin::PluginRegistrar>(registrar: &mut R) -> mln_plugin::Result<()> {
    registrar.add_layer_plugin(GltfPlugin::new())
}
