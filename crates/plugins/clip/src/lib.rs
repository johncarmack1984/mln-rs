//! The `org.maplibre.clip` layer and feature-transform plugin
//! ([README](https://github.com/maplibre/mln-rs/tree/main/crates/plugins/clip)).
//!
//! [`register`] adds the `org.maplibre.clip` data-only layer type, its
//! extension members (`org.maplibre:clip-layers`, `org.maplibre:clip-mode`),
//! and its [`mln_plugin::FeatureTransform`] to any [`PluginRegistrar`] (either
//! in-process `mln_engine::RegistryBuilder` or C Plugin ABI
//! `mln_plugin_c::PluginRegistrar`).

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

mod geometry;
mod members;
mod transform;

use mln_plugin::{PluginRegistrar, Result};

pub use crate::members::{CLIP_LAYERS_MEMBER, CLIP_MODE_MEMBER, ClipLayerPlugin, ClipLayers, ClipMode, LAYER_TYPE};
pub use crate::transform::ClipTransform;

/// Registers the `org.maplibre.clip` layer type, its style members
/// (`org.maplibre:clip-layers` and `org.maplibre:clip-mode`), and its
/// geometry-clipping feature transform.
///
/// Fails if `registrar` already has a layer type, member, or feature transform
/// with one of those names.
pub fn register<R: PluginRegistrar>(registrar: &mut R) -> Result<()> {
    registrar.add_member_plugin(members::ClipLayersMember)?;
    registrar.add_member_plugin(members::ClipModeMember)?;
    registrar.add_layer_plugin(ClipLayerPlugin)?;
    registrar.add_feature_transform_plugin(ClipTransform)?;
    Ok(())
}
