//! The `org.maplibre.mlnrs.plugin.image-process` layer plugin and its source and operations
//! ([README](https://github.com/maplibre/mln-rs/tree/main/crates/plugins/image-process)).
//! [`register`] adds them to a registry (either in-process
//! `mln_engine::RegistryBuilder` or C ABI `mln_plugin_c::RegistryBuilder`).
//!
//! An image-process layer plans its operations into passes (`plan.rs`) and
//! draws each pass but the last into a scratch target of its own
//! (`layer.rs`), with its program (`program.rs`, with its text in each
//! shading language).

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

#[cfg(feature = "glsl-es")]
#[rustfmt::skip]
mod glsl;
mod layer;
mod members;
#[cfg(target_vendor = "apple")]
#[rustfmt::skip]
mod msl;
#[cfg(windows)]
mod hlsl;
mod plan;
mod program;
#[cfg(feature = "wgsl")]
#[rustfmt::skip]
mod wgsl;

use mln_plugin::{PluginRegistrar, Result};

pub use crate::layer::{ImageProcessInstance, ImageProcessPlugin, LAYER_TYPE};
use crate::members::{OperationsMember, SourceMember};

/// Adds to `registrar` the `org.maplibre.mlnrs.plugin.image-process` layer type and its
/// source and operations. Shared targets require the host to enable experimental style features.
pub fn register<R: PluginRegistrar>(registrar: &mut R) -> Result<()> {
    registrar.add_member_plugin(SourceMember)?;
    registrar.add_member_plugin(OperationsMember)?;
    registrar.add_layer_plugin(ImageProcessPlugin::new())?;
    Ok(())
}
