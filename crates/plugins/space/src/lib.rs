//! Sourceless layers for the space behind the sky.

#![forbid(unsafe_code)]

mod backdrop;
mod image;
mod program;
mod shaders;
mod sphere;
mod starfield;

pub use backdrop::BackdropPlugin;
use mln_plugin::{PluginRegistrar, Result};
pub use starfield::StarfieldPlugin;

/// Registers both layers. List starfields before the backdrop in the style.
pub fn register(registrar: &mut impl PluginRegistrar) -> Result<()> {
    registrar.add_layer_plugin(StarfieldPlugin::default())?;
    registrar.add_layer_plugin(BackdropPlugin::default())
}
