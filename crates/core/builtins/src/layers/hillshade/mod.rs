//! The hillshade layer type, which [`register`] adds to a registry: its
//! programs, the blocks they read, and their text in each language.

pub(crate) mod ground_frames;
pub(crate) mod layer;
#[rustfmt::skip]
mod glsl;
mod hlsl;
#[rustfmt::skip]
mod msl;
pub mod programs;
pub mod ubo;
mod wgsl;

/// Adds the `hillshade` layer type. Fails when an earlier registration took its
/// name.
pub fn register(
    builder: &mut mln_engine::RegistryBuilder,
) -> Result<(), mln_style::expression::functions::RegisterError> {
    builder.add_layer_type::<layer::RenderHillshadeLayer>()
}
