//! The heatmap layer type, which [`register`] adds to a registry: its programs,
//! the blocks they read, and their text in each language.

pub(crate) mod bucket;
pub(crate) mod layer;
pub(crate) mod layout;
mod mask;
#[rustfmt::skip]
mod glsl;
mod hlsl;
#[rustfmt::skip]
mod msl;
pub mod programs;
mod shape;
pub mod ubo;
mod wgsl;

/// Adds the `heatmap` layer type. Fails when an earlier registration took its
/// name.
pub fn register(
    builder: &mut mln_engine::RegistryBuilder,
) -> Result<(), mln_style::expression::functions::RegisterError> {
    builder.add_layer_type::<layer::RenderHeatmapLayer>()
}

#[must_use]
pub(crate) fn heatmap_texture_vertices() -> Vec<bucket::HeatmapTextureLayoutVertex> {
    use mln_style::geometry::Point;

    use crate::layers::heatmap::bucket::HeatmapBucket;
    vec![
        HeatmapBucket::texture_vertex(Point::new(0, 0)),
        HeatmapBucket::texture_vertex(Point::new(1, 0)),
        HeatmapBucket::texture_vertex(Point::new(0, 1)),
        HeatmapBucket::texture_vertex(Point::new(1, 1)),
    ]
}
