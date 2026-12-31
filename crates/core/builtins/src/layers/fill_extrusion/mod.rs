//! The fill extrusion layer type, which [`register`] adds to a registry: its
//! programs, the blocks they read, and their text in each language.

pub(crate) mod bucket;
pub(crate) mod elevation;
pub(crate) mod layer;
#[rustfmt::skip]
mod glsl;
mod hlsl;
#[rustfmt::skip]
mod msl;
pub mod programs;
mod query;
pub(crate) mod rings;
#[cfg(feature = "fill-extrusion-roof")]
pub(crate) mod roof;
pub mod ubo;
mod wgsl;

/// Adds the `fill-extrusion` layer type. Fails when an earlier registration took its
/// name.
pub fn register(
    builder: &mut mln_engine::RegistryBuilder,
) -> Result<(), mln_style::expression::functions::RegisterError> {
    builder.add_layer_type::<layer::RenderFillExtrusionLayer>()
}

use crate::layers::fill_extrusion::bucket::FillExtrusionStaticVertex;
use crate::layers::segments::SegmentBase;

#[must_use]
pub(crate) fn fill_extrusion_vertices() -> Vec<FillExtrusionStaticVertex> {
    vec![[1, 0], [1, 1], [0, 0], [0, 1]]
}

#[must_use]
pub(crate) fn fill_extrusion_strip_indices() -> Vec<u16> {
    // ┌──────┐
    // │ 0  1 │ Counter-Clockwise winding order.
    // │      │ Triangle 1: 0 => 2 => 1
    // │ 2  3 │ Triangle 2: 1 => 2 => 3
    // └──────┘
    vec![0, 2, 1, 3]
}

/// A segment that draws `instance_count` fill-extrusion walls as a
/// triangle strip.
#[must_use]
pub(crate) fn fill_extrusion_segment(instance_count: usize) -> SegmentBase {
    SegmentBase { instance_count, ..SegmentBase::with_lengths(0, 0, 4, 4) }
}
