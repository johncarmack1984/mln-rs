use mln_engine::layer::binders::{CrossFadedPaintPropertyBinder, LayerBinders, PaintPropertyBinder};
use mln_engine::layer::{Bucket, GeometryVec, Upload};
use mln_style::color::Color;
use mln_style::expression::Image;
use mln_style::feature::{GeometryCollection, GeometryCoordinate};
use mln_style::hash::HashMap;
use mln_style::layers::fill_layer_properties::FillPaintProperties;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;
use mln_wire::sorted;

use crate::layers::fill::corners::FillArcVertex;
use crate::layers::fill::layer::draws_outline_quads;
use crate::layers::fill::mesh::{FillBuffers, outline_ends};
use crate::layers::segments::{Indexed, SegmentBase};
use crate::layers::tessellator::Tessellator;

mln_engine::paint_property_binders!(
    [rows]
    pub struct FillBinders for FillPaintProperties<PossiblyEvaluated> {
        // Keep colors in a single texel and the atlas rectangle texel-aligned.
        fill_color: PaintPropertyBinder<Color> => ["color"],
        fill_outline_color: PaintPropertyBinder<Color> => ["outline_color"],
        fill_pattern: CrossFadedPaintPropertyBinder<Image> => ["pattern_from", "pattern_to", "pattern_pixel_ratio"],
        fill_opacity: PaintPropertyBinder<f32> => ["opacity"],
    }
);

impl FillBinders {
    pub(crate) fn row_layout(&self) -> u32 {
        crate::layers::rows::layout(
            &self.interleaved_vertex_buffer,
            self.source_rows(),
            &[
                (&self.fill_color, 0),
                (&self.fill_outline_color, 0),
                (&self.fill_opacity, 0),
                (&self.fill_pattern, 0),
                (&self.fill_pattern, 2),
            ],
        )
    }
}

/// The position and feature index share a buffer so pulled outlines fit
/// both endpoints and the paint rows in three storage bindings.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct FillRowVertex {
    pub(crate) pos: [i16; 2],
    pub(crate) feature: u32,
}

mln_engine::vertex_attributes!(FillRowVertex { pos => "pos": Short2, feature => "feature": UInt });

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct FillLayoutVertex {
    pub(crate) a1: [i16; 2],
}

mln_engine::vertex_attributes!(FillLayoutVertex { a1 => "pos": Short2 });

impl FillLayoutVertex {
    pub(crate) fn new(p: GeometryCoordinate) -> Self {
        FillLayoutVertex { a1: [p.x, p.y] }
    }
}

#[derive(Clone, mln_wire::Wire)]
pub(crate) struct FillBucket {
    /// Outline line indices, built when `needs_outlines` is true. On devices
    /// that draw outlines as quads, upload derives per-vertex outline ends
    /// from these and discards them.
    pub(crate) basic_lines: GeometryVec<u16>,
    pub(crate) basic_line_segments: Vec<SegmentBase>,

    pub(crate) vertices: GeometryVec<FillLayoutVertex>,
    pub(crate) row_vertices: GeometryVec<FillRowVertex>,
    /// Exclusive end of each feature's vertices, used only during layout.
    #[wire(skip)]
    row_ends: Option<Vec<usize>>,
    pub(crate) triangles: GeometryVec<u16>,
    pub(crate) triangle_segments: Vec<SegmentBase>,
    pub(crate) subdivision_granularity: SubdivisionGranularitySetting,
    /// Whether the layers round the polygons' corners: then `arcs` says how
    /// each vertex moves with the corner distance, and is empty otherwise.
    pub(crate) rounds_corners: bool,
    /// Whether any layer in the group may draw outlines.
    pub(crate) needs_outlines: bool,
    /// The tile units in a meter on the ground at the tile's center
    /// ([`tile_units_per_ground_meter`](crate::layers::fill_extrusion::bucket::tile_units_per_ground_meter)),
    /// the scale that the corner distance takes across the tile: 0 where the
    /// layers don't round corners.
    pub(crate) units_per_meter: f64,
    pub(crate) arcs: GeometryVec<FillArcVertex>,

    pub(crate) paint_property_binders: LayerBinders<FillBinders>,

    #[wire(with = "sorted::map")]
    sdf_patterns: HashMap<String, bool>,
}

impl FillBucket {
    /// A bucket with no features of the layers of `paint_property_binders`,
    /// which splits its polygons as `subdivision_granularity` says, rounds
    /// their corners if `rounds_corners`, builds outlines if `needs_outlines`,
    /// in a tile with `units_per_meter` tile units in a meter on the ground.
    #[must_use]
    pub(crate) fn new(
        paint_property_binders: LayerBinders<FillBinders>,
        subdivision_granularity: SubdivisionGranularitySetting,
        rounds_corners: bool,
        needs_outlines: bool,
        units_per_meter: f64,
    ) -> Self {
        let has_rows = paint_property_binders.values().any(|b| b.interleaved_vertex_buffer.stride != 0);
        FillBucket {
            basic_lines: GeometryVec::default(),
            basic_line_segments: Vec::new(),
            vertices: GeometryVec::default(),
            row_vertices: GeometryVec::default(),
            row_ends: has_rows.then(Vec::new),
            triangles: GeometryVec::default(),
            triangle_segments: Vec::new(),
            subdivision_granularity,
            rounds_corners,
            needs_outlines,
            units_per_meter,
            arcs: GeometryVec::default(),
            paint_property_binders,
            sdf_patterns: HashMap::default(),
        }
    }

    /// Adds the polygons of `geometry`, a feature's in the tile `canonical`.
    pub(crate) fn add_geometry(
        &mut self,
        geometry: &GeometryCollection,
        canonical: &CanonicalTileID,
        tessellator: &mut Tessellator,
    ) -> Option<usize> {
        let mut buffers = FillBuffers {
            vertices: self.vertices.get_mut(),
            triangles: Indexed { indexes: self.triangles.get_mut(), segments: &mut self.triangle_segments },
            lines: self
                .needs_outlines
                .then(|| Indexed { indexes: self.basic_lines.get_mut(), segments: &mut self.basic_line_segments }),
            arcs: self.rounds_corners.then(|| self.arcs.get_mut()),
        };
        let granularity = self.subdivision_granularity.fill.granularity_for_zoom_level(canonical.z);
        buffers.add_polygons(geometry, canonical, granularity, tessellator);
        let ends = self.row_ends.as_mut()?;
        let end = self.vertices.len();
        if end == ends.last().copied().unwrap_or_default() {
            return None;
        }
        ends.push(end);
        Some(ends.len())
    }

    pub(crate) fn finish(&mut self) {
        if let Some(ends) = self.row_ends.take() {
            crate::layers::rows::interleave(&mut self.vertices, &mut self.row_vertices, ends, |v, feature| {
                FillRowVertex { pos: v.a1, feature }
            });
        }
    }

    /// Whether the bucket has anything to draw.
    #[must_use]
    pub(crate) fn has_data(&self) -> bool {
        !self.triangle_segments.is_empty() || !self.basic_line_segments.is_empty()
    }

    /// Records whether the layer `layer_id` draws a pattern that is an SDF
    /// image, keeping the first recorded mode for that layer.
    pub(crate) fn record_sdf_pattern(&mut self, layer_id: &str, sdf: bool) {
        self.sdf_patterns.entry(layer_id.to_owned()).or_insert(sdf);
    }

    /// Whether the layer `layer_id`'s patterns are SDF images.
    #[must_use]
    pub(crate) fn is_sdf_pattern(&self, layer_id: &str) -> bool {
        self.sdf_patterns.get(layer_id).copied().unwrap_or(false)
    }
}

impl Bucket for FillBucket {
    fn upload<'a>(&'a mut self, up: &mut Upload<'a>) {
        if let Some(quads) = up.caps().map(draws_outline_quads) {
            if self.basic_line_segments.is_empty() {
                self.basic_lines.discard();
            } else if quads {
                let lines = self.basic_lines.data();
                let segments = &self.basic_line_segments;
                if self.row_vertices.is_empty() {
                    up.derive(&self.vertices, |vertices| outline_ends(vertices, &lines, segments));
                } else {
                    up.derive(&self.row_vertices, |vertices| {
                        super::mesh::mapped_outline_ends(vertices, &lines, segments, |v| FillLayoutVertex { a1: v.pos })
                    });
                }
                if self.rounds_corners {
                    up.derive(&self.arcs, |arcs| outline_ends(arcs, &lines, segments));
                }
                drop(lines);
                self.basic_lines.discard();
            } else {
                up.indexes(&mut self.basic_lines);
            }
        }
        if self.row_vertices.is_empty() {
            up.vec(&mut self.vertices);
        } else {
            up.vec(&mut self.row_vertices);
        }
        up.indexes(&mut self.triangles);
        if self.rounds_corners {
            up.vec(&mut self.arcs);
        }
        up.rows(&mut self.paint_property_binders);
    }
}

#[cfg(test)]
#[path = "bucket_test.rs"]
mod tests;
