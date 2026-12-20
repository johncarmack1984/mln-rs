use mln_engine::layer::binders::{CrossFadedPaintPropertyBinder, LayerBinders, PaintPropertyBinder};
use mln_engine::layer::{Bucket, GeometryVec, Upload};
use mln_style::color::Color;
use mln_style::expression::Image;
use mln_style::feature::{GeometryCollection, GeometryCoordinate};
use mln_style::hash::{HashMap, HashSet};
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
use crate::log_target;

mln_engine::paint_property_binders!(
    pub struct FillBinders for FillPaintProperties<PossiblyEvaluated> {
        fill_color: PaintPropertyBinder<Color> => ["color"],
        fill_opacity: PaintPropertyBinder<f32> => ["opacity"],
        fill_outline_color: PaintPropertyBinder<Color> => ["outline_color"],
        fill_pattern: CrossFadedPaintPropertyBinder<Image> => ["pattern_from", "pattern_to", "pattern_pixel_ratio"],
    }
);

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
    #[wire(with = "sorted::set")]
    mixed_sdf_pattern_layers: HashSet<String>,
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
        FillBucket {
            basic_lines: GeometryVec::default(),
            basic_line_segments: Vec::new(),
            vertices: GeometryVec::default(),
            triangles: GeometryVec::default(),
            triangle_segments: Vec::new(),
            subdivision_granularity,
            rounds_corners,
            needs_outlines,
            units_per_meter,
            arcs: GeometryVec::default(),
            paint_property_binders,
            sdf_patterns: HashMap::default(),
            mixed_sdf_pattern_layers: HashSet::default(),
        }
    }

    /// Adds the polygons of `geometry`, a feature's in the tile `canonical`.
    pub(crate) fn add_geometry(
        &mut self,
        geometry: &GeometryCollection,
        canonical: &CanonicalTileID,
        tessellator: &mut Tessellator,
    ) {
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
    }

    /// Whether the bucket has anything to draw.
    #[must_use]
    pub(crate) fn has_data(&self) -> bool {
        !self.triangle_segments.is_empty() || !self.basic_line_segments.is_empty()
    }

    /// Records whether the layer `layer_id` draws a pattern that is an SDF
    /// image; a layer can't mix both.
    pub(crate) fn record_sdf_pattern(&mut self, layer_id: &str, sdf: bool) {
        match self.sdf_patterns.get(layer_id) {
            None => {
                self.sdf_patterns.insert(layer_id.to_owned(), sdf);
            }
            Some(&existing) => {
                if existing != sdf && self.mixed_sdf_pattern_layers.insert(layer_id.to_owned()) {
                    tracing::warn!(
                        target: log_target::STYLE,
                        layer_id = %layer_id,
                        "Cannot mix SDF and non-SDF fill patterns in a layer"
                    );
                }
            }
        }
    }

    /// Whether the layer `layer_id`'s patterns are SDF images.
    #[must_use]
    pub(crate) fn is_sdf_pattern(&self, layer_id: &str) -> bool {
        self.sdf_patterns.get(layer_id).copied().unwrap_or(false)
    }
}

impl Bucket for FillBucket {
    fn upload(&mut self, up: &mut Upload<'_>) {
        if let Some(quads) = up.caps().map(draws_outline_quads) {
            if self.basic_line_segments.is_empty() {
                self.basic_lines.discard();
            } else if quads {
                let lines = self.basic_lines.data();
                let segments = &self.basic_line_segments;
                up.derive(&self.vertices, |vertices| outline_ends(vertices, &lines, segments));
                if self.rounds_corners {
                    up.derive(&self.arcs, |arcs| outline_ends(arcs, &lines, segments));
                }
                drop(lines);
                self.basic_lines.discard();
            } else {
                up.indexes(&mut self.basic_lines);
            }
        }
        up.vec(&mut self.vertices);
        up.indexes(&mut self.triangles);
        if self.rounds_corners {
            up.vec(&mut self.arcs);
        }
        up.binders(&mut self.paint_property_binders);
    }
}

#[cfg(test)]
#[path = "bucket_test.rs"]
mod tests;
