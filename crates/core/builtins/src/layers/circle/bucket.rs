// The per-point instances are stored in a `GeometryVec`, which a worker fills
// and the bucket's upload moves into the context's stores, which its draws read.

use mln_engine::draw::rows::FeatureRowVertex;
use mln_engine::layer::binders::{LayerBinders, PaintPropertyBinder};
use mln_engine::layer::{Bucket, EvaluatedLayer, GeometryVec, Upload};
use mln_style::color::Color;
use mln_style::layers::circle_layer_properties::paint_slots;
use mln_style::layers::{CIRCLE_PAINT_SCHEMA, CirclePaint};

mln_engine::paint_property_binders!(
    [rows]
    pub struct CircleBinders for CirclePaint {
        // Colors come first so neither of their two components can straddle a texel.
        circle_color: PaintPropertyBinder<Color> => ["color"],
        circle_stroke_color: PaintPropertyBinder<Color> => ["stroke_color"],
        circle_blur: PaintPropertyBinder<f32> => ["blur"],
        circle_opacity: PaintPropertyBinder<f32> => ["opacity"],
        circle_radius: PaintPropertyBinder<f32> => ["radius"],
        circle_stroke_opacity: PaintPropertyBinder<f32> => ["stroke_opacity"],
        circle_stroke_width: PaintPropertyBinder<f32> => ["stroke_width"],
    }
);

/// Per-point instance data: the circle's center in tile coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct CircleLayoutVertex {
    pub(crate) pos: [i16; 2],
}

mln_engine::vertex_attributes!(CircleLayoutVertex { pos => "pos": Short2 });

/// A contiguous run of circle instances sharing one `circle-sort-key`.
#[derive(Clone, Copy, Debug, PartialEq, mln_wire::Wire)]
pub(crate) struct CircleSegment {
    pub(crate) first_instance: u32,
    pub(crate) instance_count: u32,
    pub(crate) sort_key: f32,
}

#[derive(Clone, Default, mln_wire::Wire)]
pub(crate) struct CircleBucket {
    pub(crate) vertices: GeometryVec<CircleLayoutVertex>,
    /// The center of each point, which the upload keeps before `vertices`
    /// moves: where the heights of the ground under them are sampled.
    #[wire(skip)]
    pub(crate) centers: Vec<[i16; 2]>,
    /// In `circle-sort-key` order, each run of circles of one key, which a
    /// frame orders across its tiles.
    pub(crate) segments: Vec<CircleSegment>,
    pub(crate) paint_property_binders: LayerBinders<CircleBinders>,
    pub(crate) features: GeometryVec<FeatureRowVertex>,
}

impl CircleBucket {
    /// How far outside a feature a query for `layer` still hits it, from
    /// the layer's current values and the bucket's statistics of them.
    pub(crate) fn query_radius(&self, layer: &EvaluatedLayer) -> f32 {
        let evaluated = CirclePaint::new(&layer.paint);
        let binders = self.paint_property_binders.get(&layer.style.id);
        let radius = radius_or_width(
            evaluated.circle_radius().constant(),
            CIRCLE_PAINT_SCHEMA.default_value(paint_slots::CIRCLE_RADIUS),
            binders.and_then(|b| b.circle_radius.statistics.max()),
        );
        let stroke = radius_or_width(
            evaluated.circle_stroke_width().constant(),
            CIRCLE_PAINT_SCHEMA.default_value(paint_slots::CIRCLE_STROKE_WIDTH),
            binders.and_then(|b| b.circle_stroke_width.statistics.max()),
        );
        let translate = evaluated.circle_translate();
        // The translation's length, in `f32`.
        radius + stroke + (translate[0] * translate[0] + translate[1] * translate[1]).sqrt()
    }
}

/// A data-driven property's largest value over the bucket's features, from
/// its binder's `statistics_max`, or else its constant value or default.
fn radius_or_width(evaluated_constant: Option<f32>, default_value: f32, statistics_max: Option<f32>) -> f32 {
    match statistics_max {
        Some(max) => max,
        None => evaluated_constant.unwrap_or(default_value),
    }
}

impl Bucket for CircleBucket {
    fn upload<'a>(&'a mut self, up: &mut Upload<'a>) {
        if up.caps().is_some() && !self.vertices.is_moved() {
            self.centers = self.vertices.data().iter().map(|vertex| vertex.pos).collect();
        }
        up.vec(&mut self.vertices);
        if !self.features.is_empty() {
            up.vec(&mut self.features);
        }
        up.rows(&mut self.paint_property_binders);
    }
}

impl CircleBinders {
    /// Stride in texels and offsets in units of one scalar property. Seven data-driven
    /// fields plus padding need at most twelve units with one stop and ten with two.
    pub(crate) fn row_layout(&self) -> u32 {
        crate::layers::rows::layout(
            &self.interleaved_vertex_buffer,
            self.source_rows(),
            &[
                (&self.circle_color, 0),
                (&self.circle_stroke_color, 0),
                (&self.circle_blur, 0),
                (&self.circle_opacity, 0),
                (&self.circle_radius, 0),
                (&self.circle_stroke_opacity, 0),
                (&self.circle_stroke_width, 0),
            ],
        )
    }
}
