// The vertices and indices are `GeometryVec`s, which a worker fills and the
// bucket's upload moves into the context's stores, which its draws read.

use mln_engine::draw::ground::point_center;
use mln_engine::layer::binders::{LayerBinders, PaintBinders as _, PaintPropertyBinder};
use mln_engine::layer::{Bucket, EvaluatedLayer, GeometryVec, Upload};
use mln_style::color::Color;
use mln_style::hash::HashMap;
use mln_style::layers::Circle;
use mln_style::layers::circle_layer_properties::CirclePaintProperties;
use mln_style::property::stage::PossiblyEvaluated;

use crate::layers::point_grid::{compact_quad_bytes, needs_compact_quad_paint};
use crate::layers::segments::SegmentBase;

mln_engine::paint_property_binders!(
    pub struct CircleBinders for CirclePaintProperties<PossiblyEvaluated> {
        circle_blur: PaintPropertyBinder<f32> => ["blur"],
        circle_color: PaintPropertyBinder<Color> => ["color"],
        circle_opacity: PaintPropertyBinder<f32> => ["opacity"],
        circle_radius: PaintPropertyBinder<f32> => ["radius"],
        circle_stroke_color: PaintPropertyBinder<Color> => ["stroke_color"],
        circle_stroke_opacity: PaintPropertyBinder<f32> => ["stroke_opacity"],
        circle_stroke_width: PaintPropertyBinder<f32> => ["stroke_width"],
    }
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct CircleLayoutVertex {
    pub(crate) a1: [i16; 2],
}

mln_engine::vertex_attributes!(CircleLayoutVertex { a1 => "pos": Short2 });

#[derive(Clone, Default, mln_wire::Wire)]
pub(crate) struct CircleBucket {
    pub(crate) vertices: GeometryVec<CircleLayoutVertex>,
    /// The center of each point (one per 4-vertex quad), which the upload keeps
    /// before the vertices move: where the heights of the ground under them are.
    #[wire(skip)]
    pub(crate) centers: Vec<[i16; 2]>,
    /// In `circle-sort-key` order, each of the circles of one key, which a
    /// frame orders across its tiles.
    pub(crate) segments: Vec<SegmentBase>,
    pub(crate) paint_property_binders: LayerBinders<CircleBinders>,
    /// Compact per-point paint bytes (vertex 0 of each quad) for layers whose
    /// `4 * stride` exceeds WebGL's 255-byte vertex-attribute stride limit,
    /// kept for the instanced globe grid after `paint_property_binders` moves
    /// to GPU storage.
    #[wire(skip)]
    pub(crate) compact_paint: HashMap<String, Vec<u8>>,
}

impl CircleBucket {
    /// How far outside a feature a query for `layer` still hits it, from
    /// the layer's current values and the bucket's statistics of them.
    pub(crate) fn query_radius(&self, layer: &EvaluatedLayer<Circle>) -> f32 {
        let evaluated = &layer.paint;
        let binders = self.paint_property_binders.get(&layer.style.id);
        let radius = radius_or_width(
            evaluated.circle_radius.constant(),
            CirclePaintProperties::default_circle_radius(),
            binders.and_then(|b| b.circle_radius.statistics.max()),
        );
        let stroke = radius_or_width(
            evaluated.circle_stroke_width.constant(),
            CirclePaintProperties::default_circle_stroke_width(),
            binders.and_then(|b| b.circle_stroke_width.statistics.max()),
        );
        let translate = evaluated.circle_translate.uniform();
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
    fn upload(&mut self, up: &mut Upload<'_>) {
        if up.caps().is_some() {
            if !self.vertices.is_moved() {
                self.centers = self.vertices.data().iter().step_by(4).map(|vertex| point_center(vertex.a1)).collect();
            }
            for (layer_id, binders) in self.paint_property_binders.iter_mut() {
                let buffer = &binders.interleaved_vertex_buffer;
                if !binders.depends_on_feature_state()
                    && !buffer.shared_vertex_vector.is_moved()
                    && needs_compact_quad_paint(buffer.stride)
                {
                    self.compact_paint.insert(
                        layer_id.to_owned(),
                        compact_quad_bytes(&buffer.shared_vertex_vector.data(), buffer.stride),
                    );
                }
            }
        }
        up.vec(&mut self.vertices);
        up.binders(&mut self.paint_property_binders);
    }
}
