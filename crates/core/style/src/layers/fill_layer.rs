use crate::layer::{LayerStyle, SourceKind, StyleLayerType};
use crate::layers::fill_layer_properties::{
    FILL_LAYOUT_BY_NAME, FILL_LAYOUT_PROPERTIES, FILL_PAINT_BY_NAME, FILL_PAINT_PROPERTIES, FillPaint, FillPaintStyle,
};
use crate::property::{EvaluatedProperties, LayerSchema, PropValue, Scalar};
use crate::types::LayerBlendType;

/// The `fill` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fill;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "fill",
    SourceKind::Geometry,
    true,
    &FILL_PAINT_PROPERTIES,
    &FILL_PAINT_BY_NAME,
    &FILL_LAYOUT_PROPERTIES,
    &FILL_LAYOUT_BY_NAME
)
.with_repaint_rows();

impl Fill {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Fill {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }

    /// Fills round their corners and build outline geometry only in tiles laid
    /// out to, so turning either on lays them out again. Turning either off
    /// doesn't: rounded tiles draw sharp corners at 0 (and a transition down
    /// to 0 moves along their arcs), and outlined tiles can skip drawing
    /// outlines.
    fn paint_lays_out(&self, before: &LayerStyle, after: &LayerStyle) -> bool {
        (!rounds_corners(before) && rounds_corners(after)) || (!needs_outlines(before) && needs_outlines(after))
    }

    fn layer_blend(&self, paint: &EvaluatedProperties) -> LayerBlendType {
        FillPaint::new(paint).fill_layer_blend()
    }
}

/// Whether a fill layer may round its polygons' corners: whether its
/// `fill-rounded-corner-distance` is anything but undefined or 0.
#[must_use]
pub fn rounds_corners(style: &LayerStyle) -> bool {
    match FillPaintStyle::new(style.paint()).fill_rounded_corner_distance() {
        PropValue::Constant(Scalar::Float(distance)) => *distance > 0.0,
        PropValue::Expression(_) => true,
        _ => false,
    }
}

/// Whether a fill layer may draw outlines: whether `fill-antialias` is not
/// constant `false`, and it doesn't suppress outlines by setting both
/// `fill-pattern` and `fill-outline-color`.
#[must_use]
pub fn needs_outlines(style: &LayerStyle) -> bool {
    let paint = FillPaintStyle::new(style.paint());
    let antialias = match paint.fill_antialias() {
        PropValue::Constant(Scalar::Bool(antialias)) => *antialias,
        _ => true,
    };
    let suppressed_by_pattern = !paint.fill_pattern().is_undefined() && !paint.fill_outline_color().is_undefined();
    antialias && !suppressed_by_pattern
}
