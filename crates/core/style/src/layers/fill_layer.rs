use crate::layer::{LayerStyle, LayerTypeInfo, SourceKind, StyleLayerType};
use crate::layers::fill_layer_properties::{FillLayoutProperties, FillPaintProperties};
use crate::property::stage::{PossiblyEvaluated, Transitionable, Unevaluated};
use crate::property::value::{PropertyValue, StyleValue as _};
use crate::types::LayerBlendType;

/// The `fill` layer type.
pub struct Fill;

impl StyleLayerType for Fill {
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("fill", SourceKind::Geometry, true);

    type LayoutProperties = FillLayoutProperties<Unevaluated>;
    type PaintProperties = FillPaintProperties<Transitionable>;
    type Extra = ();

    /// Fills round their corners and build outline geometry only in tiles laid
    /// out to, so turning either on lays them out again. Turning either off
    /// doesn't: rounded tiles draw sharp corners at 0 (and a transition down
    /// to 0 moves along their arcs), and outlined tiles can skip drawing
    /// outlines.
    fn paint_lays_out(before: &LayerStyle<Self>, after: &LayerStyle<Self>) -> bool {
        (!rounds_corners(before) && rounds_corners(after)) || (!needs_outlines(before) && needs_outlines(after))
    }

    fn layer_blend(paint: &FillPaintProperties<PossiblyEvaluated>) -> LayerBlendType {
        *paint.fill_layer_blend.uniform()
    }
}

/// Whether a fill layer may round its polygons' corners: whether its
/// `fill-rounded-corner-distance` is anything but undefined or 0.
#[must_use]
pub fn rounds_corners(style: &LayerStyle<Fill>) -> bool {
    match &style.paint.fill_rounded_corner_distance.value {
        PropertyValue::Undefined => false,
        PropertyValue::Constant(distance) => *distance > 0.0,
        PropertyValue::Expression(_) => true,
    }
}

/// Whether a fill layer may draw outlines: whether `fill-antialias` is not
/// constant `false`, and it doesn't suppress outlines by setting both
/// `fill-pattern` and `fill-outline-color`.
#[must_use]
pub fn needs_outlines(style: &LayerStyle<Fill>) -> bool {
    let antialias = match &style.paint.fill_antialias.value {
        PropertyValue::Undefined | PropertyValue::Expression(_) => true,
        PropertyValue::Constant(antialias) => *antialias,
    };
    let suppressed_by_pattern =
        !style.paint.fill_pattern.value.is_undefined() && !style.paint.fill_outline_color.value.is_undefined();
    antialias && !suppressed_by_pattern
}
