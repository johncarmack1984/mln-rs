use crate::layer::{LayerTypeInfo, SourceKind, StyleLayerType};
use crate::layers::circle_layer_properties::{CircleLayoutProperties, CirclePaintProperties};
use crate::property::stage::{Transitionable, Unevaluated};

/// The `circle` layer type.
pub struct Circle;

impl StyleLayerType for Circle {
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("circle", SourceKind::Geometry, true);

    type LayoutProperties = CircleLayoutProperties<Unevaluated>;
    type PaintProperties = CirclePaintProperties<Transitionable>;
    type Extra = ();
}
