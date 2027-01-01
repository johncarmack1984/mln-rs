use crate::layer::{SourceKind, StyleLayerType};
use crate::layers::circle_layer_properties::{
    CIRCLE_LAYOUT_BY_NAME, CIRCLE_LAYOUT_PROPERTIES, CIRCLE_PAINT_BY_NAME, CIRCLE_PAINT_PROPERTIES,
};
use crate::property::LayerSchema;

/// The `circle` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Circle;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "circle",
    SourceKind::Geometry,
    true,
    &CIRCLE_PAINT_PROPERTIES,
    &CIRCLE_PAINT_BY_NAME,
    &CIRCLE_LAYOUT_PROPERTIES,
    &CIRCLE_LAYOUT_BY_NAME
)
.with_repaint_rows();

impl Circle {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Circle {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }
}
