use crate::layer::{SourceKind, StyleLayerType};
use crate::layers::line_layer_properties::{
    LINE_LAYOUT_BY_NAME, LINE_LAYOUT_PROPERTIES, LINE_PAINT_BY_NAME, LINE_PAINT_PROPERTIES, LinePaint,
};
use crate::property::{EvaluatedProperties, LayerSchema};
use crate::types::LayerBlendType;

/// The `line` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Line;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "line",
    SourceKind::Geometry,
    true,
    &LINE_PAINT_PROPERTIES,
    &LINE_PAINT_BY_NAME,
    &LINE_LAYOUT_PROPERTIES,
    &LINE_LAYOUT_BY_NAME
)
.with_repaint_rows();

impl Line {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Line {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }

    fn layer_blend(&self, paint: &EvaluatedProperties) -> LayerBlendType {
        LinePaint::new(paint).line_layer_blend()
    }
}
