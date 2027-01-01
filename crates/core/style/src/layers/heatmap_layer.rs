use crate::layer::{SourceKind, StyleLayerType};
use crate::layers::heatmap_layer_properties::{
    HEATMAP_LAYOUT_BY_NAME, HEATMAP_LAYOUT_PROPERTIES, HEATMAP_PAINT_BY_NAME, HEATMAP_PAINT_PROPERTIES,
};
use crate::property::LayerSchema;

/// The `heatmap` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Heatmap;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "heatmap",
    SourceKind::Geometry,
    true,
    &HEATMAP_PAINT_PROPERTIES,
    &HEATMAP_PAINT_BY_NAME,
    &HEATMAP_LAYOUT_PROPERTIES,
    &HEATMAP_LAYOUT_BY_NAME
)
.with_repaint_rows();

impl Heatmap {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Heatmap {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }
}
