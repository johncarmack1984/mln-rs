use crate::layer::{SourceKind, StyleLayerType};
use crate::layers::raster_layer_properties::{RASTER_PAINT_BY_NAME, RASTER_PAINT_PROPERTIES, RasterPaint};
use crate::property::{EvaluatedProperties, LayerSchema};
use crate::types::LayerBlendType;

/// The `raster` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Raster;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "raster",
    SourceKind::Raster,
    true,
    &RASTER_PAINT_PROPERTIES,
    &RASTER_PAINT_BY_NAME,
    &[],
    &[]
);

impl Raster {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Raster {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }

    fn layer_blend(&self, paint: &EvaluatedProperties) -> LayerBlendType {
        RasterPaint::new(paint).raster_layer_blend()
    }
}
