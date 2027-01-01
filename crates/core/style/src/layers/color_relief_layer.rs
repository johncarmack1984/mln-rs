use crate::layer::{SourceKind, StyleLayerType};
use crate::layers::color_relief_layer_properties::{COLOR_RELIEF_PAINT_BY_NAME, COLOR_RELIEF_PAINT_PROPERTIES};
use crate::property::LayerSchema;

/// The `color-relief` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct ColorRelief;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "color-relief",
    SourceKind::RasterDem,
    true,
    &COLOR_RELIEF_PAINT_PROPERTIES,
    &COLOR_RELIEF_PAINT_BY_NAME,
    &[],
    &[]
);

impl ColorRelief {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for ColorRelief {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }
}
