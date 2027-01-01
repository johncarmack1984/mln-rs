use crate::layer::{SourceKind, StyleLayerType};
use crate::layers::hillshade_layer_properties::{HILLSHADE_PAINT_BY_NAME, HILLSHADE_PAINT_PROPERTIES};
use crate::property::LayerSchema;

/// The `hillshade` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hillshade;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "hillshade",
    SourceKind::RasterDem,
    true,
    &HILLSHADE_PAINT_PROPERTIES,
    &HILLSHADE_PAINT_BY_NAME,
    &[],
    &[]
);

impl Hillshade {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Hillshade {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }
}
