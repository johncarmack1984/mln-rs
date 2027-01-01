use crate::layer::{SourceKind, StyleLayerType};
use crate::layers::background_layer_properties::{BACKGROUND_PAINT_BY_NAME, BACKGROUND_PAINT_PROPERTIES};
use crate::property::LayerSchema;

/// The `background` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Background;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "background",
    SourceKind::None,
    true,
    &BACKGROUND_PAINT_PROPERTIES,
    &BACKGROUND_PAINT_BY_NAME,
    &[],
    &[]
);

impl Background {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for Background {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }
}
