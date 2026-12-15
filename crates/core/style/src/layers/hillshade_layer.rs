use crate::layer::{LayerTypeInfo, NoProperties, SourceKind, StyleLayerType};
use crate::layers::hillshade_layer_properties::HillshadePaintProperties;
use crate::property::stage::Transitionable;

/// The `hillshade` layer type.
pub struct Hillshade;

impl StyleLayerType for Hillshade {
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("hillshade", SourceKind::RasterDem, true);

    type LayoutProperties = NoProperties;
    type PaintProperties = HillshadePaintProperties<Transitionable>;
    type Extra = ();
}
