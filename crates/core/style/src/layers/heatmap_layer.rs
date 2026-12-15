use crate::layer::{LayerTypeInfo, NoProperties, SourceKind, StyleLayerType};
use crate::layers::heatmap_layer_properties::HeatmapPaintProperties;
use crate::property::stage::Transitionable;

/// The `heatmap` layer type.
pub struct Heatmap;

impl StyleLayerType for Heatmap {
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("heatmap", SourceKind::Geometry, true);

    type LayoutProperties = NoProperties;
    type PaintProperties = HeatmapPaintProperties<Transitionable>;
    type Extra = ();
}
