use crate::layer::{LayerTypeInfo, SourceKind, StyleLayerType};
use crate::layers::heatmap_layer_properties::{HeatmapLayoutProperties, HeatmapPaintProperties};
use crate::property::stage::{Transitionable, Unevaluated};

/// The `heatmap` layer type.
pub struct Heatmap;

impl StyleLayerType for Heatmap {
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("heatmap", SourceKind::Geometry, true);

    type LayoutProperties = HeatmapLayoutProperties<Unevaluated>;
    type PaintProperties = HeatmapPaintProperties<Transitionable>;
    type Extra = ();
}
