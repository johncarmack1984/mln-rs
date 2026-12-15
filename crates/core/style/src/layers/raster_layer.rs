use crate::layer::{LayerTypeInfo, NoProperties, SourceKind, StyleLayerType};
use crate::layers::raster_layer_properties::RasterPaintProperties;
use crate::property::stage::{PossiblyEvaluated, Transitionable};
use crate::types::LayerBlendType;

/// The `raster` layer type.
pub struct Raster;

impl StyleLayerType for Raster {
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("raster", SourceKind::Raster, true);

    type LayoutProperties = NoProperties;
    type PaintProperties = RasterPaintProperties<Transitionable>;
    type Extra = ();

    fn layer_blend(paint: &RasterPaintProperties<PossiblyEvaluated>) -> LayerBlendType {
        *paint.raster_layer_blend.uniform()
    }
}
