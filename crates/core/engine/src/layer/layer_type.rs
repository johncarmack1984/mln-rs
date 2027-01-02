//! A layer type as the engine holds it, whichever it is: the registry holds
//! each [`Layer`] as `Arc<dyn ErasedLayerType>` ([`entry`]), and a runtime
//! defined one as its `DynamicLayerType`.
//!
//! A layer's values for a frame are an [`EvaluatedLayer`], whichever its
//! type: its style, its paint properties evaluated by its type's schema,
//! and its layer type.

use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use mln_style::CrossfadeParameters;
use mln_style::collections::VecSet;
use mln_style::error::Error;
use mln_style::expression::Dependency;
use mln_style::layer::{LayerStyle, StyleLayerType, style_entry};
use mln_style::property::EvaluatedProperties;
use mln_style::wire::SharedLayer;
use mln_wire::{Reader, Wire, Writer, shared};
use smallvec::SmallVec;

use crate::layer::bucket::{ErasedBucket, Stored};
use crate::layer::bucket_parameters::BucketParameters;
use crate::layer::dynamic::DynamicLayerType;
use crate::layer::layout::{BuildCx, Layout, LayoutCx, LayoutParameters, layers_by_id};
use crate::layer::render_layer::{Layer, RenderLayer, boxed_render_layer};
use crate::layer::tile_input::input::Find;
use crate::layer::tile_layout::{Built, Resolved};
use crate::render::pass::Passes;
use crate::tile::TileLayers;
use crate::tile_store::contents::GeometryContents;

/// The values of a layer for a frame, whichever its type: its style, and
/// its paint properties evaluated by the schema of its style's type.
pub struct EvaluatedLayer {
    pub style: Arc<LayerStyle>,
    pub paint: EvaluatedProperties,
    /// The default for a type without cross-faded properties.
    pub crossfade: CrossfadeParameters,
    /// The passes the layer draws in.
    pub render_passes: Passes,
    /// The layer type whose layer has the values.
    pub(crate) layer_type: Arc<dyn ErasedLayerType>,
}

impl EvaluatedLayer {
    /// The values of the layer `style` of `layer_type`, before evaluation:
    /// each paint property's default.
    pub(crate) fn new(style: Arc<LayerStyle>, layer_type: Arc<dyn ErasedLayerType>) -> Self {
        let paint = EvaluatedProperties::defaults(&style.schema().paint);
        EvaluatedLayer::with_paint(style, paint, layer_type)
    }

    /// The values of the layer `style` of `layer_type` with its paint
    /// properties evaluated to `paint`, without a cross-fade or render
    /// passes.
    pub fn with_paint(
        style: Arc<LayerStyle>,
        paint: EvaluatedProperties,
        layer_type: Arc<dyn ErasedLayerType>,
    ) -> Self {
        EvaluatedLayer {
            style,
            paint,
            crossfade: CrossfadeParameters::default(),
            render_passes: Passes::EMPTY,
            layer_type,
        }
    }

    /// The layer type whose layer has the values.
    #[must_use]
    pub fn entry(&self) -> &dyn ErasedLayerType {
        &*self.layer_type
    }

    /// The layer's runtime-defined layer type, for a layer of one.
    #[must_use]
    pub fn dynamic_type(&self) -> Option<&DynamicLayerType> {
        self.layer_type.dynamic()
    }

    /// Bit i is set when the i-th data-driven paint property is the same for
    /// every feature.
    #[must_use]
    pub fn constants_mask(&self) -> u64 {
        self.paint.constants_mask(&self.style.schema().paint)
    }

    /// Whether `self` and `other` have the same constant vs. per-feature paint
    /// properties, including per-key constancy of map properties.
    #[must_use]
    pub fn has_same_constants(&self, other: &Self) -> bool {
        self.paint.has_same_constants(&self.style.schema().paint, &other.paint)
    }

    /// Whether a data-driven paint property interpolates per-feature values.
    #[must_use]
    pub fn has_feature_transition(&self) -> bool {
        self.paint.has_feature_transition(&self.style.schema().paint)
    }

    /// Whether `self` and `other` produce the same tile layout, so tile
    /// workers can keep using `self` without re-serializing `other`. A
    /// runtime-defined layer's handler may lay out with any of its paint
    /// values, so its layouts match only for the same values.
    #[must_use]
    pub fn same_for_layout(&self, other: &Self) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        if !Arc::ptr_eq(&self.style, &other.style) {
            return false;
        }
        match self.dynamic_type() {
            Some(_) => self.paint == other.paint,
            None => self.paint.same_for_layout(&self.style.schema().paint, &other.paint),
        }
    }

    /// The highest content elevation (in meters) known directly from the
    /// layer's evaluated constant paint properties for the current frame.
    #[must_use]
    pub fn evaluated_content_elevation(&self) -> f32 {
        self.style.evaluated_content_elevation(&self.paint)
    }

    /// The combined dependencies of the evaluated paint properties that still
    /// differ by feature.
    #[must_use]
    pub fn evaluated_dependencies(&self) -> Dependency {
        self.paint.dependencies()
    }

    /// Adds the global-state keys that the evaluated paint properties still
    /// read to `refs`.
    pub fn collect_evaluated_global_state_refs(&self, refs: &mut VecSet<String>) {
        self.paint.collect_global_state_refs(refs);
    }

    /// Adds the host-dependent expression function names that the evaluated
    /// paint properties still call to `refs`.
    pub fn collect_evaluated_host_function_refs(&self, refs: &mut VecSet<String>) {
        self.paint.collect_host_function_refs(refs);
    }

    /// Writes the values for [`read`](Self::read).
    pub(crate) fn write(&self, w: &mut Writer<'_>) {
        shared::write::<SharedLayer>(&self.style, w);
        self.paint.write(w);
        self.crossfade.write(w);
        self.render_passes.write(w);
    }

    /// Reads the values that [`write`](Self::write) wrote for a layer of
    /// `layer_type`. Fails for values of another type's layer, or whose
    /// paint properties don't match its type's.
    pub(crate) fn read(layer_type: Arc<dyn ErasedLayerType>, r: &mut Reader<'_>) -> Option<Self> {
        let style = shared::read::<SharedLayer>(r)?;
        if !style.schema().same_schema(layer_type.style().schema()) {
            return r.fail("the evaluated values of a layer of another type");
        }
        let paint = EvaluatedProperties::read(r)?;
        if !paint.matches_schema(&style.schema().paint) {
            return r.fail("evaluated paint properties of another schema than their layer's");
        }
        Some(EvaluatedLayer { style, paint, crossfade: Wire::read(r)?, render_passes: Wire::read(r)?, layer_type })
    }
}

#[cfg(test)]
impl EvaluatedLayer {
    /// [`new`](Self::new), of the layer type of `style` that the tests
    /// register.
    pub(crate) fn registered(style: Arc<LayerStyle>) -> Self {
        let layer_type = crate::tests::registry().layer_type(style.type_name()).expect("a layer type of the registry");
        Self::new(style, layer_type)
    }
}

impl std::fmt::Debug for EvaluatedLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvaluatedLayer")
            .field("type", &self.style.type_name())
            .field("id", &self.style.id)
            .field("render_passes", &self.render_passes)
            .finish_non_exhaustive()
    }
}

/// A layer type that the renderer draws, whichever it is.
pub trait ErasedLayerType: Send + Sync + 'static {
    /// The type's style half.
    fn style(&self) -> Arc<dyn StyleLayerType>;

    /// See [`Layer::FADES_TILES`].
    fn fades_tiles(&self) -> bool;

    /// See [`Layer::PLACES`].
    fn places(&self) -> bool;

    /// Whether the type draws its source geometry at its vertex heights.
    fn draws_heights(&self) -> bool {
        false
    }

    /// [`Layer::tile_fade`] of `layer`; zero for a layer of another type.
    fn tile_fade(&self, layer: &EvaluatedLayer) -> Duration;

    /// The render layer that draws the layer `style`, or `None` if `style`
    /// is another type's.
    fn create_render_layer(&self, style: &Arc<LayerStyle>) -> Option<Box<dyn RenderLayer>>;

    /// [`Layout::needs_resources`] of the type's layout; false for a layer
    /// of another type or a type that doesn't lay out.
    fn needs_resources(&self, group: &[Arc<EvaluatedLayer>]) -> bool;

    /// The type's layout of `group`, layers of the same layout on a layer
    /// of the tile, with the dependencies it records in `parameters`;
    /// `None` for a type that doesn't lay out. Fails for a layer of another
    /// type.
    fn create_layout(
        &self,
        group: &[Arc<EvaluatedLayer>],
        parameters: LayoutParameters<'_>,
    ) -> Result<Option<Box<dyn ErasedLayout>>, Error>;

    /// [`Layer::query_radius`] of the bucket that `contents` laid out
    /// for `layer`; 0 where they laid out none of the type's.
    fn query_radius(&self, contents: &GeometryContents, layer: &EvaluatedLayer) -> f32;

    /// Reads a bucket of the type, which [`ErasedBucket::write_wire`] wrote.
    fn read_bucket(&self, r: &mut Reader<'_>) -> Option<Box<dyn ErasedBucket>>;

    /// This layer type if it is a runtime-defined dynamic layer type.
    fn dynamic(&self) -> Option<&DynamicLayerType> {
        None
    }
}

/// The [`ErasedLayerType`] of `L`, which [`entry`] returns, with its style
/// half.
struct LayerEntry<L> {
    style: Arc<dyn StyleLayerType>,
    layer: PhantomData<fn() -> L>,
}

impl<L: Layer> LayerEntry<L> {
    /// Whether `style` is a layer of the type.
    fn is_of(&self, style: &LayerStyle) -> bool {
        style.schema().same_schema(self.style.schema())
    }

    /// Whether each layer of `group` is of the type.
    fn is_group(&self, group: &[Arc<EvaluatedLayer>]) -> bool {
        group.iter().all(|layer| self.is_of(&layer.style))
    }
}

impl<L: Layer> ErasedLayerType for LayerEntry<L> {
    fn style(&self) -> Arc<dyn StyleLayerType> {
        Arc::clone(&self.style)
    }

    fn fades_tiles(&self) -> bool {
        L::FADES_TILES
    }

    fn places(&self) -> bool {
        L::PLACES
    }

    fn draws_heights(&self) -> bool {
        L::DRAWS_HEIGHTS
    }

    fn tile_fade(&self, layer: &EvaluatedLayer) -> Duration {
        if self.is_of(&layer.style) { L::tile_fade(layer) } else { Duration::ZERO }
    }

    fn create_render_layer(&self, style: &Arc<LayerStyle>) -> Option<Box<dyn RenderLayer>> {
        self.is_of(style).then(|| boxed_render_layer::<L>(Arc::clone(style)))
    }

    fn needs_resources(&self, group: &[Arc<EvaluatedLayer>]) -> bool {
        self.is_group(group) && L::Input::needs_resources(group)
    }

    fn create_layout(
        &self,
        group: &[Arc<EvaluatedLayer>],
        parameters: LayoutParameters<'_>,
    ) -> Result<Option<Box<dyn ErasedLayout>>, Error> {
        if let Some(layer) = group.iter().find(|layer| !self.is_of(&layer.style)) {
            return Err(Error::failed(format!(
                "a {} layer in a group of {} layers",
                layer.style.type_name(),
                self.style.name()
            )));
        }
        L::Input::create_layout(group, parameters)
    }

    fn query_radius(&self, contents: &GeometryContents, layer: &EvaluatedLayer) -> f32 {
        if !self.is_of(&layer.style) {
            return 0.0;
        }
        L::Input::laid(contents, &layer.style.id).map_or(0.0, |data| L::query_radius(data, layer))
    }

    fn read_bucket(&self, r: &mut Reader<'_>) -> Option<Box<dyn ErasedBucket>> {
        L::Input::read_bucket(r)
    }
}

/// [`Layout::needs_resources`] of `L` for `group`.
pub(crate) fn needs_resources<L: Layout>(group: &[Arc<EvaluatedLayer>]) -> bool {
    L::needs_resources(group)
}

/// The layout `L` of `group`, layers of the same layout on a layer of the
/// tile, with the dependencies it records in `parameters`.
pub(crate) fn create_layout<L: Layout>(
    group: &[Arc<EvaluatedLayer>],
    parameters: LayoutParameters<'_>,
) -> Result<Box<dyn ErasedLayout>, Error> {
    debug_assert!(!group.is_empty());
    let needs_resources = L::needs_resources(group);
    let layout = L::new(&mut LayoutCx { layers: group, parameters })?;
    Ok(Box::new(TypedLayout::<L> { layout, layers: group.iter().cloned().collect(), needs_resources }))
}

/// A layout, whichever its layer type.
pub trait ErasedLayout: Send {
    /// [`Layout::needs_resources`] of the layout's group: whether its
    /// bucket waits for the glyphs and images it asked for.
    fn needs_resources(&self) -> bool;

    /// Makes the bucket ([`Layout::build`]) of the tile `parameters`
    /// describe, whose layers are `tile_layers`, and, if there is one, adds
    /// it to `built` for each of its layers that has none yet. `resolved` is
    /// what the dependencies resolved to, for a layout that waited for them.
    fn build(
        self: Box<Self>,
        resolved: Option<&Resolved>,
        tile_layers: &TileLayers<'_>,
        built: &mut Built,
        parameters: &BucketParameters,
        available_images: &VecSet<String>,
        first_load: bool,
    ) -> Result<(), Error>;
}

/// A layout with the group it lays out.
struct TypedLayout<L> {
    layout: L,
    // Inline for small groups, since a tile's layout copies each of its groups.
    layers: SmallVec<[Arc<EvaluatedLayer>; 4]>,
    needs_resources: bool,
}

impl<L: Layout> ErasedLayout for TypedLayout<L> {
    fn needs_resources(&self) -> bool {
        self.needs_resources
    }

    fn build(
        self: Box<Self>,
        resolved: Option<&Resolved>,
        tile_layers: &TileLayers<'_>,
        built: &mut Built,
        parameters: &BucketParameters,
        _available_images: &VecSet<String>,
        first_load: bool,
    ) -> Result<(), Error> {
        let TypedLayout { layout, layers, .. } = *self;
        let mut cx = BuildCx {
            layers: &layers,
            parameters,
            first_load,
            tile_layers,
            resolved,
            feature_index: &mut built.feature_index,
            image_dependencies: &mut built.image_dependencies,
        };
        let Some(bucket) = layout.build(&mut cx)? else {
            return Ok(());
        };
        built.buckets.add(Box::new(Stored::new(bucket)), layers_by_id(&layers));
        Ok(())
    }
}

/// The layer type `L` as a value.
pub(crate) fn entry<L: Layer>() -> Arc<dyn ErasedLayerType> {
    Arc::new(LayerEntry::<L> { style: style_entry::<L::Style>(), layer: PhantomData })
}

#[cfg(test)]
mod tests {
    use mln_style::TransitionParameters;
    use mln_style::color::Color;
    use mln_style::layer::dynamic::{DynamicDefault, DynamicLayerDesc, DynamicPropertyDesc, DynamicStyleLayerType};
    use mln_style::layer::{LayerTypeInfo, PropertyScope, SourceKind};
    use mln_style::layers::circle_layer_properties::paint_slots;
    use mln_style::layers::{Background, Circle};
    use mln_style::property::EvalProp;

    use super::*;
    use crate::tests::types::layers::{TestBackground, TestFeatures};

    fn background() -> Arc<EvaluatedLayer> {
        let style = Arc::new(LayerStyle::new(style_entry::<Background>(), "background".to_owned(), String::new()));
        Arc::new(EvaluatedLayer::new(style, entry::<TestBackground>()))
    }

    #[test]
    fn a_type_reads_no_other_types_values() {
        let layer = background();
        let circles = entry::<TestFeatures<Circle>>();
        assert!(!circles.needs_resources(std::slice::from_ref(&layer)));
        assert!(circles.create_render_layer(&layer.style).is_none());
    }

    /// A runtime-defined type named `circle`, whose layers' slots hold other
    /// properties than the built-in type's.
    fn another_circle_type() -> DynamicStyleLayerType {
        DynamicStyleLayerType::new(DynamicLayerDesc {
            info: LayerTypeInfo::borrowed("circle", SourceKind::Geometry, true),
            properties: vec![DynamicPropertyDesc {
                name: "circle-radius".into(),
                scope: PropertyScope::Paint,
                data_driven: true,
                default: DynamicDefault::Float(5.0),
                attribute: None,
                paint_lays_out: false,
                resource: None,
                transitions: true,
            }],
            reports_content_elevation: false,
        })
        .expect("a valid type")
    }

    #[test]
    fn a_type_that_only_shares_a_name_gets_neither_the_others_layers_nor_its_restyles() {
        let circles = entry::<TestFeatures<Circle>>();
        let foreign =
            Arc::new(LayerStyle::new(Arc::new(another_circle_type()), "dots".to_owned(), "source".to_owned()));
        assert_eq!(foreign.type_name(), circles.style().name());

        let evaluated = [Arc::new(EvaluatedLayer::new(Arc::clone(&foreign), Arc::clone(&circles)))];
        assert!(circles.create_render_layer(&foreign).is_none());
        assert!(!circles.needs_resources(&evaluated));
        assert_eq!(circles.tile_fade(&evaluated[0]), Duration::ZERO);

        let own = Arc::new(LayerStyle::new(circles.style(), "dots".to_owned(), "source".to_owned()));
        let mut drawn = circles.create_render_layer(&own).expect("a layer of the type");
        drawn.restyle(&TransitionParameters::default(), &foreign);
        assert!(Arc::ptr_eq(&drawn.base().style, &own));
    }

    #[test]
    fn a_type_reads_no_values_that_its_schema_lacks() {
        let style = Arc::new(LayerStyle::new(style_entry::<Circle>(), "dots".to_owned(), "source".to_owned()));
        let mut layer = EvaluatedLayer::registered(style);
        let registry = crate::tests::registry();
        let read = |layer: &EvaluatedLayer| {
            let mut writer = Writer::new();
            layer.write(&mut writer);
            let bytes = writer.finish().expect("the values encode");
            let mut context: &mln_style::StyleRegistry = registry.style();
            let mut reader = Reader::new(&bytes).with_context(&mut context);
            EvaluatedLayer::read(Arc::clone(&layer.layer_type), &mut reader).is_some()
        };
        assert!(read(&layer));

        *layer.paint.get_mut(paint_slots::CIRCLE_RADIUS).expect("the slot") = EvalProp::constant(Color::black());
        assert!(!read(&layer));
    }
}
