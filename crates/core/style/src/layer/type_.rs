//! Layer types as values.
//!
//! A layer type is a marker type that implements [`StyleLayerType`], or a
//! runtime-named [`DynamicStyleLayerType`](crate::layer::dynamic::DynamicStyleLayerType).
//! Each layer of the type holds a [`LayerStyle<T>`], shared as an
//! `Arc<dyn ErasedLayerStyle>`, and a [`StyleRegistry`](crate::StyleRegistry)
//! holds the types as `Arc<dyn ErasedStyleLayerType>`, by name. An erased
//! value gets back to its type only through [`LayerStyle::recover`] and
//! [`LayerStyle::recover_ref`].

use std::any::Any;
use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::Arc;

use mln_wire::{Reader, Wire, Writer};

use crate::collections::VecSet;
use crate::conversion::Convertible;
use crate::expression::{Dependency, Expr, Functions};
use crate::feature::ValueObject;
use crate::filter::Filter;
use crate::layer::{FontStack, PropertyScope};
use crate::member::Members;
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::table::{self, OwnerSlot, Properties, SetPropertyError, SetTable, StyleProperty, StyleValueField};
use crate::property::transition::{PropertyTransition, TransitionParameters};
use crate::property::value::PropertyValue;
use crate::types::{LayerBlendType, VisibilityType};
use crate::wire::optional_expression;

/// Where a layer type's layers get their data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// No source: the layer draws without one.
    None,
    /// Vector or GeoJSON tiles, laid out into buckets.
    Geometry,
    Raster,
    RasterDem,
    /// A source of any type, whose tiles the layer gets without their data:
    /// a layer type's kind, never a source type's.
    Any,
}

/// What the engine needs to know about a layer type besides its properties.
/// The name identifies the type: two registries that agree on a name agree
/// on the type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerTypeInfo {
    /// The layer type as style JSON names it.
    pub name: Cow<'static, str>,
    pub source: SourceKind,
    /// Whether style JSON can create a layer of the type.
    pub from_json: bool,
}

impl LayerTypeInfo {
    /// Creates a `LayerTypeInfo` with a static name (usable in `const`).
    #[must_use]
    pub const fn borrowed(name: &'static str, source: SourceKind, from_json: bool) -> Self {
        LayerTypeInfo { name: Cow::Borrowed(name), source, from_json }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// A set of layout properties as the style sets them, or [`NoProperties`].
pub trait LayoutSet: Clone + Default + PartialEq + std::fmt::Debug + Wire + Send + Sync + 'static {
    /// The set's properties.
    const TABLE: SetTable;

    /// The field of the property in `slot` of [`TABLE`](Self::TABLE).
    fn field(&self, slot: usize) -> Option<&dyn StyleValueField>;

    /// The field of the property in `slot` of [`TABLE`](Self::TABLE), to
    /// change.
    fn field_mut(&mut self, slot: usize) -> Option<&mut dyn StyleValueField>;

    /// The combined dependencies of the expressions.
    fn dependencies(&self) -> Dependency;

    fn collect_global_state_refs(&self, refs: &mut VecSet<String>);

    fn collect_host_function_refs(&self, refs: &mut VecSet<String>);
}

/// A set of paint properties as the style sets them, or [`NoProperties`].
pub trait PaintSet: Clone + Default + PartialEq + std::fmt::Debug + Wire + Send + Sync + 'static {
    /// The set's properties.
    const TABLE: SetTable;

    /// The field and transition options of the property in `slot` of
    /// [`TABLE`](Self::TABLE).
    fn field(&self, slot: usize) -> Option<(&dyn StyleValueField, &PropertyTransition)>;

    /// The field and transition options of the property in `slot` of
    /// [`TABLE`](Self::TABLE), to change.
    fn field_mut(&mut self, slot: usize) -> Option<(&mut dyn StyleValueField, &mut PropertyTransition)>;

    /// The set evaluated for a frame: a value per property, which for a
    /// data-driven one can still differ by feature.
    type PossiblyEvaluated: Clone + Default + PartialEq + std::fmt::Debug + Wire + Send + Sync + 'static;

    /// The set's values in transition from earlier values, which evaluate
    /// to [`PossiblyEvaluated`](Self::PossiblyEvaluated) for a frame.
    type Transitioning: Clone + Default + std::fmt::Debug + Send + Sync + 'static;

    /// The set's values, with nothing to transition from.
    fn untransitioned(&self) -> Self::Transitioning;

    /// The set's values, in transition from `prior`.
    fn transitioned(&self, parameters: &TransitionParameters, prior: Self::Transitioning) -> Self::Transitioning;

    /// Evaluates `transitioning` for a frame, copying from `previous`, the
    /// last frame's, each value that can't have changed.
    fn evaluate_with_previous(
        transitioning: &mut Self::Transitioning,
        parameters: &PropertyEvaluationParameters,
        previous: &Self::PossiblyEvaluated,
    ) -> Self::PossiblyEvaluated;

    /// Whether a value of `transitioning` is still in transition.
    fn has_transition(transitioning: &Self::Transitioning) -> bool;

    /// The combined dependencies of the values of `transitioning`.
    fn dependencies(transitioning: &Self::Transitioning) -> Dependency;

    /// The combined dependencies of the values in `evaluated` that still
    /// differ by feature.
    fn evaluated_dependencies(evaluated: &Self::PossiblyEvaluated) -> Dependency;

    /// Bit i is set when the i-th data-driven property of `evaluated` is
    /// the same for every feature.
    fn constants_mask(evaluated: &Self::PossiblyEvaluated) -> u64;

    /// Whether each property, including individual map entries, has the same row layout.
    fn has_same_constants(a: &Self::PossiblyEvaluated, b: &Self::PossiblyEvaluated) -> bool {
        Self::constants_mask(a) == Self::constants_mask(b)
    }

    /// Whether any field currently interpolates per-feature values.
    fn has_feature_transition(_evaluated: &Self::PossiblyEvaluated) -> bool {
        false
    }

    /// Whether `a` and `b`, evaluated from the same layer style, produce the
    /// same tile layout.
    fn same_for_layout(a: &Self::PossiblyEvaluated, b: &Self::PossiblyEvaluated) -> bool {
        Self::constants_mask(a) == Self::constants_mask(b)
            && !Self::has_feature_transition(a)
            && !Self::has_feature_transition(b)
    }

    /// Adds the global-state keys that the values in `evaluated` still read
    /// to `refs`.
    fn collect_evaluated_global_state_refs(evaluated: &Self::PossiblyEvaluated, refs: &mut VecSet<String>);

    /// Adds the host-dependent expression function names that the values in
    /// `evaluated` still call to `refs`.
    fn collect_evaluated_host_function_refs(evaluated: &Self::PossiblyEvaluated, refs: &mut VecSet<String>);
}

/// The property set of a layer type that has no properties of a scope.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoProperties;

impl Wire for NoProperties {
    fn write(&self, _w: &mut Writer<'_>) {}

    fn read(_r: &mut Reader<'_>) -> Option<Self> {
        Some(NoProperties)
    }
}

impl LayoutSet for NoProperties {
    const TABLE: SetTable = SetTable::EMPTY;

    fn field(&self, _slot: usize) -> Option<&dyn StyleValueField> {
        None
    }

    fn field_mut(&mut self, _slot: usize) -> Option<&mut dyn StyleValueField> {
        None
    }

    fn dependencies(&self) -> Dependency {
        Dependency::NONE
    }

    fn collect_global_state_refs(&self, _refs: &mut VecSet<String>) {}

    fn collect_host_function_refs(&self, _refs: &mut VecSet<String>) {}
}

impl PaintSet for NoProperties {
    const TABLE: SetTable = SetTable::EMPTY;

    fn field(&self, _slot: usize) -> Option<(&dyn StyleValueField, &PropertyTransition)> {
        None
    }

    fn field_mut(&mut self, _slot: usize) -> Option<(&mut dyn StyleValueField, &mut PropertyTransition)> {
        None
    }

    type PossiblyEvaluated = NoProperties;
    type Transitioning = NoProperties;

    fn untransitioned(&self) -> NoProperties {
        NoProperties
    }

    fn transitioned(&self, _parameters: &TransitionParameters, _prior: NoProperties) -> NoProperties {
        NoProperties
    }

    fn evaluate_with_previous(
        _transitioning: &mut NoProperties,
        _parameters: &PropertyEvaluationParameters,
        _previous: &NoProperties,
    ) -> NoProperties {
        NoProperties
    }

    fn has_transition(_transitioning: &NoProperties) -> bool {
        false
    }

    fn dependencies(_transitioning: &NoProperties) -> Dependency {
        Dependency::NONE
    }

    fn evaluated_dependencies(_evaluated: &NoProperties) -> Dependency {
        Dependency::NONE
    }

    fn constants_mask(_evaluated: &NoProperties) -> u64 {
        0
    }

    fn collect_evaluated_global_state_refs(_evaluated: &NoProperties, _refs: &mut VecSet<String>) {}

    fn collect_evaluated_host_function_refs(_evaluated: &NoProperties, _refs: &mut VecSet<String>) {}
}

/// A layer type: what its layers hold and how they differ.
pub trait StyleLayerType: Sized + Send + Sync + 'static {
    const INFO: LayerTypeInfo;

    /// Whether buckets can rebuild data-driven paint from indexed features.
    const REPAINT_ROWS: bool = false;

    /// Whether the type's filters may read the camera
    /// ([`Filter::reads_camera`](crate::filter::Filter::reads_camera)): its
    /// layers evaluate that part of the filter where they place each
    /// symbol, as the camera moves.
    const FILTER_READS_CAMERA: bool = false;

    type LayoutProperties: LayoutSet;
    type PaintProperties: PaintSet;

    /// The paint input for transitions. Section overrides depend on the layout
    /// and must apply to each endpoint before constant folding.
    fn paint_for_evaluation(style: &LayerStyle<Self>) -> Cow<'_, Self::PaintProperties> {
        Cow::Borrowed(&style.paint)
    }

    /// Data of a layer that isn't a property.
    type Extra: Clone + Default + Send + Sync + 'static;

    fn populate_font_stack(_style: &LayerStyle<Self>, _out: &mut VecSet<FontStack>) {}

    /// Collects non-fatal style parse warnings for `style`, without
    /// constructing derived collections.
    fn validate(_style: &LayerStyle<Self>, _warnings: &mut Vec<String>) {}

    /// Whether a section of a formatted value of `style` overrides the
    /// `overridable` paint properties.
    fn has_section_overrides(_style: &LayerStyle<Self>) -> bool {
        false
    }

    /// Whether going from `a` to `b` changes a paint property that the
    /// type's buckets are laid out with, besides the data-driven values
    /// that the property table says they are.
    fn paint_lays_out(_a: &LayerStyle<Self>, _b: &LayerStyle<Self>) -> bool {
        false
    }

    /// The global-state keys of the paint properties that the type's buckets
    /// are laid out with, as [`paint_lays_out`](Self::paint_lays_out) counts
    /// them: a change of one of their values lays the layer out again.
    fn paint_layout_global_state_refs(_style: &LayerStyle<Self>) -> Option<&VecSet<String>> {
        None
    }

    /// The host-dependent function names of the paint properties that the
    /// type's buckets are laid out with, as [`paint_lays_out`](Self::paint_lays_out)
    /// counts them: invalidating one of them lays the layer out again.
    fn paint_layout_host_function_refs(_style: &LayerStyle<Self>) -> Option<&VecSet<String>> {
        None
    }

    /// The property that raises the layer's content above the ground, in
    /// meters, if the type has one, such as the height of extrusions. Tile
    /// covers keep the tiles whose raised content stands in view.
    fn content_elevation(_style: &LayerStyle<Self>) -> Option<&PropertyValue<f32>> {
        None
    }

    /// The highest content elevation (in meters) known directly from the
    /// layer's evaluated constant paint properties for the current frame.
    fn evaluated_content_elevation(_paint: &<Self::PaintProperties as PaintSet>::PossiblyEvaluated) -> f32 {
        0.0
    }

    /// The property that names the collision groups the layer is in, if the
    /// type has one, such as a symbol layer's
    /// `org.maplibre.mlnrs:symbol-collision-groups`. What the layer places
    /// collides with that of the layers that share a group with it, itself
    /// among them, and with no others'; in no group (`[]`), with nothing.
    ///
    /// A layer that omits the property is in `"default"`, shared across all
    /// sources or per source without the map's cross-source collisions.
    fn collision_groups(_style: &LayerStyle<Self>) -> Option<&PropertyValue<Vec<String>>> {
        None
    }

    /// How a layer of the type with the paint values `paint` composites
    /// onto what is drawn beneath it: its `*-layer-blend`, or `normal` for a
    /// type without one.
    fn layer_blend(_paint: &<Self::PaintProperties as PaintSet>::PossiblyEvaluated) -> LayerBlendType {
        LayerBlendType::Normal
    }
}

/// The members every layer has.
#[derive(Clone, Debug, mln_wire::Wire)]
pub struct LayerBase {
    // Backs an expression-valued "visibility" layout value; the evaluated
    // result is kept in `visibility` and re-evaluated by the style whenever
    // the global state changes.
    #[wire(with = "optional_expression")]
    pub(crate) visibility_expression: Option<Arc<Expr>>,

    pub id: String,
    pub source: String,
    pub source_layer: String,
    pub filter: Filter,
    pub min_zoom: f64,
    pub max_zoom: f64,
    pub visibility: VisibilityType,
    /// The layer's extension members, which tile workers don't get.
    #[wire(skip)]
    pub(crate) members: Members,
}

impl LayerBase {
    #[must_use]
    pub fn new(layer_id: String, source_id: String) -> Self {
        LayerBase {
            visibility_expression: None,
            id: layer_id,
            source: source_id,
            source_layer: String::new(),
            filter: Filter::default(),
            min_zoom: f64::NEG_INFINITY,
            max_zoom: f64::INFINITY,
            visibility: VisibilityType::Visible,
            members: Members::default(),
        }
    }

    /// The layer's extension members.
    #[must_use]
    pub fn members(&self) -> &Members {
        &self.members
    }

    pub(crate) fn filter_dependencies(&self) -> Dependency {
        match &self.filter.expression {
            Some(expression) => expression.dependencies(),
            None => Dependency::NONE,
        }
    }

    pub(crate) fn collect_filter_global_state_refs(&self, refs: &mut VecSet<String>) {
        if let Some(expression) = &self.filter.expression {
            crate::expression::collect_global_state_refs(expression.as_ref(), refs);
        }
    }

    pub(crate) fn collect_filter_host_function_refs(&self, refs: &mut VecSet<String>) {
        if let Some(expression) = &self.filter.expression {
            crate::expression::collect_host_function_refs(expression.as_ref(), refs);
        }
    }
}

/// The style data of a layer of the type `T`: the members every layer has,
/// and its type's properties.
#[derive(mln_wire::Wire)]
#[wire(bound = "")]
pub struct LayerStyle<T: StyleLayerType> {
    pub(crate) base: LayerBase,
    pub layout: T::LayoutProperties,
    pub paint: T::PaintProperties,
    /// The type's data that isn't a property, which tile workers don't get.
    #[wire(skip)]
    pub extra: T::Extra,
}

// Written out: `derive(Clone)` would require `T: Clone` of the marker type.
impl<T: StyleLayerType> Clone for LayerStyle<T> {
    fn clone(&self) -> Self {
        LayerStyle {
            base: self.base.clone(),
            layout: self.layout.clone(),
            paint: self.paint.clone(),
            extra: self.extra.clone(),
        }
    }
}

impl<T: StyleLayerType> std::fmt::Debug for LayerStyle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerStyle")
            .field("type", &T::INFO.name)
            .field("base", &self.base)
            .field("layout", &self.layout)
            .field("paint", &self.paint)
            .finish_non_exhaustive()
    }
}

impl<T: StyleLayerType> LayerStyle<T> {
    pub(crate) fn slot(style: &mut Arc<dyn ErasedLayerStyle>) -> impl OwnerSlot<Self> {
        ErasedSlot::<T>(style, PhantomData)
    }

    /// A layer named `layer_id` of the source `source_id`, with every
    /// property undefined.
    #[must_use]
    pub fn new(layer_id: String, source_id: String) -> Self {
        LayerStyle {
            base: LayerBase::new(layer_id, source_id),
            layout: T::LayoutProperties::default(),
            paint: T::PaintProperties::default(),
            extra: T::Extra::default(),
        }
    }

    /// `style` as a `T` layer's, or `None` for another type's. The result
    /// shares `style`'s allocation.
    #[must_use]
    pub fn recover(style: &Arc<dyn ErasedLayerStyle>) -> Option<Arc<Self>> {
        let any: Arc<dyn Any + Send + Sync> = Arc::<dyn ErasedLayerStyle>::clone(style);
        any.downcast().ok()
    }

    /// `style` as a `T` layer's, or `None` for another type's.
    #[must_use]
    pub fn recover_ref(style: &dyn ErasedLayerStyle) -> Option<&Self> {
        let any: &dyn Any = style;
        any.downcast_ref()
    }
}

impl<T: StyleLayerType> std::ops::Deref for LayerStyle<T> {
    type Target = LayerBase;
    fn deref(&self) -> &LayerBase {
        &self.base
    }
}

impl<T: StyleLayerType> std::ops::DerefMut for LayerStyle<T> {
    fn deref_mut(&mut self) -> &mut LayerBase {
        &mut self.base
    }
}

impl<T: StyleLayerType> Properties for LayerStyle<T> {
    type Paint = T::PaintProperties;
    type Layout = T::LayoutProperties;

    fn paint(&self) -> &Self::Paint {
        &self.paint
    }

    fn paint_mut(&mut self) -> &mut Self::Paint {
        &mut self.paint
    }

    fn layout(&self) -> Option<&Self::Layout> {
        Some(&self.layout)
    }

    fn layout_mut(&mut self) -> Option<&mut Self::Layout> {
        Some(&mut self.layout)
    }
}

/// A layer's style data, whichever its type.
pub trait ErasedLayerStyle: Any + Send + Sync {
    fn base(&self) -> &LayerBase;

    fn info(&self) -> LayerTypeInfo;

    /// The layer type's style JSON name.
    fn type_name(&self) -> &str;

    /// Whether going from `self` to `other` changes what the layer's tiles
    /// lay out. True when `other` is another type's.
    fn layout_difference(&self, other: &dyn ErasedLayerStyle) -> bool;

    /// Whether a tile can update paint without rebuilding its geometry.
    fn repaints_rows(&self) -> bool {
        false
    }

    /// Whether going from `self` to `other` lays the layer's tiles out
    /// again: [`layout_difference`](Self::layout_difference), but for
    /// data-driven values that the tiles' buckets write anew without a
    /// layout.
    fn relayout_difference(&self, other: &dyn ErasedLayerStyle) -> bool {
        self.layout_difference(other)
    }

    /// The dependencies of what affects tile layout: the filter and the
    /// layout properties.
    fn layout_dependencies(&self) -> Dependency;

    /// Adds the global-state keys read by what affects tile layout, as
    /// [`layout_dependencies`](Self::layout_dependencies) counts it,
    /// to `refs`.
    fn collect_layout_global_state_refs(&self, refs: &mut VecSet<String>);

    /// Adds the host-dependent expression function names called by what
    /// affects tile layout, as [`layout_dependencies`](Self::layout_dependencies)
    /// counts it, to `refs`.
    fn collect_layout_host_function_refs(&self, _refs: &mut VecSet<String>) {}

    fn populate_font_stack(&self, out: &mut VecSet<FontStack>);

    /// Collects non-fatal style parse warnings for this layer.
    fn validate(&self, _warnings: &mut Vec<String>) {}

    /// Adds the URLs of the files that the layer's resource properties name
    /// to `out`, those the style alone names: its constants and the literal
    /// outputs of its expressions. An offline pack downloads them; the URLs
    /// that come from tile data can't be known before the tiles are.
    fn populate_resource_urls(&self, _out: &mut VecSet<String>) {}

    fn content_elevation(&self) -> Option<&PropertyValue<f32>>;

    /// [`StyleLayerType::collision_groups`] of the layer.
    fn collision_groups(&self) -> Option<&PropertyValue<Vec<String>>> {
        None
    }

    /// Whether tile buckets built for this layer report content elevation
    /// (`Bucket::max_elevation`) even without a built-in elevation property.
    fn reports_bucket_elevation(&self) -> bool {
        false
    }

    fn layer_type(&self) -> Arc<dyn ErasedStyleLayerType>;

    /// The property `name` (or a paint property's `<name>-transition`),
    /// undefined for a name the type lacks.
    fn property(&self, name: &str) -> StyleProperty;

    /// Writes the defined properties into a layer's style JSON `out`, under
    /// "paint" and "layout". A key already there stays.
    fn serialize_properties(&self, out: &mut ValueObject);

    /// A copy named `id`, without the paint properties.
    fn copy_without_paint(&self, id: &str) -> Arc<dyn ErasedLayerStyle>;

    /// Writes the value for its type's [`ErasedStyleLayerType::read_style`].
    fn write(&self, w: &mut Writer<'_>);
}

impl<T: StyleLayerType> ErasedLayerStyle for LayerStyle<T> {
    fn base(&self) -> &LayerBase {
        &self.base
    }

    fn info(&self) -> LayerTypeInfo {
        T::INFO
    }

    fn type_name(&self) -> &str {
        layer_type_name::<T>()
    }

    fn layout_difference(&self, other: &dyn ErasedLayerStyle) -> bool {
        LayerStyle::<T>::recover_ref(other).is_none_or(|other| layout_difference(self, other))
    }

    fn repaints_rows(&self) -> bool {
        T::REPAINT_ROWS
    }

    fn relayout_difference(&self, other: &dyn ErasedLayerStyle) -> bool {
        if !T::REPAINT_ROWS {
            return self.layout_difference(other);
        }
        LayerStyle::<T>::recover_ref(other).is_none_or(|other| {
            T::INFO.source == SourceKind::Geometry
                && (other_than_properties_differ(self, other)
                    || table::relayout_properties_differ(self, other, T::has_section_overrides(self)))
        })
    }

    fn layout_dependencies(&self) -> Dependency {
        let mut paint = Dependency::NONE;
        if T::paint_layout_global_state_refs(self).is_some() {
            paint |= Dependency::GLOBAL_STATE;
        }
        if T::paint_layout_host_function_refs(self).is_some() {
            paint |= Dependency::HOST;
        }
        self.layout.dependencies() | self.base.filter_dependencies() | paint
    }

    fn collect_layout_global_state_refs(&self, refs: &mut VecSet<String>) {
        self.layout.collect_global_state_refs(refs);
        self.base.collect_filter_global_state_refs(refs);
        if let Some(paint) = T::paint_layout_global_state_refs(self) {
            refs.extend(paint.iter().cloned());
        }
    }

    fn collect_layout_host_function_refs(&self, refs: &mut VecSet<String>) {
        self.layout.collect_host_function_refs(refs);
        self.base.collect_filter_host_function_refs(refs);
        if let Some(paint) = T::paint_layout_host_function_refs(self) {
            refs.extend(paint.iter().cloned());
        }
    }

    fn populate_font_stack(&self, out: &mut VecSet<FontStack>) {
        T::populate_font_stack(self, out);
    }

    fn validate(&self, warnings: &mut Vec<String>) {
        T::validate(self, warnings);
    }

    fn content_elevation(&self) -> Option<&PropertyValue<f32>> {
        T::content_elevation(self)
    }

    fn collision_groups(&self) -> Option<&PropertyValue<Vec<String>>> {
        T::collision_groups(self)
    }

    fn layer_type(&self) -> Arc<dyn ErasedStyleLayerType> {
        style_entry::<T>()
    }

    fn property(&self, name: &str) -> StyleProperty {
        table::property(self, name)
    }

    fn serialize_properties(&self, out: &mut ValueObject) {
        table::serialize_properties(self, out);
    }

    fn copy_without_paint(&self, id: &str) -> Arc<dyn ErasedLayerStyle> {
        let mut copy = self.clone();
        copy.base.id = id.to_owned();
        copy.paint = T::PaintProperties::default();
        Arc::new(copy)
    }

    fn write(&self, w: &mut Writer<'_>) {
        Wire::write(self, w);
    }
}

fn layout_difference<T: StyleLayerType>(a: &LayerStyle<T>, b: &LayerStyle<T>) -> bool {
    T::INFO.source == SourceKind::Geometry
        && (other_than_properties_differ(a, b) || table::layout_properties_differ(a, b, T::has_section_overrides(a)))
}

fn other_than_properties_differ<T: StyleLayerType>(a: &LayerStyle<T>, b: &LayerStyle<T>) -> bool {
    a.base.source != b.base.source
        || a.base.source_layer != b.base.source_layer
        || a.base.filter != b.base.filter
        || a.base.visibility != b.base.visibility
        || T::paint_lays_out(a, b)
}

/// A layer type, whichever it is.
pub trait ErasedStyleLayerType: Send + Sync + 'static {
    fn info(&self) -> LayerTypeInfo;

    /// The layer type's style JSON name.
    fn name(&self) -> &str;

    /// [`StyleLayerType::FILTER_READS_CAMERA`] of the type.
    fn filter_reads_camera(&self) -> bool {
        false
    }

    /// The style data of a layer of the type named `id` of the source
    /// `source`, with every property undefined.
    fn create(&self, id: &str, source: &str) -> Arc<dyn ErasedLayerStyle>;

    /// Sets the property `name` (or a paint property's `<name>-transition`)
    /// of `style`, which must be of the type, from a style JSON value whose
    /// expressions parse against `functions`. When `scope` is `Some`, only
    /// properties of that scope match. `style` is copied only when the value
    /// changes it and it is shared.
    ///
    /// # Errors
    ///
    /// When the type has no such property in `scope`, or the value doesn't
    /// convert.
    fn set_property(
        &self,
        style: &mut Arc<dyn ErasedLayerStyle>,
        name: &str,
        scope: Option<PropertyScope>,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Result<(), SetPropertyError>;

    /// Calls `f` with the members every layer has of `style`, which must be
    /// of the type, copying it first if it is shared.
    fn mutate_base(&self, style: &mut Arc<dyn ErasedLayerStyle>, f: &mut dyn FnMut(&mut LayerBase));

    /// Reads the value that [`ErasedLayerStyle::write`] wrote for a layer of
    /// the type.
    fn read_style(&self, r: &mut Reader<'_>) -> Option<Arc<dyn ErasedLayerStyle>>;
}

/// The [`ErasedStyleLayerType`] of `T`, which [`style_entry`] returns.
pub struct LayerTypeEntry<T>(PhantomData<fn() -> T>);

impl<T: 'static> LayerTypeEntry<T> {
    pub const INSTANCE: &'static Self = &LayerTypeEntry(PhantomData);
}

/// The static name from `T::INFO`, usable in `const` contexts.
#[must_use]
pub const fn layer_type_name<T: StyleLayerType>() -> &'static str {
    let info = T::INFO;
    let name = match &info.name {
        Cow::Borrowed(name) => *name,
        Cow::Owned(_) => "",
    };
    std::mem::forget(info);
    name
}

/// The source kind from `T::INFO`, usable in `const` contexts.
#[must_use]
pub const fn layer_type_source<T: StyleLayerType>() -> SourceKind {
    let info = T::INFO;
    let source = info.source;
    std::mem::forget(info);
    source
}

impl<T: StyleLayerType> ErasedStyleLayerType for LayerTypeEntry<T> {
    fn info(&self) -> LayerTypeInfo {
        T::INFO
    }

    fn name(&self) -> &str {
        layer_type_name::<T>()
    }

    fn filter_reads_camera(&self) -> bool {
        T::FILTER_READS_CAMERA
    }

    fn create(&self, id: &str, source: &str) -> Arc<dyn ErasedLayerStyle> {
        Arc::new(LayerStyle::<T>::new(id.to_owned(), source.to_owned()))
    }

    fn set_property(
        &self,
        style: &mut Arc<dyn ErasedLayerStyle>,
        name: &str,
        scope: Option<PropertyScope>,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Result<(), SetPropertyError> {
        let mut slot = LayerStyle::<T>::slot(style);
        if slot.get().is_none() {
            return Err(SetPropertyError::Unknown);
        }
        table::set_property(&mut slot, name, scope, value, functions)
    }

    fn mutate_base(&self, style: &mut Arc<dyn ErasedLayerStyle>, f: &mut dyn FnMut(&mut LayerBase)) {
        if let Some(style) = LayerStyle::<T>::slot(style).make_mut() {
            f(&mut style.base);
        }
    }

    fn read_style(&self, r: &mut Reader<'_>) -> Option<Arc<dyn ErasedLayerStyle>> {
        Some(Arc::new(LayerStyle::<T>::read(r)?))
    }
}

/// The same layout property accepts additional values in opted-in styles.
pub(super) fn set_experimental_roof_shape(
    style: &mut Arc<dyn ErasedLayerStyle>,
    name: &str,
    scope: Option<PropertyScope>,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
) -> Option<Result<(), crate::conversion::Error>> {
    use crate::layers::FillExtrusion;

    let mut slot = LayerStyle::<FillExtrusion>::slot(style);
    let current = slot.get()?;
    let table = LayerStyle::<FillExtrusion>::TABLE;
    let info = table.info(table.find(name, scope)?);
    let shape = match PropertyValue::parse(value, info, functions, true) {
        Ok(shape) => shape,
        Err(error) => return Some(Err(error)),
    };
    if shape != current.layout.fill_extrusion_roof_shape {
        slot.make_mut()?.layout.fill_extrusion_roof_shape = shape;
    }
    Some(Ok(()))
}

/// An erased style that is a `LayerStyle<T>`, as the slot that property
/// changes copy and change it in.
struct ErasedSlot<'a, T>(&'a mut Arc<dyn ErasedLayerStyle>, PhantomData<fn() -> T>);

impl<T: StyleLayerType> OwnerSlot<LayerStyle<T>> for ErasedSlot<'_, T> {
    fn get(&self) -> Option<&LayerStyle<T>> {
        LayerStyle::recover_ref(&**self.0)
    }

    #[inline(never)]
    fn make_mut(&mut self) -> Option<&mut LayerStyle<T>> {
        if Arc::get_mut(self.0).is_none() {
            let copy = self.get()?.clone();
            *self.0 = Arc::new(copy);
        }
        let style: &mut dyn ErasedLayerStyle = Arc::get_mut(self.0)?;
        let any: &mut dyn Any = style;
        any.downcast_mut()
    }
}

/// The layer type `T` as an `Arc<dyn ErasedStyleLayerType>`.
#[must_use]
pub fn style_entry<T: StyleLayerType>() -> Arc<dyn ErasedStyleLayerType> {
    Arc::new(LayerTypeEntry::<T>(PhantomData))
}

// Debug is not a supertrait of this trait, nor of the other layer and source
// traits that have a `dyn` Debug impl like this one: through the vtable it
// would keep every implementation's derived Debug (and those of everything it
// holds) in the binary. Each prints what tells its values apart instead.
impl std::fmt::Debug for dyn ErasedLayerStyle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerStyle")
            .field("id", &self.base().id)
            .field("type", &self.type_name())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "type_test.rs"]
mod tests;
