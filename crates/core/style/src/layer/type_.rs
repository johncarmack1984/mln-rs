//! Unified layer type contract ([`StyleLayerType`]) and concrete layer style
//! data ([`LayerStyle`]) shared by built-in, custom Rust, and runtime-defined
//! dynamic plugin layers.

use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;

use mln_wire::{Reader, Wire, Writer};

use crate::collections::VecSet;
use crate::conversion::{Convertible, Error};
use crate::expression::{Dependency, Expr, Functions};
use crate::feature::ValueObject;
use crate::filter::Filter;
use crate::layer::{FontStack, PropertyScope};
use crate::member::Members;
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::scalar::{ConstDefault, Scalar};
use crate::property::schema::{
    Kind, LayerSchema, PropertyFlags, PropertySpec, SetPropertyError, StyleProperty, insert_properties,
};
use crate::property::set::{
    EvaluatedProperties, LayoutValues, PaintValues, ParsedPropertyEdit, TransitioningProperties,
};
use crate::property::transition::TransitionParameters;
use crate::property::value::PropValue;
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
/// The name identifies the type within a registry; across registries, two
/// types are the same if their schemas are ([`LayerSchema::same_schema`]).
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

/// Non-generic contract implemented by every style layer type (built-in,
/// custom Rust, and runtime-defined dynamic plugin layers).
pub trait StyleLayerType: Send + Sync + 'static {
    /// Complete property and capability schema for this layer type.
    fn schema(&self) -> &LayerSchema;

    /// The layer type's metadata.
    fn info(&self) -> &LayerTypeInfo {
        &self.schema().info
    }

    /// The layer type's style JSON name.
    fn name(&self) -> &str {
        self.schema().info.name()
    }

    /// Paint input for transitions. Section overrides depend on layout and
    /// must apply to each endpoint before constant folding.
    fn paint_for_evaluation<'a>(&self, style: &'a LayerStyle) -> Cow<'a, PaintValues> {
        Cow::Borrowed(&style.paint)
    }

    /// Whether a section of a formatted value of `style` overrides
    /// `overridable` paint properties.
    fn has_section_overrides(&self, _style: &LayerStyle) -> bool {
        false
    }

    /// Whether going from `a` to `b` changes a paint property that buckets are
    /// laid out with beyond what the schema flags already cover.
    fn paint_lays_out(&self, _a: &LayerStyle, _b: &LayerStyle) -> bool {
        false
    }

    /// Global-state keys of paint properties that affect tile layout via
    /// [`paint_lays_out`](Self::paint_lays_out).
    fn paint_layout_global_state_refs<'a>(&self, _style: &'a LayerStyle) -> Option<&'a VecSet<String>> {
        None
    }

    /// Host-dependent function names of paint properties that affect tile
    /// layout via [`paint_lays_out`](Self::paint_lays_out).
    fn paint_layout_host_function_refs<'a>(&self, _style: &'a LayerStyle) -> Option<&'a VecSet<String>> {
        None
    }

    /// Populates statically known font stacks used by `style`.
    fn populate_font_stack(&self, _style: &LayerStyle, _out: &mut VecSet<FontStack>) {}

    /// Collects non-fatal style parse warnings for `style`.
    fn validate(&self, _style: &LayerStyle, _warnings: &mut Vec<String>) {}

    /// Adds any extra resource URLs beyond schema-declared `resource` slots.
    fn populate_resource_urls(&self, _style: &LayerStyle, _out: &mut VecSet<String>) {}

    /// The property raising the layer's content above ground (in meters).
    fn content_elevation<'a>(&self, _style: &'a LayerStyle) -> Option<&'a PropValue> {
        None
    }

    /// The highest content elevation (in meters) known directly from the
    /// layer's evaluated constant paint properties for the current frame.
    fn evaluated_content_elevation(&self, _paint: &EvaluatedProperties) -> f32 {
        0.0
    }

    /// The property naming the collision groups the layer belongs to.
    fn collision_groups<'a>(&self, _style: &'a LayerStyle) -> Option<&'a PropValue> {
        None
    }

    /// How a layer with `paint` composites onto what is drawn beneath it.
    fn layer_blend(&self, _paint: &EvaluatedProperties) -> LayerBlendType {
        LayerBlendType::Normal
    }

    /// Optional custom setter hook for layer-specific validation/parsing (such
    /// as experimental `fill-extrusion-roof-shape` or `symbol` palette limits).
    /// Returning `None` falls through to standard schema-based property setting.
    fn set_custom_property(
        &self,
        _style: &mut Arc<LayerStyle>,
        _name: &str,
        _scope: Option<PropertyScope>,
        _value: &Convertible<'_>,
        _functions: &Arc<Functions>,
        _experimental_style: bool,
    ) -> Option<Result<(), Error>> {
        None
    }
}

/// Wraps a `Default` marker layer type into an `Arc<dyn StyleLayerType>`.
#[must_use]
pub fn style_entry<T: StyleLayerType + Default>() -> Arc<dyn StyleLayerType> {
    Arc::new(T::default())
}

/// Concrete style data of a layer of any type: base fields, unevaluated layout
/// values, transitionable paint values, its [`StyleLayerType`], and optional
/// non-property extra data.
#[derive(Clone)]
pub struct LayerStyle {
    pub(crate) base: LayerBase,
    pub(crate) layout: LayoutValues,
    pub(crate) paint: PaintValues,
    layer_type: Arc<dyn StyleLayerType>,
    extra: Option<Arc<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for LayerStyle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerStyle").field("id", &self.base.id).field("type", &self.type_name()).finish_non_exhaustive()
    }
}

impl std::ops::Deref for LayerStyle {
    type Target = LayerBase;

    #[inline]
    fn deref(&self) -> &LayerBase {
        &self.base
    }
}

impl std::ops::DerefMut for LayerStyle {
    #[inline]
    fn deref_mut(&mut self) -> &mut LayerBase {
        &mut self.base
    }
}

impl AsRef<LayerStyle> for LayerStyle {
    #[inline]
    fn as_ref(&self) -> &LayerStyle {
        self
    }
}

impl LayerStyle {
    /// Creates a new layer style with every property undefined.
    #[must_use]
    pub fn new(layer_type: Arc<dyn StyleLayerType>, id: String, source: String) -> Self {
        let schema = layer_type.schema();
        let layout = LayoutValues::new(&schema.layout);
        let paint = PaintValues::new(&schema.paint);
        Self { base: LayerBase::new(id, source), layout, paint, layer_type, extra: None }
    }

    #[inline]
    #[must_use]
    pub fn type_name(&self) -> &str {
        self.layer_type.name()
    }

    #[inline]
    #[must_use]
    pub fn info(&self) -> &LayerTypeInfo {
        self.layer_type.info()
    }

    #[inline]
    #[must_use]
    pub fn schema(&self) -> &LayerSchema {
        self.layer_type.schema()
    }

    #[inline]
    #[must_use]
    pub fn layer_type(&self) -> &Arc<dyn StyleLayerType> {
        &self.layer_type
    }

    #[inline]
    #[must_use]
    pub fn base(&self) -> &LayerBase {
        &self.base
    }

    #[inline]
    #[must_use]
    pub fn base_mut(&mut self) -> &mut LayerBase {
        &mut self.base
    }

    #[inline]
    #[must_use]
    pub fn layout(&self) -> &LayoutValues {
        &self.layout
    }

    #[inline]
    #[must_use]
    pub fn layout_mut(&mut self) -> &mut LayoutValues {
        &mut self.layout
    }

    #[inline]
    #[must_use]
    pub fn paint(&self) -> &PaintValues {
        &self.paint
    }

    #[inline]
    #[must_use]
    pub fn paint_mut(&mut self) -> &mut PaintValues {
        &mut self.paint
    }

    /// Paint values prepared for transition/evaluation (applying section
    /// overrides where applicable).
    #[must_use]
    pub fn paint_for_evaluation(&self) -> Cow<'_, PaintValues> {
        self.layer_type.paint_for_evaluation(self)
    }

    /// Creates an untransitioned paint state for this layer.
    #[must_use]
    pub fn untransitioned_paint(&self) -> TransitioningProperties {
        self.paint_for_evaluation().untransitioned(&self.schema().paint)
    }

    /// Transitions this layer's paint from `prior`.
    #[must_use]
    pub fn transitioned_paint(
        &self,
        parameters: &TransitionParameters,
        prior: TransitioningProperties,
    ) -> TransitioningProperties {
        self.paint_for_evaluation().transitioned(&self.schema().paint, parameters, prior)
    }

    /// Evaluates this layer's layout properties at `parameters`.
    #[must_use]
    pub fn evaluate_layout(&self, parameters: &PropertyEvaluationParameters) -> EvaluatedProperties {
        self.layout.evaluate(&self.schema().layout, parameters)
    }

    #[inline]
    #[must_use]
    pub fn repaints_rows(&self) -> bool {
        self.schema().repaint_rows
    }

    #[inline]
    #[must_use]
    pub fn reports_bucket_elevation(&self) -> bool {
        self.schema().reports_bucket_elevation
    }

    /// Reads the property `name` (or `<paint>-transition`) as a [`StyleProperty`].
    #[must_use]
    pub fn property(&self, name: &str) -> StyleProperty {
        let schema = self.schema();
        let Some((scope, slot, transition)) = schema.resolve(name, None) else {
            return StyleProperty::default();
        };
        match scope {
            PropertyScope::Paint => {
                let enum_spec = schema.paint.get(slot).and_then(|s| s.enum_spec.as_ref());
                self.paint.get(slot).map_or_else(StyleProperty::default, |p| p.style_property(enum_spec, transition))
            }
            PropertyScope::Layout => {
                let enum_spec = schema.layout.get(slot).and_then(|s| s.enum_spec.as_ref());
                self.layout.get(slot).map_or_else(StyleProperty::default, |p| p.style_property(enum_spec))
            }
        }
    }

    /// Copy-on-write property setter on an `Arc<LayerStyle>`: parses and
    /// compares before cloning a shared `Arc`.
    pub(crate) fn set_property_cow(
        style: &mut Arc<Self>,
        name: &str,
        scope: Option<PropertyScope>,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
        experimental_style: bool,
    ) -> Result<(), SetPropertyError> {
        let layer_type = Arc::clone(&style.layer_type);
        if let Some(result) = layer_type.set_custom_property(style, name, scope, value, functions, experimental_style) {
            return result.map_err(SetPropertyError::Invalid);
        }
        let schema = layer_type.schema();
        let (scope, slot, is_transition) = schema.resolve(name, scope).ok_or(SetPropertyError::Unknown)?;
        let set = match scope {
            PropertyScope::Paint => &schema.paint,
            PropertyScope::Layout => &schema.layout,
        };
        let edit = ParsedPropertyEdit::parse(set, slot, is_transition, value, functions, experimental_style)?;
        match scope {
            PropertyScope::Paint if style.paint.changes(&edit) => Arc::make_mut(style).paint.apply(edit),
            PropertyScope::Layout if style.layout.changes(&edit) => Arc::make_mut(style).layout.apply(edit),
            PropertyScope::Paint | PropertyScope::Layout => {}
        }
        Ok(())
    }

    /// Writes the defined properties into a layer's style JSON `out`, under
    /// `"paint"` and `"layout"`. Existing keys stay untouched.
    pub fn serialize_properties(&self, out: &mut ValueObject) {
        let schema = self.schema();
        let paint_values =
            schema.paint.styled_properties().iter().zip(self.paint.as_slice()).filter_map(|(spec, prop)| {
                let value = prop.style_property(spec.enum_spec.as_ref(), false);
                (value.kind() != Kind::Undefined).then(|| (spec.name.as_ref().to_owned(), PropertyScope::Paint, value))
            });
        let paint_transitions =
            schema.paint.styled_properties().iter().zip(self.paint.as_slice()).filter_map(|(spec, prop)| {
                let value = prop.style_property(spec.enum_spec.as_ref(), true);
                (value.kind() != Kind::Undefined)
                    .then(|| (format!("{}-transition", spec.name), PropertyScope::Paint, value))
            });
        let layout_values =
            schema.layout.styled_properties().iter().zip(self.layout.as_slice()).filter_map(|(spec, prop)| {
                let value = prop.style_property(spec.enum_spec.as_ref());
                (value.kind() != Kind::Undefined).then(|| (spec.name.as_ref().to_owned(), PropertyScope::Layout, value))
            });
        let defined = paint_values.chain(paint_transitions).chain(layout_values).collect();
        insert_properties(defined, out);
    }

    /// Whether going from `self` to `other` changes what tiles lay out.
    #[must_use]
    pub fn layout_difference(&self, other: &Self) -> bool {
        self.diff_for_layout(other, true)
    }

    /// Whether going from `self` to `other` requires full tile relayout
    /// (excluding ordinary per-feature paint changes when `repaint_rows` is true).
    #[must_use]
    pub fn relayout_difference(&self, other: &Self) -> bool {
        if !self.schema().repaint_rows {
            return self.layout_difference(other);
        }
        self.diff_for_layout(other, false)
    }

    fn diff_for_layout(&self, other: &Self, include_paint: bool) -> bool {
        let schema = self.schema();
        if !schema.same_schema(other.schema()) {
            return true;
        }
        if schema.info.source != SourceKind::Geometry {
            return false;
        }
        if self.layout.len() != other.layout.len() || self.paint.len() != other.paint.len() {
            return true;
        }
        if self.base.source != other.base.source
            || self.base.source_layer != other.base.source_layer
            || self.base.filter != other.base.filter
            || self.base.visibility != other.base.visibility
            || self.layer_type.paint_lays_out(self, other)
        {
            return true;
        }
        if self.layout != other.layout {
            return true;
        }
        let section_overrides = self.layer_type.has_section_overrides(self);
        schema.paint.styled_properties().iter().enumerate().any(|(slot, spec)| {
            let any = spec.flags.is_cross_faded_data_driven() || spec.flags.contains(PropertyFlags::PAINT_LAYS_OUT);
            let data_driven = spec.is_data_driven() && include_paint;
            let constant = section_overrides && spec.flags.contains(PropertyFlags::OVERRIDABLE);
            if !(any || data_driven || constant) {
                return false;
            }
            let (Some(a), Some(b)) = (self.paint.get(slot), other.paint.get(slot)) else {
                return true;
            };
            if any && a.value != b.value {
                return true;
            }
            if spec.is_map() {
                if data_driven && constant && a.value != b.value {
                    return true;
                }
                data_driven && a.value.has_data_driven_difference(&b.value)
            } else {
                (data_driven && a.value.has_data_driven_difference(&b.value))
                    || (constant && a.value.constant_differs(&b.value))
            }
        })
    }

    /// Dependencies of what affects tile layout: filter, layout properties,
    /// and any paint properties that lay out tiles.
    #[must_use]
    pub fn layout_dependencies(&self) -> Dependency {
        let mut deps = self.layout.dependencies() | self.base.filter_dependencies();
        for (spec, prop) in self.schema().paint.styled_properties().iter().zip(self.paint.as_slice()) {
            if spec.flags.contains(PropertyFlags::PAINT_LAYS_OUT) {
                deps |= prop.value.dependencies();
            }
        }
        if self.layer_type.paint_layout_global_state_refs(self).is_some() {
            deps |= Dependency::GLOBAL_STATE;
        }
        if self.layer_type.paint_layout_host_function_refs(self).is_some() {
            deps |= Dependency::HOST;
        }
        deps
    }

    pub fn collect_layout_global_state_refs(&self, refs: &mut VecSet<String>) {
        self.layout.collect_global_state_refs(refs);
        self.base.collect_filter_global_state_refs(refs);
        for (spec, prop) in self.schema().paint.styled_properties().iter().zip(self.paint.as_slice()) {
            if spec.flags.contains(PropertyFlags::PAINT_LAYS_OUT) {
                prop.value.collect_global_state_refs(refs);
            }
        }
        if let Some(paint) = self.layer_type.paint_layout_global_state_refs(self) {
            refs.extend(paint.iter().cloned());
        }
    }

    pub fn collect_layout_host_function_refs(&self, refs: &mut VecSet<String>) {
        self.layout.collect_host_function_refs(refs);
        self.base.collect_filter_host_function_refs(refs);
        for (spec, prop) in self.schema().paint.styled_properties().iter().zip(self.paint.as_slice()) {
            if spec.flags.contains(PropertyFlags::PAINT_LAYS_OUT) {
                prop.value.collect_host_function_refs(refs);
            }
        }
        if let Some(paint) = self.layer_type.paint_layout_host_function_refs(self) {
            refs.extend(paint.iter().cloned());
        }
    }

    pub fn populate_font_stack(&self, out: &mut VecSet<FontStack>) {
        self.layer_type.populate_font_stack(self, out);
    }

    pub fn validate(&self, warnings: &mut Vec<String>) {
        self.layer_type.validate(self, warnings);
    }

    /// Adds the URLs of files named by this layer's resource properties in the
    /// style alone (constants and literal expression outputs).
    pub fn populate_resource_urls(&self, out: &mut VecSet<String>) {
        let schema = self.schema();
        for (spec, prop) in schema.paint.styled_properties().iter().zip(self.paint.as_slice()) {
            if spec.resource.is_some() {
                collect_resource_urls(spec, &prop.value, out);
            }
        }
        for (spec, prop) in schema.layout.styled_properties().iter().zip(self.layout.as_slice()) {
            if spec.resource.is_some() {
                collect_resource_urls(spec, prop, out);
            }
        }
        self.layer_type.populate_resource_urls(self, out);
    }

    #[must_use]
    pub fn content_elevation(&self) -> Option<&PropValue> {
        self.layer_type.content_elevation(self)
    }

    #[must_use]
    pub fn evaluated_content_elevation(&self, paint: &EvaluatedProperties) -> f32 {
        self.layer_type.evaluated_content_elevation(paint)
    }

    #[must_use]
    pub fn collision_groups(&self) -> Option<&PropValue> {
        self.layer_type.collision_groups(self)
    }

    #[must_use]
    pub fn layer_blend(&self, paint: &EvaluatedProperties) -> LayerBlendType {
        self.layer_type.layer_blend(paint)
    }

    /// Borrows the typed extra data attached to this layer style, if any.
    #[must_use]
    pub fn extra_ref<E: Any + Send + Sync>(&self) -> Option<&E> {
        self.extra.as_deref()?.downcast_ref()
    }

    /// Attaches typed extra data to this layer style (builder form).
    #[must_use]
    pub fn with_extra<E: Any + Send + Sync>(mut self, extra: E) -> Self {
        self.extra = Some(Arc::new(extra));
        self
    }

    /// Replaces the typed extra data attached to this layer style.
    pub fn set_extra<E: Any + Send + Sync>(&mut self, extra: E) {
        self.extra = Some(Arc::new(extra));
    }

    /// Encodes `base`, `layout`, and `paint` to `mln_wire`.
    pub fn write_wire(&self, w: &mut Writer<'_>) {
        self.base.write(w);
        self.layout.write(w);
        self.paint.write(w);
    }

    /// Decodes `base`, `layout`, and `paint` from `mln_wire`, validating slot
    /// counts and value kinds against `layer_type.schema()`.
    pub fn read_wire(layer_type: Arc<dyn StyleLayerType>, r: &mut Reader<'_>) -> Option<Self> {
        let base = LayerBase::read(r)?;
        let layout = LayoutValues::read(r)?;
        let paint = PaintValues::read(r)?;
        let schema = layer_type.schema();
        if !layout.matches_schema(&schema.layout) || !paint.matches_schema(&schema.paint) {
            return r.fail("layer style property schema mismatch");
        }
        Some(Self { base, layout, paint, layer_type, extra: None })
    }
}

fn collect_resource_urls(spec: &PropertySpec, value: &PropValue, out: &mut VecSet<String>) {
    let ConstDefault::Str(default) = &spec.default else {
        return;
    };
    match value {
        PropValue::Undefined => {
            if !default.is_empty() {
                out.insert(default.as_ref().to_owned());
            }
        }
        PropValue::Constant(Scalar::String(url)) => {
            if !url.is_empty() {
                out.insert(url.clone());
            }
        }
        PropValue::Expression(expression) => {
            for url in expression.possible_outputs::<String>().into_iter().flatten() {
                if !url.is_empty() {
                    out.insert(url);
                }
            }
            if !default.is_empty() {
                out.insert(default.as_ref().to_owned());
            }
        }
        _ => {}
    }
}

#[cfg(test)]
#[path = "type_test.rs"]
mod tests;
