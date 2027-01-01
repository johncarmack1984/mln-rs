//! Layers of any type: a style's [`Layer`]s and their list ([`LayerList`]),
//! their conversion from style JSON ([`convert_layer`]), and the contract a
//! layer type implements ([`StyleLayerType`]).

// A layer cannot point back at the style that owns it, so a style edits a
// copy of its layer (`Style::update_layer`) and keeps the copy if the
// layer's style data changed. A change copies the style data when it is
// shared, as it is while the style still holds the original, and leaves it
// alone when the value doesn't change.

use std::sync::Arc;

use crate::collections::VecSet;
use crate::conversion::{Converter, Convertible, Error, convert};
use crate::expression::formatted::TEXT_OVERRIDE_COLORS;
use crate::expression::{
    Dependency, EvaluationContext, Expr, Functions, GlobalStateMap, ParsingContext, Type, from_expression_value,
};
use crate::feature::{Value, ValueObject};
use crate::filter::{Filter, convert_filter_reading_camera};
use crate::member::Members;
use crate::property::schema::{SetPropertyError, StyleProperty};
use crate::registry::{LayerParser, MemberValue, StyleRegistry};
use crate::types::VisibilityType;

mod convert;
pub mod dynamic;
mod list;
#[cfg(test)]
mod tests;
mod type_;

pub use convert::convert_layer;
pub(crate) use convert::{InvalidProperty, convert_layer_with};
pub use list::LayerList;
pub use type_::{LayerBase, LayerStyle, LayerTypeInfo, SourceKind, StyleLayerType, style_entry};

pub(crate) type FontStack = Vec<String>;

/// The font stacks `layers` use, found by statically evaluating their
/// `text-font` values.
pub fn font_stacks<L: AsRef<LayerStyle>>(layers: impl IntoIterator<Item = L>) -> VecSet<FontStack> {
    let mut result = VecSet::new();
    for layer in layers {
        layer.as_ref().populate_font_stack(&mut result);
    }
    result
}

/// The URLs of the files that the resource properties of `layers` name in
/// the style alone ([`LayerStyle::populate_resource_urls`]).
pub fn resource_urls<L: AsRef<LayerStyle>>(layers: impl IntoIterator<Item = L>) -> VecSet<String> {
    let mut result = VecSet::new();
    for layer in layers {
        layer.as_ref().populate_resource_urls(&mut result);
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropertyScope {
    Paint,
    Layout,
}

/// A layer from the MapLibre Style Spec, of any layer type: its concrete
/// [`LayerStyle`], and the expression functions its property values parse
/// against. A clone shares them until either changes.
#[derive(Clone)]
pub struct Layer {
    style: Arc<LayerStyle>,
    parser: Arc<LayerParser>,
}

impl AsRef<LayerStyle> for Layer {
    #[inline]
    fn as_ref(&self) -> &LayerStyle {
        &self.style
    }
}

impl Layer {
    /// A layer of the type named `kind` in `registry`, named `id`, of the
    /// source `source`, with every property undefined.
    ///
    /// # Errors
    ///
    /// When `registry` has no layer type named `kind`, or one whose layers
    /// can't be made by name, such as a type whose style data needs an
    /// object from the caller.
    pub fn new(registry: &StyleRegistry, kind: &str, id: &str, source: &str) -> Result<Layer, crate::error::Error> {
        let Some(layer_type) = registry.layer_type(kind) else {
            return Err(crate::error::Error::invalid_argument(format!("unknown layer type '{kind}'")));
        };
        if !layer_type.info().from_json {
            return Err(crate::error::Error::invalid_argument(format!("layer type '{kind}' can't be created by name")));
        }
        let style = Arc::new(LayerStyle::new(layer_type, id.to_owned(), source.to_owned()));
        Ok(Layer { style, parser: Arc::clone(&registry.parser) })
    }

    /// Takes on the parsing policy of the receiving style for subsequent
    /// edits. Fails for a layer that the style's own couldn't be: an
    /// experimental one, which can carry values that a default registry
    /// would refuse to parse, or one whose type only shares its name with the
    /// registry's.
    pub(crate) fn bind_registry(&mut self, registry: &StyleRegistry) -> Result<(), crate::error::Error> {
        if self.parser.experimental_style && !registry.experimental_style() {
            return Err(crate::error::Error::invalid_argument(format!(
                "layer '{}' was built with experimental style features enabled",
                self.id()
            )));
        }
        let info = self.info();
        if let Some(layer_type) = registry.layer_type(info.name())
            && !layer_type.schema().same_schema(self.style.schema())
        {
            return Err(crate::error::Error::invalid_argument(format!(
                "layer '{}' is of another type named '{}' than the style's",
                self.id(),
                info.name()
            )));
        }
        self.parser = Arc::clone(&registry.parser);
        Ok(())
    }

    /// The layer of `style`, whose property values parse against `registry`.
    /// Adding it to a style fails where the style's registry has another
    /// layer type of the name of `style`'s.
    #[must_use]
    pub fn from_style(style: Arc<LayerStyle>, registry: &StyleRegistry) -> Layer {
        Layer { style, parser: Arc::clone(&registry.parser) }
    }

    #[must_use]
    pub fn style(&self) -> &Arc<LayerStyle> {
        &self.style
    }

    /// Changes the base members, copying the style data if it is shared.
    fn mutate_base(&mut self, f: impl FnOnce(&mut LayerBase)) {
        f(Arc::make_mut(&mut self.style).base_mut());
    }

    #[must_use]
    pub fn property(&self, name: &str) -> StyleProperty {
        self.style.property(name)
    }

    /// The expression functions that the layer's property values, filter and
    /// visibility parse against.
    #[must_use]
    pub fn functions(&self) -> &Arc<Functions> {
        &self.parser.functions
    }

    #[must_use]
    pub fn serialize(&self) -> Value {
        let mut result = ValueObject::new();
        result.insert("id".to_owned(), Value::String(self.id().to_owned()));
        result.insert("type".to_owned(), Value::String(self.info().name().to_owned()));

        let source = self.source_id();
        if !source.is_empty() {
            result.insert("source".to_owned(), Value::String(source.to_owned()));
        }

        let source_layer = self.source_layer();
        if !source_layer.is_empty() {
            result.insert("source-layer".to_owned(), Value::String(source_layer.to_owned()));
        }

        if self.filter().is_set() {
            result.insert("filter".to_owned(), self.filter().serialize());
        }

        if self.min_zoom() != f64::NEG_INFINITY {
            result.insert("minzoom".to_owned(), Value::Double(self.min_zoom()));
        }

        if self.max_zoom() != f64::INFINITY {
            result.insert("maxzoom".to_owned(), Value::Double(self.max_zoom()));
        }

        if let Some(visibility) = self.visibility_value() {
            let mut layout = ValueObject::new();
            layout.insert("visibility".to_owned(), visibility);
            result.insert("layout".to_owned(), Value::Object(layout));
        }

        self.style.serialize_properties(&mut result);
        self.style.base().members.serialize(&mut result);
        Value::Object(result)
    }

    /// The layer's extension members.
    #[must_use]
    pub fn members(&self) -> &Members {
        &self.style.base().members
    }

    /// Sets the extension member `name` to `value`, or with `None` unsets
    /// it, copying the style data only when the member changes.
    pub(crate) fn set_member(&mut self, name: &str, value: Option<MemberValue>) {
        let held = self.members().json(name);
        if held == value.as_ref().map(|(json, _)| json) {
            return;
        }
        self.mutate_base(|base| base.members.set(name, value));
    }

    /// Sets the property `name` of the layer's type, or its
    /// `<name>-transition`, from a style JSON value: `None` if the type has
    /// no such property, and else why it fails.
    pub(crate) fn set_type_property(
        &mut self,
        name: &str,
        value: &Convertible<'_>,
        scope: Option<PropertyScope>,
    ) -> Option<Result<(), Error>> {
        if !self.parser.experimental_style {
            let layer_kind = self.style.type_name();
            let base = name.strip_suffix("-transition").unwrap_or(name);
            let blocked_layout = scope != Some(PropertyScope::Paint)
                && ((matches!(
                    name,
                    "org.maplibre.mlnrs:symbol-collision-groups" | "org.maplibre.mlnrs:text-language"
                ) && layer_kind == "symbol")
                    || (name == "org.maplibre.mlnrs:line-pitch-alignment" && layer_kind == "line")
                    || (name == "org.maplibre.mlnrs:fill-extrusion-roof-orientation"
                        && layer_kind == "fill-extrusion"));
            let blocked_paint = scope != Some(PropertyScope::Layout)
                && ((base == TEXT_OVERRIDE_COLORS && layer_kind == "symbol")
                    || base
                        .strip_prefix("org.maplibre.mlnrs:")
                        .and_then(|rest| rest.strip_suffix("-lighting-mix"))
                        .is_some_and(|kind| kind == layer_kind && kind != "fill-extrusion"));
            if blocked_layout || blocked_paint {
                return Some(Err(Error::new(format!(
                    "layer '{}': enable experimental style features to use '{name}'",
                    self.id()
                ))));
            }
        }
        match LayerStyle::set_property_cow(
            &mut self.style,
            name,
            scope,
            value,
            &self.parser.functions,
            self.parser.experimental_style,
        ) {
            Ok(()) => Some(Ok(())),
            Err(SetPropertyError::Invalid(error)) => Some(Err(error)),
            Err(SetPropertyError::Unknown) => None,
        }
    }

    /// Sets the property `name` (a property of the layer's type, its
    /// `<name>-transition`, or a member every layer has) from a style JSON
    /// value. When `scope` is `Some`, only properties of that scope match
    /// (`visibility` is in `Layout`, and root members like `minzoom` match
    /// only when `scope` is `None`). Returns why it fails.
    pub fn set_property(&mut self, name: &str, value: &Convertible<'_>, scope: Option<PropertyScope>) -> Option<Error> {
        if let Some(result) = self.set_type_property(name, value, scope) {
            return result.err();
        }
        if name == "visibility" && scope != Some(PropertyScope::Paint) {
            return self.set_visibility_value(value);
        }
        let mut error = Error::new(format!("layer '{}' doesn't support property '{}'", self.id(), name));
        if scope.is_some() {
            return Some(error);
        }
        if name == "minzoom" {
            if let Some(zoom) = convert::<f64>(value, &mut error) {
                self.set_min_zoom(zoom);
                return None;
            }
        } else if name == "maxzoom" {
            if let Some(zoom) = convert::<f64>(value, &mut error) {
                self.set_max_zoom(zoom);
                return None;
            }
        } else if name == "filter" {
            let reads_camera = self.style.schema().filter_reads_camera;
            if let Some(filter) = convert_filter_reading_camera(value, &self.parser.functions, reads_camera, &mut error)
            {
                self.set_filter(&filter);
                return None;
            }
        } else if name == "source-layer" {
            if let Some(source_layer) = convert::<String>(value, &mut error) {
                if self.info().source == SourceKind::None {
                    return None;
                }
                self.set_source_layer(&source_layer);
                return None;
            }
        } else if name == "source"
            && let Some(source_id) = convert::<String>(value, &mut error)
        {
            if self.info().source == SourceKind::None {
                return None;
            }
            self.set_source_id(&source_id);
            return None;
        }
        Some(error)
    }

    fn set_visibility_value(&mut self, value: &Convertible<'_>) -> Option<Error> {
        if value.is_undefined() {
            self.set_visibility(VisibilityType::Visible);
            return None;
        }

        if value.is_array() {
            // Per the style specification, visibility expressions may only use "global-state".
            let mut ctx = ParsingContext::with_expected(&self.parser.functions, Type::String);
            let Some(parsed) = ctx.parse_expression(value, None) else {
                return Some(Error::new(ctx.combined_errors()));
            };
            let allowed = Dependency::GLOBAL_STATE | Dependency::BIND | Dependency::VAR;
            if (parsed.dependencies() | allowed) != allowed {
                return Some(Error::new(r#"visibility expressions may only use the "global-state" expression"#));
            }

            let expression: Arc<Expr> = Arc::from(parsed);
            self.mutate_base(|base| base.visibility_expression = Some(Arc::clone(&expression)));
            return None;
        }

        let mut error = Error::default();
        let visibility = <VisibilityType as Converter>::convert(value, &mut error);
        match visibility {
            Some(visibility) => {
                self.set_visibility(visibility);
                None
            }
            None => Some(error),
        }
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.style.base().id
    }

    #[must_use]
    pub fn source_id(&self) -> &str {
        &self.style.base().source
    }

    #[must_use]
    pub fn source_layer(&self) -> &str {
        &self.style.base().source_layer
    }

    pub fn set_source_layer(&mut self, source_layer: &str) {
        if self.style.base().source_layer == source_layer {
            return;
        }
        self.mutate_base(|base| base.source_layer = source_layer.to_owned());
    }

    pub fn set_source_id(&mut self, source_id: &str) {
        if self.style.base().source == source_id {
            return;
        }
        self.mutate_base(|base| base.source = source_id.to_owned());
    }

    #[must_use]
    pub fn filter(&self) -> Filter {
        self.style.base().filter.clone()
    }

    pub fn set_filter(&mut self, filter: &Filter) {
        if self.style.base().filter == *filter {
            return;
        }
        self.mutate_base(|base| base.filter = filter.clone());
    }

    #[must_use]
    pub fn visibility(&self) -> VisibilityType {
        self.style.base().visibility
    }

    pub fn set_visibility(&mut self, value: VisibilityType) {
        if value == self.visibility() && self.style.base().visibility_expression.is_none() {
            return;
        }
        self.mutate_base(|base| {
            base.visibility = value;
            base.visibility_expression = None;
        });
    }

    /// Re-evaluates the layer's visibility expression against `global_state`.
    /// Returns a warning if the expression did not evaluate to `"visible"` or
    /// `"none"`.
    pub fn reevaluate_visibility(&mut self, global_state: &GlobalStateMap) -> Option<&'static str> {
        let expression = self.style.base().visibility_expression.as_ref()?;
        let (value, warning) = evaluate_visibility_expression(expression.as_ref(), global_state);
        if value != self.style.base().visibility {
            self.mutate_base(|base| base.visibility = value);
        }
        warning
    }

    /// The `visibility` layout value as the layer's JSON has it: the
    /// visibility expression, `"none"`, or `None` for the default `"visible"`.
    #[must_use]
    pub fn visibility_value(&self) -> Option<Value> {
        if let Some(expression) = &self.style.base().visibility_expression {
            Some(expression.serialize())
        } else {
            (self.visibility() == VisibilityType::None).then(|| Value::String("none".to_owned()))
        }
    }

    /// The serialized visibility expression, or a null value when the
    /// visibility is a constant.
    #[must_use]
    pub fn visibility_expression(&self) -> Value {
        match &self.style.base().visibility_expression {
            Some(expression) => expression.serialize(),
            None => Value::Null,
        }
    }

    #[must_use]
    pub fn min_zoom(&self) -> f64 {
        self.style.base().min_zoom
    }

    #[must_use]
    pub fn max_zoom(&self) -> f64 {
        self.style.base().max_zoom
    }

    pub fn set_min_zoom(&mut self, min_zoom: f64) {
        if self.min_zoom() == min_zoom {
            return;
        }
        self.mutate_base(|base| base.min_zoom = min_zoom);
    }

    pub fn set_max_zoom(&mut self, max_zoom: f64) {
        if self.max_zoom() == max_zoom {
            return;
        }
        self.mutate_base(|base| base.max_zoom = max_zoom);
    }

    #[must_use]
    pub fn info(&self) -> &LayerTypeInfo {
        self.style.info()
    }
}

fn evaluate_visibility_expression(
    expression: &Expr,
    global_state: &GlobalStateMap,
) -> (VisibilityType, Option<&'static str>) {
    let result = expression.evaluate(&EvaluationContext::default().with_global_state(Some(global_state)));
    if let Ok(result) = result
        && let Some(string) = from_expression_value::<String>(&result)
        && let Ok(visibility) = string.parse::<VisibilityType>()
    {
        return (visibility, None);
    }
    (
        VisibilityType::Visible,
        Some(r#"visibility expression did not evaluate to "visible" or "none"; defaulting to "visible""#),
    )
}

impl std::fmt::Debug for Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layer")
            .field("id", &self.style.base().id)
            .field("type", &self.info().name())
            .finish_non_exhaustive()
    }
}
