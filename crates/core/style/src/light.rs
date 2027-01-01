use std::sync::Arc;

use crate::color::Color;
use crate::conversion::{Convertible, Error};
use crate::expression::Functions;
use crate::interpolate::NO_NUMBER;
use crate::property::scalar::{ConstDefault, Scalar, ValueKind};
use crate::property::schema::{PropertyFlags, PropertySetSchema, PropertySpec, SetPropertyError, StyleProperty};
use crate::property::set::{EvaluatedProperties, PaintValues, TransitioningProperties};
use crate::property::transition::{PropertyTransition, TransitionParameters};
use crate::property::value::PropValue;
use crate::types::{LightAnchorType, Position};

pub mod slots {
    pub const ANCHOR: usize = 0;
    pub const POSITION: usize = 1;
    pub const COLOR: usize = 2;
    pub const INTENSITY: usize = 3;
    pub const SHADOW_INTENSITY: usize = 4;
    pub const AMBIENT_COLOR: usize = 5;
    pub const AMBIENT_INTENSITY: usize = 6;
    pub const GROUND_LIGHTING_MIX: usize = 7;
}

/// A property whose values interpolate and transition.
const fn interpolated(name: &'static str, kind: ValueKind, default: ConstDefault) -> PropertySpec {
    PropertySpec::paint(name, kind, default).with_flags(PropertyFlags::INTERPOLATED.union(PropertyFlags::TRANSITIONS))
}

const fn color(name: &'static str, default: Color) -> PropertySpec {
    interpolated(name, ValueKind::Color, ConstDefault::Value(Scalar::Color(default)))
}

const fn float(name: &'static str, default: f32) -> PropertySpec {
    interpolated(name, ValueKind::Float, ConstDefault::Value(Scalar::Float(default)))
}

static LIGHT_PROPERTIES: [PropertySpec; 8] = [
    PropertySpec::paint_enum("anchor", LightAnchorType::Viewport as u16, LightAnchorType::SPEC)
        .with_flags(PropertyFlags::TRANSITIONS),
    interpolated("position", ValueKind::Position, ConstDefault::Position([1.15, 210.0, 30.0])),
    color("color", Color::white()),
    float("intensity", 0.5),
    float("shadow-intensity", 0.0),
    color("ambient-color", Color::NONE),
    float("ambient-intensity", NO_NUMBER),
    float("org.maplibre.mlnrs:ground-lighting-mix", 0.0),
];
static LIGHT_BY_NAME: [u8; LIGHT_PROPERTIES.len()] = PropertySetSchema::sorted_by_name(&LIGHT_PROPERTIES);

pub static LIGHT_SCHEMA: PropertySetSchema = crate::static_property_set_schema!(&LIGHT_PROPERTIES, &LIGHT_BY_NAME);

/// Zero-cost `Copy` typed view over evaluated light paint properties.
#[derive(Clone, Copy, Debug)]
pub struct LightPaint<'a> {
    values: &'a EvaluatedProperties,
}

impl<'a> LightPaint<'a> {
    #[inline]
    #[must_use]
    pub const fn new(values: &'a EvaluatedProperties) -> Self {
        Self { values }
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> &'a EvaluatedProperties {
        self.values
    }

    #[inline]
    #[must_use]
    pub fn anchor(self) -> LightAnchorType {
        self.values.slot(slots::ANCHOR).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn position(self) -> Position {
        self.values.slot(slots::POSITION).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn color(self) -> Color {
        self.values.slot(slots::COLOR).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn intensity(self) -> f32 {
        self.values.slot(slots::INTENSITY).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn shadow_intensity(self) -> f32 {
        self.values.slot(slots::SHADOW_INTENSITY).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn ambient_color(self) -> Color {
        self.values.slot(slots::AMBIENT_COLOR).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn ambient_intensity(self) -> f32 {
        self.values.slot(slots::AMBIENT_INTENSITY).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn ground_lighting_mix(self) -> f32 {
        self.values.slot(slots::GROUND_LIGHTING_MIX).uniform_copy()
    }

    /// The ambient override for this frame, with either missing component
    /// derived from the evaluated directional light. Without an override,
    /// surfaces keep their own implicit ambient shading.
    #[must_use]
    pub fn ambient(self) -> Option<(Color, f32)> {
        let color = self.ambient_color();
        let intensity = self.ambient_intensity();
        if color == Color::NONE && intensity == NO_NUMBER {
            return None;
        }
        Some((
            if color == Color::NONE { self.color() } else { color },
            if intensity == NO_NUMBER { 1.0 - self.intensity() } else { intensity },
        ))
    }

    /// Resolves a draped ground layer's lighting mix in `[0, 1]`, falling back
    /// to `ground_lighting_mix` when `layer_mix` is unset ([`NO_NUMBER`]).
    #[must_use]
    pub fn resolved_ground_lighting_mix(self, layer_mix: f32) -> f32 {
        let raw = if layer_mix <= NO_NUMBER { self.ground_lighting_mix() } else { layer_mix };
        raw.clamp(0.0, 1.0)
    }
}

/// Zero-cost `Copy` typed view over unevaluated light paint properties.
#[derive(Clone, Copy, Debug)]
pub struct LightPaintStyle<'a> {
    values: &'a PaintValues,
}

impl<'a> LightPaintStyle<'a> {
    #[inline]
    #[must_use]
    pub const fn new(values: &'a PaintValues) -> Self {
        Self { values }
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> &'a PaintValues {
        self.values
    }

    #[inline]
    #[must_use]
    pub fn anchor(self) -> &'a PropValue {
        self.values.slot(slots::ANCHOR)
    }

    #[inline]
    #[must_use]
    pub fn position(self) -> &'a PropValue {
        self.values.slot(slots::POSITION)
    }

    #[inline]
    #[must_use]
    pub fn color(self) -> &'a PropValue {
        self.values.slot(slots::COLOR)
    }

    #[inline]
    #[must_use]
    pub fn intensity(self) -> &'a PropValue {
        self.values.slot(slots::INTENSITY)
    }

    #[inline]
    #[must_use]
    pub fn intensity_transition(self) -> PropertyTransition {
        self.values.transition_at(slots::INTENSITY)
    }

    #[inline]
    #[must_use]
    pub fn shadow_intensity(self) -> &'a PropValue {
        self.values.slot(slots::SHADOW_INTENSITY)
    }

    #[inline]
    #[must_use]
    pub fn ambient_color(self) -> &'a PropValue {
        self.values.slot(slots::AMBIENT_COLOR)
    }

    #[inline]
    #[must_use]
    pub fn ambient_intensity(self) -> &'a PropValue {
        self.values.slot(slots::AMBIENT_INTENSITY)
    }

    #[inline]
    #[must_use]
    pub fn ground_lighting_mix(self) -> &'a PropValue {
        self.values.slot(slots::GROUND_LIGHTING_MIX)
    }
}

/// The style's light.
#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    pub properties: PaintValues,
}

impl Default for Light {
    fn default() -> Self {
        Self { properties: PaintValues::new(&LIGHT_SCHEMA) }
    }
}

impl Light {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn schema() -> &'static PropertySetSchema {
        &LIGHT_SCHEMA
    }

    #[inline]
    #[must_use]
    pub fn style_view(&self) -> LightPaintStyle<'_> {
        LightPaintStyle::new(&self.properties)
    }

    #[must_use]
    pub fn untransitioned(&self) -> TransitioningProperties {
        self.properties.untransitioned(&LIGHT_SCHEMA)
    }

    #[must_use]
    pub fn transitioned(
        &self,
        parameters: &TransitionParameters,
        prior: TransitioningProperties,
    ) -> TransitioningProperties {
        self.properties.transitioned(&LIGHT_SCHEMA, parameters, prior)
    }

    /// Sets a property (or `<name>-transition`) from a style JSON value,
    /// whose expressions parse against `functions`.
    pub fn set_property(&mut self, name: &str, value: &Convertible<'_>, functions: &Arc<Functions>) -> Option<Error> {
        match self.properties.set_property(&LIGHT_SCHEMA, name, value, functions) {
            Ok(()) => None,
            Err(SetPropertyError::Invalid(error)) => Some(error),
            Err(SetPropertyError::Unknown) => Some(Error::new("light doesn't support this property")),
        }
    }

    #[must_use]
    pub fn property(&self, name: &str) -> StyleProperty {
        let Some((slot, is_transition)) = LIGHT_SCHEMA.resolve_paint(name) else {
            return StyleProperty::default();
        };
        let enum_spec = LIGHT_SCHEMA.get(slot).and_then(|s| s.enum_spec.as_ref());
        self.properties.get(slot).map_or_else(StyleProperty::default, |p| p.style_property(enum_spec, is_transition))
    }
}

/// Experimental `light` property name gated behind `enable_experimental_style()`.
pub(crate) const EXPERIMENTAL_GROUND_LIGHTING_MIX: &str = "org.maplibre.mlnrs:ground-lighting-mix";
/// Experimental `light.anchor` value gated behind `enable_experimental_style()`.
pub(crate) const EXPERIMENTAL_LIGHT_ANCHOR_PLANET: &str = "org.maplibre.mlnrs:planet";

fn is_experimental_light_property(name: &str) -> bool {
    name == EXPERIMENTAL_GROUND_LIGHTING_MIX
        || name.strip_suffix("-transition") == Some(EXPERIMENTAL_GROUND_LIGHTING_MIX)
}

fn contains_string(value: &Convertible<'_>, needle: &str) -> bool {
    if value.as_str() == Some(needle) {
        return true;
    }
    if value.is_array() {
        return (0..value.array_length()).any(|i| contains_string(&value.array_member(i), needle));
    }
    if value.is_object() {
        let mut found = false;
        let _ = value.each_member(|_, child| {
            if contains_string(child, needle) {
                found = true;
            }
            None
        });
        return found;
    }
    false
}

/// Converts the style's `light`, whose expressions parse against `functions`.
pub fn convert_light(value: &Convertible<'_>, functions: &Arc<Functions>, error: &mut Error) -> Option<Light> {
    convert_light_with(value, functions, true, None, error)
}

/// Converts the style's `light`, enforcing `experimental_style`. When
/// `warnings` is `Some` (style document load), disabled experimental
/// properties record a warning and are skipped rather than failing the whole
/// light object.
pub(crate) fn convert_light_with(
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    experimental_style: bool,
    mut warnings: Option<&mut Vec<String>>,
    error: &mut Error,
) -> Option<Light> {
    if !value.is_object() {
        error.message = "light must be an object".to_owned();
        return None;
    }

    let mut light = Light::new();
    for name in LIGHT_SCHEMA.paint_names() {
        let Some(member) = value.object_member(&name) else {
            continue;
        };
        if !experimental_style && is_experimental_light_property(&name) {
            let message = format!("light: enable experimental style features to use '{name}'");
            if let Some(warnings) = warnings.as_deref_mut() {
                warnings.push(message);
                continue;
            }
            error.message = message;
            return None;
        }
        if !experimental_style && name == "anchor" && contains_string(&member, EXPERIMENTAL_LIGHT_ANCHOR_PLANET) {
            let message =
                format!("light: enable experimental style features to use anchor '{EXPERIMENTAL_LIGHT_ANCHOR_PLANET}'");
            if let Some(warnings) = warnings.as_deref_mut() {
                warnings.push(message);
                continue;
            }
            error.message = message;
            return None;
        }
        if let Some(conversion_error) = light.set_property(&name, &member, functions) {
            *error = conversion_error;
            return None;
        }
    }

    Some(light)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::util::parse_json;

    fn convert(json: &str) -> Result<Light, String> {
        let mut error = Error::default();
        convert_light(&Convertible::from(&parse_json(json)), &Functions::with_builtins(), &mut error)
            .ok_or(error.message)
    }

    #[test]
    fn a_light_reads_its_properties_and_transitions() {
        let light = convert(
            r#"{"color": {"stops": [[14, "blue"], [16, "red"]]}, "intensity": 0.3, "position": [3, 90, 90],
                "intensity-transition": {"duration": 1000}}"#,
        )
        .unwrap();
        let view = light.style_view();
        assert!(view.anchor().is_undefined());
        assert_eq!(Some(&0.3), view.intensity().as_constant::<f32>());
        assert_eq!(Some(std::time::Duration::from_millis(1000)), view.intensity_transition().duration);
        assert_eq!(None, view.intensity_transition().delay);
        assert!(!view.color().as_expression().unwrap().is_zoom_constant());
        assert_eq!(Some(&Position::new([3.0, 90.0, 90.0])), view.position().as_constant::<Position>());

        let mut light = convert("{}").unwrap();
        let blue = mln_wire::json!("blue");
        assert!(light.set_property("color", &Convertible::from(&blue), &Functions::with_builtins()).is_none());
        assert_eq!(Some(&Color::blue()), light.style_view().color().as_constant::<Color>());
        let error = light.set_property("colour", &Convertible::from(&blue), &Functions::with_builtins());
        assert_eq!(Some("light doesn't support this property"), error.as_ref().map(|error| error.message.as_str()));
    }

    #[test]
    fn an_invalid_light_is_refused_with_a_reason() {
        for (json, error) in [
            ("[]", "light must be an object"),
            (r#"{"intensity": false}"#, "value must be a number"),
            (r#"{"intensity": {"stops": [[15, "red"], [17, "blue"]]}}"#, "Expected number but found string instead."),
            (r#"{"color": 5}"#, "value must be a string"),
            (r#"{"position": [0, 5]}"#, "value must be an array of 3 numbers"),
            (r#"{"anchor": "something"}"#, "value must be a valid enumeration value"),
        ] {
            assert_eq!(Err(error.to_owned()), convert(json).map(|_| ()), "{json}");
        }
    }
}
