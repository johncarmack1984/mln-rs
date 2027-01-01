use std::sync::Arc;

use crate::color::Color;
use crate::conversion::{Convertible, Error};
use crate::expression::Functions;
use crate::interpolate::NO_NUMBER;
use crate::layer::NoProperties;
use crate::property::stage::{PossiblyEvaluated, PropertySet, Stage, Transitionable};
use crate::property::table::{self, InPlace, Properties, SetPropertyError, StyleProperty};
use crate::types::{LightAnchorType, Position};

/// The light's properties.
#[derive(Clone, Debug, Default, PartialEq, PropertySet)]
#[property_set(paint, crate = crate)]
pub struct LightProperties<S: Stage = Transitionable> {
    #[property(default = LightAnchorType::Viewport)]
    pub anchor: S::Of<LightAnchorType>,
    #[property(default = Position::new([1.15_f32, 210.0_f32, 30.0_f32]))]
    pub position: S::Of<Position>,
    #[property(default = Color::white())]
    pub color: S::Of<Color>,
    #[property(default = 0.5_f32)]
    pub intensity: S::Of<f32>,
    #[property(default = 0.0_f32)]
    pub shadow_intensity: S::Of<f32>,
    /// [`Color::NONE`] inherits the directional light's `color`.
    #[property(default = Color::NONE)]
    pub ambient_color: S::Of<Color>,
    /// [`NO_NUMBER`] gives the ambient light an intensity of `1 - intensity`.
    #[property(default = NO_NUMBER)]
    pub ambient_intensity: S::Of<f32>,
    /// Default lighting mix for draped ground layers (`0` = unlit, `1` = fully lit).
    #[property(name = "org.maplibre.mlnrs:ground-lighting-mix", default = 0.0_f32)]
    pub ground_lighting_mix: S::Of<f32>,
}

impl LightProperties<PossiblyEvaluated> {
    /// The ambient override for this frame, with either missing component
    /// derived from the evaluated directional light. Without an override,
    /// surfaces keep their own implicit ambient shading.
    #[must_use]
    pub fn ambient(&self) -> Option<(Color, f32)> {
        let color = *self.ambient_color.uniform();
        let intensity = *self.ambient_intensity.uniform();
        if color == Color::NONE && intensity == NO_NUMBER {
            return None;
        }
        Some((
            if color == Color::NONE { *self.color.uniform() } else { color },
            if intensity == NO_NUMBER { 1.0 - self.intensity.uniform() } else { intensity },
        ))
    }

    /// Resolves a draped ground layer's lighting mix in `[0, 1]`, falling back
    /// to `ground_lighting_mix` when `layer_mix` is unset ([`NO_NUMBER`]).
    #[must_use]
    pub fn resolved_ground_lighting_mix(&self, layer_mix: f32) -> f32 {
        let raw = if layer_mix <= NO_NUMBER { *self.ground_lighting_mix.uniform() } else { layer_mix };
        raw.clamp(0.0, 1.0)
    }
}

/// The style's light.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Light {
    pub properties: LightProperties,
}

impl Properties for Light {
    type Paint = LightProperties;
    type Layout = NoProperties;

    fn paint(&self) -> &LightProperties {
        &self.properties
    }

    fn paint_mut(&mut self) -> &mut LightProperties {
        &mut self.properties
    }
}

impl Light {
    #[must_use]
    pub fn new() -> Self {
        Light::default()
    }

    /// Sets a property (or `<name>-transition`) from a style JSON value,
    /// whose expressions parse against `functions`.
    pub fn set_property(&mut self, name: &str, value: &Convertible<'_>, functions: &Arc<Functions>) -> Option<Error> {
        match table::set_property(&mut InPlace(self), name, None, value, functions) {
            Ok(()) => None,
            Err(SetPropertyError::Invalid(error)) => Some(error),
            Err(SetPropertyError::Unknown) => Some(Error::new("light doesn't support this property")),
        }
    }

    #[must_use]
    pub fn property(&self, name: &str) -> StyleProperty {
        table::property(self, name)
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
    if value.to_string().as_deref() == Some(needle) {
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
    convert_light_with(value, functions, true, false, error)
}

/// Converts the style's `light`, enforcing `experimental_style`. When
/// `skip_experimental` is true (style document load), disabled experimental
/// properties warn and are skipped rather than failing the whole light object.
pub(crate) fn convert_light_with(
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    experimental_style: bool,
    skip_experimental: bool,
    error: &mut Error,
) -> Option<Light> {
    if !value.is_object() {
        error.message = "light must be an object".to_owned();
        return None;
    }

    let mut light = Light::new();
    for name in table::names::<Light>() {
        let Some(member) = value.object_member(&name) else {
            continue;
        };
        if !experimental_style && is_experimental_light_property(&name) {
            let message = format!("light: enable experimental style features to use '{name}'");
            if skip_experimental {
                tracing::warn!(target: crate::log_target::PARSE_STYLE, error = %message, "Style light property is invalid");
                continue;
            }
            error.message = message;
            return None;
        }
        if !experimental_style && name == "anchor" && contains_string(&member, EXPERIMENTAL_LIGHT_ANCHOR_PLANET) {
            let message =
                format!("light: enable experimental style features to use anchor '{EXPERIMENTAL_LIGHT_ANCHOR_PLANET}'");
            if skip_experimental {
                tracing::warn!(target: crate::log_target::PARSE_STYLE, error = %message, "Style light property is invalid");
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
    use crate::property::value::StyleValue as _;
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
        let properties = &light.properties;
        assert!(properties.anchor.value.is_undefined());
        assert_eq!(Some(&0.3), properties.intensity.value.as_constant());
        assert_eq!(Some(std::time::Duration::from_millis(1000)), properties.intensity.options.duration);
        assert_eq!(None, properties.intensity.options.delay);
        assert!(!properties.color.value.as_expression().unwrap().is_zoom_constant());
        assert_eq!(Some(&Position::new([3.0, 90.0, 90.0])), properties.position.value.as_constant());

        let mut light = convert("{}").unwrap();
        let blue = mln_wire::json!("blue");
        assert!(light.set_property("color", &Convertible::from(&blue), &Functions::with_builtins()).is_none());
        assert_eq!(Some(&Color::blue()), light.properties.color.value.as_constant());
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
