use std::sync::Arc;

use crate::color::Color;
use crate::conversion::{Convertible, Error};
use crate::expression::Functions;
use crate::interpolate::NO_NUMBER;
use crate::layer::NoProperties;
use crate::property::stage::{PossiblyEvaluated, PropertySet, Stage, Transitionable};
use crate::property::table::{self, InPlace, Properties, SetPropertyError, StyleProperty};

/// The sky's properties.
#[derive(Clone, Debug, Default, PartialEq, PropertySet)]
#[property_set(paint, crate = crate)]
pub struct SkyProperties<S: Stage = Transitionable> {
    #[property(
        default = Color::rgba(136.0_f32 / 255.0_f32, 198.0_f32 / 255.0_f32, 252.0_f32 / 255.0_f32, 1.0_f32)
    )]
    pub sky_color: S::Of<Color>,
    #[property(default = Color::white())]
    pub horizon_color: S::Of<Color>,
    #[property(default = Color::white())]
    pub fog_color: S::Of<Color>,
    #[property(default = 0.5_f32)]
    pub fog_ground_blend: S::Of<f32>,
    #[property(default = 0.8_f32)]
    pub horizon_fog_blend: S::Of<f32>,
    #[property(default = 0.8_f32)]
    pub sky_horizon_blend: S::Of<f32>,
    #[property(default = 0.8_f32)]
    pub atmosphere_blend: S::Of<f32>,
    /// Experimental: physical Rayleigh atmosphere visibility along the planet's
    /// limb and outer shell (`NO_NUMBER` inherits `atmosphere_blend`).
    #[property(name = "org.maplibre.mlnrs:atmosphere-rim-blend", default = NO_NUMBER)]
    pub atmosphere_rim_blend: S::Of<f32>,
    /// Experimental: soft atmospheric halo glow color around the globe's limb.
    #[property(name = "org.maplibre.mlnrs:atmosphere-halo-color", default = Color::rgba(0.0, 0.0, 0.0, 0.0))]
    pub atmosphere_halo_color: S::Of<Color>,
    /// Experimental: extent of the soft outer halo in planet radii.
    #[property(name = "org.maplibre.mlnrs:atmosphere-halo-size", default = 0.08_f32)]
    pub atmosphere_halo_size: S::Of<f32>,
}

impl SkyProperties<PossiblyEvaluated> {
    /// Resolves the physical Rayleigh rim visibility in `[0, 1]`, falling back
    /// to `atmosphere_blend` when `atmosphere_rim_blend` is unset.
    #[must_use]
    pub fn resolved_atmosphere_rim_blend(&self) -> f32 {
        let raw = *self.atmosphere_rim_blend.uniform();
        let value = if raw <= NO_NUMBER { *self.atmosphere_blend.uniform() } else { raw };
        value.clamp(0.0, 1.0)
    }
}

/// The style's sky.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sky {
    pub properties: SkyProperties,
}

impl Properties for Sky {
    type Paint = SkyProperties;
    type Layout = NoProperties;

    fn paint(&self) -> &SkyProperties {
        &self.properties
    }

    fn paint_mut(&mut self) -> &mut SkyProperties {
        &mut self.properties
    }
}

impl Sky {
    #[must_use]
    pub fn new() -> Self {
        Sky::default()
    }

    /// Sets a property (or `<name>-transition`) from a style JSON value,
    /// whose expressions parse against `functions`.
    pub fn set_property(&mut self, name: &str, value: &Convertible<'_>, functions: &Arc<Functions>) -> Option<Error> {
        match table::set_property(&mut InPlace(self), name, None, value, functions) {
            Ok(()) => None,
            Err(SetPropertyError::Invalid(error)) => Some(error),
            Err(SetPropertyError::Unknown) => Some(Error::new("sky doesn't support this property")),
        }
    }

    #[must_use]
    pub fn property(&self, name: &str) -> StyleProperty {
        table::property(self, name)
    }
}

/// Experimental `sky` property names gated behind `enable_experimental_style()`.
const EXPERIMENTAL_SKY_PROPERTIES: [&str; 3] = [
    "org.maplibre.mlnrs:atmosphere-rim-blend",
    "org.maplibre.mlnrs:atmosphere-halo-color",
    "org.maplibre.mlnrs:atmosphere-halo-size",
];

fn is_experimental_sky_property(name: &str) -> bool {
    let base = name.strip_suffix("-transition").unwrap_or(name);
    EXPERIMENTAL_SKY_PROPERTIES.contains(&base)
}

/// Converts the style's `sky`, whose expressions parse against `functions`.
pub fn convert_sky(value: &Convertible<'_>, functions: &Arc<Functions>, error: &mut Error) -> Option<Sky> {
    convert_sky_with(value, functions, true, false, error)
}

/// Converts the style's `sky`, enforcing `experimental_style`. When
/// `skip_experimental` is true (style document load), disabled experimental
/// properties warn and are skipped rather than failing the whole sky object.
pub(crate) fn convert_sky_with(
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    experimental_style: bool,
    skip_experimental: bool,
    error: &mut Error,
) -> Option<Sky> {
    if !value.is_object() {
        error.message = "sky must be an object".to_owned();
        return None;
    }

    let mut sky = Sky::new();
    for name in table::names::<Sky>() {
        let Some(member) = value.object_member(&name) else {
            continue;
        };
        if !experimental_style && is_experimental_sky_property(&name) {
            let message = format!("sky: enable experimental style features to use '{name}'");
            if skip_experimental {
                tracing::warn!(target: crate::log_target::PARSE_STYLE, error = %message, "Style sky property is invalid");
                continue;
            }
            error.message = message;
            return None;
        }
        if let Some(conversion_error) = sky.set_property(&name, &member, functions) {
            *error = conversion_error;
            return None;
        }
    }

    Some(sky)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sky_that_doesnt_convert_says_why() {
        // (sky, error)
        let cases = [
            ("[]", "sky must be an object"),
            (r#"{"atmosphere-blend": "opaque"}"#, "value must be a number"),
            (r#"{"sky-color": 5}"#, "value must be a string"),
        ];
        for (json, message) in cases {
            let json: mln_wire::json::Value = mln_wire::json::parse_str(json).expect("JSON");
            let mut error = Error::default();
            assert_eq!(None, convert_sky(&Convertible::from(&json), &Functions::with_builtins(), &mut error), "{json}");
            assert_eq!(message, error.message, "{json}");
        }
    }

    #[test]
    fn a_sky_property_reads_its_transition() {
        let json = mln_wire::json!({
            "sky-color": "#123456",
            "sky-color-transition": {"duration": 1000, "delay": 20},
        });
        let mut error = Error::default();
        let sky = convert_sky(&Convertible::from(&json), &Functions::with_builtins(), &mut error).expect("sky");
        let options = &sky.properties.sky_color.options;
        assert_eq!(Some(std::time::Duration::from_millis(1000)), options.duration);
        assert_eq!(Some(std::time::Duration::from_millis(20)), options.delay);
    }
}
