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

pub mod slots {
    pub const SKY_COLOR: usize = 0;
    pub const HORIZON_COLOR: usize = 1;
    pub const FOG_COLOR: usize = 2;
    pub const FOG_GROUND_BLEND: usize = 3;
    pub const HORIZON_FOG_BLEND: usize = 4;
    pub const SKY_HORIZON_BLEND: usize = 5;
    pub const ATMOSPHERE_BLEND: usize = 6;
    pub const ATMOSPHERE_RIM_BLEND: usize = 7;
    pub const ATMOSPHERE_HALO_COLOR: usize = 8;
    pub const ATMOSPHERE_HALO_SIZE: usize = 9;
}

const FLAGS: PropertyFlags = PropertyFlags::INTERPOLATED.union(PropertyFlags::TRANSITIONS);

const fn color(name: &'static str, default: Color) -> PropertySpec {
    PropertySpec::paint(name, ValueKind::Color, ConstDefault::Value(Scalar::Color(default))).with_flags(FLAGS)
}

const fn float(name: &'static str, default: f32) -> PropertySpec {
    PropertySpec::paint(name, ValueKind::Float, ConstDefault::Value(Scalar::Float(default))).with_flags(FLAGS)
}

static SKY_PROPERTIES: [PropertySpec; 10] = [
    color("sky-color", Color::rgba(136.0 / 255.0, 198.0 / 255.0, 252.0 / 255.0, 1.0)),
    color("horizon-color", Color::white()),
    color("fog-color", Color::white()),
    float("fog-ground-blend", 0.5),
    float("horizon-fog-blend", 0.8),
    float("sky-horizon-blend", 0.8),
    float("atmosphere-blend", 0.8),
    float("org.maplibre.mlnrs:atmosphere-rim-blend", NO_NUMBER),
    color("org.maplibre.mlnrs:atmosphere-halo-color", Color::rgba(0.0, 0.0, 0.0, 0.0)),
    float("org.maplibre.mlnrs:atmosphere-halo-size", 0.08),
];
static SKY_BY_NAME: [u8; SKY_PROPERTIES.len()] = PropertySetSchema::sorted_by_name(&SKY_PROPERTIES);

pub static SKY_SCHEMA: PropertySetSchema = crate::static_property_set_schema!(&SKY_PROPERTIES, &SKY_BY_NAME);

/// Zero-cost `Copy` typed view over evaluated sky paint properties.
#[derive(Clone, Copy, Debug)]
pub struct SkyPaint<'a> {
    values: &'a EvaluatedProperties,
}

impl<'a> SkyPaint<'a> {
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
    pub fn sky_color(self) -> Color {
        self.values.slot(slots::SKY_COLOR).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn horizon_color(self) -> Color {
        self.values.slot(slots::HORIZON_COLOR).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn fog_color(self) -> Color {
        self.values.slot(slots::FOG_COLOR).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn fog_ground_blend(self) -> f32 {
        self.values.slot(slots::FOG_GROUND_BLEND).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn horizon_fog_blend(self) -> f32 {
        self.values.slot(slots::HORIZON_FOG_BLEND).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn sky_horizon_blend(self) -> f32 {
        self.values.slot(slots::SKY_HORIZON_BLEND).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_blend(self) -> f32 {
        self.values.slot(slots::ATMOSPHERE_BLEND).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_rim_blend(self) -> f32 {
        self.values.slot(slots::ATMOSPHERE_RIM_BLEND).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_halo_color(self) -> Color {
        self.values.slot(slots::ATMOSPHERE_HALO_COLOR).uniform_copy()
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_halo_size(self) -> f32 {
        self.values.slot(slots::ATMOSPHERE_HALO_SIZE).uniform_copy()
    }

    /// Resolves the physical Rayleigh rim visibility in `[0, 1]`, falling back
    /// to `atmosphere_blend` when `atmosphere_rim_blend` is unset.
    #[must_use]
    pub fn resolved_atmosphere_rim_blend(self) -> f32 {
        let raw = self.atmosphere_rim_blend();
        let value = if raw <= NO_NUMBER { self.atmosphere_blend() } else { raw };
        value.clamp(0.0, 1.0)
    }
}

/// Zero-cost `Copy` typed view over unevaluated sky paint properties.
#[derive(Clone, Copy, Debug)]
pub struct SkyPaintStyle<'a> {
    values: &'a PaintValues,
}

impl<'a> SkyPaintStyle<'a> {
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
    pub fn sky_color(self) -> &'a PropValue {
        self.values.slot(slots::SKY_COLOR)
    }

    #[inline]
    #[must_use]
    pub fn sky_color_transition(self) -> PropertyTransition {
        self.values.transition_at(slots::SKY_COLOR)
    }

    #[inline]
    #[must_use]
    pub fn horizon_color(self) -> &'a PropValue {
        self.values.slot(slots::HORIZON_COLOR)
    }

    #[inline]
    #[must_use]
    pub fn fog_color(self) -> &'a PropValue {
        self.values.slot(slots::FOG_COLOR)
    }

    #[inline]
    #[must_use]
    pub fn fog_ground_blend(self) -> &'a PropValue {
        self.values.slot(slots::FOG_GROUND_BLEND)
    }

    #[inline]
    #[must_use]
    pub fn horizon_fog_blend(self) -> &'a PropValue {
        self.values.slot(slots::HORIZON_FOG_BLEND)
    }

    #[inline]
    #[must_use]
    pub fn sky_horizon_blend(self) -> &'a PropValue {
        self.values.slot(slots::SKY_HORIZON_BLEND)
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_blend(self) -> &'a PropValue {
        self.values.slot(slots::ATMOSPHERE_BLEND)
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_rim_blend(self) -> &'a PropValue {
        self.values.slot(slots::ATMOSPHERE_RIM_BLEND)
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_halo_color(self) -> &'a PropValue {
        self.values.slot(slots::ATMOSPHERE_HALO_COLOR)
    }

    #[inline]
    #[must_use]
    pub fn atmosphere_halo_size(self) -> &'a PropValue {
        self.values.slot(slots::ATMOSPHERE_HALO_SIZE)
    }
}

/// The style's sky.
#[derive(Clone, Debug, PartialEq)]
pub struct Sky {
    pub properties: PaintValues,
}

impl Default for Sky {
    fn default() -> Self {
        Self { properties: PaintValues::new(&SKY_SCHEMA) }
    }
}

impl Sky {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn schema() -> &'static PropertySetSchema {
        &SKY_SCHEMA
    }

    #[inline]
    #[must_use]
    pub fn style_view(&self) -> SkyPaintStyle<'_> {
        SkyPaintStyle::new(&self.properties)
    }

    #[must_use]
    pub fn untransitioned(&self) -> TransitioningProperties {
        self.properties.untransitioned(&SKY_SCHEMA)
    }

    #[must_use]
    pub fn transitioned(
        &self,
        parameters: &TransitionParameters,
        prior: TransitioningProperties,
    ) -> TransitioningProperties {
        self.properties.transitioned(&SKY_SCHEMA, parameters, prior)
    }

    /// Sets a property (or `<name>-transition`) from a style JSON value,
    /// whose expressions parse against `functions`.
    pub fn set_property(&mut self, name: &str, value: &Convertible<'_>, functions: &Arc<Functions>) -> Option<Error> {
        match self.properties.set_property(&SKY_SCHEMA, name, value, functions) {
            Ok(()) => None,
            Err(SetPropertyError::Invalid(error)) => Some(error),
            Err(SetPropertyError::Unknown) => Some(Error::new("sky doesn't support this property")),
        }
    }

    #[must_use]
    pub fn property(&self, name: &str) -> StyleProperty {
        let Some((slot, is_transition)) = SKY_SCHEMA.resolve_paint(name) else {
            return StyleProperty::default();
        };
        let enum_spec = SKY_SCHEMA.get(slot).and_then(|s| s.enum_spec.as_ref());
        self.properties.get(slot).map_or_else(StyleProperty::default, |p| p.style_property(enum_spec, is_transition))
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
    convert_sky_with(value, functions, true, None, error)
}

/// Converts the style's `sky`, enforcing `experimental_style`. When `warnings`
/// is `Some` (style document load), disabled experimental properties record a
/// warning and are skipped rather than failing the whole sky object.
pub(crate) fn convert_sky_with(
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    experimental_style: bool,
    mut warnings: Option<&mut Vec<String>>,
    error: &mut Error,
) -> Option<Sky> {
    if !value.is_object() {
        error.message = "sky must be an object".to_owned();
        return None;
    }

    let mut sky = Sky::new();
    for name in SKY_SCHEMA.paint_names() {
        let Some(member) = value.object_member(&name) else {
            continue;
        };
        if !experimental_style && is_experimental_sky_property(&name) {
            let message = format!("sky: enable experimental style features to use '{name}'");
            if let Some(warnings) = warnings.as_deref_mut() {
                warnings.push(message);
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
        let options = sky.style_view().sky_color_transition();
        assert_eq!(Some(std::time::Duration::from_millis(1000)), options.duration);
        assert_eq!(Some(std::time::Duration::from_millis(20)), options.delay);
    }
}
