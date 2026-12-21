//! Paint property schema, slot constants, enums, and evaluated parameter
//! extraction for `org.maplibre.mlnrs.plugin.particle-overlay`.

use mln_plugin::{Color, EvaluatedLayer, LayerBlend, PropertyDefault, PropertyDesc};

/// Maximum particle slots per octave (two octaves are drawn).
pub(crate) const MAX_OCTAVE_COUNT: f32 = 16_384.0;

/// Style-spec blend mode names matching `mln_style::types::LayerBlendType`.
pub(crate) const LAYER_BLEND_VARIANTS: &[&str] = &[
    "normal",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "color-dodge",
    "color-burn",
    "hard-light",
    "soft-light",
    "difference",
    "exclusion",
    "hue",
    "saturation",
    "color",
    "luminosity",
    "plus-lighter",
];

/// Maps a `particle-layer-blend` enum index to [`LayerBlend`].
#[must_use]
pub(crate) const fn layer_blend_from_index(index: u32) -> LayerBlend {
    match index {
        1 => LayerBlend::Multiply,
        2 => LayerBlend::Screen,
        3 => LayerBlend::Overlay,
        4 => LayerBlend::Darken,
        5 => LayerBlend::Lighten,
        6 => LayerBlend::ColorDodge,
        7 => LayerBlend::ColorBurn,
        8 => LayerBlend::HardLight,
        9 => LayerBlend::SoftLight,
        10 => LayerBlend::Difference,
        11 => LayerBlend::Exclusion,
        12 => LayerBlend::Hue,
        13 => LayerBlend::Saturation,
        14 => LayerBlend::Color,
        15 => LayerBlend::Luminosity,
        16 => LayerBlend::PlusLighter,
        _ => LayerBlend::Normal,
    }
}

/// Sprite sampling mode packed into `ParticleOverlayUbo::sprite.x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum SpriteMode {
    /// No image set: procedural blurred disc or capsule.
    Procedural = 0,
    /// Premultiplied RGBA style image tinted by `particle-color`.
    Rgba = 1,
    /// Signed-distance-field style image tinted by `particle-color`.
    Sdf = 2,
}

// ---------------------------------------------------------------------------
// Paint property slots (0..16)
// ---------------------------------------------------------------------------

pub(crate) const SLOT_DENSITY: u32 = 0;
pub(crate) const SLOT_COLOR: u32 = 1;
pub(crate) const SLOT_OPACITY: u32 = 2;
pub(crate) const SLOT_LAYER_BLEND: u32 = 3;
pub(crate) const SLOT_SIZE: u32 = 4;
pub(crate) const SLOT_BLUR: u32 = 5;
pub(crate) const SLOT_IMAGE: u32 = 6;
pub(crate) const SLOT_DIRECTION: u32 = 7;
pub(crate) const SLOT_ELEVATION: u32 = 8;
pub(crate) const SLOT_SPREAD: u32 = 9;
pub(crate) const SLOT_SPEED: u32 = 10;
pub(crate) const SLOT_STRETCH: u32 = 11;
pub(crate) const SLOT_TURBULENCE: u32 = 12;
pub(crate) const SLOT_SPIN: u32 = 13;
pub(crate) const SLOT_SEED: u32 = 14;
pub(crate) const SLOT_TIME: u32 = 15;

/// Paint property table for `org.maplibre.mlnrs.plugin.particle-overlay`.
pub(crate) const OVERLAY_PROPERTIES: &[PropertyDesc<'static>] = &[
    PropertyDesc::paint("particle-density", PropertyDefault::Float(2.0)),
    PropertyDesc::paint("particle-color", PropertyDefault::Color(Color::WHITE)),
    PropertyDesc::paint("particle-opacity", PropertyDefault::Float(1.0)),
    PropertyDesc::paint(
        "particle-layer-blend",
        PropertyDefault::Enum { variants: LAYER_BLEND_VARIANTS, default_index: 0 },
    )
    .with_transitions(false),
    PropertyDesc::paint("particle-size", PropertyDefault::Float(6.0)),
    PropertyDesc::paint("particle-blur", PropertyDefault::Float(0.5)),
    PropertyDesc::paint("particle-image", PropertyDefault::String("")).with_transitions(false),
    PropertyDesc::paint("particle-direction", PropertyDefault::RotationDegrees(0.0)),
    PropertyDesc::paint("particle-elevation", PropertyDefault::Float(-90.0)),
    PropertyDesc::paint("particle-spread", PropertyDefault::Float(10.0)),
    PropertyDesc::paint("particle-speed", PropertyDefault::Float(80.0)),
    PropertyDesc::paint("particle-stretch", PropertyDefault::Float(0.0)),
    PropertyDesc::paint("particle-turbulence", PropertyDefault::Float(0.0)),
    PropertyDesc::paint("particle-spin", PropertyDefault::Float(0.0)),
    PropertyDesc::paint("particle-seed", PropertyDefault::Float(0.0)).with_transitions(false),
    PropertyDesc::paint("particle-time", PropertyDefault::Float(-1.0)).with_transitions(false),
];

/// Returns whether the evaluated overlay layer can produce any visible pixels.
#[must_use]
pub(crate) fn overlay_is_visible(evaluated: EvaluatedLayer<'_>) -> bool {
    let opacity = evaluated.paint_f32(SLOT_OPACITY).unwrap_or(1.0);
    let density = evaluated.paint_f32(SLOT_DENSITY).unwrap_or(2.0);
    let color_a = evaluated.paint_color(SLOT_COLOR).unwrap_or(Color::WHITE).a;
    let size = evaluated.paint_f32(SLOT_SIZE).unwrap_or(6.0);
    opacity > 0.0 && density > 0.0 && color_a > 0.0 && size > 0.0
}

/// Returns whether the evaluated overlay layer has any time-dependent motion.
#[must_use]
pub(crate) fn overlay_has_motion(evaluated: EvaluatedLayer<'_>) -> bool {
    let speed = evaluated.paint_f32(SLOT_SPEED).unwrap_or(80.0);
    let turbulence = evaluated.paint_f32(SLOT_TURBULENCE).unwrap_or(0.0);
    let spin = evaluated.paint_f32(SLOT_SPIN).unwrap_or(0.0);
    speed > 0.0 || turbulence > 0.0 || spin > 0.0
}

/// Evaluated and clamped paint properties for one `org.maplibre.mlnrs.plugin.particle-overlay`
/// frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OverlayProps {
    pub(crate) density: f32,
    pub(crate) color: Color,
    pub(crate) opacity: f32,
    pub(crate) layer_blend: LayerBlend,
    pub(crate) size: f32,
    pub(crate) blur: f32,
    pub(crate) direction_deg: f32,
    pub(crate) elevation_deg: f32,
    pub(crate) spread_deg: f32,
    pub(crate) speed: f32,
    pub(crate) stretch: f32,
    pub(crate) turbulence: f32,
    pub(crate) spin_deg_s: f32,
    pub(crate) seed: f32,
    /// The `particle-time` override in seconds, if it fixes the time.
    pub(crate) fixed_time_s: Option<f32>,
}

impl OverlayProps {
    /// Reads and clamps all paint properties from `evaluated`.
    #[must_use]
    pub(crate) fn read(evaluated: EvaluatedLayer<'_>) -> Self {
        let density = evaluated.paint_f32(SLOT_DENSITY).unwrap_or(2.0).max(0.0);
        let color = evaluated.paint_color(SLOT_COLOR).unwrap_or(Color::WHITE);
        let opacity = evaluated.paint_f32(SLOT_OPACITY).unwrap_or(1.0).clamp(0.0, 1.0);
        let layer_blend = layer_blend_from_index(evaluated.paint_enum(SLOT_LAYER_BLEND).unwrap_or(0));
        let size = evaluated.paint_f32(SLOT_SIZE).unwrap_or(6.0).clamp(0.0, 512.0);
        let blur = evaluated.paint_f32(SLOT_BLUR).unwrap_or(0.5).clamp(0.0, 1.0);
        let direction_deg = evaluated.paint_rotation_degrees(SLOT_DIRECTION).unwrap_or(0.0);
        let elevation_deg = evaluated.paint_f32(SLOT_ELEVATION).unwrap_or(-90.0).clamp(-90.0, 90.0);
        let spread_deg = evaluated.paint_f32(SLOT_SPREAD).unwrap_or(10.0).clamp(0.0, 180.0);
        let speed = evaluated.paint_f32(SLOT_SPEED).unwrap_or(80.0).clamp(0.0, 10_000.0);
        let stretch = evaluated.paint_f32(SLOT_STRETCH).unwrap_or(0.0).clamp(0.0, 2.0);
        let turbulence = evaluated.paint_f32(SLOT_TURBULENCE).unwrap_or(0.0).clamp(0.0, 2_000.0);
        let spin_deg_s = evaluated.paint_f32(SLOT_SPIN).unwrap_or(0.0).clamp(0.0, 3_600.0);
        let seed = evaluated.paint_f32(SLOT_SEED).unwrap_or(0.0).clamp(0.0, 65_535.0).floor();
        let particle_time = evaluated.paint_f32(SLOT_TIME).unwrap_or(-1.0);
        let fixed_time_s = (particle_time.is_finite() && particle_time >= 0.0).then_some(particle_time);

        Self {
            density,
            color,
            opacity,
            layer_blend,
            size,
            blur,
            direction_deg,
            elevation_deg,
            spread_deg,
            speed,
            stretch,
            turbulence,
            spin_deg_s,
            seed,
            fixed_time_s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn property_table_slots_and_transitions_match_schema() {
        assert_eq!(OVERLAY_PROPERTIES.len(), 16);
        assert_eq!(OVERLAY_PROPERTIES[SLOT_DENSITY as usize].name, "particle-density");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_COLOR as usize].name, "particle-color");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_OPACITY as usize].name, "particle-opacity");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_LAYER_BLEND as usize].name, "particle-layer-blend");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_SIZE as usize].name, "particle-size");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_BLUR as usize].name, "particle-blur");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_IMAGE as usize].name, "particle-image");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_DIRECTION as usize].name, "particle-direction");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_ELEVATION as usize].name, "particle-elevation");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_SPREAD as usize].name, "particle-spread");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_SPEED as usize].name, "particle-speed");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_STRETCH as usize].name, "particle-stretch");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_TURBULENCE as usize].name, "particle-turbulence");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_SPIN as usize].name, "particle-spin");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_SEED as usize].name, "particle-seed");
        assert_eq!(OVERLAY_PROPERTIES[SLOT_TIME as usize].name, "particle-time");

        for prop in OVERLAY_PROPERTIES {
            assert!(prop.name.starts_with("particle-"), "property '{}' must use particle-* prefix", prop.name);
            let non_transitioning =
                matches!(prop.name, "particle-layer-blend" | "particle-image" | "particle-seed" | "particle-time");
            assert_eq!(prop.transitions, !non_transitioning, "unexpected transition flag for '{}'", prop.name);
        }
    }

    #[test]
    fn layer_blend_indices_cover_all_variants() {
        assert_eq!(LAYER_BLEND_VARIANTS.len(), 17);
        assert_eq!(layer_blend_from_index(0), LayerBlend::Normal);
        assert_eq!(layer_blend_from_index(1), LayerBlend::Multiply);
        assert_eq!(layer_blend_from_index(2), LayerBlend::Screen);
        assert_eq!(layer_blend_from_index(16), LayerBlend::PlusLighter);
        assert_eq!(layer_blend_from_index(99), LayerBlend::Normal);
    }
}
