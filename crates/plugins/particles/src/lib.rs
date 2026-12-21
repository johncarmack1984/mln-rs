//! The `org.maplibre.mlnrs.plugin.particle-overlay` layer plugin: a sourceless GPU particle
//! overlay for weather and ambient effects (rain, snow, ash, embers) locked to
//! a dual-octave 3D world volume around the camera.
//!
//! Built solely on [`mln_plugin`], [`register`] and [`ParticleOverlayPlugin`]
//! register identically on an in-process `mln_engine::RegistryBuilder` and on a
//! C Plugin ABI host (`mln_plugin_c::RegistryBuilder`).

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(test), warn(clippy::unreachable, clippy::print_stdout, clippy::print_stderr))]

mod camera;
#[cfg(feature = "glsl-es")]
#[rustfmt::skip]
mod glsl;
mod layer;
#[cfg(target_vendor = "apple")]
#[rustfmt::skip]
mod msl;
#[cfg(windows)]
mod hlsl;
mod program;
mod schema;
mod sprite;
mod travel;
#[cfg(feature = "wgsl")]
#[rustfmt::skip]
mod wgsl;

use mln_plugin::{PluginRegistrar, Result};

pub use crate::layer::{LAYER_TYPE, ParticleOverlayInstance, ParticleOverlayPlugin};

/// Adds the `org.maplibre.mlnrs.plugin.particle-overlay` layer type to `registrar`.
///
/// Fails if `registrar` already has a layer type of that name.
pub fn register<R: PluginRegistrar>(registrar: &mut R) -> Result<()> {
    registrar.add_layer_plugin(ParticleOverlayPlugin::new())
}

#[cfg(test)]
mod tests {
    use mln_engine::draw::{Pass, Passes};
    use mln_engine::{RegistryBuilder, Repaint};
    use mln_style::time::Instant;
    use mln_style::{PropertyEvaluationParameters, Style};

    use super::*;

    #[test]
    fn register_adds_particle_overlay_layer_type() {
        let mut builder = RegistryBuilder::new();
        register(&mut builder).unwrap();
        assert!(builder.has_layer_type(LAYER_TYPE));
        assert!(register(&mut builder).is_err(), "duplicate registration must fail");
        let registry = builder.build();
        assert!(registry.layer_type(LAYER_TYPE).is_some());
    }

    #[test]
    fn overlay_idle_and_repaint_contract() {
        type EvalCase<'a> = (&'a str, &'a str, f64, Option<Instant>, Passes, bool);

        let mut builder = RegistryBuilder::new();
        mln_builtins::register_builtins(&mut builder).unwrap();
        register(&mut builder).unwrap();
        let registry = builder.build();
        let layer_type = registry.layer_type(LAYER_TYPE).expect("particle overlay registered");
        let now = Instant::now();

        let eval = |paint_json: &str, zoom: f64, clock: Option<Instant>| -> (Passes, bool) {
            let style_json = format!(
                r#"{{"version": 8, "sources": {{}}, "layers": [{{"id": "fx", "type": "{LAYER_TYPE}", "paint": {paint_json}}}]}}"#
            );
            let style = Style::from_json(registry.style(), &style_json).unwrap();
            let layer_style = style.layer("fx").expect("fx layer").style();
            let mut render_layer = layer_type.create_render_layer(layer_style).expect("render layer");
            let mut params = PropertyEvaluationParameters::new(zoom);
            params.now = clock;
            render_layer.evaluate(&params);
            (render_layer.base().passes(), render_layer.repaint() == Repaint::Now)
        };

        let cases: &[EvalCase<'_>] = &[
            ("active animated", "{}", 10.0, Some(now), Passes::only(Pass::Translucent), true),
            ("static clock", "{}", 10.0, None, Passes::only(Pass::Translucent), false),
            ("frozen at zero", r#"{"particle-time": 0}"#, 10.0, Some(now), Passes::only(Pass::Translucent), false),
            ("frozen positive", r#"{"particle-time": 3.5}"#, 10.0, Some(now), Passes::only(Pass::Translucent), false),
            (
                "motionless",
                r#"{"particle-speed": 0, "particle-turbulence": 0, "particle-spin": 0}"#,
                10.0,
                Some(now),
                Passes::only(Pass::Translucent),
                false,
            ),
            (
                "turbulence only",
                r#"{"particle-speed": 0, "particle-turbulence": 12}"#,
                10.0,
                Some(now),
                Passes::only(Pass::Translucent),
                true,
            ),
            (
                "spin only",
                r#"{"particle-speed": 0, "particle-spin": 45}"#,
                10.0,
                Some(now),
                Passes::only(Pass::Translucent),
                true,
            ),
            ("zero opacity", r#"{"particle-opacity": 0}"#, 10.0, Some(now), Passes::EMPTY, false),
            ("zero density", r#"{"particle-density": 0}"#, 10.0, Some(now), Passes::EMPTY, false),
            ("zero size", r#"{"particle-size": 0}"#, 10.0, Some(now), Passes::EMPTY, false),
            (
                "transparent color",
                r#"{"particle-color": "rgba(255, 255, 255, 0)"}"#,
                10.0,
                Some(now),
                Passes::EMPTY,
                false,
            ),
            (
                "zoom-interpolated density off at z4",
                r#"{"particle-density": ["interpolate", ["linear"], ["zoom"], 4, 0, 8, 4]}"#,
                4.0,
                Some(now),
                Passes::EMPTY,
                false,
            ),
            (
                "zoom-interpolated density on at z6",
                r#"{"particle-density": ["interpolate", ["linear"], ["zoom"], 4, 0, 8, 4]}"#,
                6.0,
                Some(now),
                Passes::only(Pass::Translucent),
                true,
            ),
            (
                "zoom-interpolated size off at z4",
                r#"{"particle-size": ["interpolate", ["linear"], ["zoom"], 4, 0, 8, 6]}"#,
                4.0,
                Some(now),
                Passes::EMPTY,
                false,
            ),
            (
                "zoom-interpolated size on at z6",
                r#"{"particle-size": ["interpolate", ["linear"], ["zoom"], 4, 0, 8, 6]}"#,
                6.0,
                Some(now),
                Passes::only(Pass::Translucent),
                true,
            ),
        ];

        for &(label, paint_json, zoom, clock, expected_passes, expected_repaint) in cases {
            let (passes, repaint) = eval(paint_json, zoom, clock);
            assert_eq!(passes, expected_passes, "{label}: passes mismatch");
            assert_eq!(repaint, expected_repaint, "{label}: needs_repaint mismatch");
        }
    }
}
