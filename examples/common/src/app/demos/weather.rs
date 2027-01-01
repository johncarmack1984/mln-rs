//! Showcase: "Weather" (`mln-rs-particles`).
//!
//! GPU-instanced volumetric particles overlaid directly on whichever style,
//! 3D terrain, or projection the user currently has loaded: rain streaks,
//! fluttering snow, glowing embers, and spinning autumn leaves using a
//! procedural SDF style image.
//!
//! Embers stack three layers that share particle positions: a `multiply` soot
//! halo, then a soft `plus-lighter` glow and a small hot core. Light only adds,
//! so on a light map the glow and core alone would wash out to white; the soot
//! darkens the map under each ember so the light has somewhere to go. On a dark
//! map the soot barely changes anything and the embers glow as pure light.
//!
//! Every preset keeps its own layers in the style, and only the selected
//! preset's are opaque. Switching effects crossfades their `particle-opacity`,
//! so one effect fades out as the next fades in rather than morphing into it.

use mln_particles::LAYER_TYPE;
use mln_style::bitmap::PremultipliedImage;
use mln_style::image::StyleImage;
use mln_style::size::Size;
use mln_wire::json;

use crate::app::{Base, Demo, DemoInfo, Scene, Ui};

const LEAF_IMAGE_ID: &str = "app-weather-leaf";
const FROZEN_TIME_S: f64 = 12.5;
/// How long switching effects takes to fade one out and the next in.
const FADE_MS: u32 = 600;

/// How one layer of a preset draws its particles. Every pass leaves
/// `particle-seed` at its default, so a preset's layers place the same
/// particles at the same positions.
#[derive(Clone, Copy)]
struct Pass {
    id: &'static str,
    color: &'static str,
    opacity: f64,
    layer_blend: &'static str,
    size: f64,
    blur: f64,
}

#[derive(Clone, Copy)]
struct PresetSpec {
    effect: &'static str,
    /// The preset's layers, bottom to top.
    passes: &'static [Pass],
    image: &'static str,
    base_elevation: f64,
    wind_elevation_shift: f64,
    spread: f64,
    base_speed: f64,
    wind_speed_boost: f64,
    stretch: f64,
    base_turbulence: f64,
    wind_turbulence_boost: f64,
    spin: f64,
}

const RAIN: PresetSpec = PresetSpec {
    effect: "rain",
    passes: &[Pass {
        id: "app-weather-rain",
        color: "rgba(195, 222, 255, 0.72)",
        opacity: 1.0,
        layer_blend: "normal",
        size: 2.2,
        blur: 0.25,
    }],
    image: "",
    base_elevation: -86.0,
    wind_elevation_shift: 28.0,
    spread: 5.0,
    base_speed: 480.0,
    wind_speed_boost: 260.0,
    stretch: 0.048,
    base_turbulence: 4.0,
    wind_turbulence_boost: 16.0,
    spin: 0.0,
};

const SNOW: PresetSpec = PresetSpec {
    effect: "snow",
    passes: &[Pass {
        id: "app-weather-snow",
        color: "rgba(248, 252, 255, 0.92)",
        opacity: 1.0,
        layer_blend: "normal",
        size: 5.5,
        blur: 0.65,
    }],
    image: "",
    base_elevation: -84.0,
    wind_elevation_shift: 42.0,
    spread: 18.0,
    base_speed: 52.0,
    wind_speed_boost: 75.0,
    stretch: 0.0,
    base_turbulence: 22.0,
    wind_turbulence_boost: 44.0,
    spin: 75.0,
};

const EMBERS: PresetSpec = PresetSpec {
    effect: "embers",
    passes: &[
        // A `particle-blur` of 1 fades from the center out, so the soot and
        // glow have no solid disc or hard rim.
        Pass {
            id: "app-weather-embers-soot",
            color: "#5a200c",
            opacity: 0.55,
            layer_blend: "multiply",
            size: 12.0,
            blur: 1.0,
        },
        Pass {
            id: "app-weather-embers-glow",
            color: "#ff4a0a",
            opacity: 0.5,
            layer_blend: "plus-lighter",
            size: 9.0,
            blur: 1.0,
        },
        Pass {
            id: "app-weather-embers-core",
            color: "#ffd48a",
            opacity: 1.0,
            layer_blend: "plus-lighter",
            size: 2.5,
            blur: 0.6,
        },
    ],
    image: "",
    base_elevation: 72.0,
    wind_elevation_shift: -36.0,
    spread: 24.0,
    base_speed: 90.0,
    wind_speed_boost: 120.0,
    stretch: 0.016,
    base_turbulence: 28.0,
    wind_turbulence_boost: 52.0,
    spin: 0.0,
};

const LEAVES: PresetSpec = PresetSpec {
    effect: "leaves",
    passes: &[Pass {
        id: "app-weather-leaves",
        color: "#e06a2b",
        opacity: 0.92,
        layer_blend: "normal",
        size: 14.0,
        blur: 0.0,
    }],
    image: LEAF_IMAGE_ID,
    base_elevation: -70.0,
    wind_elevation_shift: 42.0,
    spread: 24.0,
    base_speed: 65.0,
    wind_speed_boost: 95.0,
    stretch: 0.0,
    base_turbulence: 30.0,
    wind_turbulence_boost: 60.0,
    spin: 135.0,
};

/// Every preset, in the order their layers stack.
const PRESETS: [PresetSpec; 4] = [RAIN, SNOW, EMBERS, LEAVES];

/// Every preset's layer ids.
fn layer_ids() -> impl Iterator<Item = &'static str> {
    PRESETS.iter().flat_map(|preset| preset.passes).map(|pass| pass.id)
}

/// Generates a crisp 32×32 analytical SDF silhouette of a pointed leaf with a
/// short stem, using MapLibre's `0.75` SDF contour convention.
fn leaf_sdf_image() -> StyleImage {
    const DIM: u32 = 32;
    let half = DIM as f32 * 0.5;
    let mut data = Vec::with_capacity((DIM * DIM * 4) as usize);
    for y in 0..DIM {
        let v = (y as f32 + 0.5) / half - 1.0;
        let v_body = v + 0.08;
        let stem_dy = v - v.clamp(0.56, 0.84);
        for x in 0..DIM {
            let u = (x as f32 + 0.5) / half - 1.0;
            // Pointed leaf body: intersection of two symmetric circles.
            let d_body = ((u - 0.48).hypot(v_body) - 0.84).max((u + 0.48).hypot(v_body) - 0.84);
            let d_stem = u.hypot(stem_dy) - 0.055;
            let dist_px = d_body.min(d_stem) * half;
            let alpha = (0.75 - dist_px / 6.0).clamp(0.0, 1.0);
            let a = (alpha * 255.0).round() as u8;
            data.extend_from_slice(&[a, a, a, a]);
        }
    }
    let bitmap = PremultipliedImage::from_vec(Size::new(DIM, DIM), data);
    StyleImage::new(LEAF_IMAGE_ID.to_owned(), bitmap, 2.0, true, Vec::new(), Vec::new(), None, None, None)
        .expect("leaf SDF image dimensions and ratio are valid")
}

pub(crate) struct Weather {
    effect: &'static str,
    intensity: f64,
    wind_dir: f64,
    wind: f64,
    frozen: bool,
}

impl Default for Weather {
    fn default() -> Self {
        Self { effect: "rain", intensity: 12.0, wind_dir: 135.0, wind: 35.0, frozen: false }
    }
}

impl Weather {
    fn wind_factor(&self) -> f64 {
        (self.wind / 100.0).clamp(0.0, 1.0)
    }

    fn elevation(&self, s: &PresetSpec) -> f64 {
        (s.base_elevation + s.wind_elevation_shift * self.wind_factor()).clamp(-90.0, 90.0)
    }

    fn speed(&self, s: &PresetSpec) -> f64 {
        s.base_speed + s.wind_speed_boost * self.wind_factor()
    }

    fn turbulence(&self, s: &PresetSpec) -> f64 {
        s.base_turbulence + s.wind_turbulence_boost * self.wind_factor()
    }

    /// The opacity `pass` of `preset` draws at: its own while `preset` is the
    /// selected effect, otherwise `0`, which also stops its draws.
    fn opacity(&self, preset: &PresetSpec, pass: &Pass) -> f64 {
        if preset.effect == self.effect { pass.opacity } else { 0.0 }
    }

    fn time_value(&self) -> f64 {
        if self.frozen { FROZEN_TIME_S } else { -1.0 }
    }

    /// Every preset's layers, bottom to top.
    pub(crate) fn layers_json(&self) -> Vec<String> {
        PRESETS.iter().flat_map(|s| s.passes.iter().map(move |pass| self.layer_json(s, pass))).collect()
    }

    fn layer_json(&self, s: &PresetSpec, pass: &Pass) -> String {
        json!({
            "id": pass.id,
            "type": LAYER_TYPE,
            "paint": {
                "particle-density": self.intensity,
                "particle-color": pass.color,
                "particle-opacity": self.opacity(s, pass),
                "particle-opacity-transition": { "duration": FADE_MS, "delay": 0 },
                "particle-layer-blend": pass.layer_blend,
                "particle-size": pass.size,
                "particle-blur": pass.blur,
                "particle-image": s.image,
                "particle-direction": self.wind_dir,
                "particle-elevation": self.elevation(s),
                "particle-spread": s.spread,
                "particle-speed": self.speed(s),
                "particle-stretch": s.stretch,
                "particle-turbulence": self.turbulence(s),
                "particle-spin": s.spin,
                "particle-time": self.time_value(),
            }
        })
        .to_string()
    }

    fn attach(&self, cx: &mut Scene<'_>) {
        cx.set_style_image(leaf_sdf_image());
        Self::remove_layers(cx);
        for json in self.layers_json() {
            cx.add_layer_json(&json, None);
        }
    }

    fn remove_layers(cx: &mut Scene<'_>) {
        for id in layer_ids() {
            cx.remove_layer(id);
        }
    }

    /// Sets a property to the same value on every preset's layers, so a hidden
    /// preset is current when it fades in.
    fn set_all(cx: &mut Scene<'_>, property: &str, value_json: &str) {
        for id in layer_ids() {
            cx.set_layer_property(id, property, value_json);
        }
    }

    /// Sets a property to a per-preset value on each preset's layers.
    fn set_each(cx: &mut Scene<'_>, property: &str, value: impl Fn(&PresetSpec) -> f64) {
        for preset in &PRESETS {
            let value_json = format!("{:.1}", value(preset));
            for pass in preset.passes {
                cx.set_layer_property(pass.id, property, &value_json);
            }
        }
    }

    /// Fades the selected preset's layers in and every other preset's out.
    fn show_selected(&self, cx: &mut Scene<'_>) {
        for preset in &PRESETS {
            for pass in preset.passes {
                cx.set_layer_property(pass.id, "particle-opacity", &format!("{:.2}", self.opacity(preset, pass)));
            }
        }
    }
}

impl Demo for Weather {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "weather",
            title: "Weather",
            icon: "cloud-rain",
            description: "Rain, snow, embers, and falling leaves over any map.",
            base: Base::Current,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        let intensity_display =
            if self.intensity <= 0.0 { "Off".to_owned() } else { format!("{}", self.intensity.round() as u32) };

        if let Some(cx) = ui.choice(
            "effect",
            "Effect",
            &mut self.effect,
            [("rain", "Rain"), ("snow", "Snow"), ("embers", "Embers"), ("leaves", "Leaves")],
        ) {
            self.show_selected(cx);
        }
        if let Some((n, cx)) =
            ui.slider_display("intensity", "Intensity", self.intensity, 0.0..=24.0, 1.0, intensity_display)
        {
            self.intensity = n;
            Self::set_all(cx, "particle-density", &format!("{:.2}", self.intensity));
        }
        if let Some(cx) = ui.slider("wind_dir", "Wind direction", &mut self.wind_dir, 0.0..=360.0, 5.0, "°") {
            Self::set_all(cx, "particle-direction", &format!("{:.1}", self.wind_dir));
        }
        if let Some(cx) = ui.slider("wind", "Wind", &mut self.wind, 0.0..=100.0, 5.0, "%") {
            Self::set_each(cx, "particle-elevation", |s| self.elevation(s));
            Self::set_each(cx, "particle-speed", |s| self.speed(s));
            Self::set_each(cx, "particle-turbulence", |s| self.turbulence(s));
        }
        if let Some(cx) = ui.switch("frozen", "Freeze in mid-air", &mut self.frozen) {
            Self::set_all(cx, "particle-time", &format!("{:.1}", self.time_value()));
        }
        ui.stat("hint", "Works over any map style, 3D terrain, or globe");
    }

    fn setup(&mut self, cx: &mut Scene<'_>) {
        self.attach(cx);
    }

    fn close(&mut self, cx: &mut Scene<'_>) {
        Self::remove_layers(cx);
        cx.remove_style_image(LEAF_IMAGE_ID);
    }
}
