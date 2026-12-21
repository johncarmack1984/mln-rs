use std::sync::{Arc, OnceLock};

use mln_plugin::{
    Color, Draws, Error, EvaluateCx, EvaluatedLayer, Evaluation, Host, LatLng, LayerDesc, LayerInput, LayerInstance,
    LayerPlugin, PrepareCx, Program, PropertyDefault as Value, PropertyDesc as Property, RenderPasses, Result,
    TextureSlot, TextureWrap,
};

use crate::image::Image;
use crate::program::{self, Quad, Stars};
use crate::sphere;

#[repr(u32)]
enum Slot {
    Density,
    Distribution,
    Pole,
    Width,
    Color,
    Opacity,
    Size,
    Blur,
    Image,
    SizeVariation,
    BrightnessVariation,
    Twinkle,
    Speed,
    Seed,
    Time,
    DensityImage,
    Center,
    Roll,
}

const PAINT: &[Property<'static>] = &[
    Property::paint("star-density", Value::Float(4000.0)),
    Property::paint("star-distribution", Value::Enum { variants: &["uniform", "band"], default_index: 0 }),
    Property::paint("star-band-pole", Value::LatLng(LatLng::new(90.0, 0.0))),
    Property::paint("star-band-width", Value::Float(10.0)),
    Property::paint("star-color", Value::Color(Color::WHITE)),
    Property::paint("star-opacity", Value::Float(1.0)),
    Property::paint("star-size", Value::Float(2.0)),
    Property::paint("star-blur", Value::Float(0.4)),
    Property::paint("star-image", Value::String("")),
    Property::paint("star-size-variation", Value::Float(0.0)),
    Property::paint("star-brightness-variation", Value::Float(0.0)),
    Property::paint("star-twinkle", Value::Float(0.0)),
    Property::paint("star-twinkle-speed", Value::Float(1.0)),
    Property::paint("star-seed", Value::Float(0.0)).with_transitions(false),
    Property::paint("star-time", Value::Float(-1.0)).with_transitions(false),
    Property::paint("star-density-image", Value::String("")),
    Property::paint("star-center", Value::LatLng(LatLng::new(0.0, 0.0))),
    Property::paint("star-roll", Value::RotationDegrees(0.0)),
];

/// A population of stars fixed to the celestial sphere.
#[derive(Default)]
pub struct StarfieldPlugin(Option<Shared>);

#[derive(Clone)]
struct Shared {
    program: Program,
    sprite: TextureSlot,
    density: TextureSlot,
    origin: Arc<OnceLock<i64>>,
}

impl LayerPlugin for StarfieldPlugin {
    type Instance = Starfield;

    fn desc(&self) -> LayerDesc<'_> {
        LayerDesc {
            properties: PAINT,
            reads_style_images: true,
            ..LayerDesc::new("org.maplibre.mlnrs.plugin.starfield", LayerInput::Frame)
        }
    }

    fn init(&mut self, host: &Host<'_>) -> Result<()> {
        let program = program::starfield(host)?;
        self.0 = Some(Shared {
            sprite: program.texture_slot("sprite_tex")?,
            density: program.texture_slot("density_tex")?,
            program,
            origin: Arc::default(),
        });
        Ok(())
    }

    fn create_instance(&self, _: EvaluatedLayer<'_>) -> Result<Starfield> {
        let shared = self.0.clone().ok_or_else(|| Error::invalid_state("uninitialized starfield"))?;
        Ok(Starfield { shared, quad: Quad::default(), sprite: None, mask: None, clock: Clock::default() })
    }
}

pub struct Starfield {
    shared: Shared,
    quad: Quad,
    sprite: Option<Image>,
    mask: Option<Image>,
    clock: Clock,
}

// Integrate rate changes without multiplying the new speed by the whole age of the map.
#[derive(Default)]
struct Clock {
    last: Option<(i64, f32)>,
    turns: f64,
}

impl Clock {
    fn advance(&mut self, origin: &OnceLock<i64>, now: Option<i64>, time: f32, speed: f32) {
        if time >= 0.0 || now.is_none() {
            self.last = None;
            self.turns = f64::from(time.max(0.0)) * f64::from(speed);
        } else if let Some(now) = now {
            let (last, rate) = self.last.replace((now, speed)).unwrap_or_else(|| {
                self.turns = 0.0;
                (*origin.get_or_init(|| now), speed)
            });
            self.turns += now.saturating_sub(last) as f64 * 1e-9 * f64::from(rate);
        }
        self.turns = self.turns.rem_euclid(1.0);
    }

    fn phase(&self) -> f32 {
        self.turns as f32
    }
}

impl LayerInstance for Starfield {
    type TileResources = ();

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let layer = cx.evaluated();
        let number = |slot: Slot| layer.paint_f32(slot as u32).unwrap_or_default();
        let time = layer.paint_f32(Slot::Time as u32).unwrap_or(-1.0);
        let speed = number(Slot::Speed).clamp(0.0, 60.0);
        // Advance in evaluate so speed changes while the layer is hidden are recorded before it draws again.
        self.clock.advance(&self.shared.origin, cx.time_point_ns(), time, speed);
        if number(Slot::Density) <= 0.0
            || number(Slot::Size) <= 0.0
            || number(Slot::Opacity) <= 0.0
            || !layer.paint_color(Slot::Color as u32).is_ok_and(|c| c.a > 0.0)
        {
            return Evaluation::default();
        }
        Evaluation {
            passes: RenderPasses::TRANSLUCENT,
            needs_repaint: number(Slot::Twinkle) > 0.0 && speed > 0.0 && time < 0.0 && cx.time_point_ns().is_some(),
            ..Evaluation::default()
        }
    }

    fn prepare(&mut self, cx: &mut PrepareCx<'_, ()>, draws: &mut Draws<'_>) {
        let _ = self.draw(cx, draws);
    }
}

impl Starfield {
    fn draw(&mut self, cx: &mut PrepareCx<'_, ()>, draws: &mut Draws<'_>) -> Result<()> {
        let layer = cx.evaluated();
        let number = |slot: Slot| layer.paint_f32(slot as u32);
        let unit = |slot| number(slot).map(|v| v.clamp(0.0, 1.0));
        let target = number(Slot::Density)?.clamp(0.0, 32_768.0) * 4.0 * std::f32::consts::PI;
        let size = number(Slot::Size)?.clamp(0.0, 512.0);
        let opacity = unit(Slot::Opacity)?;
        let color = layer.paint_color(Slot::Color as u32)?.to_premultiplied().map(|c| c * opacity);
        let sprite_name = layer.paint_str(Slot::Image as u32)?;
        let mask_name = layer.paint_str(Slot::DensityImage as u32)?;
        let Some(sprite) = Image::resolve(&mut self.sprite, cx, sprite_name, TextureWrap::Clamp)? else {
            return Ok(());
        };
        let Some(mask) = Image::resolve(&mut self.mask, cx, mask_name, TextureWrap::Repeat)? else { return Ok(()) };
        let pole = layer.paint_lat_lng(Slot::Pole as u32)?;
        let (sin_lon, cos_lon) = pole.longitude.to_radians().sin_cos();
        let (sin_lat, cos_lat) = pole.latitude.to_radians().sin_cos();
        let width = if layer.paint_enum(Slot::Distribution as u32)? == 1 {
            number(Slot::Width)?.clamp(0.1, 90.0).to_radians().recip()
        } else {
            0.0
        };
        let frame = cx.frame();
        let info = frame.info();
        let phase = self.clock.phase();
        let props = Stars {
            projection: sphere::projection(
                frame,
                layer.paint_lat_lng(Slot::Center as u32)?,
                layer.paint_rotation_degrees(Slot::Roll as u32)?,
            )?
            .to_cols_array(),
            color,
            band: [(sin_lon * cos_lat) as f32, sin_lat as f32, (cos_lon * cos_lat) as f32, width],
            shape: [
                size * info.pixel_ratio / info.width.max(1) as f32,
                size * info.pixel_ratio / info.height.max(1) as f32,
                unit(Slot::Blur)?,
                unit(Slot::SizeVariation)?,
            ],
            population: [
                target,
                number(Slot::Seed)?.clamp(0.0, 65535.0).floor(),
                unit(Slot::BrightnessVariation)?,
                unit(Slot::Twinkle)?,
            ],
            appearance: [phase, sprite.mode, sprite.aspect, f32::from(!mask_name.is_empty())],
        };
        let program = &self.shared.program;
        let capacity = (target.ceil() as u32).next_power_of_two();
        let mesh = self.quad.mesh(cx, program, Some(capacity))?;
        let mut res = cx.resources();
        mesh.set_texture(&mut res, self.shared.sprite, Some(&sprite.texture))?;
        mesh.set_sampler(&mut res, self.shared.density, Image::sampler(TextureWrap::Repeat))?;
        mesh.set_texture(&mut res, self.shared.density, Some(&mask.texture))?;
        program::draw(draws, program, mesh, bytemuck::bytes_of(&props))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_rate_change_preserves_phase_and_a_fixed_time_ignores_the_frame_clock() {
        let origin = OnceLock::new();
        let mut clock = Clock::default();
        clock.advance(&origin, Some(0), -1.0, 1.0);
        assert_eq!(clock.phase(), 0.0);
        clock.advance(&origin, Some(250_000_000), -1.0, 2.0);
        assert_eq!(clock.phase(), 0.25);
        clock.advance(&origin, Some(500_000_000), -1.0, 2.0);
        assert_eq!(clock.phase(), 0.75);
        clock.advance(&origin, Some(600_000_000), 0.25, 2.0);
        assert_eq!(clock.phase(), 0.5);
        clock.advance(&origin, None, 0.25, 2.0);
        assert_eq!(clock.phase(), 0.5);
    }
}
