use std::sync::{Arc, OnceLock};

use glam::{Mat4, Vec3};
use mln_plugin::{
    Color, Draws, Error, EvaluateCx, EvaluatedLayer, Evaluation, Frame, Host, LatLng, LayerDesc, LayerInput,
    LayerInstance, LayerPlugin, PrepareCx, Program, PropertyDefault as Value, PropertyDesc as Property, RenderPasses,
    Result, SamplerState, Texture, TextureFilter, TextureFormat, TextureSlot, TextureWrap, TileId, TileTransform,
};

use crate::program::{self, Quad, Stars};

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
            ..LayerDesc::new("org.maplibre.starfield", LayerInput::Frame)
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

struct Image {
    name: String,
    version: u64,
    texture: Texture,
    aspect: f32,
    mode: f32,
}

impl Image {
    fn resolve<'a>(
        cache: &'a mut Option<Self>,
        cx: &mut PrepareCx<'_, ()>,
        name: &str,
        wrap_u: TextureWrap,
    ) -> Result<Option<&'a Self>> {
        let version = if name.is_empty() { 0 } else { cx.style_image_version() };
        if !cache.as_ref().is_some_and(|image| image.name == name && image.version == version) {
            let (pixels, width, height, mode) = if name.is_empty() {
                (&[255u8; 4][..], 1, 1, 0.0)
            } else {
                let Some(info) = cx.style_image_info(name) else { return Ok(None) };
                let Some(data) = cx.style_image_pixels(name) else { return Ok(None) };
                if info.width == 0 || info.height == 0 {
                    return Ok(None);
                }
                (data, info.width, info.height, if info.sdf { 2.0 } else { 1.0 })
            };
            let mut res = cx.resources();
            let texture = res.create_texture(
                TextureFormat::Rgba8Unorm,
                SamplerState { filter: TextureFilter::Linear, wrap_u, max_anisotropy: 1, ..SamplerState::default() },
            )?;
            res.write_texture(&texture, pixels, width, height)?;
            *cache = Some(Self { name: name.to_owned(), version, texture, aspect: width as f32 / height as f32, mode });
        }
        Ok(cache.as_ref())
    }
}

// Integrate rate changes without multiplying the new speed by the whole age of the map.
#[derive(Default)]
struct Clock {
    last: Option<(i64, f32)>,
    turns: f64,
}

impl Clock {
    fn phase(&mut self, origin: &OnceLock<i64>, now: Option<i64>, time: f32, speed: f32) -> f32 {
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
        self.turns as f32
    }
}

// A direction has w = 0, dropping the camera and tile translations. On a flat
// map express that same sphere in the local east, north, up frame at the center.
fn projection(frame: Frame<'_>) -> Result<[f32; 16]> {
    let view = frame.view();
    let info = view.info();
    if info.is_globe {
        return Ok(frame.tile_projection(TileId::from_canonical(0, 0, 0), TileTransform::default())?.matrix);
    }
    let m = Mat4::from_cols_array(&frame.camera_relative_projection([0.0; 3], false));
    let scale = Mat4::from_scale(Vec3::new(1.0, -1.0, view.height_meters_per_world_unit() as f32));
    let local = Mat4::from_rotation_x(info.center.latitude.to_radians() as f32)
        * Mat4::from_rotation_y(-info.center.longitude.to_radians() as f32);
    Ok((m * scale * local).to_cols_array())
}

impl LayerInstance for Starfield {
    type TileResources = ();

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let layer = cx.evaluated();
        let number = |slot: Slot| layer.paint_f32(slot as u32).unwrap_or_default();
        if number(Slot::Density) <= 0.0
            || number(Slot::Size) <= 0.0
            || number(Slot::Opacity) <= 0.0
            || !layer.paint_color(Slot::Color as u32).is_ok_and(|c| c.a > 0.0)
        {
            return Evaluation::default();
        }
        Evaluation {
            passes: RenderPasses::TRANSLUCENT,
            needs_repaint: number(Slot::Twinkle) > 0.0
                && number(Slot::Speed) > 0.0
                && number(Slot::Time) < 0.0
                && cx.time_point_ns().is_some(),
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
        let phase = self.clock.phase(
            &self.shared.origin,
            info.time_point_ns,
            number(Slot::Time)?,
            number(Slot::Speed)?.clamp(0.0, 60.0),
        );
        let props = Stars {
            projection: projection(frame)?,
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
        assert_eq!(clock.phase(&origin, Some(0), -1.0, 1.0), 0.0);
        assert_eq!(clock.phase(&origin, Some(250_000_000), -1.0, 2.0), 0.25);
        assert_eq!(clock.phase(&origin, Some(500_000_000), -1.0, 2.0), 0.75);
        assert_eq!(clock.phase(&origin, Some(600_000_000), 0.25, 2.0), 0.5);
        assert_eq!(clock.phase(&origin, None, 0.25, 2.0), 0.5);
    }
}
