use mln_plugin::{
    Color, Draws, Error, EvaluateCx, EvaluatedLayer, Evaluation, Host, LatLng, LayerDesc, LayerInput, LayerInstance,
    LayerPlugin, PrepareCx, Program, PropertyDefault as Value, PropertyDesc as Property, RenderPasses, Result,
    TextureSlot, TextureWrap, Vec2,
};

use crate::image::Image;
use crate::program::{self, Quad};
use crate::sphere;

#[repr(u32)]
enum Slot {
    Color,
    Gradient,
    GradientColor,
    Angle,
    Stops,
    Image,
    ImageOpacity,
    Center,
    Roll,
}

const LINEAR: u32 = 1;
const RADIAL: u32 = 2;

const PAINT: &[Property<'static>] = &[
    Property::paint("backdrop-color", Value::Color(Color::TRANSPARENT)),
    Property::paint("backdrop-gradient", Value::Enum { variants: &["none", "linear", "radial"], default_index: 0 }),
    Property::paint("backdrop-gradient-color", Value::Color(Color::TRANSPARENT)),
    Property::paint("backdrop-gradient-angle", Value::RotationDegrees(0.0)),
    Property::paint("backdrop-gradient-stops", Value::Vec2(Vec2::new(0.0, 1.0))),
    Property::paint("backdrop-image", Value::String("")),
    Property::paint("backdrop-image-opacity", Value::Float(1.0)),
    Property::paint("backdrop-center", Value::LatLng(LatLng::new(0.0, 0.0))),
    Property::paint("backdrop-roll", Value::RotationDegrees(0.0)),
];

/// A panoramic skybox over a viewport-sized color or gradient.
#[derive(Default)]
pub struct BackdropPlugin(Option<Shared>);

#[derive(Clone)]
struct Shared {
    program: Program,
    texture: TextureSlot,
}

impl LayerPlugin for BackdropPlugin {
    type Instance = Backdrop;

    fn desc(&self) -> LayerDesc<'_> {
        LayerDesc {
            properties: PAINT,
            reads_style_images: true,
            ..LayerDesc::new("org.maplibre.mlnrs.plugin.backdrop", LayerInput::Frame)
        }
    }

    fn init(&mut self, host: &Host<'_>) -> Result<()> {
        let program = program::backdrop(host)?;
        self.0 = Some(Shared { texture: program.texture_slot("sky_tex")?, program });
        Ok(())
    }

    fn create_instance(&self, _: EvaluatedLayer<'_>) -> Result<Backdrop> {
        Ok(Backdrop {
            shared: self.0.clone().ok_or_else(|| Error::invalid_state("uninitialized backdrop"))?,
            quad: Quad::default(),
            image: None,
        })
    }
}

pub struct Backdrop {
    shared: Shared,
    quad: Quad,
    image: Option<Image>,
}

fn has_base(layer: EvaluatedLayer<'_>) -> bool {
    layer.paint_color(Slot::Color as u32).is_ok_and(|color| color.a > 0.0)
        || (layer.paint_enum(Slot::Gradient as u32).is_ok_and(|kind| kind != 0)
            && layer.paint_color(Slot::GradientColor as u32).is_ok_and(|color| color.a > 0.0))
}

fn has_panorama(layer: EvaluatedLayer<'_>) -> bool {
    layer.paint_str(Slot::Image as u32).is_ok_and(|name| !name.is_empty())
        && layer.paint_f32(Slot::ImageOpacity as u32).is_ok_and(|opacity| opacity > 0.0)
}

impl LayerInstance for Backdrop {
    type TileResources = ();

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let layer = cx.evaluated();
        if has_base(layer) || has_panorama(layer) {
            Evaluation::passes(RenderPasses::TRANSLUCENT)
        } else {
            Evaluation::default()
        }
    }

    fn prepare(&mut self, cx: &mut PrepareCx<'_, ()>, draws: &mut Draws<'_>) {
        let _ = self.draw(cx, draws);
    }
}

impl Backdrop {
    fn draw(&mut self, cx: &mut PrepareCx<'_, ()>, draws: &mut Draws<'_>) -> Result<()> {
        let layer = cx.evaluated();
        let name = if has_panorama(layer) { layer.paint_str(Slot::Image as u32)? } else { "" };
        let image = if let Some(image) = Image::resolve(&mut self.image, cx, name, TextureWrap::Repeat)? {
            image
        } else {
            // A missing panorama still leaves the base visible.
            let Some(fallback) = Image::resolve(&mut self.image, cx, "", TextureWrap::Repeat)? else {
                return Ok(());
            };
            fallback
        };
        let mut rays = [0.0; 16];
        let mut opacity = 0.0;
        if image.mode != 0.0 {
            let projection = sphere::projection(
                cx.frame(),
                layer.paint_lat_lng(Slot::Center as u32)?,
                layer.paint_rotation_degrees(Slot::Roll as u32)?,
            )?;
            if let Some(inverse) = sphere::rays(projection) {
                rays = inverse.to_cols_array();
                opacity = layer.paint_f32(Slot::ImageOpacity as u32)?.clamp(0.0, 1.0);
            }
        }
        let info = cx.frame().info();
        let (w, h) = (info.width.max(1) as f32, info.height.max(1) as f32);
        let kind = layer.paint_enum(Slot::Gradient as u32)?;
        // Map clip coordinates to a fraction of the viewport's extent along
        // the gradient direction, or the distance from its center to a corner.
        let axis = match kind {
            LINEAR => {
                let (sin, cos) = layer.paint_rotation_degrees(Slot::Angle as u32)?.to_radians().sin_cos();
                let span = 2.0 * (w * sin.abs() + h * cos.abs());
                [w * sin / span, -h * cos / span]
            }
            RADIAL => {
                let diagonal = w.hypot(h);
                [w / diagonal, h / diagonal]
            }
            _ => [0.0; 2],
        };
        let stops = layer.paint_vec2(Slot::Stops as u32)?;
        let start = stops.x.clamp(0.0, 1.0);
        let end = stops.y.clamp(0.0, 1.0);
        let props = program::Backdrop {
            rays,
            color: layer.paint_color(Slot::Color as u32)?.to_premultiplied(),
            end_color: layer.paint_color(Slot::GradientColor as u32)?.to_premultiplied(),
            axis: [axis[0], axis[1], kind as f32, start],
            params: [(end - start).max(1e-6).recip(), opacity, 0.0, 0.0],
        };
        let program = &self.shared.program;
        let mesh = self.quad.mesh(cx, program, None)?;
        mesh.set_sampler(&mut cx.resources(), self.shared.texture, Image::sampler(TextureWrap::Repeat))?;
        mesh.set_texture(&mut cx.resources(), self.shared.texture, Some(&image.texture))?;
        program::draw(draws, program, mesh, bytemuck::bytes_of(&props))
    }
}
