use mln_plugin::{
    Color, Draws, Error, EvaluateCx, EvaluatedLayer, Evaluation, Host, LayerDesc, LayerInput, LayerInstance,
    LayerPlugin, PrepareCx, Program, PropertyDefault, PropertyDesc, RenderPasses, Result,
};

use crate::program::{self, Quad};

/// A viewport-sized color behind the map, the sky and preceding starfields.
#[derive(Default)]
pub struct BackdropPlugin(Option<Program>);

impl LayerPlugin for BackdropPlugin {
    type Instance = Backdrop;

    fn desc(&self) -> LayerDesc<'_> {
        const PAINT: &[PropertyDesc<'static>] =
            &[PropertyDesc::paint("backdrop-color", PropertyDefault::Color(Color::TRANSPARENT))];
        LayerDesc { properties: PAINT, ..LayerDesc::new("org.maplibre.backdrop", LayerInput::Frame) }
    }

    fn init(&mut self, host: &Host<'_>) -> Result<()> {
        self.0 = Some(program::backdrop(host)?);
        Ok(())
    }

    fn create_instance(&self, _: EvaluatedLayer<'_>) -> Result<Backdrop> {
        Ok(Backdrop {
            program: self.0.clone().ok_or_else(|| Error::invalid_state("uninitialized backdrop"))?,
            quad: Quad::default(),
        })
    }
}

pub struct Backdrop {
    program: Program,
    quad: Quad,
}

impl LayerInstance for Backdrop {
    type TileResources = ();

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        if cx.evaluated().paint_color(0).is_ok_and(|color| color.a > 0.0) {
            Evaluation::passes(RenderPasses::TRANSLUCENT)
        } else {
            Evaluation::default()
        }
    }

    fn prepare(&mut self, cx: &mut PrepareCx<'_, ()>, draws: &mut Draws<'_>) {
        let Ok(color) = cx.evaluated().paint_color(0) else { return };
        let Ok(mesh) = self.quad.mesh(cx, &self.program, None) else { return };
        let _ = program::draw(draws, &self.program, mesh, bytemuck::bytes_of(&color.to_premultiplied()));
    }
}
