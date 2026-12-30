//! The renderer through its frames: what the terrain loads and tells the
//! map, which drapes draw again and what they hold, cross-fades, and what
//! the orchestrator drops on its workers.

mod crossfade;
mod drape_redraws;
mod drapes;
mod dynamic_plugins;
mod expression_invalidation;
mod failed_builds;
mod frame_scissor;
mod ground_depth;
mod layer_blend;
mod layer_repaint;
mod msaa;
mod orchestrator;
mod pipelines_before_bindings;
mod pixel_ratio;
mod shader_prewarm;
mod sprites;
#[cfg(feature = "webgpu")]
mod stencil_clear;
mod terrain;

use std::num::NonZeroU64;
use std::sync::Arc;

use mln_gfx::frame::FrameTarget;
use mln_gfx::offscreen_target::OffscreenTarget;
use mln_style::bitmap::PremultipliedImage;
use mln_style::size::Size;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::{Edit, Style};

use crate::camera::{Elevation, View};
use crate::exec::pool::Pool;
use crate::map::{MapMode, TerrainOptions};
use crate::render::events::{RenderMode, RendererEvent, RendererEvents};
use crate::render::orchestrator::RenderOrchestrator;
use crate::render::renderer::Renderer;
use crate::render::update_parameters::{StillImageId, UpdateId, UpdateParameters};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::storage::{FileSource, Response};
use crate::tests::fake_gpu::FakeGpu;

/// The still image request numbered `n`.
pub(super) fn still(n: u64) -> StillImageId {
    StillImageId::new(NonZeroU64::new(n).expect("requests number from 1"))
}

/// An update in `mode` of `style`, loaded, in `view`, with the map's
/// defaults otherwise: no clock, file source, fades or ground.
pub(super) fn update_parameters(style: Arc<Style>, view: View, mode: MapMode) -> UpdateParameters {
    UpdateParameters {
        style_loaded: true,
        mode,
        pixel_ratio: 1.0,
        time_point: None,
        view,
        min_zoom: 0.0,
        max_zoom: 22.0,
        camera_moving: false,
        style,
        font_faces: None,
        sprite_loaded: true,
        feature_states: Arc::default(),
        file_source: None,
        prefetch_zoom_delta: 0,
        still_image: None,
        update_id: UpdateId::default(),
        cross_source_collisions: true,
        fade_duration: None,
        fades: true,
        terrain: TerrainOptions::default(),
        elevation: None,
        tile_lod_zoom_tolerance: crate::tile_store::DEFAULT_ZOOM_TOLERANCE,
        tile_lod_zoom_shift: 0.0,
        subdivision_granularity: SubdivisionGranularitySetting::none(),
        image_frames: Arc::default(),
        image_source_frames: Arc::default(),
        host_expression_epochs: Arc::default(),
        clear_color: mln_style::color::Color::default(),
        antialiasing_sample_count: 1,
    }
}

/// The style of `json`: its sources with what their types know without a
/// fetch, its layers, its terrain, its sky and its transition.
pub(super) fn style_of(json: &str) -> Style {
    style_with_registry(&crate::tests::registry(), json)
}

fn style_with_registry(registry: &crate::Registry, json: &str) -> Style {
    let parsed = Style::from_json(registry.style(), json).expect("the style");
    let mut style = Style::new(Arc::clone(registry.style()));
    for source in parsed.sources().iter() {
        style.apply(Edit::AddSource(crate::tests::ready(source.clone()))).unwrap();
    }
    for layer in parsed.layer_list().iter() {
        style.apply(Edit::AddLayer { layer: layer.clone(), before: None }).unwrap();
    }
    style.apply(Edit::SetTerrain(parsed.terrain().map(|terrain| (**terrain).clone()))).unwrap();
    style.apply(Edit::SetSky(parsed.sky().map(|sky| Box::new((**sky).clone())))).unwrap();
    style.apply(Edit::SetTransition(parsed.transition())).unwrap();
    style
}

/// A file source whose every response is a DEM tile at sea level, in the
/// Mapbox encoding: (1 · 65536 + 134 · 256 + 160) · 0.1 − 10000 = 0 m.
pub(super) fn sea_level_dem() -> Arc<dyn FileSource> {
    let mut sea_level = PremultipliedImage::new(Size::new(256, 256));
    for texel in sea_level.data.as_chunks_mut::<4>().0 {
        *texel = [1, 134, 160, 255];
    }
    let tile = Response::ok(Arc::new(crate::image::encode_png(&sea_level)));
    let tiles = StubFileSource::new(ResponseType::Synchronous);
    tiles.set_global_response(move |_| Some(tile.clone()));
    Arc::new(tiles)
}

/// Draws frames of `parameters` until one draws the whole map, running the
/// background work they start between them and telling each the ground the
/// last one drew.
pub(super) fn draw_whole_map(renderer: &mut TestRenderer, pool: &Pool, mut parameters: UpdateParameters) {
    for _ in 0..20 {
        let mut full = false;
        let mut elevation: Option<Option<Arc<dyn Elevation>>> = None;
        for event in renderer.frame(&Arc::new(parameters.clone())) {
            match event {
                RendererEvent::RenderFrameFinished { mode, error, .. } => {
                    assert_eq!(error, None, "the frame's error");
                    full = mode == RenderMode::Full;
                }
                RendererEvent::TerrainElevation(ground) => elevation = Some(ground),
                _ => {}
            }
        }
        let grounded = elevation.is_none();
        if let Some(elevation) = elevation {
            parameters.elevation = elevation;
        }
        if full && grounded {
            return;
        }
        pool.run_all();
    }
    panic!("the frames never drew the whole map");
}

/// An orchestrator whose background work runs on `pool`.
pub(super) fn orchestrator(pool: &Pool) -> RenderOrchestrator {
    RenderOrchestrator::new(
        true,
        8192,
        crate::text::local_fonts::LocalGlyphs::default(),
        Arc::default(),
        crate::text::font_face_engine::default_engine(),
        crate::tests::registry(),
        Arc::new(|| {}),
        pool,
    )
}

/// A renderer that draws its frames on the tests' GPU, which draws nothing,
/// into an offscreen target.
pub(super) struct TestRenderer {
    pub(super) gpu: FakeGpu,
    target: OffscreenTarget<FakeGpu>,
    pub(super) renderer: Renderer,
    events: RendererEvents,
    /// Whether passes draw into the frame's depth and stencil only with its
    /// color, as into a window's.
    window_attachments: bool,
}

impl TestRenderer {
    /// A renderer of `size` pixels whose background work runs on `pool`.
    pub(super) fn new(size: Size, pool: &Pool) -> Self {
        Self::with_registry(size, crate::tests::registry(), pool)
    }

    /// A renderer of `size` pixels with `registry` whose background work runs
    /// on `pool`.
    pub(super) fn with_registry(size: Size, registry: Arc<crate::Registry>, pool: &Pool) -> Self {
        let gpu = FakeGpu::default();
        let mut renderer =
            Renderer::new(&gpu, 1.0, crate::text::local_fonts::LocalGlyphs::default(), registry, Arc::new(|| {}), pool);
        let events = RendererEvents::new();
        renderer.set_event_queue(Some(events.clone()));
        let target = OffscreenTarget::new(mln_gfx::Size::new(size.width, size.height));
        TestRenderer { gpu, target, renderer, events, window_attachments: false }
    }

    /// A renderer of `size` pixels whose background work runs on `pool`,
    /// whose frames' depth and stencil passes draw into only with the
    /// frames' color, as into a window's.
    pub(super) fn with_window_attachments(size: Size, pool: &Pool) -> Self {
        let mut renderer = Self::new(size, pool);
        renderer.window_attachments = true;
        renderer
    }

    /// Draws a frame of `parameters`, and returns what the renderer reported.
    pub(super) fn frame(&mut self, parameters: &Arc<UpdateParameters>) -> Vec<RendererEvent> {
        let (rendered, events) = self.try_frame(parameters);
        assert!(rendered, "a continuous map's frame");
        events
    }

    /// Updates and, if ready, draws a frame of `parameters`. Returns whether a
    /// frame was rendered alongside the events the renderer reported.
    pub(super) fn try_frame(&mut self, parameters: &Arc<UpdateParameters>) -> (bool, Vec<RendererEvent>) {
        let gpu = &mut self.gpu;
        let Some(frame) = self.renderer.update(gpu, parameters) else {
            return (false, self.events.take());
        };
        let mut image = self.target.begin_frame(gpu).expect("the frame's image");
        if self.window_attachments
            && let Some(depth_stencil) = image.depth_stencil
        {
            gpu.pair_attachments(image.color, depth_stencil);
            image.depth_attachable_to_any_color = false;
        }
        let drawn = self.renderer.render(gpu, &image, frame);
        let handoff = self.target.end_frame(gpu);
        self.renderer.finish_frame(gpu, drawn, handoff);
        (true, self.events.take())
    }
}

impl Drop for TestRenderer {
    fn drop(&mut self) {
        self.target.tear_down(&mut self.gpu);
    }
}

#[test]
fn a_frame_flushes_once_in_end_frame() {
    let pool = Pool::local();
    let size = Size::new(64, 64);
    let mut renderer = TestRenderer::new(size, &pool);
    let style = Arc::new(style_of(r#"{"version": 8, "sources": {}, "layers": []}"#));
    let mut transform = crate::camera::transform::Transform::new(crate::camera::ConstrainMode::None);
    transform.resize(size).unwrap();
    let parameters = Arc::new(update_parameters(style, transform.view().clone(), MapMode::Continuous));

    let frame = renderer.renderer.update(&mut renderer.gpu, &parameters).expect("frame update");
    let image = renderer.target.begin_frame(&mut renderer.gpu).expect("frame image");
    let before = renderer.gpu.flushes();
    let drawn = renderer.renderer.render(&mut renderer.gpu, &image, frame);
    assert_eq!(renderer.gpu.flushes(), before, "Renderer::render must not flush before target::end_frame");
    let handoff = renderer.target.end_frame(&mut renderer.gpu);
    assert_eq!(renderer.gpu.flushes(), before + 1, "target::end_frame flushes the frame once");
    renderer.renderer.finish_frame(&mut renderer.gpu, drawn, handoff);
    assert_eq!(renderer.gpu.flushes(), before + 1, "Renderer::finish_frame adds no extra flush");
}
