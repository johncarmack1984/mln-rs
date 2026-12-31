//! The shaders the renderer compiles ahead of the draws: those its layers
//! add from their values (`Layer::shaders`), which the backend starts
//! compiling on the renderer's pool (`Gpu::prepare_shader`).

use std::sync::{Arc, mpsc};

use mln_gfx::gpu::PipelineKey;
use mln_style::size::Size;

use super::{TestRenderer, style_of, update_parameters};
use crate::camera::transform::Transform;
use crate::camera::{CameraOptions, ConstrainMode, ViewProjection};
use crate::exec::pool::Pool;
use crate::map::MapMode;
use crate::tests::fake_gpu::ShaderCall;

const SIZE: Size = Size::new(64, 64);

const STYLE: &str = r#"{"version": 8, "sources": {}, "layers": [{"id": "background", "type": "background", "paint": {"background-color": "white"}}]}"#;

/// A transform of the tests' size, on the globe if `globe`.
fn transform(globe: bool) -> Transform {
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(SIZE).unwrap();
    if globe {
        transform.set_projection(ViewProjection::vertical_perspective());
        assert!(transform.view().is_globe());
    }
    transform
}

/// The keys that `calls` made without preparing them first.
fn made_unprepared(calls: &[ShaderCall]) -> Vec<String> {
    let mut unprepared = Vec::new();
    for (at, call) in calls.iter().enumerate() {
        if let ShaderCall::Create(key) = call
            && !calls[..at].contains(&ShaderCall::Prepare(key.clone()))
        {
            unprepared.push(format!("{} {:?}", key.program().name, key.define_values()));
        }
    }
    unprepared
}

/// While initial load is still in progress (or in still mode), only currently
/// renderable layers are prepared; once a continuous map's initial load
/// completes, visible out-of-zoom layers follow (after active ones) so zooming
/// into their range does not compile mid-zoom, while hidden layers are never
/// prepared.
#[test]
fn the_prepared_shaders_are_those_the_frames_draw() {
    const LAYERS: &str = r#"{"version": 8, "sources": {}, "layers": [
        {"id": "shown", "type": "background"},
        {"id": "closer", "type": "background", "minzoom": 10},
        {"id": "hidden", "type": "background", "layout": {"visibility": "none"}}
    ]}"#;
    let prepared_layers = |calls: &[ShaderCall]| -> Vec<String> {
        calls
            .iter()
            .filter_map(|call| match call {
                ShaderCall::Prepare(key) => {
                    key.define_values().into_iter().find_map(|(name, _)| name.strip_prefix("LAYER_").map(str::to_owned))
                }
                _ => None,
            })
            .collect()
    };

    let style = Arc::new(style_of(LAYERS));
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    let mut transform = transform(false);

    // Before initial load completes, only currently renderable layers are prepared.
    transform.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    let mut loading = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
    loading.style_loaded = false;
    renderer.frame(&Arc::new(loading));
    assert_eq!(made_unprepared(renderer.gpu.shader_calls()), Vec::<String>::new());
    assert_eq!(prepared_layers(renderer.gpu.shader_calls()), vec!["shown"]);

    // The frame that completes initial load renders with only active layers
    // prepared so cold load is not stalled on out-of-zoom shaders.
    let loaded = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
    renderer.frame(&Arc::new(loaded));
    assert_eq!(made_unprepared(renderer.gpu.shader_calls()), Vec::<String>::new());
    assert_eq!(prepared_layers(renderer.gpu.shader_calls()), vec!["shown"]);

    // On the next frame after initial load has completed, out-of-zoom visible
    // layers prewarm while hidden layers stay unprepared.
    let settled = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
    renderer.frame(&Arc::new(settled));
    assert_eq!(made_unprepared(renderer.gpu.shader_calls()), Vec::<String>::new());
    assert_eq!(prepared_layers(renderer.gpu.shader_calls()), vec!["shown", "closer"]);

    // Zooming into `closer`'s range draws it without any new shader prepare.
    let prepared_before_zoom =
        renderer.gpu.shader_calls().iter().filter(|call| matches!(call, ShaderCall::Prepare(_))).count();
    transform.jump_to(&CameraOptions { zoom: Some(11.0), ..Default::default() });
    renderer.frame(&Arc::new(update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous)));
    assert_eq!(made_unprepared(renderer.gpu.shader_calls()), Vec::<String>::new());
    let prepared_after_zoom =
        renderer.gpu.shader_calls().iter().filter(|call| matches!(call, ShaderCall::Prepare(_))).count();
    assert_eq!(prepared_after_zoom, prepared_before_zoom, "zooming into closer's range prepared no new shaders");

    // In still mode, out-of-zoom layers are never prepared.
    let mut still_renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    transform.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    still_renderer.frame(&Arc::new(update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Static)));
    assert_eq!(prepared_layers(still_renderer.gpu.shader_calls()), vec!["shown"]);
}

/// A visible layer whose zoom-dependent opacity currently evaluates to 0 is
/// still prewarmed once initial load completes, while a layer with constant 0
/// opacity is not.
#[test]
fn zoom_faded_layers_prewarm_after_initial_load() {
    const LAYERS: &str = r#"{"version": 8, "sources": {}, "layers": [
        {"id": "fades_in", "type": "background", "paint": {"background-opacity": ["interpolate", ["linear"], ["zoom"], 10, 0, 12, 1]}},
        {"id": "always_zero", "type": "background", "paint": {"background-opacity": 0}}
    ]}"#;
    let style = Arc::new(style_of(LAYERS));
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    let mut transform = transform(false);
    transform.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });

    // Initial load frame completes without prewarming faded-out layers; the
    // following frame prewarms zoom-faded layers but not constant-zero ones.
    renderer.frame(&Arc::new(update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous)));
    assert!(
        !renderer.gpu.shader_calls().iter().any(|call| matches!(call, ShaderCall::Prepare(_))),
        "initial load frame should not prewarm faded-out layers"
    );
    renderer.frame(&Arc::new(update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous)));
    let layers: Vec<String> = renderer
        .gpu
        .shader_calls()
        .iter()
        .filter_map(|call| match call {
            ShaderCall::Prepare(key) => {
                key.define_values().into_iter().find_map(|(name, _)| name.strip_prefix("LAYER_").map(str::to_owned))
            }
            _ => None,
        })
        .collect();
    assert_eq!(layers, vec!["fades_in"]);
}

/// The first frame's draws, and those of a frame in another projection,
/// make shaders the layers prepared before.
#[test]
fn draws_make_the_shaders_their_layers_prepared() {
    let style = Arc::new(style_of(STYLE));
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    for globe in [false, true] {
        let view = transform(globe).view().clone();
        renderer.frame(&Arc::new(update_parameters(Arc::clone(&style), view, MapMode::Continuous)));
        let calls = renderer.gpu.shader_calls();
        assert!(calls.iter().any(|call| matches!(call, ShaderCall::Create(_))), "globe {globe}: no draw");
        assert_eq!(made_unprepared(calls), Vec::<String>::new(), "globe {globe}");
    }
}

/// A backend that compiles shaders only as they're made is asked to prepare
/// none: the renderer doesn't work out the keys of a style's shaders for it.
#[test]
fn a_backend_that_prepares_no_shaders_is_asked_for_none() {
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    renderer.gpu.prepare_no_shaders();
    let view = transform(false).view().clone();
    renderer.frame(&Arc::new(update_parameters(Arc::new(style_of(STYLE)), view, MapMode::Continuous)));
    let calls = renderer.gpu.shader_calls();
    assert!(calls.iter().any(|call| matches!(call, ShaderCall::Create(_))), "no draw");
    assert!(!calls.iter().any(|call| matches!(call, ShaderCall::Prepare(_))), "a shader prepared");
}

/// The compile jobs that the backend hands out run on the renderer's pool,
/// off the thread that draws.
#[test]
fn compile_jobs_run_on_the_renderers_pool() {
    let style = Arc::new(style_of(STYLE));
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    let (jobs, ran) = mpsc::channel();
    renderer.gpu.send_jobs_to(jobs);
    let view = transform(false).view().clone();
    renderer.frame(&Arc::new(update_parameters(style, view, MapMode::Continuous)));
    let (_, thread) = ran.recv().expect("a job ran");
    assert_ne!(thread, std::thread::current().id());
}

/// A compile job that hasn't started when its renderer goes doesn't run:
/// nothing draws with its shader anymore.
#[test]
fn compile_jobs_left_by_a_renderer_dont_run() {
    let pool = Pool::local();
    let style = Arc::new(style_of(STYLE));
    let (jobs, ran) = mpsc::channel();
    {
        let mut renderer = TestRenderer::new(SIZE, &pool);
        renderer.gpu.send_jobs_to(jobs);
        let view = transform(false).view().clone();
        renderer.frame(&Arc::new(update_parameters(style, view, MapMode::Continuous)));
    }
    pool.run_all();
    assert!(ran.try_recv().is_err(), "a job of a renderer that went ran");
}

/// Losing the GPU context cancels compile jobs still queued on the pool.
#[test]
fn lose_context_cancels_queued_compile_jobs() {
    let pool = Pool::local();
    let style = Arc::new(style_of(STYLE));
    let (jobs, ran) = mpsc::channel();
    let mut renderer = TestRenderer::new(SIZE, &pool);
    renderer.gpu.send_jobs_to(jobs);
    let view = transform(false).view().clone();
    renderer.frame(&Arc::new(update_parameters(style, view, MapMode::Continuous)));
    renderer.renderer.lose_context();
    pool.run_all();
    assert!(ran.try_recv().is_err(), "a job queued before lose_context ran");
}

/// The pipelines a frame's draws make were prepared, and their compiles
/// run, before the frame's passes, as the draws draw: on Mercator, where 2D layers test depth, on
/// the globe, where they don't, and into the layer composite's texture, with
/// the composite's onto the frame.
#[test]
fn draws_make_the_pipelines_prepared_before_the_passes() {
    const COMPOSITED: &str = r#"{"version": 8, "sources": {}, "layers": [{"id": "background", "type": "background", "paint": {"background-color": "white", "background-opacity": 0.5}}]}"#;
    for (style, globe) in [(STYLE, false), (STYLE, true), (COMPOSITED, false)] {
        let style = Arc::new(style_of(style));
        let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
        let view = transform(globe).view().clone();
        renderer.frame(&Arc::new(update_parameters(Arc::clone(&style), view, MapMode::Continuous)));
        let calls = renderer.gpu.shader_calls();
        let made: Vec<&PipelineKey> = calls
            .iter()
            .enumerate()
            .filter_map(|(at, call)| match call {
                ShaderCall::CreatePipeline(key) if !calls[..at].contains(&ShaderCall::PreparePipeline(key.clone())) => {
                    Some(key)
                }
                _ => None,
            })
            .collect();
        assert!(calls.iter().any(|call| matches!(call, ShaderCall::CreatePipeline(_))), "globe {globe}: no draw");
        assert_eq!(made, Vec::<&PipelineKey>::new(), "globe {globe}: pipelines made unprepared");
        // Each prepared pipeline's job ran before the frame's first pass.
        let prepared = calls.iter().filter(|call| matches!(call, ShaderCall::PreparePipeline(_))).count();
        let ran = calls.iter().find_map(|call| match call {
            ShaderCall::BeginPass(ran) => Some(*ran),
            _ => None,
        });
        assert_eq!(ran, Some(prepared), "globe {globe}: the jobs that ran by the first pass");
    }
}

/// A backend that compiles pipelines only as they're made is asked to prepare
/// none: the renderer skips the pre-pass pipeline sweep for it.
#[test]
fn a_backend_that_prepares_no_pipelines_is_asked_for_none() {
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    renderer.gpu.prepare_no_pipelines();
    let view = transform(false).view().clone();
    renderer.frame(&Arc::new(update_parameters(Arc::new(style_of(STYLE)), view, MapMode::Continuous)));
    let calls = renderer.gpu.shader_calls();
    assert!(calls.iter().any(|call| matches!(call, ShaderCall::CreatePipeline(_))), "no draw");
    assert!(!calls.iter().any(|call| matches!(call, ShaderCall::PreparePipeline(_))), "a pipeline prepared");
}
