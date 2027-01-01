//! A shader or pipeline that the backend refuses to build fails each frame
//! that draws with it, without being built again until the renderer reduces
//! its memory use; one that fails for lack of memory is built again.

use std::sync::Arc;

use mln_gfx::gpu::GpuError;
use mln_style::size::Size;
use rstest::rstest;

use super::{TestRenderer, style_of, update_parameters};
use crate::camera::ConstrainMode;
use crate::camera::transform::Transform;
use crate::map::MapMode;
use crate::render::events::RendererEvent;
use crate::tests::fake_gpu::{Build, ShaderCall};

const SIZE: Size = Size::new(64, 64);

const STYLE: &str = r#"{"version": 8, "sources": {}, "layers": [{"id": "background", "type": "background", "paint": {"background-color": "white"}}]}"#;

const FRAMES: usize = 3;

fn refused() -> GpuError {
    GpuError::invalid("the driver refused it")
}

fn out_of_memory() -> GpuError {
    GpuError::out_of_memory("the device ran out of memory")
}

#[rstest]
#[case::refused_shader(Build::Shaders, refused(), false)]
#[case::refused_pipeline(Build::Pipelines, refused(), false)]
#[case::shader_out_of_memory(Build::Shaders, out_of_memory(), true)]
#[case::pipeline_out_of_memory(Build::Pipelines, out_of_memory(), true)]
fn a_failed_build_fails_each_frame_and_is_built_again_only_after_running_out_of_memory(
    #[case] failing: Build,
    #[case] error: GpuError,
    #[case] built_again: bool,
) {
    let style = Arc::new(style_of(STYLE));
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    renderer.gpu.fail_builds(failing, error);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(SIZE).unwrap();
    for frame in 0..FRAMES {
        let parameters = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
        let events = renderer.frame(&Arc::new(parameters));
        let failed =
            events.iter().any(|event| matches!(event, RendererEvent::RenderFrameFinished { error: Some(_), .. }));
        assert!(failed, "frame {frame} didn't report the failed build");
    }
    let calls = renderer.gpu.shader_calls();
    let mut builds: Vec<&ShaderCall> = calls
        .iter()
        .filter(|call| match failing {
            Build::Shaders => matches!(call, ShaderCall::Prepare(_) | ShaderCall::Create(_)),
            Build::Pipelines => matches!(call, ShaderCall::PreparePipeline(_) | ShaderCall::CreatePipeline(_)),
        })
        .collect();
    assert!(!builds.is_empty(), "no frame built anything");
    let count = builds.len();
    builds.sort_by_key(|call| format!("{call:?}"));
    builds.dedup();
    assert_eq!(builds.len() < count, built_again, "{calls:#?}");
}

/// Reducing the renderer's memory use builds a refused shader again at its
/// next use, as the memory freed may let a backend that can't tell running
/// out of memory from a refusal build it.
#[test]
fn reducing_memory_use_builds_a_refused_shader_again() {
    let style = Arc::new(style_of(STYLE));
    let mut renderer = TestRenderer::new(SIZE, &crate::tests::pool());
    renderer.gpu.fail_builds(Build::Shaders, refused());
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(SIZE).unwrap();
    let frame = |renderer: &mut TestRenderer| {
        let parameters = update_parameters(Arc::clone(&style), transform.view().clone(), MapMode::Continuous);
        renderer.frame(&Arc::new(parameters));
        renderer.gpu.shader_calls().iter().filter(|call| matches!(call, ShaderCall::Create(_))).count()
    };
    let built = frame(&mut renderer);
    assert!(built > 0, "the frame built no shader");
    assert_eq!(frame(&mut renderer), built, "a refused shader built again");
    renderer.renderer.reduce_memory_use(&mut renderer.gpu);
    assert_eq!(frame(&mut renderer), 2 * built, "the refused shaders weren't built again");
}
