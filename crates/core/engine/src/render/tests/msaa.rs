//! Multisample anti-aliasing (MSAA) pass setup, clamping, translucent
//! composite interaction, and fallback behavior in the renderer.

use std::sync::Arc;

use mln_gfx::gpu::{Caps, Gpu as _, SampleCounts};
use mln_style::size::Size;

use super::{TestRenderer, style_of, update_parameters};
use crate::camera::transform::Transform;
use crate::camera::{CameraOptions, ConstrainMode};
use crate::map::MapMode;
use crate::render::events::{RenderMode, RendererEvent};
use crate::render::update_parameters::UpdateParameters;

const STYLE_OPAQUE: &str = r#"{
    "version": 8,
    "transition": {"duration": 0},
    "sources": {
        "shapes": {
            "type": "geojson",
            "data": {"type": "Polygon", "coordinates": [[[-60, -60], [60, -60], [60, 60], [-60, 60], [-60, -60]]]}
        }
    },
    "layers": [
        {"id": "background", "type": "background", "paint": {"background-color": "white"}},
        {"id": "fill", "type": "fill", "source": "shapes", "paint": {"fill-color": "blue"}}
    ]
}"#;

const STYLE_WITH_SHADER_BLEND: &str = r#"{
    "version": 8,
    "transition": {"duration": 0},
    "sources": {
        "shapes": {
            "type": "geojson",
            "data": {"type": "Polygon", "coordinates": [[[-60, -60], [60, -60], [60, 60], [-60, 60], [-60, -60]]]}
        }
    },
    "layers": [
        {"id": "background", "type": "background", "paint": {"background-color": "white"}},
        {"id": "fill", "type": "fill", "source": "shapes", "paint": {"fill-color": "blue", "fill-layer-blend": "multiply"}}
    ]
}"#;

fn render_until_full(renderer: &mut TestRenderer, parameters: &Arc<UpdateParameters>, pool: &crate::exec::pool::Pool) {
    let mut full = false;
    for _ in 0..10 {
        for event in renderer.frame(parameters) {
            if let RendererEvent::RenderFrameFinished { mode, error, .. } = event {
                assert_eq!(error, None, "frame error");
                full = mode == RenderMode::Full;
            }
        }
        if full {
            break;
        }
        pool.run_all();
    }
    assert!(full, "the frames never drew the whole map");
}

#[test]
fn msaa_selects_transient_vs_backed_attachments_and_toggles_cleanly() {
    let pool = crate::exec::pool::Pool::local();
    let mut renderer = TestRenderer::new(Size::new(128, 128), &pool);
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(Size::new(128, 128)).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    let params = |style: &Arc<_>, samples| {
        Arc::new(UpdateParameters {
            antialiasing_sample_count: samples,
            ..update_parameters(Arc::clone(style), transform.view().clone(), MapMode::Continuous)
        })
    };

    // Opaque-only MSAA frames use transient (memoryless) attachments.
    let opaque = Arc::new(style_of(STYLE_OPAQUE));
    render_until_full(&mut renderer, &params(&opaque, 4), &pool);
    let msaa_textures: Vec<_> = renderer.gpu.textures().filter(|t| t.sample_count == 4).copied().collect();
    assert_eq!(msaa_textures.len(), 2, "main MSAA color and depth");
    assert!(msaa_textures.iter().all(|t| t.usage.transient), "opaque frame uses transient MSAA attachments");

    // A composited (shader-blend) layer suspends the main pass, so main MSAA
    // attachments become backed (`transient: false`).
    let blend = Arc::new(style_of(STYLE_WITH_SHADER_BLEND));
    render_until_full(&mut renderer, &params(&blend, 4), &pool);
    // One more frame destroys the previous frame's released transient textures.
    render_until_full(&mut renderer, &params(&blend, 4), &pool);
    let msaa_textures: Vec<_> = renderer.gpu.textures().filter(|t| t.sample_count == 4).copied().collect();
    assert_eq!(msaa_textures.len(), 2, "main MSAA color and depth");
    assert!(msaa_textures.iter().all(|t| !t.usage.transient), "composited frame uses backed MSAA attachments");

    // Returning to an opaque style reclaims backed MSAA memory and uses transient again.
    render_until_full(&mut renderer, &params(&opaque, 4), &pool);
    render_until_full(&mut renderer, &params(&opaque, 4), &pool);
    let msaa_textures: Vec<_> = renderer.gpu.textures().filter(|t| t.sample_count == 4).copied().collect();
    assert_eq!(msaa_textures.len(), 2);
    assert!(msaa_textures.iter().all(|t| t.usage.transient), "opaque frame returns to transient MSAA attachments");

    // Toggling 1x drops MSAA attachments; 8x clamps to 4x; 1x-only device falls back cleanly.
    render_until_full(&mut renderer, &params(&blend, 1), &pool);
    render_until_full(&mut renderer, &params(&blend, 1), &pool);
    assert_eq!(renderer.gpu.textures().filter(|t| t.sample_count > 1).count(), 0);
    render_until_full(&mut renderer, &params(&blend, 8), &pool);
    assert_eq!(renderer.gpu.textures().filter(|t| t.sample_count == 4).count(), 2);

    let caps = Caps { sample_counts: SampleCounts::ONE, ..*renderer.gpu.caps() };
    renderer.gpu.set_caps(caps);
    render_until_full(&mut renderer, &params(&blend, 4), &pool);
    render_until_full(&mut renderer, &params(&blend, 4), &pool);
    assert_eq!(renderer.gpu.textures().filter(|t| t.sample_count > 1).count(), 0);
}
