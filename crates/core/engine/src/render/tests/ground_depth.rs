//! Terrain depth is only needed for occlusion or visible screen-space fog.

use std::sync::Arc;

use mln_style::size::Size;
use rstest::rstest;

use super::{TestRenderer, draw_whole_map, sea_level_dem, style_of, update_parameters};
use crate::camera::transform::Transform;
use crate::camera::{CameraLimits, CameraOptions, ConstrainMode};
use crate::exec::pool::Pool;
use crate::map::MapMode;
use crate::render::update_parameters::UpdateParameters;

fn draws_ground_depth(layer_type: &str, pitch: f64) -> bool {
    let style = format!(
        r#"{{
            "version": 8,
            "terrain": {{"source": "dem"}},
            "sky": {{"fog-ground-blend": 0}},
            "sources": {{
                "dem": {{"type": "raster-dem", "tiles": ["dem/{{z}}/{{x}}/{{y}}.png"], "tileSize": 256, "maxzoom": 10}},
                "point": {{"type": "geojson", "data": {{"type": "Point", "coordinates": [0, 0]}}}}
            }},
            "layers": [{{"id": "points", "type": "{layer_type}", "source": "point"}}]
        }}"#
    );
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.set_limits(CameraLimits::widest()).unwrap();
    transform.resize(Size::new(256, 256)).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(10.0), pitch: Some(pitch), ..Default::default() });
    let pool = Pool::local();
    let mut renderer = TestRenderer::new(Size::new(256, 256), &pool);
    let parameters = UpdateParameters {
        file_source: Some(sea_level_dem()),
        ..update_parameters(Arc::new(style_of(&style)), transform.view().clone(), MapMode::Continuous)
    };
    draw_whole_map(&mut renderer, &pool, parameters);
    renderer.gpu.passes().iter().any(|(label, _)| label == "ground depth")
}

#[rstest]
#[case::occlusion_without_fog("circle", 30.0, true)]
#[case::heatmap_with_fog("heatmap", 75.0, true)]
#[case::heatmap_without_fog("heatmap", 30.0, false)]
fn draw_ground_depth_only_when_needed(#[case] layer_type: &str, #[case] pitch: f64, #[case] draws: bool) {
    assert_eq!(draws_ground_depth(layer_type, pitch), draws);
}
