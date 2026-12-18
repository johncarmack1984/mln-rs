//! A frustum offset insets the frame's scissor: the frame's layers draw
//! within it, in each pass at its target's scale, and nowhere once nothing
//! of the view is left, while a frame drawn into a texture reaches its
//! target whole.

use std::sync::Arc;

use mln_gfx::gpu::Scissor;
use mln_style::size::Size;

use super::{TestRenderer, draw_whole_map, sea_level_dem, style_of, update_parameters};
use crate::camera::transform::Transform;
use crate::camera::{CameraOptions, ConstrainMode};
use crate::exec::pool::Pool;
use crate::geo::EdgeInsets;
use crate::map::MapMode;
use crate::render::update_parameters::UpdateParameters;

const SIDE: u32 = 256;

const SHAPES: &str = r#"{
    "type": "geojson",
    "data": {"type": "Polygon", "coordinates": [[[-60, -60], [60, -60], [60, 60], [-60, 60], [-60, -60]]]}
}"#;

/// A map of `SIDE` pixels a side at zoom 2 whose frustum is inset by
/// `offset`.
fn transform(offset: EdgeInsets) -> Transform {
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(Size::new(SIDE, SIDE)).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    transform.set_frustum_offset(&offset);
    transform
}

/// The scissors of the draws in the passes that `picked` picks by their
/// label and whether they have a depth and stencil.
fn scissors(renderer: &TestRenderer, picked: impl Fn(&str, bool) -> bool) -> Vec<Scissor> {
    let passes = renderer.gpu.passes();
    let draws = renderer.gpu.scissors().iter();
    draws
        .filter(|(pass, _)| passes.get(*pass).is_some_and(|(label, depth)| picked(label, depth.is_some())))
        .map(|&(_, scissor)| scissor)
        .collect()
}

#[test]
fn an_offset_that_leaves_none_of_the_view_draws_no_layer() {
    let style = format!(
        r#"{{
            "version": 8,
            "sources": {{"shapes": {SHAPES}}},
            "layers": [
                {{"id": "background", "type": "background", "paint": {{"background-color": "white"}}}},
                {{"id": "fill", "type": "fill", "source": "shapes", "paint": {{"fill-color": "blue"}}}}
            ]
        }}"#
    );
    let pool = Pool::local();
    let mut renderer = TestRenderer::new(Size::new(SIDE, SIDE), &pool);
    let view = transform(EdgeInsets::new(0.0, f64::from(SIDE), 0.0, 0.0)).view().clone();
    draw_whole_map(&mut renderer, &pool, update_parameters(Arc::new(style_of(&style)), view, MapMode::Continuous));

    assert_eq!(scissors(&renderer, |label, _| label == "main buffer"), []);
}

#[test]
fn a_frame_drawn_into_a_texture_reaches_its_target_whole() {
    // A layer that blends in the shader has the frame draw into a texture,
    // which a pass without depth then copies into the frame's target.
    let style = format!(
        r#"{{
            "version": 8,
            "sources": {{"shapes": {SHAPES}}},
            "layers": [
                {{"id": "background", "type": "background", "paint": {{"background-color": "white"}}}},
                {{
                    "id": "fill",
                    "type": "fill",
                    "source": "shapes",
                    "paint": {{"fill-color": "blue", "fill-layer-blend": "multiply"}}
                }}
            ]
        }}"#
    );
    let pool = Pool::local();
    let mut renderer = TestRenderer::with_window_attachments(Size::new(SIDE, SIDE), &pool);
    let view = transform(EdgeInsets::new(32.0, 64.0, 0.0, 0.0)).view().clone();
    draw_whole_map(&mut renderer, &pool, update_parameters(Arc::new(style_of(&style)), view, MapMode::Continuous));

    let layers = scissors(&renderer, |label, depth| label == "main buffer" && depth);
    assert!(!layers.is_empty(), "the frame drew no layer");
    assert!(layers.iter().all(|&scissor| scissor == Scissor { x: 64, y: 32, width: 192, height: 224 }), "{layers:?}");
    let copies = scissors(&renderer, |label, depth| label == "main buffer" && !depth);
    assert!(!copies.is_empty(), "the frame wasn't copied into its target");
    assert!(copies.iter().all(|&scissor| scissor == Scissor::whole(mln_gfx::Size::new(SIDE, SIDE))), "{copies:?}");
}

#[test]
fn the_grounds_depth_draws_within_the_scissor_at_its_textures_scale() {
    // Circles hide behind the ground, whose depth draws into a texture of
    // half the frame's size.
    const STYLE: &str = r#"{
        "version": 8,
        "terrain": {"source": "dem"},
        "sources": {
            "dem": {"type": "raster-dem", "tiles": ["dem/{z}/{x}/{y}.png"], "tileSize": 256, "maxzoom": 10},
            "point": {"type": "geojson", "data": {"type": "Point", "coordinates": [0, 0]}}
        },
        "layers": [
            {"id": "background", "type": "background", "paint": {"background-color": "white"}},
            {"id": "circle", "type": "circle", "source": "point"}
        ]
    }"#;
    let pool = Pool::local();
    let mut renderer = TestRenderer::new(Size::new(SIDE, SIDE), &pool);
    let view = transform(EdgeInsets::new(32.0, 64.0, 0.0, 0.0)).view().clone();
    let parameters = UpdateParameters {
        file_source: Some(sea_level_dem()),
        ..update_parameters(Arc::new(style_of(STYLE)), view, MapMode::Continuous)
    };
    draw_whole_map(&mut renderer, &pool, parameters);

    let ground = scissors(&renderer, |label, _| label == "ground depth");
    assert!(!ground.is_empty(), "the frames drew no ground");
    assert!(ground.iter().all(|&scissor| scissor == Scissor { x: 32, y: 16, width: 96, height: 112 }), "{ground:?}");
}
