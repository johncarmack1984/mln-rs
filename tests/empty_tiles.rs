//! The empty and absent tiles of vector and raster sources. Raster sources
//! and `sparse` vector sources draw an ancestor in place of an absent tile
//! (HTTP 404), up to ten zoom levels up; a non-sparse vector source's 404 and
//! any source's empty response (HTTP 204) draw empty.

use std::sync::Arc;

use mln_rs::mln_engine::camera::TileOptions;
use mln_rs::mln_engine::image::encode_png;
use mln_rs::mln_engine::storage::{Data, Response};
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::mln_style::feature::{Identifier, Value};
use mln_rs::mln_style::size::Size;
use mln_rs::{FeatureState, FeatureStateSelector, PitchLimit};
use rstest::rstest;

use crate::support::mvt::{full_tile_with_id, tile_with_features};
use crate::support::{StillMap, pixel, serve};

/// A tile whose layer "l" has one polygon over the whole tile and its buffer.
fn full_tile() -> Vec<u8> {
    full_tile_with_id(1)
}

/// How tile 1/0/0 answers.
#[derive(Clone, Copy, Debug)]
enum Answer {
    /// HTTP 204.
    NoContent,
    /// HTTP 404, as the HTTP file source and the archives report a tile the
    /// tileset doesn't have.
    NotFound,
    /// A file source's Not Found error.
    NotFoundError,
}

/// Renders a red background under a green fill of the vector source
/// `source` in a 256 px view at `zoom` and `center`, whose tiles each answer
/// with what `answer` makes of their `z/x/y`.
fn render(
    source: &str,
    zoom: f64,
    center: [f64; 2],
    answer: impl Fn((i64, i64, i64)) -> Response + Send + Sync + 'static,
) -> PremultipliedImage {
    let mut map = StillMap::still();
    serve(&map.context, move |resource| {
        let tile_data = resource.tile_data.as_ref().expect("tile data");
        answer((tile_data.z.into(), tile_data.x.into(), tile_data.y.into()))
    });
    map.load_json(&format!(
        r##"{{
  "version": 8,
  "center": [{}, {}],
  "zoom": {zoom},
  "sources": {{ "tiles": {source} }},
  "layers": [
    {{ "id": "background", "type": "background", "paint": {{ "background-color": "#f00" }} }},
    {{ "id": "layer", "source": "tiles", "type": "fill", "source-layer": "l",
      "paint": {{ "fill-color": "#0f0", "fill-antialias": false }} }}
  ]
}}"##,
        center[0], center[1],
    ));
    map.render()
}

const GREEN: [u8; 4] = [0, 255, 0, 255];
const RED: [u8; 4] = [255, 0, 0, 255];

/// Whether `sparse` or not, a source's tile 1/0/0 that answers with
/// `answer` draws as `drawn`: a sparse tileset's tile that isn't there draws
/// its parent in its place, and every other is empty, as is a tile that
/// answers without content. The 256 px view at z1 shows a quarter of each z1
/// tile; tile 1/0/0 is its top left quarter.
#[rstest]
#[case::sparse_not_found(true, Answer::NotFound, GREEN)]
#[case::sparse_not_found_error(true, Answer::NotFoundError, GREEN)]
#[case::sparse_no_content(true, Answer::NoContent, RED)]
#[case::dense_not_found(false, Answer::NotFound, RED)]
#[case::dense_not_found_error(false, Answer::NotFoundError, RED)]
#[case::dense_no_content(false, Answer::NoContent, RED)]
fn a_tile_without_data_draws_its_parent_only_where_a_sparse_tileset_leaves_it_out(
    #[case] sparse: bool,
    #[case] answer: Answer,
    #[case] drawn: [u8; 4],
) {
    let tile: Data = Arc::new(full_tile());
    let image = render(
        &format!(r#"{{ "type": "vector", "sparse": {sparse}, "tiles": ["{{z}}/{{x}}/{{y}}"] }}"#),
        1.0,
        [0.0, 0.0],
        move |zxy| {
            if zxy != (1, 0, 0) {
                return Response::ok(Arc::clone(&tile));
            }
            match answer {
                Answer::NoContent => Response::no_content(),
                Answer::NotFound => Response::absent_tile(),
                Answer::NotFoundError => Response::not_found("not found"),
            }
        },
    );
    assert_eq!(pixel(&image, 64, 64), drawn, "tile 1/0/0");
    for (x, y) in [(192, 64), (64, 192), (192, 192)] {
        assert_eq!(pixel(&image, x, y), GREEN, "the quarter at {x}, {y}");
    }
}

/// A sparse tileset's ancestor draws in place of a tile the tileset leaves
/// out from at most ten zoom levels above it: for a view past the tileset's
/// last zoom, z12, above the tile there that the view's tiles are cut from.
/// The tileset has only the tiles of `data_zoom`.
#[rstest]
#[case::ten_levels_up(2, GREEN)]
#[case::eleven_levels_up(1, RED)]
fn a_sparse_tileset_draws_an_ancestor_from_ten_zoom_levels_up(#[case] data_zoom: i64, #[case] drawn: [u8; 4]) {
    let tile: Data = Arc::new(full_tile());
    let image = render(
        r#"{ "type": "vector", "sparse": true, "maxzoom": 12, "tiles": ["{z}/{x}/{y}"] }"#,
        14.0,
        [45.0, 45.0],
        move |(z, _, _)| {
            if z != data_zoom {
                return Response::absent_tile();
            }
            Response::ok(Arc::clone(&tile))
        },
    );
    assert_eq!(pixel(&image, 128, 128), drawn);
}

/// A raster tileset's tile that answers without content is there, with nothing
/// in it: the ancestor that draws in place of a sibling the tileset leaves out
/// doesn't draw over it. Tile 1/0/0 answers with a 204 and tile 1/1/0 with a
/// 404, which the tileset's z0 tile stands in for.
#[test]
fn an_ancestor_doesnt_draw_over_an_empty_raster_tile() {
    let mut green = PremultipliedImage::new(Size::new(256, 256));
    for pixel in green.data.as_chunks_mut::<4>().0 {
        pixel.copy_from_slice(&GREEN);
    }
    let green: Data = Arc::new(encode_png(&green));
    let mut map = StillMap::still();
    serve(&map.context, move |resource| {
        let tile_data = resource.tile_data.as_ref().expect("tile data");
        match (tile_data.z, tile_data.x, tile_data.y) {
            (1, 0, 0) => Response::no_content(),
            (1, 1, 0) => Response::absent_tile(),
            _ => Response::ok(Arc::clone(&green)),
        }
    });
    map.load_json(
        r##"{
  "version": 8,
  "center": [0, 0],
  "zoom": 1,
  "sources": { "tiles": { "type": "raster", "tileSize": 512, "tiles": ["{z}/{x}/{y}"] } },
  "layers": [
    { "id": "background", "type": "background", "paint": { "background-color": "#f00" } },
    { "id": "layer", "source": "tiles", "type": "raster", "paint": { "raster-fade-duration": 0 } }
  ]
}"##,
    );
    let image = map.render();
    assert_eq!(pixel(&image, 64, 64), RED, "tile 1/0/0");
    for (x, y) in [(192, 64), (64, 192), (192, 192)] {
        assert_eq!(pixel(&image, x, y), GREEN, "the quarter at {x}, {y}");
    }
}

/// In a mixed-zoom cover (pitched Mercator with zero LOD tolerance), near
/// tiles at z12 of a sparse tileset search only down to z2 and stay empty,
/// while far tiles at z11 reach a shared z1 ancestor (`1/1/0`) and render it.
/// The z1 ancestor must not paint over the near z12 region—for raster masks
/// or vector stencil clipping.
#[rstest]
#[case::vector(false, 11.4)]
#[case::raster(true, 11.1)]
fn a_shared_ancestor_doesnt_paint_over_an_exhausted_sparse_region(#[case] raster: bool, #[case] zoom: f64) {
    let payload: Data = if raster {
        let mut green = PremultipliedImage::new(Size::new(256, 256));
        for pixel in green.data.as_chunks_mut::<4>().0 {
            pixel.copy_from_slice(&GREEN);
        }
        Arc::new(encode_png(&green))
    } else {
        Arc::new(full_tile())
    };
    let mut map = StillMap::still();
    map.map
        .set_camera_settings(&mln_engine::camera::CameraSettingsOptions {
            max_pitch: Some(PitchLimit::Fixed(60.0)),
            ..mln_engine::camera::CameraSettingsOptions::default()
        })
        .unwrap();
    map.map.set_tile_options(&TileOptions { lod_zoom_tolerance: Some(0.0), ..TileOptions::default() });
    serve(&map.context, move |resource| {
        let tile_data = resource.tile_data.as_ref().expect("tile data");
        if tile_data.z == 1 { Response::ok(Arc::clone(&payload)) } else { Response::absent_tile() }
    });
    let (source, layer) = if raster {
        (
            r#"{ "type": "raster", "tileSize": 512, "tiles": ["{z}/{x}/{y}"] }"#,
            r#"{ "id": "layer", "source": "tiles", "type": "raster", "paint": { "raster-fade-duration": 0 } }"#,
        )
    } else {
        (
            r#"{ "type": "vector", "sparse": true, "tiles": ["{z}/{x}/{y}"] }"#,
            r##"{ "id": "layer", "source": "tiles", "type": "fill", "source-layer": "l", "paint": { "fill-color": "#0f0", "fill-antialias": false } }"##,
        )
    };
    map.load_json(&format!(
        r##"{{
  "version": 8,
  "center": [45, 45],
  "zoom": {zoom},
  "pitch": 60,
  "sources": {{ "tiles": {source} }},
  "layers": [
    {{ "id": "background", "type": "background", "paint": {{ "background-color": "#f00" }} }},
    {layer}
  ]
}}"##,
    ));
    let image = map.render();
    assert_eq!(pixel(&image, 128, 8), GREEN, "far z11 region reaches z1 ancestor");
    assert_eq!(pixel(&image, 128, 224), RED, "near z12 region stops at z2 and stays empty");
}

/// Across the antimeridian on the full globe, an ancestor standing in for an
/// absent sparse tile doesn't overwrite a loaded empty sibling's stencil mask
/// (vector) or paint over it (raster). Looking at -179° E, 1/1/0 lies west of
/// the antimeridian (left) and 1/0/0 east of it (right).
#[test]
fn globe_antimeridian_vector_stencil_clips_ancestor_under_empty_sibling() {
    let tile: Data = Arc::new(full_tile());
    let mut map = StillMap::still();
    serve(&map.context, move |resource| {
        let tile_data = resource.tile_data.as_ref().expect("tile data");
        match (tile_data.z, tile_data.x, tile_data.y) {
            (1, 1, 0) => Response::no_content(),
            (1, 0, 0) => Response::absent_tile(),
            _ => Response::ok(Arc::clone(&tile)),
        }
    });
    map.load_json(
        r##"{
  "version": 8,
  "projection": { "type": "globe" },
  "center": [-179, 0],
  "zoom": 1.5,
  "sources": { "tiles": { "type": "vector", "sparse": true, "tiles": ["{z}/{x}/{y}"] } },
  "layers": [
    { "id": "background", "type": "background", "paint": { "background-color": "#f00" } },
    { "id": "layer", "source": "tiles", "type": "fill", "source-layer": "l",
      "paint": { "fill-color": "#0f0", "fill-antialias": false } }
  ]
}"##,
    );
    let image = map.render();
    assert_eq!(pixel(&image, 96, 96), RED, "empty tile 1/1/0 west of antimeridian");
    assert_eq!(pixel(&image, 160, 96), GREEN, "absent tile 1/0/0 east of antimeridian draws z0");
}

#[test]
fn globe_antimeridian_raster_mask_excludes_empty_sibling() {
    let mut green = PremultipliedImage::new(Size::new(256, 256));
    for pixel in green.data.as_chunks_mut::<4>().0 {
        pixel.copy_from_slice(&GREEN);
    }
    let green: Data = Arc::new(encode_png(&green));
    let mut map = StillMap::still();
    serve(&map.context, move |resource| {
        let tile_data = resource.tile_data.as_ref().expect("tile data");
        match (tile_data.z, tile_data.x, tile_data.y) {
            (1, 0, 0) => Response::no_content(),
            (1, 1, 0) => Response::absent_tile(),
            _ => Response::ok(Arc::clone(&green)),
        }
    });
    map.load_json(
        r##"{
  "version": 8,
  "projection": { "type": "globe" },
  "center": [179, 0],
  "zoom": 1,
  "sources": { "tiles": { "type": "raster", "tileSize": 512, "tiles": ["{z}/{x}/{y}"] } },
  "layers": [
    { "id": "background", "type": "background", "paint": { "background-color": "#f00" } },
    { "id": "layer", "source": "tiles", "type": "raster", "paint": { "raster-fade-duration": 0 } }
  ]
}"##,
    );
    let image = map.render();
    assert_eq!(pixel(&image, 96, 96), GREEN, "absent tile 1/1/0 west of antimeridian draws z0");
    assert_eq!(pixel(&image, 160, 96), RED, "empty tile 1/0/0 east of antimeridian");
}

/// A missing northwest tile needs the parent. Its northeast sibling is
/// explicitly empty, and the two southern tiles have heat of their own.
#[test]
fn a_sparse_heatmap_uses_the_parents_heat_only_in_the_missing_tile() {
    let mut map = StillMap::still();
    let parent = Arc::new(full_tile_with_id(1));
    let child = Arc::new(full_tile_with_id(2));
    serve(&map.context, move |resource| {
        let id = resource.tile_data.as_ref().unwrap();
        match (id.z, id.x, id.y) {
            (1, 0, 0) => Response::absent_tile(),
            (1, 1, 0) => Response::no_content(),
            (0, _, _) => Response::ok(Arc::clone(&parent)),
            _ => Response::ok(Arc::clone(&child)),
        }
    });
    map.load_json(r#"{
        "version": 8, "center": [0,0], "zoom": 1,
        "sources": {"tiles": {"type": "vector", "sparse": true, "tiles": ["{z}/{x}/{y}"]}},
        "layers": [{"id":"heat","type":"heatmap","source":"tiles","source-layer":"l",
            "layout":{"heatmap-geometry-mode":"polygon"},
            "paint":{"heatmap-weight":["case",["==",["id"],1],0.4,0.6],"heatmap-radius":12,
                "heatmap-color":["interpolate",["linear"],["heatmap-density"],0,"transparent",0.35,"lime",0.45,"lime",0.55,"blue",0.65,"blue",0.75,"red"]}}]
    }"#);
    let image = map.render();
    assert_eq!(pixel(&image, 64, 64), GREEN);
    assert_eq!(pixel(&image, 192, 64), [0; 4]);
    assert_eq!(pixel(&image, 64, 192), [0, 0, 255, 255]);
    assert_eq!(pixel(&image, 192, 192), [0, 0, 255, 255]);
    let seam = pixel(&image, 64, 128);
    assert!(seam[0] == 0 && seam[1] > 0 && seam[2] > 0 && seam[3] == 255, "{seam:?}");
    let spill = pixel(&image, 129, 64);
    assert!(spill[3] > 0 && spill[3] < 255, "{spill:?}");
}

/// Only the northwest tile is absent. Its parent has a point in each
/// northern quadrant and a line across both. The northeast tile is empty.
#[test]
fn a_sparse_heatmap_cuts_lines_and_selects_points_before_spreading_their_heat() {
    let parent = Arc::new(tile_with_features(&[
        (1, 1, &[9, 4608, 3584]),              // Point at (2304, 1792)
        (2, 1, &[9, 3584, 3584]),              // Point at (1792, 1792)
        (3, 2, &[9, 3584, 3840, 10, 1024, 0]), // Line from (1792, 1920) to (2304, 1920)
    ]));
    let mut map = StillMap::still();
    serve(&map.context, move |resource| {
        let id = resource.tile_data.as_ref().unwrap();
        match (id.z, id.x, id.y) {
            (1, 0, 0) => Response::absent_tile(),
            (0, _, _) => Response::ok(Arc::clone(&parent)),
            _ => Response::no_content(),
        }
    });
    map.load_json(
        r#"{
        "version": 8, "center": [0,0], "zoom": 1,
        "sources": {"tiles": {"type": "vector", "sparse": true, "tiles": ["{z}/{x}/{y}"]}},
        "layers": [{"id":"heat","type":"heatmap","source":"tiles","source-layer":"l",
            "layout":{"heatmap-geometry-mode":"line"},
            "paint":{"heatmap-weight":["case",["boolean",["feature-state","hidden"],false],0,["==",["id"],1],0.1,1],"heatmap-radius":12,
                "heatmap-color":["interpolate",["linear"],["heatmap-density"],0,"transparent",0.2,"lime"]}}]
    }"#,
    );
    let image = map.render();
    assert_eq!(pixel(&image, 64, 64), GREEN, "point in missing tile");
    assert_eq!(pixel(&image, 192, 64), [0; 4], "point in empty tile");
    assert_eq!(pixel(&image, 96, 96), GREEN, "line in missing tile");
    assert_eq!(pixel(&image, 160, 96), [0; 4], "line in empty tile");
    assert!(pixel(&image, 129, 96)[3] > 0, "heat from the line end");

    let point = FeatureStateSelector::feature("tiles", Identifier::Uint(2)).with_source_layer("l");
    map.map.set_feature_state(&point, FeatureState::from_iter([("hidden".to_owned(), Value::Bool(true))])).unwrap();
    let image = map.render();
    assert_eq!(pixel(&image, 64, 64), [0; 4], "updated point weight in the parent");
    assert_eq!(pixel(&image, 96, 96), GREEN, "line in the same parent");
}

/// The missing 3/5/3 falls back to the root. Its siblings are empty.
fn fallback_heatmap(camera: &str, parent: Vec<u8>) -> PremultipliedImage {
    let parent = Arc::new(parent);
    let mut map = StillMap::still();
    serve(&map.context, move |resource| {
        let id = resource.tile_data.as_ref().unwrap();
        match (id.z, id.x, id.y) {
            (0, _, _) => Response::ok(Arc::clone(&parent)),
            (3, 5, 3) | (2, 2, 1) | (1, 1, 0) => Response::absent_tile(),
            _ => Response::no_content(),
        }
    });
    map.load_json(&format!(
        r#"{{
        "version": 8, "zoom": 3, {camera},
        "sources": {{"tiles": {{"type": "vector", "sparse": true, "tiles": ["{{z}}/{{x}}/{{y}}"]}}}},
        "layers": [{{"id":"heat","type":"heatmap","source":"tiles","source-layer":"l",
            "layout":{{"heatmap-geometry-mode":"line"}},
            "paint":{{"heatmap-radius":24,
                "heatmap-color":["interpolate",["linear"],["heatmap-density"],0,"transparent",0.2,"lime"]}}}}]
    }}"#
    ));
    map.render()
}

/// At zoom 3 the globe anchors the fallback near the camera, away from
/// the middle of its zoom-0 tile. Its kernels stay over their features.
#[test]
fn a_sparse_globe_heatmap_keeps_the_parent_point_and_line_in_place() {
    let parent = tile_with_features(&[
        (1, 1, &[9, 6016, 3968]),             // (3008, 1984)
        (2, 2, &[9, 5952, 4032, 10, 128, 0]), // (2976, 2016) to (3040, 2016)
    ]);
    let image = fallback_heatmap(r#""center":[84.375,5.615986],"projection":{"type":"vertical-perspective"}"#, parent);
    assert_eq!(pixel(&image, 128, 128), GREEN, "point at the center");
    assert_eq!(pixel(&image, 128, 160), GREEN, "line south of the center");
}

/// The missing 3/5/3 needs the parent. The point is in 3/4/3, five pixels
/// west of the viewport, but the edge of its kernel is on screen.
#[test]
fn heat_from_an_offscreen_part_of_a_fallback_reaches_the_viewport() {
    let parent = tile_with_features(&[(1, 1, &[9, 5118, 3168])]); // (2559, 1584)
    let image = fallback_heatmap(r#""center":[56.6015625,37.71859]"#, parent);
    assert_eq!(pixel(&image, 0, 128), GREEN);
}
