//! The empty and absent tiles of a vector source. A `sparse` tileset leaves
//! out tiles, and an ancestor draws in place of each it leaves out; any
//! other tile without data is empty. The render suite's sparse tilesets pin
//! how sources that aren't sparse draw an empty (HTTP 204) or absent (HTTP
//! 404) tile.

use std::sync::Arc;

use mln_rs::PitchLimit;
use mln_rs::mln_engine::camera::TileOptions;
use mln_rs::mln_engine::image::encode_png;
use mln_rs::mln_engine::storage::response::{Reason, ResourceError};
use mln_rs::mln_engine::storage::{Data, Response};
use mln_rs::mln_style::bitmap::PremultipliedImage;
use mln_rs::mln_style::size::Size;
use rstest::rstest;

use crate::support::mvt::{bytes_field, varint, varint_field};
use crate::support::{StillMap, pixel, serve};

/// A tile whose layer "l" has one polygon over the whole tile and its buffer.
fn full_tile() -> Vec<u8> {
    let mut geometry = Vec::new();
    // MoveTo(-64, -64); LineTo(+4224, 0), (0, +4224), (-4224, 0); ClosePath
    // (zigzag-encoded deltas).
    for value in [9, 127, 127, 26, 8448, 0, 0, 8448, 8447, 0, 15] {
        varint(&mut geometry, value);
    }
    let mut feature = Vec::new();
    varint_field(&mut feature, 3, 3); // POLYGON
    bytes_field(&mut feature, 4, &geometry);

    let mut layer = Vec::new();
    varint_field(&mut layer, 15, 2); // version
    bytes_field(&mut layer, 1, b"l");
    bytes_field(&mut layer, 2, &feature);
    varint_field(&mut layer, 5, 4096); // extent
    let mut tile = Vec::new();
    bytes_field(&mut tile, 3, &layer);
    tile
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
                let mut response = Response::new();
                response.data = Some(Arc::clone(&tile));
                return response;
            }
            match answer {
                Answer::NoContent => {
                    let mut response = Response::new();
                    response.no_content = true;
                    response
                }
                Answer::NotFound => Response::absent_tile(),
                Answer::NotFoundError => {
                    let mut response = Response::new();
                    response.error = Some(Box::new(ResourceError::new(Reason::NotFound, "not found")));
                    response
                }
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
            let mut response = Response::new();
            response.data = Some(Arc::clone(&tile));
            response
        },
    );
    assert_eq!(pixel(&image, 128, 128), drawn);
}

/// A sparse raster tileset's tile that answers without content is there,
/// with nothing in it: the ancestor that draws in place of a sibling the
/// tileset leaves out doesn't draw over it. Tile 1/0/0 answers with a 204
/// and tile 1/1/0 with a 404, which the tileset's z0 tile stands in for.
#[test]
fn an_ancestor_doesnt_draw_over_an_empty_tile_of_a_sparse_raster_tileset() {
    let mut green = PremultipliedImage::new(Size::new(256, 256));
    for pixel in green.data.as_chunks_mut::<4>().0 {
        pixel.copy_from_slice(&GREEN);
    }
    let green: Data = Arc::new(encode_png(&green));
    let mut map = StillMap::still();
    serve(&map.context, move |resource| {
        let tile_data = resource.tile_data.as_ref().expect("tile data");
        match (tile_data.z, tile_data.x, tile_data.y) {
            (1, 0, 0) => Response { no_content: true, ..Response::default() },
            (1, 1, 0) => Response::absent_tile(),
            _ => Response { data: Some(Arc::clone(&green)), ..Response::default() },
        }
    });
    map.load_json(
        r##"{
  "version": 8,
  "center": [0, 0],
  "zoom": 1,
  "sources": { "tiles": { "type": "raster", "sparse": true, "tileSize": 512, "tiles": ["{z}/{x}/{y}"] } },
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
        if tile_data.z == 1 {
            Response { data: Some(Arc::clone(&payload)), ..Response::default() }
        } else {
            Response::absent_tile()
        }
    });
    let (source, layer) = if raster {
        (
            r#"{ "type": "raster", "sparse": true, "tileSize": 512, "tiles": ["{z}/{x}/{y}"] }"#,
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
            (1, 1, 0) => Response { no_content: true, ..Response::default() },
            (1, 0, 0) => Response::absent_tile(),
            _ => Response { data: Some(Arc::clone(&tile)), ..Response::default() },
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
            (1, 0, 0) => Response { no_content: true, ..Response::default() },
            (1, 1, 0) => Response::absent_tile(),
            _ => Response { data: Some(Arc::clone(&green)), ..Response::default() },
        }
    });
    map.load_json(
        r##"{
  "version": 8,
  "projection": { "type": "globe" },
  "center": [179, 0],
  "zoom": 1,
  "sources": { "tiles": { "type": "raster", "sparse": true, "tileSize": 512, "tiles": ["{z}/{x}/{y}"] } },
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
