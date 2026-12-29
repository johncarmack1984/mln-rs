// Which tiles a source requests for a map's tile options: the levels of
// detail it loads far from the camera, the coarser zoom it prefetches, and
// the one tile of tile mode. Each case takes its camera and options from the
// update a map publishes, so the map's settings, in the units it takes them
// in, are what the source sees.

use std::collections::BTreeSet;
use std::sync::Arc;

use mln_style::size::Size;
use mln_style::tileset::PartialTileset;

use super::{SourceTest, Tiled, requested_tiles, tiles_tileset};
use crate::camera::CameraOptions;
use crate::map::{Map, MapMode, MapOptions, TileSettings};
use crate::render::update_parameters::UpdateParameters;
use crate::storage::FileSource;
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::tile_store::tile_parameters::TileParameters;

/// The update that a map of `size` pixels square in `mode` publishes for a
/// style without sources in `projection`, after `tile` changes its tile
/// settings and `camera` moves it. A still mode's map publishes it for a
/// still image.
fn map_update(
    mode: MapMode,
    size: u32,
    projection: &str,
    tile: impl FnOnce(&mut TileSettings),
    camera: &CameraOptions,
) -> Arc<UpdateParameters> {
    let options = MapOptions { map_mode: mode, size: Size::new(size, size), ..MapOptions::default() };
    let file_source: Arc<dyn FileSource> = Arc::new(StubFileSource::new(ResponseType::Manual));
    let mut map =
        Map::with_file_source(file_source, options, crate::tests::registry(), &crate::tests::pool()).expect("map");
    crate::tests::hold_clock(&map.frame_clock());
    map.load_style_json(&format!(
        r#"{{"version":8,"projection":{{"type":"{projection}"}},"sources":{{}},"layers":[]}}"#
    ));
    let mut settings = map.snapshot().tile;
    tile(&mut settings);
    map.set_tile_settings(&settings);
    map.set_camera_settings(&crate::camera::CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(camera);
    if mode != MapMode::Continuous {
        map.request_still_image().expect("a still image");
    }
    map.update_reader().latest().expect("an update").parameters
}

/// The tiles, as zoom, x and y, that one update of a fresh `kind` source of
/// `tileset` requests for the frame of `update`.
fn requested(update: &UpdateParameters, kind: Tiled, tileset: PartialTileset) -> Vec<(u8, u32, u32)> {
    let test = SourceTest::new();
    let file_source = Arc::new(StubFileSource::new(ResponseType::Manual));
    let parameters = TileParameters {
        shadow_displacement: glam::DVec2::ZERO,
        pixel_ratio: update.pixel_ratio,
        view: &update.view,
        min_zoom: update.min_zoom,
        max_zoom: update.max_zoom,
        file_source: Some(Arc::<StubFileSource>::clone(&file_source)),
        mode: update.mode,
        time: update.time_point,
        prefetch_zoom_delta: update.prefetch_zoom_delta,
        tile_lod_zoom_tolerance: update.tile_lod_zoom_tolerance,
        tile_lod_zoom_shift: update.tile_lod_zoom_shift,
        subdivision_granularity: update.subdivision_granularity,
        global_state: None,
        font_faces: None,
        glyph_url: "glyphs/{fontstack}/{range}.pbf",
        placement_commits: 0,
        terrain: None,
    };
    let source = kind.source(tileset);
    let mut store = test.store();
    let mut render_source = crate::tests::create_render_source(&source, &mut store);
    render_source.update(&mut store, source.clone(), &kind.layers(), true, true, &parameters);
    requested_tiles(&file_source.requests())
}

/// The level of detail options decide how many tiles a 256 pixel still
/// image over the equator requests from a vector source of zooms 0 to 18:
/// the zoom shift moves the cover's zoom, and the zoom tolerance decides how
/// much of a pitched view keeps it.
#[test]
fn the_level_of_detail_options_pick_the_tiles_a_source_requests() {
    const DEFAULT: f64 = crate::tile_store::DEFAULT_ZOOM_TOLERANCE;
    let cases = [
        ("a shift of four zooms in", 12.0, 0.0, DEFAULT, 4.0, 100),
        ("a shift of four zooms out", 12.0, 0.0, DEFAULT, -4.0, 4),
        ("a pitched view at the default tolerance", 10.0, 60.0, DEFAULT, 4.0, 328),
        ("a pitched view at a tolerance of a level", 10.0, 60.0, 1.0, 4.0, 150),
        ("a pitched view at no tolerance", 10.0, 60.0, 0.0, 4.0, 70),
    ];
    for (name, zoom, pitch, tolerance, zoom_shift, tiles) in cases {
        let tile = |settings: &mut TileSettings| {
            settings.prefetch_zoom_delta = 0;
            settings.lod_zoom_tolerance = tolerance;
            settings.lod_zoom_shift = zoom_shift;
        };
        let camera = CameraOptions { zoom: Some(zoom), pitch: Some(pitch), ..CameraOptions::default() };
        let update = map_update(MapMode::Static, 256, "mercator", tile, &camera);
        let tileset = PartialTileset { max_zoom: Some(18), ..tiles_tileset() };
        assert_eq!(tiles, requested(&update, Tiled::Vector, tileset).len(), "{name}");
    }
}

/// A view just below a source's lowest zoom requests the source's tiles
/// where the camera magnifies them to that zoom, and none where it doesn't:
/// on a flat map, pitched, with each tile at the zoom its size on screen
/// calls for. At the default tolerance every tile keeps the view's zoom,
/// which the source has no tiles of.
#[test]
fn a_view_below_a_sources_lowest_zoom_requests_the_tiles_it_magnifies() {
    for (tolerance, zooms) in [(0.0, [14].as_slice()), (crate::tile_store::DEFAULT_ZOOM_TOLERANCE, &[])] {
        let tile = |settings: &mut TileSettings| {
            settings.prefetch_zoom_delta = 0;
            settings.lod_zoom_tolerance = tolerance;
        };
        let camera = CameraOptions { zoom: Some(13.9), pitch: Some(60.0), ..CameraOptions::default() };
        let update = map_update(MapMode::Static, 512, "mercator", tile, &camera);
        let tileset = PartialTileset { min_zoom: Some(14), max_zoom: Some(18), ..tiles_tileset() };
        let requested: BTreeSet<u8> = requested(&update, Tiled::Vector, tileset).iter().map(|&(z, ..)| z).collect();
        assert_eq!(BTreeSet::from_iter(zooms.iter().copied()), requested, "tolerance {tolerance}");
    }
}

/// A source requests the tiles of its view's zoom and, with a prefetch zoom
/// delta, four by default, a tile that many zooms coarser, no coarser than
/// its tileset's minzoom, on a flat map as on the globe.
#[test]
fn the_prefetch_zoom_delta_requests_a_coarser_zoom_down_to_the_minzoom() {
    let cases = [
        ("mercator", 0, Some(0), [8].as_slice()),
        ("mercator", 0, None, &[4, 8]),
        ("mercator", 0, Some(5), &[3, 8]),
        ("mercator", 2, Some(20), &[2, 8]),
        ("vertical-perspective", 0, None, &[4, 8]),
    ];
    for (projection, min_zoom, delta, zooms) in cases {
        let tile = |settings: &mut TileSettings| {
            if let Some(delta) = delta {
                settings.prefetch_zoom_delta = delta;
            }
        };
        let center = mln_style::geo::LatLng::new(40.7, -74.0).unwrap();
        let camera = CameraOptions { center: Some(center), zoom: Some(8.0), ..CameraOptions::default() };
        let update = map_update(MapMode::Continuous, 512, projection, tile, &camera);
        let tileset = PartialTileset { min_zoom: Some(min_zoom), ..tiles_tileset() };
        let requested: BTreeSet<u8> = requested(&update, Tiled::Vector, tileset).iter().map(|&(z, ..)| z).collect();
        assert_eq!(
            BTreeSet::from_iter(zooms.iter().copied()),
            requested,
            "{projection}, minzoom {min_zoom}, delta {delta:?}"
        );
    }
}

/// A tile mode map draws in the registered projection its style names, and
/// a view centered on a tile of that projection's grid at its zoom requests
/// that one tile, though its neighbors touch the view's edges.
#[test]
fn tile_mode_requests_one_tile_of_the_registered_projections_grid() {
    // The identity's tile 1/1/0 spans lng 0 to 90 and lat 0 to 90.
    let center = mln_style::geo::LatLng::new(45.0, 45.0).unwrap();
    let camera = CameraOptions { center: Some(center), zoom: Some(1.0), ..CameraOptions::default() };
    let update = map_update(MapMode::Tile, 512, "identity", |_| {}, &camera);
    assert_eq!("identity", update.view.world().name());
    assert_eq!(vec![(1, 1, 0)], requested(&update, Tiled::Raster, tiles_tileset()));
}

/// On the globe near a pole, a zoomed-out view whose Mercator zoom is below
/// `min_zoom` (0) keeps its negative zoom instead of clamping up to 0 and
/// inflating equatorial detail.
#[test]
fn a_polar_globe_view_below_zoom_zero_does_not_inflate_equatorial_detail() {
    let center = mln_style::geo::LatLng::new(85.0, 0.0).unwrap();
    // Equatorial zoom ~0.5: at 85° N, view.zoom() is around -3.0.
    let zoom = 0.5 + crate::camera::ViewProjection::vertical_perspective().zoom_delta_for_latitudes(0.0, 85.0);
    let camera = CameraOptions { center: Some(center), zoom: Some(zoom), ..CameraOptions::default() };
    let tile = |settings: &mut TileSettings| {
        settings.prefetch_zoom_delta = 0;
    };
    let update = map_update(MapMode::Static, 512, "vertical-perspective", tile, &camera);
    assert!(update.view.zoom() < -2.0, "expected negative polar zoom, got {}", update.view.zoom());
    let tiles = requested(&update, Tiled::Vector, tiles_tileset());
    assert_eq!(vec![(0, 0, 0)], tiles);
}
