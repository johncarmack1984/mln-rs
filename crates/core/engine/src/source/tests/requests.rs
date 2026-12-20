// Which tiles a source requests as the camera moves, in what order, and
// which it keeps requesting.

use std::collections::BTreeSet;
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::size::Size;
use mln_style::tileset::PartialTileset;
use parking_lot::Mutex;
use rstest::rstest;

use super::{SourceTest, Tiled, requested_tiles, tiles_tileset};
use crate::camera::{CameraOptions, ViewProjection};
use crate::map::MapMode;
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::storage::{FileSource, Kind, Response};
use crate::tile::DataTileID;
use crate::tile_store::store::{StoreEvent, TileStore};

/// A tile that leaves the view while it loads goes on loading, and is the
/// one the view gets back when it turns back, as a map rotated back and
/// forth does at its corners: its request is neither cancelled nor made
/// again.
#[test]
fn tile_out_of_view_keeps_loading() {
    let mut test = SourceTest::new();
    test.transform.set_limits(crate::camera::CameraLimits::fixed()).unwrap();
    test.transform.resize(Size::new(1024, 128)).unwrap();
    let file_source = Arc::new(StubFileSource::new(ResponseType::Manual));
    let layers = Tiled::Vector.layers();
    let source = Tiled::Vector.source(tiles_tileset());
    let mut store = test.store();
    let mut render_source = crate::tests::create_render_source(&source, &mut store);
    let fs: Arc<dyn FileSource> = Arc::<StubFileSource>::clone(&file_source);
    // Requests made so far, after an update with the camera at `bearing`.
    let mut turn = |test: &mut SourceTest, bearing: f64, needs_relayout: bool| {
        test.transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(20.0, 20.0).unwrap()),
            zoom: Some(4.0),
            bearing: Some(bearing),
            ..Default::default()
        });
        let parameters = test.parameters(MapMode::Continuous, Some(Arc::clone(&fs)));
        render_source.update(&mut store, source.clone(), &layers, true, needs_relayout, &parameters);
        requested_tiles(&file_source.requests())
    };

    let unturned = turn(&mut test, 0.0, true);
    let turned = turn(&mut test, 90.0, false);
    assert!(turned.len() > unturned.len(), "turning shows other tiles");
    let back = turn(&mut test, 0.0, false);
    assert_eq!(turned, back, "no tile is requested again");
    assert!(file_source.cancelled().is_empty(), "no request is cancelled");
}

/// A view's tiles that load before the coarse tile prefetched for them keep
/// their requests, which the file source answers again as their data
/// expires: they stand in for the coarse tile until it loads, but they stay
/// the view's own.
#[test]
fn view_tiles_loaded_before_their_prefetched_parent_keep_their_requests() {
    let mut test = SourceTest::new();
    test.look_at(LatLng::default(), 1.0);
    let file_source = Arc::new(StubFileSource::new(ResponseType::Manual));
    let layers = Tiled::Raster.layers();
    let source = Tiled::Raster.source(tiles_tileset());
    let mut store = test.store();
    let mut render_source = crate::tests::create_render_source(&source, &mut store);
    let key = render_source.tiles().expect("a tiled source");
    let fs: Arc<dyn FileSource> = Arc::<StubFileSource>::clone(&file_source);
    let mut update = |test: &SourceTest, store: &mut TileStore, needs_relayout: bool| {
        let mut parameters = test.parameters(MapMode::Continuous, Some(Arc::clone(&fs)));
        parameters.prefetch_zoom_delta = 4;
        render_source.update(store, source.clone(), &layers, true, needs_relayout, &parameters);
    };
    let ideal_renderable = |store: &mut TileStore| {
        let tiles = store.source(key).expect("the source's tiles");
        let ideal: Vec<&crate::tile_store::tile::Tile> =
            tiles.cover().filter(|tile| tile.id.overscaled_z == 1).collect();
        !ideal.is_empty() && ideal.iter().all(|tile| tile.is_renderable())
    };

    update(&test, &mut store, true);
    let requested: Vec<u8> = requested_tiles(&file_source.requests()).into_iter().map(|(z, _, _)| z).collect();
    assert!(requested.contains(&0) && requested.contains(&1), "the view's tiles and their prefetched parent load");

    // The view's tiles load; their parent doesn't yet.
    let image = mln_style::bitmap::PremultipliedImage::new(Size::new(1, 1));
    let response = Response::ok(Arc::new(crate::image::encode_png(&image)));
    file_source.respond_held(|resource| {
        (resource.tile_data.as_ref().expect("only tiles are requested").z == 1).then(|| response.clone())
    });
    test.turn_until(&mut store, ideal_renderable);
    update(&test, &mut store, false);

    assert!(file_source.cancelled().is_empty(), "no request is cancelled");
}

/// The requests for a view's tiles stand in the order the view needs them:
/// the coarse cover's, then the ideal cover's from the centre outwards. A
/// tile that leaves the view while it loads, and goes on loading next to it,
/// stands behind them all until the view comes back to it.
#[test]
fn tile_requests_follow_the_view() {
    const UNWANTED: u32 = u32::MAX;
    let mut test = SourceTest::new();
    // One ideal tile wide and several tall, so that a move of one tile to
    // the side leaves every ideal tile behind, next to the new ones.
    test.transform.resize(Size::new(256, 1024)).unwrap();
    let file_source = Arc::new(StubFileSource::new(ResponseType::Manual));
    let layers = Tiled::Vector.layers();
    let source = Tiled::Vector.source(tiles_tileset());
    let mut store = test.store();
    let mut render_source = crate::tests::create_render_source(&source, &mut store);
    let fs: Arc<dyn FileSource> = Arc::<StubFileSource>::clone(&file_source);
    // The tiles requested so far and where their requests stand now, after
    // an update with the camera at `center`.
    let mut look_at = |test: &mut SourceTest, center: LatLng, needs_relayout: bool| {
        test.look_at(center, 6.0);
        let mut parameters = test.parameters(MapMode::Continuous, Some(Arc::clone(&fs)));
        parameters.prefetch_zoom_delta = 4;
        render_source.update(&mut store, source.clone(), &layers, true, needs_relayout, &parameters);
        let resources = file_source.requests();
        let orders: Vec<u32> = resources.iter().map(|r| r.order.get()).collect();
        (requested_tiles(&resources), orders)
    };

    // The middle of the zoom 6 tile column `x`.
    let column = |x: f64| LatLng::new(20.0, -180.0 + (x + 0.5) * 360.0 / 64.0).unwrap();
    let here = column(35.0);
    let (tiles, first) = look_at(&mut test, here, true);
    let coarse: Vec<u32> = tiles.iter().zip(&first).filter(|(tile, _)| tile.0 == 2).map(|(_, order)| *order).collect();
    let ideal: Vec<u32> = tiles.iter().zip(&first).filter(|(tile, _)| tile.0 == 6).map(|(_, order)| *order).collect();
    assert_eq!(coarse.len() + ideal.len(), tiles.len());
    assert!(!coarse.is_empty() && ideal.len() > 1, "the view has coarse tiles and several ideal ones");
    assert!(coarse.iter().all(|order| *order > 0), "a tile's request comes after the requests that set no order");
    assert!(coarse.iter().max() < ideal.iter().min(), "the coarse tiles come first");
    assert!(ideal.is_sorted_by(|a, b| a < b), "the ideal tiles come in the cover's order");
    assert!(ideal.iter().all(|order| *order < UNWANTED));

    let first_tiles = tiles;
    let (tiles, second) = look_at(&mut test, column(36.0), false);
    assert!(tiles.len() > first.len(), "the new view needs other tiles");
    for ((tile, before), after) in first_tiles.iter().zip(&first).zip(&second) {
        if tile.0 == 6 {
            assert_eq!(*after, UNWANTED, "the tiles left behind come last");
        } else {
            assert_eq!(after, before, "the coarse tile stays in view");
        }
    }
    assert!(second[first.len()..].iter().all(|order| *order < UNWANTED));

    let (back_tiles, back) = look_at(&mut test, here, false);
    assert_eq!(back_tiles, tiles, "no tile is requested again");
    assert_eq!(back[..first.len()], first, "the first view's tiles stand as they did");
    assert!(back[first.len()..].iter().all(|order| *order == UNWANTED));
}

/// A source's bounds pick its tiles in the grid of the projection the map
/// draws in.
#[test]
fn bounds_pick_tiles_in_the_grid_of_the_maps_projection() {
    // Lng 0 to 45 and lat 45 to 80: at zoom 3, rows 0 and 1 of the identity's
    // grid, whose row 2 starts at lat 45, and rows 1 and 2 of Mercator's.
    let bounds = LatLngBounds::hull(LatLng::new(45.0, 0.0).unwrap(), LatLng::new(80.0, 45.0).unwrap());
    // The tiles requested for a view of zoom 3 at lat 45 in `world`, which
    // shows columns 4 and 5 of rows 1 and 2 in the identity, and of rows 2
    // and 3 in Mercator.
    let requested_in = |world: mln_style::crs::WorldMapping| {
        let mut test = SourceTest::new();
        test.transform.set_projection(ViewProjection::planar(world));
        test.look_at(LatLng::new(45.0, 22.5).unwrap(), 3.0);
        let file_source = Arc::new(StubFileSource::new(ResponseType::Manual));
        let layers = Tiled::Vector.layers();
        let source = Tiled::Vector.source(PartialTileset { bounds: Some(bounds), ..tiles_tileset() });
        let mut store = test.store();
        let mut render_source = crate::tests::create_render_source(&source, &mut store);
        let parameters = test.parameters(MapMode::Continuous, Some(Arc::<StubFileSource>::clone(&file_source)));
        render_source.update(&mut store, source.clone(), &layers, true, true, &parameters);
        requested_tiles(&file_source.requests())
    };

    let identity = requested_in(crate::tests::crs::identity());
    assert!(identity.contains(&(3, 4, 1)), "{identity:?}");
    assert!(!identity.contains(&(3, 4, 2)), "{identity:?}");
    let mercator = requested_in(mln_style::crs::WorldMapping::default());
    assert!(mercator.contains(&(3, 4, 2)), "{mercator:?}");
}

/// A file source on `test`'s loop that answers each tile request through
/// `answer`, given the tile's x, and records the zoom of each request.
fn recording_source(
    test: &SourceTest,
    answer: impl Fn(u32) -> Response + Send + Sync + 'static,
) -> (Arc<dyn FileSource>, Arc<Mutex<Vec<u8>>>) {
    let file_source = StubFileSource::on_queue(&test.run_loop, ResponseType::Asynchronous);
    let zooms = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&zooms);
    file_source.set_response(Kind::Tile, move |resource| {
        let tile = resource.tile_data.as_ref()?;
        recorded.lock().push(tile.z);
        Some(answer(tile.x))
    });
    (file_source, zooms)
}

/// An empty answer, which marks the tile missing from the tileset when
/// `missing`.
fn empty_response(missing: bool) -> Response {
    if missing { Response::absent_tile() } else { Response::no_content() }
}

/// A raster-dem source covers a fractional zoom with the tiles of the
/// nearest whole one.
#[test]
fn raster_dem_sources_request_the_tiles_of_the_rounded_zoom() {
    let mut test = SourceTest::new();
    test.look_at(LatLng::default(), 4.6);
    let (file_source, zooms) = recording_source(&test, |_| empty_response(false));
    let source = Tiled::RasterDem.source(tiles_tileset());
    let mut store = test.store();
    let mut render_source = crate::tests::create_render_source(&source, &mut store);
    let parameters = test.parameters(MapMode::Continuous, Some(file_source));
    render_source.update(&mut store, source.clone(), &Tiled::RasterDem.layers(), true, true, &parameters);
    test.turn_until(&mut store, |store| store.take_events().iter().any(|event| matches!(event, StoreEvent::Changed)));

    let zooms = zooms.lock();
    assert!(!zooms.is_empty());
    assert!(zooms.iter().all(|&z| z == 5), "{zooms:?}");
}

/// A tile that a raster, raster-dem, or sparse vector tileset doesn't have
/// looks for an ancestor to draw in its place up to ten zoom levels up, and
/// neither below the tileset's minimum zoom nor further up than the source's
/// maximum overscale factor. A non-sparse vector tileset draws such a tile
/// empty, and looks for none.
#[rstest]
#[case::raster_ten_levels_up(Tiled::Raster, false, 0, None, 4..=14)]
#[case::raster_down_to_the_minimum_zoom(Tiled::Raster, false, 8, None, 8..=14)]
#[case::raster_up_to_a_nearer_max_overscale_factor(Tiled::Raster, false, 0, Some(3), 11..=14)]
#[case::raster_ten_levels_up_within_a_further_max_overscale_factor(Tiled::Raster, false, 0, Some(12), 4..=14)]
#[case::raster_dem_ten_levels_up(Tiled::RasterDem, false, 0, None, 4..=14)]
#[case::sparse_vector_ten_levels_up(Tiled::Vector, true, 0, None, 4..=14)]
#[case::dense_vector_none(Tiled::Vector, false, 0, None, 14..=14)]
fn the_parents_a_source_requests_for_a_tile_the_tileset_doesnt_have(
    #[case] kind: Tiled,
    #[case] sparse: bool,
    #[case] min_zoom: u8,
    #[case] max_overscale_factor: Option<u8>,
    #[case] requested: RangeInclusive<u8>,
) {
    let mut test = SourceTest::new();
    test.look_at(LatLng::default(), 14.0);
    let (file_source, zooms) = recording_source(&test, |_| empty_response(true));
    let layers = kind.layers();
    let source = kind.source(PartialTileset { min_zoom: Some(min_zoom), sparse: Some(sparse), ..tiles_tileset() });
    let mut common = *source.common();
    common.max_overscale_factor = max_overscale_factor;
    let source = source.with_common(common);
    let mut store = test.store();
    let mut render_source = crate::tests::create_render_source(&source, &mut store);
    let parameters = test.parameters(MapMode::Continuous, Some(file_source));
    render_source.update(&mut store, source.clone(), &layers, true, true, &parameters);

    // Each tile that changes updates the source again, until no tile it
    // wants loads.
    test.turn_until(&mut store, |store| {
        if !store.take_events().iter().any(|event| matches!(event, StoreEvent::Changed)) {
            return false;
        }
        render_source.update(store, source.clone(), &layers, true, true, &parameters);
        render_source.is_loaded(store)
    });

    assert_eq!(requested.collect::<BTreeSet<_>>(), zooms.lock().iter().copied().collect());
}

/// A raster-dem source seen past its maxzoom draws its deepest tiles
/// larger, as a raster source does: zooming in keeps the maxzoom's tiles,
/// each with that zoom in its id, and requests none again.
#[test]
fn raster_dem_tiles_past_the_maxzoom_stay_at_their_zoom() {
    let mut test = SourceTest::new();
    test.transform.resize(Size::new(256, 256)).unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&requests);
    let (file_source, _) = recording_source(&test, move |x| {
        counted.fetch_add(1, Ordering::SeqCst);
        Response::ok(crate::tests::dem_png(x))
    });
    let layers = Tiled::RasterDem.layers();
    let source = Tiled::RasterDem.source(PartialTileset { max_zoom: Some(3), ..tiles_tileset() });
    let mut store = test.store();
    let mut render_source = crate::tests::create_render_source(&source, &mut store);

    let mut relayout = true;
    // The view sees the middle of tile 3/4/3 alone.
    for zoom in [3.0, 4.0, 5.0, 6.0] {
        test.look_at(LatLng::new(21.9, 22.5).unwrap(), zoom);
        loop {
            let parameters = test.parameters(MapMode::Continuous, Some(Arc::clone(&file_source)));
            render_source.update(&mut store, source.clone(), &layers, true, relayout, &parameters);
            relayout = false;
            if render_source.is_loaded(&store) {
                break;
            }
            test.turn(&mut store);
        }
        let tiles = render_source.tiles().and_then(|key| store.source(key)).expect("the source's tiles");
        let cover: Vec<DataTileID> = tiles.cover().map(|tile| tile.id).collect();
        assert_eq!(vec![DataTileID::with_zxy(3, 3, 4, 3)], cover, "at zoom {zoom}");
        assert_eq!(1, requests.load(Ordering::SeqCst), "tile requests by zoom {zoom}");
    }
}
