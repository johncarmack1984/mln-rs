use approx::assert_abs_diff_eq;
use mln_style::MapProjection;
use mln_style::crs::MERCATOR;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::size::Size;

use super::*;
use crate::camera::transform::Transform;
use crate::camera::{CameraLimits, CameraOptions, ConstrainMode, PaddingKeep, ViewProjection};
use crate::geo::{EdgeInsets, Focus, ScreenCoordinate};

const ZOOM_RANGE: Range<u8> = Range::new(0, 14);

fn ll(lat: f64, lon: f64) -> LatLng {
    LatLng::new(lat, lon).unwrap()
}

fn os(z: u8, x: u32, y: u32) -> OverscaledTileID {
    OverscaledTileID::from_zxy(z, x, y)
}

fn osw(overscaled_z: u8, wrap: i16, z: u8, x: u32, y: u32) -> OverscaledTileID {
    OverscaledTileID::new(overscaled_z, wrap, CanonicalTileID::new(z, x, y))
}

fn cn(z: u8, x: u32, y: u32) -> CanonicalTileID {
    CanonicalTileID::new(z, x, y)
}

fn ids(tiles: &[(u8, u32, u32)]) -> Vec<OverscaledTileID> {
    tiles.iter().map(|&(z, x, y)| os(z, x, y)).collect()
}

/// A Mercator view `width` by `height` pixels.
fn transform(width: u32, height: u32) -> Transform {
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.set_limits(CameraLimits::fixed()).unwrap();
    transform.resize(Size::new(width, height)).unwrap();
    transform
}

/// A globe view `size` pixels square, pitched up to 80 degrees.
fn globe(size: u32, camera: &CameraOptions) -> Transform {
    let mut transform = transform(size, size);
    transform.set_projection(ViewProjection::vertical_perspective());
    transform
        .set_limits(CameraLimits { max_pitch: crate::camera::PitchLimit::Fixed(80.0), ..*transform.state().limits() })
        .unwrap();
    transform.jump_to(camera);
    assert!(transform.view().is_globe());
    transform
}

/// The parameters of a cover of `transform`'s view at the default zoom
/// tolerance.
fn params(transform: &Transform) -> TileCoverParameters<'_> {
    TileCoverParameters::new(transform.view())
}

/// The parameters of a cover of `transform`'s view at a zoom tolerance of
/// 0: each tile at the zoom its size on screen calls for.
fn by_size(transform: &Transform) -> TileCoverParameters<'_> {
    TileCoverParameters { zoom_tolerance: 0.0, ..params(transform) }
}

/// A camera over `(lat, lng)` at `zoom`.
fn at(lat: f64, lng: f64, zoom: f64) -> CameraOptions {
    CameraOptions { center: Some(ll(lat, lng)), zoom: Some(zoom), ..Default::default() }
}

#[test]
fn the_covering_zoom_floors_or_rounds_for_the_tile_size() {
    // (zoom, round, tile size, covering zoom)
    let cases = [(4.6, false, 512, 4), (4.6, true, 512, 5), (4.4, true, 512, 4), (4.6, true, 256, 6)];
    for (zoom, round, size, covering) in cases {
        assert_eq!(covering, covering_zoom_level(zoom, round, size), "{zoom} {round} {size}");
    }
}

/// Equally distant tiles keep the order they were found in.
#[test]
fn sort_by_distance_keeps_ties_in_order() {
    // Found in order 0, 1, 2, …, with four exactly equal distances.
    let distance = |i: u32| f64::from(3 - i % 4);
    let mut tiles: Vec<u32> = (0..40).collect();
    sort_by_distance(&mut tiles, |&i| distance(i));
    let mut expected: Vec<u32> = (0..40).collect();
    expected.sort_by_key(|&i| (3 - i % 4, i));
    assert_eq!(expected, tiles);
}

/// A Mercator view's cover, nearest the camera's center first, which the
/// focus moves off the middle of the view.
#[test]
fn a_mercator_view_covers_the_tiles_it_shows() {
    struct Case {
        what: &'static str,
        size: (u32, u32),
        camera: CameraOptions,
        z: u8,
        /// The zoom the tiles of a source whose finest zoom is `z` load
        /// overscaled at.
        overscaled_z: Option<u8>,
        tiles: Vec<OverscaledTileID>,
    }
    // Centers a hair off the tiles' corners, so the order doesn't hang on
    // precision.
    let cases = [
        Case {
            what: "pitched",
            size: (512, 512),
            camera: CameraOptions { bearing: Some(5.0), pitch: Some(40.0), ..at(0.1, -0.1, 2.0) },
            z: 2,
            overscaled_z: None,
            tiles: ids(&[(2, 1, 1), (2, 2, 1), (2, 1, 2), (2, 2, 2)]),
        },
        Case {
            what: "pitched, turned and tall",
            size: (412, 691),
            camera: CameraOptions {
                bearing: Some(mln_style::math::rad2deg(0.749_639_382_565_672_6)),
                pitch: Some(mln_style::math::rad2deg(1.047_197_551_196_597_6)),
                ..at(59.116_898_740_996_106, 91.565_660_781_803_62, 2.055_112_674_841_721_4)
            },
            z: 2,
            overscaled_z: None,
            tiles: vec![os(2, 3, 1), os(2, 2, 1), os(2, 3, 0), os(2, 2, 0), osw(2, 1, 2, 0, 0), osw(2, 1, 2, 1, 0)],
        },
        Case {
            what: "pitched with its center moved down by its focus",
            size: (512, 512),
            camera: CameraOptions {
                // 444 pixels down.
                focus: Some(Focus::new(0.5, 0.867_187_5)),
                bearing: Some(45.0),
                pitch: Some(60.0),
                ..at(0.1, -0.1, 8.0)
            },
            z: 3,
            overscaled_z: None,
            tiles: ids(&[(3, 3, 3), (3, 4, 3), (3, 3, 4), (3, 4, 4), (3, 4, 2), (3, 5, 3), (3, 5, 2)]),
        },
        Case {
            what: "across the antimeridian",
            size: (512, 512),
            camera: at(0.1, -180.1, 1.0),
            z: 1,
            overscaled_z: None,
            tiles: vec![osw(1, -1, 1, 1, 0), osw(1, 0, 1, 0, 0), osw(1, -1, 1, 1, 1), osw(1, 0, 1, 0, 1)],
        },
        Case {
            what: "four copies of the world east",
            size: (512, 512),
            camera: at(0.1, 1440.0 - 180.1, 1.0),
            z: 1,
            overscaled_z: None,
            tiles: vec![osw(1, 3, 1, 1, 0), osw(1, 4, 1, 0, 0), osw(1, 3, 1, 1, 1), osw(1, 4, 1, 0, 1)],
        },
        Case {
            what: "overscaled",
            size: (512, 512),
            camera: at(0.1, -0.1, 2.0),
            z: 2,
            overscaled_z: Some(3),
            tiles: vec![osw(3, 0, 2, 1, 1), osw(3, 0, 2, 2, 1), osw(3, 0, 2, 1, 2), osw(3, 0, 2, 2, 2)],
        },
        Case {
            what: "overscaled and pitched",
            size: (512, 512),
            camera: CameraOptions { pitch: Some(61.0), ..at(30.0, -10.0, 3.5) },
            z: 3,
            overscaled_z: Some(5),
            tiles: vec![
                osw(5, 0, 3, 3, 3),
                osw(5, 0, 3, 4, 3),
                osw(5, 0, 3, 3, 2),
                osw(5, 0, 3, 4, 2),
                osw(5, 0, 3, 3, 1),
                osw(5, 0, 3, 4, 1),
                osw(5, 0, 3, 2, 1),
            ],
        },
        Case {
            what: "overscaled across the antimeridian",
            size: (512, 512),
            camera: at(0.1, -180.1, 1.0),
            z: 1,
            overscaled_z: Some(2),
            tiles: vec![osw(2, -1, 1, 1, 0), osw(2, 0, 1, 0, 0), osw(2, -1, 1, 1, 1), osw(2, 0, 1, 0, 1)],
        },
    ];
    for case in cases {
        let mut transform = transform(case.size.0, case.size.1);
        transform.jump_to(&case.camera);
        // An overscaled source's finest zoom is the cover's.
        let range = if case.overscaled_z.is_some() { Range::new(0, case.z) } else { ZOOM_RANGE };
        let cover = tile_cover(&params(&transform), case.z, range, case.overscaled_z);
        assert_eq!(case.tiles, cover, "{}", case.what);
    }
}

/// A view's cover holds the tiles that only touch its edges, whose content
/// can reach into it, unless the content stays inside its tiles.
#[test]
fn a_cover_holds_the_tiles_that_touch_the_view_when_their_content_overflows() {
    // Row 1's middle at zoom 2.
    let row_1 = f64::atan(f64::sinh(std::f64::consts::FRAC_PI_4)).to_degrees();
    let cases: [(&str, u32, CameraOptions, u8, Vec<OverscaledTileID>); 2] = [
        (
            "a view as wide as the world",
            514,
            at(0.0, 0.0, 0.0),
            0,
            vec![osw(0, -1, 0, 0, 0), osw(0, 0, 0, 0, 0), osw(0, 1, 0, 0, 0)],
        ),
        (
            "a view on one tile",
            512,
            at(row_1, -45.0, 2.0),
            2,
            (0..3).flat_map(|x| (0..3).map(move |y| os(2, x, y))).collect(),
        ),
    ];
    for (what, size, camera, z, touching) in cases {
        let mut transform = transform(size, size);
        transform.jump_to(&camera);
        let mut parameters = params(&transform);
        let mut cover = tile_cover(&parameters, z, ZOOM_RANGE, None);
        cover.sort();
        assert_eq!(touching, cover, "{what}");
        parameters.content_overflows = false;
        let inside = tile_cover(&parameters, z, ZOOM_RANGE, None);
        assert_eq!(vec![touching[touching.len() / 2]], inside, "{what}, content inside its tiles");
    }
}

/// A wide view whose padding moves the camera's center down it lists the
/// tiles nearest that center first, on both sides of it.
#[test]
fn a_wide_pitched_view_lists_the_nearest_tiles_first() {
    let mut transform = transform(1024, 768);
    transform.set_padding(&EdgeInsets::new(400.0, 0.0, 0.0, 0.0), PaddingKeep::Center);
    transform.jump_to(&CameraOptions {
        bearing: Some(-142.263_000_000_352_92),
        pitch: Some(60.0),
        ..at(0.1, -0.1, 5.0)
    });
    let cover = tile_cover(&params(&transform), 5, ZOOM_RANGE, None);
    let nearest = ids(&[
        (5, 15, 15),
        (5, 16, 15),
        (5, 15, 16),
        (5, 16, 16),
        (5, 14, 15),
        (5, 14, 16),
        (5, 15, 17),
        (5, 16, 17),
        (5, 14, 17),
        (5, 13, 16),
        (5, 15, 18),
        (5, 16, 18),
        (5, 13, 17),
        (5, 14, 18),
        (5, 12, 16),
        (5, 13, 18),
    ]);
    assert_eq!(nearest, cover[..nearest.len()]);
}

#[test]
fn steep_pitch_keeps_the_tiles_whose_buildings_stand_in_view() {
    let mut transform = transform(512, 512);
    transform
        .set_limits(CameraLimits { max_pitch: crate::camera::PitchLimit::Fixed(90.0), ..*transform.state().limits() })
        .unwrap();
    transform.jump_to(&CameraOptions { pitch: Some(80.0), ..at(0.0, 0.0, 14.0) });

    // The camera is over the tiles of row 8193. The bottom of the view
    // meets the ground north of them, but tall buildings on them stand
    // in it.
    let cover = tile_cover(&params(&transform), 14, ZOOM_RANGE, None);
    for tile in [os(14, 8191, 8193), os(14, 8192, 8193)] {
        assert!(cover.contains(&tile), "{tile:?} in {cover:?}");
    }
}

/// Tiles whose ground has left the bottom of a pitched view stay while the
/// source's content, as tall as the view's buildings, still stands in it:
/// on a map and a globe, on flat ground, and on terrain whose height is
/// known, where the content stands on the ground.
#[test]
fn a_pitched_view_keeps_the_tiles_whose_content_rises_into_it() {
    // The tile below the view comes into it with content about 25 m high.
    // On terrain 20 m up, 20 m of content reaches it only from the ground.
    let mut raised = ElevationRanges::default();
    raised.insert(cn(0, 0, 0), 20.0, 20.0);
    for projection in ["mercator", "vertical-perspective"] {
        for (ranges, content) in [(None, 40.0), (Some(&raised), 20.0)] {
            let mut transform = transform(1024, 768);
            transform.set_projection(if projection == "vertical-perspective" {
                ViewProjection::vertical_perspective()
            } else {
                ViewProjection::mercator()
            });
            transform.jump_to(&CameraOptions { pitch: Some(55.0), ..at(48.8545, 2.3468, 18.8) });
            let bottom = transform.view().tile_at_pixel(&ScreenCoordinate::new(512.0, 768.0), 18).p;
            // The tile south of the one the bottom of the view meets.
            let below = cn(18, bottom.x as u32, bottom.y as u32 + 1);

            let mut parameters = params(&transform);
            parameters.requested_zoom = Some(transform.view().zoom());
            let covers_below = |parameters: &TileCoverParameters<'_>| {
                let range = Range::new(0, 18);
                let cover = match ranges {
                    Some(ranges) => terrain_tile_cover(parameters, 18, range, None, ranges),
                    None => tile_cover(parameters, 18, range, None),
                };
                cover.iter().any(|tile| tile.canonical == below)
            };
            let case = format!("{projection}, terrain: {}", ranges.is_some());
            assert!(!covers_below(&parameters), "{case}, no content");
            parameters.max_content_elevation = content;
            assert!(covers_below(&parameters), "{case}, {content} m of content");
        }
    }
}

/// Below-ground content can enter the top of the view from beyond
/// the far edge of the ground visible on screen.
#[test]
fn a_pitched_view_keeps_tiles_whose_content_dips_into_it() {
    for projection in [ViewProjection::mercator(), ViewProjection::vertical_perspective()] {
        let mut transform = transform(1024, 768);
        transform.set_projection(projection);
        transform.jump_to(&CameraOptions { pitch: Some(45.0), ..at(48.8545, 2.3468, 18.8) });
        let top = transform.view().tile_at_pixel(&ScreenCoordinate::new(512.0, 0.0), 18).p;
        let above = cn(18, top.x as u32, top.y as u32 - 1);
        let covers = |view: &View| {
            let params = TileCoverParameters::new(view);
            tile_cover(&params, 18, Range::new(0, 18), None).iter().any(|tile| tile.canonical == above)
        };
        let view = transform.view();
        assert!(!covers(view));
        assert!(covers(&view.with_min_content_elevation(-100.0)), "globe {}", view.is_globe());
    }
}

/// At the default zoom tolerance, a view pitched as far as 60 degrees, no
/// wider than 16:9, shows every tile at one zoom, the nominal one: on a map
/// and a globe, on flat ground and over terrain. Turning terrain or the
/// globe on changes no tile's zoom.
#[test]
fn the_default_tolerance_keeps_a_view_pitched_60_degrees_at_one_zoom() {
    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    let mut sea_level = ElevationRanges::default();
    sea_level.insert(cn(0, 0, 0), 0.0, 0.0);
    for size in [(390, 844), (1024, 768), (2560, 1440), (800, 2400)] {
        for zoom in [14.0, 14.3, 15.0, 15.9, 16.0] {
            for projection in ["mercator", "vertical-perspective"] {
                for ranges in [None, Some(&sea_level)] {
                    let mut transform =
                        Camera { pitch: 60.0, ..Camera::new(size, (-73.9855, 40.758), zoom) }.transform();
                    transform.set_projection(if projection == "vertical-perspective" {
                        ViewProjection::vertical_perspective()
                    } else {
                        ViewProjection::mercator()
                    });
                    let (by_size, z, range, _) = source_cover(&transform, options);
                    let held = TileCoverParameters { zoom_tolerance: DEFAULT_ZOOM_TOLERANCE, ..by_size };
                    let cover = |parameters: &TileCoverParameters<'_>| match ranges {
                        Some(ranges) => terrain_tile_cover(parameters, z, range, None, ranges),
                        None => tile_cover(parameters, z, range, None),
                    };
                    let case = format!("{size:?} at zoom {zoom}, {projection}, terrain: {}", ranges.is_some());
                    let zooms =
                        |tiles: &[OverscaledTileID]| tiles.iter().map(|tile| tile.canonical.z).collect::<Vec<_>>();
                    assert!(zooms(&cover(&by_size)).iter().any(|&zoom| zoom < z), "{case}, by size");
                    assert!(zooms(&cover(&held)).iter().all(|&zoom| zoom == z), "{case}: {:?}", zooms(&cover(&held)));
                }
            }
        }
    }
}

/// Past the pitch that the tolerance keeps at one zoom, the tiles far from
/// the camera load coarser than the nominal zoom. The more tolerance, the
/// more of the view keeps the nominal zoom and the finer its coarsest tile;
/// with no limit on it, every tile loads at the nominal zoom.
#[test]
fn a_zoom_tolerance_keeps_more_of_a_steep_view_at_the_nominal_zoom() {
    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    let transform = Camera { pitch: 75.0, ..Camera::new((1024, 768), (-73.9855, 40.758), 15.5) }.transform();
    let (by_size, z, range, _) = source_cover(&transform, options);
    let zooms = |tolerance: f64| {
        let parameters = TileCoverParameters { zoom_tolerance: tolerance, ..by_size };
        tile_cover(&parameters, z, range, None).iter().map(|tile| tile.canonical.z).collect::<Vec<_>>()
    };
    let coarsest = |tolerance: f64| zooms(tolerance).into_iter().min();
    let nominal = |tolerance: f64| zooms(tolerance).into_iter().filter(|&zoom| zoom == z).count();

    assert_eq!(z, 15);
    assert!(coarsest(0.0) <= Some(z - 3), "{:?}", coarsest(0.0));
    assert!(coarsest(0.0) < coarsest(1.0) && coarsest(1.0) <= coarsest(3.0), "{:?}", [0.0, 1.0, 3.0].map(coarsest));
    assert!(nominal(0.0) < nominal(1.0) && nominal(1.0) < nominal(3.0), "{:?}", [0.0, 1.0, 3.0].map(nominal));
    assert!(zooms(f64::INFINITY).iter().all(|&zoom| zoom == z));
}

/// A tile that the camera magnifies loads finer than the nominal zoom, up
/// to the source's finest, once its size on screen calls for a zoom more
/// than the tolerance above it.
#[test]
fn tiles_near_a_low_camera_load_finer_than_the_nominal_zoom_past_the_tolerance() {
    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    let transform = Camera { pitch: 80.0, ..Camera::new((1024, 768), (-73.9855, 40.758), 15.9) }.transform();
    let (by_size, z, range, _) = source_cover(&transform, options);
    let finest = |tolerance: f64| {
        let parameters = TileCoverParameters { zoom_tolerance: tolerance, ..by_size };
        tile_cover(&parameters, z, range, None).iter().map(|tile| tile.canonical.z).max()
    };
    assert!(finest(0.0) > Some(z + 1), "{:?}", finest(0.0));
    assert_eq!(finest(1.0), finest(0.0).map(|zoom| zoom - 1));
    assert_eq!(finest(f64::INFINITY), Some(z));
    // The source has nothing finer than its finest zoom.
    let parameters = TileCoverParameters { zoom_tolerance: 0.0, ..by_size };
    assert_eq!(tile_cover(&parameters, z, Range::new(0, z), None).iter().map(|tile| tile.canonical.z).max(), Some(z));
}

/// The globe's cover, nearest the center first: its level of detail falls
/// off with the distance from the camera, and the far side of the planet
/// isn't covered.
#[test]
fn a_globe_view_covers_the_tiles_it_shows() {
    let pitched = |bearing| CameraOptions { pitch: Some(80.0), bearing: Some(bearing), ..at(0.001, -0.002, 8.0) };
    // (what, size, camera, cover's zoom, zoom range, tiles)
    let cases = [
        ("zoomed out", 128, at(0.0, 0.0, -1.0), 0, ZOOM_RANGE, ids(&[(0, 0, 0)])),
        ("below zoom 0", 128, at(80.0, 0.0, -0.5), 0, Range::new(0, 0), ids(&[(0, 0, 0)])),
        ("at zoom 0", 512, at(40.0, 10.0, 0.0), 0, ZOOM_RANGE, ids(&[(0, 0, 0)])),
        ("zoomed in", 128, at(0.01, -0.02, 3.0), 3, ZOOM_RANGE, ids(&[(3, 3, 3), (3, 3, 4), (3, 4, 3), (3, 4, 4)])),
        (
            "zoomed in, larger",
            512,
            at(0.01, -0.02, 3.0),
            3,
            ZOOM_RANGE,
            ids(&[(3, 3, 3), (3, 3, 4), (3, 4, 3), (3, 4, 4), (3, 2, 3), (3, 2, 4), (3, 5, 3), (3, 5, 4)]),
        ),
        (
            "pitched",
            128,
            pitched(0.0),
            8,
            ZOOM_RANGE,
            ids(&[(10, 511, 512), (10, 512, 512), (10, 511, 513), (10, 512, 513), (6, 31, 31), (6, 32, 31)]),
        ),
        (
            "pitched and turned",
            128,
            pitched(45.0),
            8,
            ZOOM_RANGE,
            ids(&[(10, 511, 512), (7, 63, 63), (7, 64, 64), (6, 32, 31)]),
        ),
        (
            "east of the antimeridian",
            128,
            at(-0.001, 179.99, 5.0),
            5,
            ZOOM_RANGE,
            vec![os(5, 31, 16), os(5, 31, 15), os(5, 0, 16), os(5, 0, 15)],
        ),
        (
            "west of the antimeridian",
            128,
            at(0.001, -179.99, 5.0),
            5,
            ZOOM_RANGE,
            vec![os(5, 0, 15), os(5, 0, 16), os(5, 31, 15), os(5, 31, 16)],
        ),
        (
            "at the zoom it hands off to Mercator",
            128,
            at(-0.087, -179.73, 11.0),
            11,
            Range::new(0, 15),
            vec![os(11, 1, 1024)],
        ),
    ];
    for (what, size, camera, z, zoom_range, tiles) in cases {
        let transform = globe(size, &camera);
        assert_eq!(tiles, tile_cover(&by_size(&transform), z, zoom_range, None), "{what}");
    }

    // Over the south pole, the polar ring stays at the nominal zoom and
    // tiles closer to the equator (wider on the sphere) load finer.
    let south_pole = globe(512, &at(-90.0, 0.0, 1.6));
    let cover = tile_cover(&by_size(&south_pole), 5, ZOOM_RANGE, None);
    let polar_ring: Vec<_> = cover.iter().filter(|t| t.canonical.z == 5 && t.canonical.y == 31).collect();
    assert_eq!(32, polar_ring.len(), "all 32 tiles of the south polar ring");
    assert!(cover.iter().any(|t| t.canonical.z == 6), "wider lower-latitude tiles load finer: {cover:?}");
}

/// Moving the camera across the latitude of a tile can put the tile under
/// the camera or well off center without changing the size of the globe.
#[test]
fn panning_across_florida_keeps_its_detail_at_a_fixed_globe_size() {
    let projection = ViewProjection::vertical_perspective();
    for (apparent, round_zoom) in [(4.0, false), (4.1, false), (3.5, true), (3.6, true)] {
        for lat in [10.0, 25.0, 33.0, 45.0, 47.7, 50.0] {
            let zoom = apparent + projection.zoom_delta_for_latitudes(0.0, lat);
            let transform = globe(1024, &at(lat, -80.0, zoom));
            let parameters =
                TileCoverParameters { requested_zoom: Some(transform.view().zoom()), round_zoom, ..params(&transform) };
            let z = covering_zoom_level(zoom, round_zoom, 512) as u8;
            let cover = tile_cover(&parameters, z, ZOOM_RANGE, None);
            assert!(cover.contains(&os(4, 4, 6)), "apparent zoom {apparent}, center {lat}°: {cover:?}");
        }
    }
}

#[test]
fn local_globe_views_keep_one_level_at_vector_and_raster_zoom_boundaries() {
    for (zoom, round_zoom) in [(10.0, false), (9.5, true)] {
        let transform = globe(1024, &at(51.5074, -0.1278, zoom));
        let parameters = TileCoverParameters { requested_zoom: Some(zoom), round_zoom, ..params(&transform) };
        let cover = tile_cover(&parameters, 10, ZOOM_RANGE, None);
        assert!(cover.contains(&os(10, 511, 340)), "{zoom}: {cover:?}");
        assert!(cover.iter().all(|tile| tile.canonical.z == 10), "{zoom}: {cover:?}");
    }
}

/// Panning north/south on the globe at a constant apparent planet size keeps
/// consistent tile detail across latitudes instead of collapsing the whole
/// visible hemisphere to zoom 0 near the poles, while keeping the polar ring
/// bounded at higher zooms.
#[test]
fn the_globe_cover_keeps_consistent_detail_across_latitudes() {
    let projection = ViewProjection::vertical_perspective();

    // A globe at equatorial zoom 3.0 (radius ~652 px), panned from the
    // equator to the north pole at constant apparent size.
    let z_eq = 3.0;
    let cover_at = |lat: f64, tolerance: f64| {
        let zoom = z_eq + projection.zoom_delta_for_latitudes(0.0, lat);
        let transform = globe(1024, &at(lat, 0.0, zoom));
        let mut parameters = TileCoverParameters { zoom_tolerance: tolerance, ..params(&transform) };
        parameters.requested_zoom = Some(zoom);
        let nominal = covering_zoom_level(zoom, false, 512).max(0) as u8;
        tile_cover(&parameters, nominal, ZOOM_RANGE, None)
    };

    for tolerance in [DEFAULT_ZOOM_TOLERANCE, 0.0] {
        // Mid-latitude tile covering Europe/North Atlantic (40.98°–66.51° N, 0°–45° E).
        let europe = CanonicalTileID::new(3, 4, 2);
        let at_equator = cover_at(0.0, tolerance);
        let at_60 = cover_at(60.0, tolerance);
        let at_75 = cover_at(75.0, tolerance);
        let at_pole = cover_at(85.0, tolerance);

        // Even centered at 85° N (where view.zoom() is -0.53), the northern
        // hemisphere does not collapse to zoom 0.
        assert!(at_pole.iter().all(|t| t.canonical.z >= 1), "tol {tolerance}: {at_pole:?}");
        assert!(at_pole.iter().any(|t| t.canonical.z >= 2), "tol {tolerance}: {at_pole:?}");

        if tolerance == DEFAULT_ZOOM_TOLERANCE {
            // At the default tolerance, Europe stays at zoom 3 whether the
            // camera is centered at 0°, 60° N, 75° N, or 85° N.
            for (lat, cover) in [(0.0, &at_equator), (60.0, &at_60), (75.0, &at_75), (85.0, &at_pole)] {
                assert!(cover.iter().any(|t| t.canonical == europe), "expected {europe} at lat {lat}°, got {cover:?}");
            }
            // The polar row above 66.5° N stays at zoom 2 rather than
            // crowding at zoom 3.
            assert!(at_pole.iter().any(|t| t.canonical.z == 2 && t.canonical.y == 0), "{at_pole:?}");
        }
    }

    // At higher equatorial zoom (z_eq = 8.0) over the north pole, the polar
    // tiles stay coarse to match their physical size instead of exploding
    // into 256 zoom-8 slivers.
    let high_zoom = 8.0 + projection.zoom_delta_for_latitudes(0.0, 85.0);
    let pole_high = globe(1024, &at(85.0, 0.0, high_zoom));
    let mut pole_params = params(&pole_high);
    pole_params.requested_zoom = Some(high_zoom);
    let pole_cover =
        tile_cover(&pole_params, covering_zoom_level(high_zoom, false, 512).max(0) as u8, ZOOM_RANGE, None);
    assert!(pole_cover.len() < 80, "polar tile count should stay bounded, got {}", pole_cover.len());
    assert!(pole_cover.iter().all(|t| t.canonical.z <= 6), "{pole_cover:?}");
}

#[test]
fn the_globe_hides_its_far_side() {
    let transform = globe(512, &at(0.0, 0.0, 3.0));
    let cover = tile_cover(&by_size(&transform), 3, ZOOM_RANGE, None);
    for tile in [os(3, 3, 3), os(3, 4, 4)] {
        assert!(cover.contains(&tile), "{tile:?}");
    }
    // Longitudes 135 to 180 at the equator.
    for tile in [os(3, 7, 3), os(3, 0, 4)] {
        assert!(!cover.contains(&tile), "{tile:?}");
    }
    assert!(cover.len() < 64);
}

/// A center that crosses the antimeridian keeps covering the same tiles.
#[test]
fn the_globe_cover_survives_crossing_the_antimeridian() {
    let mut transform = globe(512, &at(0.0, 179.0, 1.0));
    let cover = |transform: &Transform| {
        let mut tiles = tile_cover(&params(transform), 1, ZOOM_RANGE, None);
        tiles.sort();
        tiles
    };
    let east = cover(&transform);
    assert_eq!(4, east.len());
    transform.jump_to(&at(0.0, -179.0, 1.0));
    assert_eq!(east, cover(&transform));
}

/// A center spun into another world copy stays at wrap 0 on the full globe,
/// and moves into that copy while blending into Mercator.
#[test]
fn the_globe_cover_follows_the_center_into_other_world_copies() {
    let mut full = globe(512, &CameraOptions { pitch: Some(50.0), ..at(10.0, 20.0, 6.0) });
    let home = tile_cover(&by_size(&full), 6, ZOOM_RANGE, None);
    assert!(home.iter().all(|tile| tile.wrap == 0));
    for step in 1..=6 {
        full.jump_to(&CameraOptions { center: Some(ll(10.0, 20.0 + 120.0 * f64::from(step))), ..Default::default() });
    }
    assert_abs_diff_eq!(740.0, full.view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
    assert_eq!(home, tile_cover(&by_size(&full), 6, ZOOM_RANGE, None));

    let mut blending = globe(512, &CameraOptions { pitch: Some(50.0), ..at(10.0, 20.0, 6.0) });
    blending.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.5).unwrap(),
    );
    let home = tile_cover(&by_size(&blending), 6, ZOOM_RANGE, None);
    for step in 1..=6 {
        blending
            .jump_to(&CameraOptions { center: Some(ll(10.0, 20.0 + 120.0 * f64::from(step))), ..Default::default() });
    }
    assert_abs_diff_eq!(740.0, blending.view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
    let spun = tile_cover(&by_size(&blending), 6, ZOOM_RANGE, None);
    let moved: Vec<_> = home.iter().map(|tile| OverscaledTileID { wrap: tile.wrap + 2, ..*tile }).collect();
    assert_eq!(moved, spun);

    // While blending into Mercator, tiles past the antimeridian wrap into the
    // neighboring world copy so their flat half stays beside the camera.
    let mut antimeridian = globe(128, &at(-0.001, 179.99, 5.0));
    antimeridian.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.5).unwrap(),
    );
    let cover = tile_cover(&by_size(&antimeridian), 5, ZOOM_RANGE, None);
    assert_eq!(vec![os(5, 31, 16), os(5, 31, 15), osw(5, 1, 5, 0, 16), osw(5, 1, 5, 0, 15)], cover);
}

/// On the globe, the level of detail falls off from the map's zoom and only
/// then meets the source's maximum, and raster sources round their zoom.
#[test]
fn the_globe_cover_of_a_source_falls_off_from_the_maps_zoom() {
    struct Case {
        what: &'static str,
        zoom: f64,
        pitch: f64,
        tile_size: u16,
        max_zoom: u8,
        raster: bool,
        expected: Vec<CanonicalTileID>,
    }
    let cases = vec![
        Case {
            what: "overzoomed",
            zoom: 10.5,
            pitch: 60.0,
            tile_size: 512,
            max_zoom: 8,
            raster: false,
            expected: vec![cn(8, 135, 113), cn(8, 134, 113)],
        },
        Case {
            what: "overzoomed to the horizon",
            zoom: 10.5,
            pitch: 75.0,
            tile_size: 512,
            max_zoom: 8,
            raster: false,
            expected: vec![cn(8, 135, 113), cn(8, 134, 113), cn(8, 135, 112), cn(8, 134, 112), cn(5, 16, 13)],
        },
        Case {
            what: "raster rounding up",
            zoom: 5.6,
            pitch: 60.0,
            tile_size: 256,
            max_zoom: 22,
            raster: true,
            expected: vec![
                cn(7, 67, 56),
                cn(7, 67, 57),
                cn(7, 68, 56),
                cn(7, 66, 56),
                cn(7, 68, 57),
                cn(7, 66, 57),
                cn(7, 67, 58),
                cn(6, 33, 27),
                cn(7, 69, 56),
                cn(7, 68, 58),
                cn(7, 65, 56),
                cn(7, 66, 58),
                cn(6, 34, 27),
                cn(6, 32, 27),
                cn(6, 33, 26),
                cn(6, 34, 26),
                cn(6, 32, 26),
                cn(6, 35, 26),
                cn(5, 16, 12),
                cn(5, 17, 12),
                cn(5, 15, 12),
            ],
        },
        Case {
            what: "raster rounding down",
            zoom: 5.3,
            pitch: 60.0,
            tile_size: 256,
            max_zoom: 22,
            raster: true,
            expected: vec![
                cn(6, 33, 28),
                cn(6, 34, 28),
                cn(7, 67, 58),
                cn(6, 33, 27),
                cn(7, 68, 58),
                cn(7, 66, 58),
                cn(6, 34, 27),
                cn(6, 32, 28),
                cn(6, 32, 27),
                cn(6, 33, 26),
                cn(6, 35, 27),
                cn(6, 34, 26),
                cn(6, 32, 26),
                cn(6, 35, 26),
                cn(5, 16, 12),
                cn(5, 17, 12),
                cn(5, 15, 12),
            ],
        },
    ];
    for case in &cases {
        let transform = globe(512, &CameraOptions { pitch: Some(case.pitch), ..at(20.0, 10.0, case.zoom) });
        // As a source's tiles ask for them.
        let covering_zoom = covering_zoom_level(case.zoom, case.raster, case.tile_size);
        let ideal_zoom = std::cmp::min(i32::from(case.max_zoom), covering_zoom) as u8;
        let mut parameters = by_size(&transform);
        parameters.requested_zoom = Some(case.zoom + (512.0 / f64::from(case.tile_size)).log2());
        parameters.round_zoom = case.raster;
        let tiles = tile_cover(
            &parameters,
            ideal_zoom,
            Range::new(0, case.max_zoom),
            Some(if case.raster { ideal_zoom } else { covering_zoom as u8 }),
        );
        assert!(tiles.iter().all(|tile| tile.wrap == 0), "{}: {tiles:?}", case.what);
        let canonical: Vec<_> = tiles.iter().map(|tile| tile.canonical).collect();
        assert_eq!(case.expected, canonical, "{}", case.what);
    }
}

/// The zoom range and tile size of a source.
#[derive(Clone, Copy)]
struct Options {
    min_zoom: u8,
    max_zoom: u8,
    tile_size: u16,
    /// Whether the source cuts overscaled tiles.
    overscale: bool,
}

const DEFAULT_OPTIONS: Options = Options { min_zoom: 1, max_zoom: 10, tile_size: 512, overscale: false };

/// A Mercator camera that pitches up to 85 degrees.
#[derive(Clone, Copy)]
struct Camera {
    size: (u32, u32),
    /// Longitude, then latitude.
    center: (f64, f64),
    zoom: f64,
    pitch: f64,
    bearing: f64,
    padding_top: f64,
    elevation: f64,
    fov: Option<f64>,
}

impl Camera {
    const fn new(size: (u32, u32), center: (f64, f64), zoom: f64) -> Self {
        Camera { size, center, zoom, pitch: 0.0, bearing: 0.0, padding_top: 0.0, elevation: 0.0, fov: None }
    }

    fn transform(&self) -> Transform {
        let mut transform = transform(self.size.0, self.size.1);
        transform
            .set_limits(CameraLimits {
                max_pitch: crate::camera::PitchLimit::Fixed(85.0),
                ..*transform.state().limits()
            })
            .unwrap();
        transform.set_padding(&EdgeInsets::new(self.padding_top, 0.0, 0.0, 0.0), PaddingKeep::Center);
        transform.jump_to(&CameraOptions {
            center: Some(ll(self.center.1, self.center.0)),
            center_altitude: Some(self.elevation),
            zoom: Some(self.zoom),
            pitch: Some(self.pitch),
            bearing: Some(self.bearing),
            fov: self.fov,
            ..Default::default()
        });
        transform
    }
}

/// The parameters, the nominal zoom, the zoom range and the overscaled zoom
/// of the cover of the view of `transform` for a source with `options`, as
/// a source's tiles ask for it, at a zoom tolerance of 0: each tile at the
/// zoom its size on screen calls for.
fn source_cover(transform: &Transform, options: Options) -> (TileCoverParameters<'_>, u8, Range<u8>, Option<u8>) {
    let zoom = transform.view().zoom();
    let desired = covering_zoom_level(zoom, false, options.tile_size).max(0) as u8;
    let mut parameters = by_size(transform);
    parameters.requested_zoom = Some(zoom + (512.0 / f64::from(options.tile_size)).log2());
    let range = Range::new(options.min_zoom, options.max_zoom);
    (parameters, desired.min(options.max_zoom), range, options.overscale.then_some(desired))
}

/// The cover over terrain of the view of `transform` for a source with
/// `options`, culled by `ranges`.
fn terrain_cover_of(transform: &Transform, options: Options, ranges: &ElevationRanges) -> Vec<OverscaledTileID> {
    let (parameters, z, range, overscaled_z) = source_cover(transform, options);
    terrain_tile_cover(&parameters, z, range, overscaled_z, ranges)
}

fn terrain_cover(camera: &Camera, options: Options, ranges: &ElevationRanges) -> Vec<OverscaledTileID> {
    terrain_cover_of(&camera.transform(), options, ranges)
}

/// Over flat terrain, each tile's zoom falls off with its distance from the
/// camera at any pitch, the tiles culled by the view, padded or over a
/// raised center, and listed nearest the center first.
#[test]
fn a_mercator_cover_holds_the_tiles_a_source_shows() {
    let flat = ElevationRanges::default();
    // Centers a hair off the tiles' corners, so the order doesn't hang on
    // precision.
    let camera = Camera::new((200, 200), (-0.01, 0.01), 0.0);
    // The view's top edge a little south of the equator, which padding at
    // the top brings into view, and the bottom edge a little south of the
    // next row of tiles, which it takes out.
    let south = Camera::new((512, 512), (0.01, -22.75), 3.0);
    let pitched = Camera { size: (1024, 768), center: (56.90, 48.20), zoom: 5.1, pitch: 60.0, bearing: 32.0, ..camera };
    let tall = Camera { size: (50, 1000), center: (20.918, 39.232), zoom: 8.0, pitch: 85.0, ..camera };
    let turned = Camera { size: (300, 50), center: (25.02, 60.15), zoom: 8.0, pitch: 60.0, bearing: 45.0, ..camera };
    let overscaled = Options { min_zoom: 1, max_zoom: 15, tile_size: 512, overscale: true };
    // (what, camera, options, tiles)
    let cases = [
        ("below the zoom range", camera, DEFAULT_OPTIONS, vec![]),
        (
            "between zooms",
            Camera { zoom: 2.4, ..camera },
            DEFAULT_OPTIONS,
            ids(&[(2, 1, 1), (2, 2, 1), (2, 1, 2), (2, 2, 2)]),
        ),
        (
            "past the maximum zoom",
            Camera { zoom: 11.0, ..camera },
            DEFAULT_OPTIONS,
            ids(&[(10, 511, 511), (10, 512, 511), (10, 511, 512), (10, 512, 512)]),
        ),
        ("unpadded", south, DEFAULT_OPTIONS, ids(&[(3, 4, 4), (3, 3, 4), (3, 4, 5), (3, 3, 5)])),
        (
            "padded at the top",
            Camera { padding_top: 40.0, ..south },
            DEFAULT_OPTIONS,
            ids(&[(3, 4, 4), (3, 3, 4), (2, 2, 1), (2, 1, 1)]),
        ),
        (
            "pitched and turned",
            pitched,
            DEFAULT_OPTIONS,
            ids(&[
                (5, 21, 11),
                (5, 20, 11),
                (5, 21, 10),
                (5, 20, 10),
                (5, 21, 12),
                (4, 11, 5),
                (4, 11, 4),
                (4, 10, 4),
                (3, 6, 2),
                (2, 2, 0),
                (6, 41, 24),
            ]),
        ),
        (
            "tall and pitched to the horizon",
            tall,
            DEFAULT_OPTIONS,
            ids(&[(8, 142, 98), (7, 71, 48), (5, 17, 11), (5, 17, 10), (9, 285, 198), (9, 285, 199)]),
        ),
        ("short and turned", turned, DEFAULT_OPTIONS, ids(&[(7, 73, 37), (7, 72, 36), (9, 291, 148)])),
        (
            "of a source of zoom 0 alone",
            Camera::new((200, 200), (0.01, 0.01), 8.0),
            Options { min_zoom: 0, max_zoom: 0, tile_size: 512, overscale: false },
            ids(&[(0, 0, 0)]),
        ),
        ("over sea level", Camera::new((128, 128), (0.03, 0.0915), 11.0), overscaled, ids(&[(11, 1024, 1023)])),
        (
            "over a raised center, which sees more of the sea-level ground",
            Camera { elevation: 20000.0, ..Camera::new((128, 128), (0.03, 0.0915), 11.0) },
            overscaled,
            ids(&[(11, 1024, 1023), (10, 511, 511)]),
        ),
        ("at the antimeridian", Camera::new((128, 128), (-179.73, -0.087), 11.0), overscaled, ids(&[(11, 1, 1024)])),
        ("near the pole", Camera::new((128, 128), (-179.73, 85.028), 11.0), overscaled, ids(&[(11, 1, 1)])),
    ];
    for (what, camera, options, tiles) in cases {
        assert_eq!(tiles, terrain_cover(&camera, options, &flat), "{what}");
    }
}

/// A source that cuts overscaled tiles loads the tiles at its maximum zoom
/// overscaled.
#[test]
fn a_cover_over_terrain_overscales_the_tiles_at_the_maximum_zoom() {
    let options = Options { min_zoom: 1, max_zoom: 10, tile_size: 256, overscale: true };
    let camera = Camera { pitch: 85.0, fov: Some(10.0), ..Camera::new((10, 400), (-0.01, 0.01), 10.0) };
    let tiles = terrain_cover(&camera, options, &ElevationRanges::default());
    assert_ne!(tiles, Vec::<OverscaledTileID>::new());
    for tile in &tiles {
        assert!(tile.overscaled_z >= tile.canonical.z, "{tile}");
    }
}

#[test]
fn a_coarse_source_tile_covers_visible_ground_in_a_finer_dem() {
    let options = Options { min_zoom: 0, max_zoom: 8, tile_size: 512, overscale: false };
    let camera = Camera { pitch: 60.0, ..Camera::new((512, 512), (10.0, 45.0), 14.0) };
    let center = MERCATOR.world_from_lat_lng(&ll(45.0, 10.0));
    let fine = cn(13, (center.x * 8192.0) as u32, (center.y * 8192.0) as u32);
    let mut ground = ElevationRanges::default();
    ground.insert(fine.scaled_to(5), 3000.0, 3000.0);
    ground.insert(fine, 0.0, 0.0);
    let cover = terrain_cover(&camera, options, &ground);
    assert!(cover.iter().any(|id| id.canonical == fine.scaled_to(8)));
}

#[test]
fn raised_tiles_stay_where_flat_ones_are_culled() {
    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    let camera = Camera { pitch: 60.0, ..Camera::new((512, 512), (10.0, 45.0), 14.0) };
    let flat = terrain_cover(&camera, options, &ElevationRanges::default());

    // Mountains 900 m high everywhere, as far as the DEM's root tile
    // says: 260 px at this zoom, below the camera's 380.
    let mut mountains = ElevationRanges::default();
    mountains.insert(cn(0, 0, 0), 0.0, 900.0);
    let raised = terrain_cover(&camera, options, &mountains);

    // Raised ground in front of the camera, below the bottom edge of the
    // view, rises into it; the zoom of a tile doesn't hang on its range.
    for tile in &flat {
        assert!(raised.contains(tile), "{tile}");
    }
    let center_y = MERCATOR.world_from_lat_lng(&ll(45.0, 10.0)).y;
    let added: Vec<_> = raised.iter().filter(|tile| !flat.contains(tile)).collect();
    assert_ne!(added, Vec::<&OverscaledTileID>::new());
    for tile in added {
        let top = f64::from(tile.canonical.y) / f64::from(1u32 << tile.canonical.z);
        assert!(top > center_y, "{tile} is south of the center");
    }

    // Ground known to be lower than the camera allows near the horizon
    // culls tiles that the flat allowance keeps.
    let mut sea = ElevationRanges::default();
    sea.insert(cn(0, 0, 0), 0.0, 0.0);
    let horizon = Camera { pitch: 80.0, ..camera };
    let sea_level = terrain_cover(&horizon, options, &sea);
    let allowance = terrain_cover(&horizon, options, &ElevationRanges::default());
    assert!(sea_level.iter().all(|tile| allowance.contains(tile)));
}

/// A globe view of `camera`.
fn globe_of(camera: &Camera) -> Transform {
    let mut transform = camera.transform();
    transform.set_projection(ViewProjection::vertical_perspective());
    assert!(transform.view().is_globe());
    transform
}

/// On the globe, ground 3,000 m up under the bottom edge of a pitched
/// view rises into it: the cover keeps the tiles there, which a volume at
/// sea level culls.
#[test]
fn the_globe_cover_keeps_tiles_its_ranges_raise() {
    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    // The bottom edge of the view sees a row of tiles' north edge,
    // which the ground there raised by 3,000 m brings into view.
    let transform = globe_of(&Camera { pitch: 60.0, ..Camera::new((512, 512), (10.0, 45.16), 9.0) });
    let mut sea = ElevationRanges::default();
    sea.insert(cn(0, 0, 0), 0.0, 0.0);
    let mut mountains = ElevationRanges::default();
    mountains.insert(cn(0, 0, 0), 0.0, 3000.0);
    let (sea_level, raised) =
        (terrain_cover_of(&transform, options, &sea), terrain_cover_of(&transform, options, &mountains));
    assert_ne!(Vec::<OverscaledTileID>::new(), sea_level);

    for tile in &sea_level {
        assert!(raised.contains(tile), "{tile}");
    }
    let center_y = MERCATOR.world_from_lat_lng(&ll(45.16, 10.0)).y;
    let added: Vec<_> = raised.iter().filter(|tile| !sea_level.contains(tile)).collect();
    assert_ne!(added, Vec::<&OverscaledTileID>::new());
    for tile in added {
        let top = f64::from(tile.canonical.y) / f64::from(1u32 << tile.canonical.z);
        assert!(top > center_y, "{tile} is south of the center");
    }
    // Without terrain, the globe's flat allowance culls as before.
    let mut parameters = by_size(&transform);
    parameters.requested_zoom = Some(transform.view().zoom());
    let z = covering_zoom_level(transform.view().zoom(), false, options.tile_size) as u8;
    let range = Range::new(options.min_zoom, options.max_zoom);
    assert_eq!(
        tile_cover(&parameters, z, range, None),
        terrain_tile_cover(&parameters, z, range, None, &ElevationRanges::default())
    );
}

/// On the globe, mountains past the sea-level horizon rise into a view
/// low over the ground, and the terrain draws them: the cover keeps the
/// tiles under them.
#[test]
fn the_globe_cover_keeps_mountains_past_the_horizon() {
    use crate::camera::VerticalPerspectiveProjection;

    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    let transform = globe_of(&Camera { pitch: 80.0, ..Camera::new((512, 512), (10.0, 45.0), 10.0) });
    let view = transform.view();
    let height = 3000.0;
    let mut mountains = ElevationRanges::default();
    mountains.insert(cn(0, 0, 0), 0.0, height as f32);
    let cover = terrain_cover_of(&transform, options, &mountains);

    // Peaks north of the center, behind the sea-level horizon, whose
    // line of sight from the camera clears the sea-level sphere and that
    // the view frames.
    let camera = view.globe_camera_position();
    let peaks: Vec<_> = (1..2000)
        .map(|step| ll(45.0 + f64::from(step) / 200.0, 10.0))
        .filter(|peak| {
            let top = VerticalPerspectiveProjection::surface_vector(peak)
                * (1.0 + height / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS);
            // The point of the line of sight nearest the planet's center
            // is above sea level, or past the peak.
            let ray = top - camera;
            let t = (-camera.dot(ray) / ray.length_squared()).clamp(0.0, 1.0);
            let clear = (camera + ray * t).length() > 1.0;
            let (pixel, clip) = VerticalPerspectiveProjection::lat_lng_to_screen_coordinate(view, peak, height);
            let framed = clip.w > 0.0 && (0.0..512.0).contains(&pixel.x) && (0.0..512.0).contains(&pixel.y);
            view.is_location_occluded(peak) && clear && framed
        })
        .collect();
    assert_ne!(Vec::<LatLng>::new(), peaks);
    for peak in peaks {
        let point = MERCATOR.world_from_lat_lng(&peak);
        let covered = cover.iter().any(|tile| {
            let tiles = f64::from(1u32 << tile.canonical.z);
            (point.x * tiles).floor() == f64::from(tile.canonical.x)
                && (point.y * tiles).floor() == f64::from(tile.canonical.y)
        });
        assert!(covered, "no tile covers {peak:?}");
    }
}

/// Over terrain, the globe's cover measures tile distance to the raised
/// ground shell at `center_altitude` rather than sea level, so a high-zoom
/// view over an elevated plateau keeps its nominal zoom.
#[test]
fn the_globe_cover_over_elevated_terrain_keeps_the_nominal_zoom() {
    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    let transform = globe_of(&Camera { elevation: 3000.0, ..Camera::new((512, 512), (0.0, 0.0), 18.0) });
    let mut plateau = ElevationRanges::default();
    plateau.insert(cn(0, 0, 0), 3000.0, 3000.0);
    let (by_size, z, range, _) = source_cover(&transform, options);
    let held = TileCoverParameters { zoom_tolerance: DEFAULT_ZOOM_TOLERANCE, ..by_size };
    for parameters in [&by_size, &held] {
        let cover = terrain_tile_cover(parameters, z, range, None, &plateau);
        assert_ne!(Vec::<OverscaledTileID>::new(), cover);
        assert!(cover.iter().all(|tile| tile.canonical.z == 18), "{cover:?}");
    }
}

/// Without terrain, the globe's cover measures from sea level, where the
/// ground is: a center raised 3,000 m covers no tile finer than the view
/// shows.
#[test]
fn the_globe_cover_without_terrain_ignores_a_raised_center() {
    let transform =
        globe(512, &CameraOptions { center_altitude: Some(3000.0), pitch: Some(60.0), ..at(45.0, 10.0, 12.0) });
    assert_eq!(
        ids(&[
            (12, 2161, 1473),
            (12, 2162, 1473),
            (12, 2161, 1472),
            (12, 2162, 1472),
            (12, 2160, 1472),
            (10, 540, 367),
            (10, 539, 367),
        ]),
        tile_cover(&by_size(&transform), 12, Range::new(0, 22), None)
    );
}

/// On the globe, ground wholly below sea level under the camera stays
/// in the cover: at zoom 14 straight down, the horizon plane of the
/// sea-level sphere passes some 1,800 m below the center, above a sea
/// floor 2,500 m down. A tile's volume reaches up to sea level at least.
#[test]
fn the_globe_cover_keeps_the_sea_floor_under_the_camera() {
    let options = Options { min_zoom: 0, max_zoom: 22, tile_size: 512, overscale: false };
    let transform = globe_of(&Camera::new((256, 256), (0.0, 0.0), 14.0));
    let mut sea_floor = ElevationRanges::default();
    sea_floor.insert(cn(0, 0, 0), -2500.0, -2500.0);
    let cover = terrain_cover_of(&transform, options, &sea_floor);
    assert_eq!(cover, terrain_cover_of(&transform, options, &ElevationRanges::default()));
    assert_ne!(Vec::<OverscaledTileID>::new(), cover);
}

/// `visible_world_copies` matches the wraps of a zoom-0 `tile_cover`
/// across Mercator (normal, wide, shifted, pitched), globe (full and blending),
/// non-wrapping planar, and empty views.
#[test]
fn visible_world_copies_matches_root_tile_cover() {
    let cover_wraps = |view: &View| -> Vec<i16> {
        let parameters = TileCoverParameters { content_overflows: false, ..TileCoverParameters::new(view) };
        tile_cover(&parameters, 0, Range::new(0, 0), None).into_iter().map(|t| t.wrap).collect()
    };

    let mut mercator_normal = transform(512, 512);
    mercator_normal.jump_to(&at(0.1, -0.1, 2.0));

    let mut mercator_wide = transform(3 * 512, 512);
    mercator_wide.jump_to(&at(0.0, 0.0, 0.0));

    let mut mercator_shifted = transform(512, 512);
    mercator_shifted.jump_to(&at(0.1, 1440.0 - 180.1, 1.0));

    let mut mercator_pitched = transform(1024, 768);
    mercator_pitched.jump_to(&CameraOptions { pitch: Some(60.0), bearing: Some(35.0), ..at(40.0, -179.0, 2.0) });

    let full_globe = globe(512, &at(10.0, 20.0, 3.0));

    let mut blending_globe = globe(512, &at(10.0, 20.0, 6.0));
    blending_globe.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.5).unwrap(),
    );
    for step in 1..=6 {
        blending_globe
            .jump_to(&CameraOptions { center: Some(ll(10.0, 20.0 + 120.0 * f64::from(step))), ..Default::default() });
    }

    let mut non_wrapping = transform(512, 512);
    non_wrapping.set_projection(ViewProjection::planar(crate::tests::crs::identity()));
    non_wrapping.jump_to(&at(0.0, 0.0, 1.0));

    let empty = Transform::new(ConstrainMode::HeightOnly);

    for (what, view) in [
        ("mercator normal", mercator_normal.view()),
        ("mercator wide", mercator_wide.view()),
        ("mercator shifted", mercator_shifted.view()),
        ("mercator pitched", mercator_pitched.view()),
        ("full globe", full_globe.view()),
        ("blending globe", blending_globe.view()),
        ("non-wrapping planar", non_wrapping.view()),
        ("empty view", empty.view()),
    ] {
        assert_eq!(visible_world_copies(view).as_slice(), cover_wraps(view).as_slice(), "{what}");
    }
}

#[test]
fn low_sun_adds_only_sunward_tiles_and_preserves_the_visible_cover() {
    let mut transform = transform(256, 256);
    transform.jump_to(&at(0.0, 0.00072, 17.0));
    let levels = Range::new(0, 17);
    for max_content_elevation in [0.0, 15.0, 52.0] {
        let state = TileCoverParameters { max_content_elevation, ..params(&transform) };
        let ordinary = tile_cover(&state, 17, levels, None);
        let mut extra = Vec::new();
        let expanded = shadow_tile_cover(&state, 17, levels, None, None, DVec2::new(2.0, 0.0), &mut extra);
        assert_eq!(extra.len(), 2, "elevation={max_content_elevation}");
        assert!(extra.iter().all(|tile| tile.canonical.x == (1 << 16) - 1));
        let camera: Vec<_> = expanded.into_iter().filter(|id| !extra.contains(&id.to_unwrapped())).collect();
        assert_eq!(camera, ordinary);
    }
}
