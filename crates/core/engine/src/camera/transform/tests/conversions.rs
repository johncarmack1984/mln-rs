//! Where the flat map draws a location and which location a point shows:
//! world copies, the viewport's padding, anchors, moves, tile matrices and the Mercator
//! transform's answers.

use approx::{assert_abs_diff_eq, assert_relative_eq, assert_ulps_eq};
use glam::{DVec4, dvec3};
use mln_style::constants::{EXTENT, LATITUDE_MAX};
use mln_style::geo::LatLngBounds;
use mln_style::geometry::Point;
use mln_style::tile_id::CanonicalTileID;
use rstest::rstest;

use super::*;
use crate::camera::view_converter::pixel_for_lat_lng;
use crate::camera::{CameraProjection, ProjectedLocation, TileProjector};
use crate::tile::UnwrappedTileID;

#[test]
fn the_integer_zoom_is_the_zoom_rounded_down() {
    let mut transform = sized(1, 1);
    for (zoom, integer) in [(0.0, 0), (0.5, 0), (0.99, 0), (1.0, 1), (7.25, 7), (19.99, 19), (20.0, 20)] {
        transform.jump_to(&CameraOptions { zoom: Some(zoom), ..Default::default() });
        assert_eq!(integer, transform.view().integer_zoom(), "{zoom}");
    }
}

/// A 1000 by 1000 map pitched to look north across a street's width of
/// ground, so that the ground a little south of the center is behind the
/// camera.
fn pitched_north() -> Transform {
    let mut transform = sized(1000, 1000);
    transform.jump_to(&CameraOptions {
        center: Some(ll(38.0, -77.0)),
        zoom: Some(18.0),
        pitch: Some(60.0),
        ..Default::default()
    });
    transform
}

fn projected(transform: &Transform, location: LatLng) -> ProjectedLocation {
    pixel_for_lat_lng(transform.view(), None, &location)
}

#[test]
fn a_location_behind_a_pitched_camera_has_no_screen_point() {
    let transform = pitched_north();
    let ahead = projected(&transform, ll(38.0005, -77.0));
    assert!(ahead.camera_distance > 1.0, "{ahead:?}");
    assert_eq!(Some(ahead.point), ahead.screen_point());

    let behind = projected(&transform, ll(37.99, -77.0));
    assert!(behind.camera_distance < 0.0, "{behind:?}");
    assert_eq!(None, behind.screen_point());
}

/// The camera looks north, so a location to its southwest is down and to the
/// left of the middle of the screen, where its mirror image is up and to the
/// right.
#[test]
fn the_direction_to_a_location_behind_the_camera_points_away_from_its_mirror_image() {
    let transform = pitched_north();
    let middle = sc(500.0, 500.0);
    let southwest = projected(&transform, ll(37.99, -77.01));
    assert!(southwest.camera_distance < 0.0, "{southwest:?}");
    assert!(southwest.point.x > middle.x && southwest.point.y < middle.y, "{southwest:?}");
    let direction = southwest.direction_from(&middle).unwrap();
    assert!(direction.x < 0.0 && direction.y > 0.0, "{direction:?}");
    assert_relative_eq!(1.0, direction.x.hypot(direction.y), max_relative = 1e-12);

    let south = projected(&transform, ll(37.99, -77.0)).direction_from(&middle).unwrap();
    assert_abs_diff_eq!(0.0, south.x, epsilon = 1e-9);
    assert_abs_diff_eq!(1.0, south.y, epsilon = 1e-9);
}

/// Walking south from beside the center to behind the camera, the direction
/// to the walker never jumps, though their point leaves the top of the
/// screen's plane and returns from its bottom.
#[test]
fn the_direction_to_a_location_turns_smoothly_as_it_passes_behind_the_camera() {
    let transform = pitched_north();
    let middle = sc(500.0, 500.0);
    let walk: Vec<ProjectedLocation> =
        (0..=200).map(|step| projected(&transform, ll(38.0 - f64::from(step) * 1e-4, -77.002))).collect();
    assert!(walk[0].camera_distance > 0.0 && walk[200].camera_distance < 0.0);
    for pair in walk.windows(2) {
        let (from, to) = (pair[0].direction_from(&middle).unwrap(), pair[1].direction_from(&middle).unwrap());
        assert!(from.x * to.x + from.y * to.y > 0.99, "{pair:?}");
    }
}

#[test]
fn a_location_that_draws_at_the_anchor_or_in_no_view_has_no_direction() {
    let transform = pitched_north();
    let center = projected(&transform, ll(38.0, -77.0));
    assert_eq!(None, center.direction_from(&center.point));

    let nowhere = projected(&new_transform(), ll(38.0, -77.0));
    assert_eq!(ProjectedLocation { point: sc(0.0, 0.0), camera_distance: 0.0, occluded: false }, nowhere);
    assert_eq!(None, nowhere.screen_point());
    assert_eq!(None, nowhere.direction_from(&sc(1.0, 1.0)));
}

/// The camera's distance to a location is in units of its distance to the
/// center, whatever the size, zoom, pitch, padding or projection.
#[rstest]
#[case::overhead(false, 0.0)]
#[case::pitched(false, 60.0)]
#[case::globe(true, 0.0)]
#[case::pitched_globe(true, 45.0)]
fn the_center_is_at_a_camera_distance_of_one(#[case] on_globe: bool, #[case] pitch: f64) {
    let center = ll(38.0, -77.0);
    let mut transform = if on_globe { globe(center, 3.0, 30.0, pitch) } else { sized(1000, 600) };
    for zoom in [3.0, 12.0] {
        transform.jump_to(&CameraOptions {
            center: Some(center),
            zoom: Some(zoom),
            pitch: Some(pitch),
            bearing: Some(30.0),
            ..Default::default()
        });
        assert_relative_eq!(1.0, projected(&transform, center).camera_distance, max_relative = 1e-9);
        transform.set_padding(&insets(100.0, 0.0, 0.0, 50.0), PaddingKeep::Center);
        assert_relative_eq!(1.0, projected(&transform, center).camera_distance, max_relative = 1e-9);
        transform.set_padding(&insets(0.0, 0.0, 0.0, 0.0), PaddingKeep::Center);
    }
}

#[test]
fn the_globe_occludes_a_location_on_its_far_side() {
    let transform = square_globe(ll(0.0, 0.0), 2.0);
    let near = projected(&transform, ll(10.0, 10.0));
    assert!(!near.occluded);
    assert_eq!(Some(near.point), near.screen_point());

    let far = projected(&transform, ll(10.0, 170.0));
    assert!(far.occluded && far.camera_distance > 1.0, "{far:?}");
    assert_eq!(None, far.screen_point());
}

/// A location on another world copy converts to the screen and back on that
/// copy.
#[test]
fn a_location_keeps_its_world_copy_through_the_screen() {
    let mut transform = sized(1000, 1000);
    transform.jump_to(&CameraOptions {
        center: Some(ll(38.0, -77.0)),
        zoom: Some(10.0),
        pitch: Some(51.57),
        ..Default::default()
    });
    let view = transform.view();
    for longitude in [-77.0, 283.0, -437.0] {
        let point = view.lat_lng_to_screen_coordinate(&ll(38.0, longitude));
        let back = view.screen_coordinate_to_lat_lng(&point, WrapMode::Unwrapped).unwrap();
        assert_abs_diff_eq!(38.0, back.latitude(), epsilon = 1e-8);
        assert_abs_diff_eq!(longitude, back.longitude(), epsilon = 1e-8);
    }
    let middle = view.screen_coordinate_to_lat_lng(&sc(500.0, 500.0), WrapMode::Unwrapped).unwrap();
    assert_abs_diff_eq!(38.0, middle.latitude(), epsilon = 1e-8);
    assert_abs_diff_eq!(-77.0, middle.longitude(), epsilon = 1e-8);
}

/// The copy of a location nearest the center: across the antimeridian from
/// it, and in the center's own world when bounds keep the center past the
/// antimeridian.
#[test]
fn the_copy_of_a_location_near_the_center_is_the_nearest() {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, -10.0)), zoom: Some(4.0), ..Default::default() });
    for (longitude, near) in [(179.0, -181.0), (170.0, 170.0)] {
        assert_abs_diff_eq!(
            near,
            transform.view().lat_lng_near_center(&ll(0.0, longitude)).longitude(),
            epsilon = 1e-9
        );
    }

    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(-10.0, 170.0), ll(10.0, 190.0))))
        .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 181.0)), ..Default::default() });
    assert_abs_diff_eq!(181.0, unwrapped_center(&transform).longitude(), epsilon = 1e-9);
    for (longitude, near) in [(179.0, 179.0), (-179.8, 180.2), (-10.0, 350.0)] {
        assert_abs_diff_eq!(
            near,
            transform.view().lat_lng_near_center(&ll(0.0, longitude)).longitude(),
            epsilon = 1e-9
        );
    }
}

/// With the center across the antimeridian from a location, the location
/// draws a world away, and its copy nearest the center draws beside it;
/// both convert back to the location. The center keeps the world copy it is
/// given, so the location draws beside the same center a world west.
#[test]
fn a_location_across_the_antimeridian_draws_a_world_away() {
    let san_francisco = ll(37.7833, -122.4167);
    let mut transform = sized(1000, 1000);
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(1.0), ..Default::default() });
    let pixel = transform.lat_lng_to_screen_coordinate(&san_francisco);
    assert_relative_eq!(151.792_494_371_764_32, pixel.x, max_relative = 1e-7);
    assert_relative_eq!(383.767_207_825_276_6, pixel.y, max_relative = 1e-7);

    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 179.0)), ..Default::default() });
    let longest = transform.lat_lng_to_screen_coordinate(&san_francisco);
    assert_relative_eq!(-357.363_066_164_128_16, longest.x, max_relative = 1e-7);
    assert_ulps_eq!(pixel.y, longest.y);
    let mut nearest = san_francisco.wrapped();
    nearest.unwrap_for_shortest_path(&center(&transform));
    let shortest = transform.lat_lng_to_screen_coordinate(&nearest);
    assert_relative_eq!(666.636_943_852_191_7, shortest.x, max_relative = 1e-7);
    assert_ulps_eq!(pixel.y, shortest.y);

    transform.jump_to(&CameraOptions { center: Some(ll(0.0, -181.0)), ..Default::default() });
    assert_relative_eq!(shortest.x, transform.lat_lng_to_screen_coordinate(&san_francisco).x, max_relative = 1e-7);

    let waikiri = ll(-16.9310, 179.9787);
    transform.jump_to(&CameraOptions {
        center: Some(ll(waikiri.latitude(), -179.9787)),
        zoom: Some(10.0),
        ..Default::default()
    });
    let longest = transform.lat_lng_to_screen_coordinate(&waikiri);
    assert_relative_eq!(524_725.964_381_082_3, longest.x, max_relative = 1e-7);
    let mut nearest = waikiri.wrapped();
    nearest.unwrap_for_shortest_path(&center(&transform));
    assert_relative_eq!(
        437.959_252_726_483_44,
        transform.lat_lng_to_screen_coordinate(&nearest).x,
        max_relative = 1e-7
    );
    let back = transform.screen_coordinate_to_lat_lng(&longest, WrapMode::Wrapped).unwrap();
    assert_abs_diff_eq!(waikiri.latitude(), back.latitude(), epsilon = 1e-4);
    assert_abs_diff_eq!(waikiri.longitude(), back.longitude(), epsilon = 1e-4);
}

/// A zoom around a point across the antimeridian moves the center past it,
/// in the world copy the center was in, with or without bounds across the
/// antimeridian.
#[rstest]
#[case::unbounded(None)]
#[case::bounded(Some(LatLngBounds::hull(ll(-10.0, 170.0), ll(10.0, 190.0))))]
fn a_zoom_around_a_point_across_the_antimeridian_keeps_the_centers_world_copy(#[case] bounds: Option<LatLngBounds>) {
    let mut transform = sized(256, 256);
    if bounds.is_some() {
        limit(&mut transform, |limits| limits.bounds = bounds).unwrap();
    }
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 179.9)), zoom: Some(5.0), ..Default::default() });
    transform.jump_to(&CameraOptions { zoom: Some(6.0), anchor: Some(sc(230.0, 128.0)), ..Default::default() });
    let longitude = unwrapped_center(&transform).longitude();
    assert!(180.0 < longitude && longitude < 182.0, "{longitude}");
}

/// A change around an anchor applies the change and holds the location under
/// the anchor; the same change without one keeps the center.
#[rstest]
#[case::zoom(CameraOptions { zoom: Some(5.5), ..Default::default() })]
#[case::bearing(CameraOptions { bearing: Some(45.0), ..Default::default() })]
#[case::pitch(CameraOptions { pitch: Some(20.0), ..Default::default() })]
fn a_jump_around_an_anchor_holds_the_location_under_it(#[case] change: CameraOptions) {
    let anchor = sc(150.0, 150.0);
    let start = || {
        let mut transform = sized(1000, 1000);
        transform.jump_to(&CameraOptions { center: Some(ll(10.0, -100.0)), zoom: Some(10.0), ..Default::default() });
        transform
    };
    let mut centered = start();
    centered.jump_to(&change);
    assert_abs_diff_eq!(10.0, center(&centered).latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(-100.0, center(&centered).longitude(), epsilon = 1e-9);

    let mut anchored = start();
    let location = anchored.screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    anchored.jump_to(&CameraOptions { anchor: Some(anchor), ..change });
    let point = anchored.lat_lng_to_screen_coordinate(&location);
    assert_abs_diff_eq!(anchor.x, point.x, epsilon = 1e-6);
    assert_abs_diff_eq!(anchor.y, point.y, epsilon = 1e-6);

    for transform in [&centered, &anchored] {
        let options = transform.camera_options();
        assert_abs_diff_eq!(change.zoom.unwrap_or(10.0), options.zoom.unwrap(), epsilon = 1e-9);
        assert_abs_diff_eq!(change.bearing.unwrap_or(0.0), options.bearing.unwrap(), epsilon = 1e-9);
        assert_abs_diff_eq!(change.pitch.unwrap_or(0.0), options.pitch.unwrap(), epsilon = 1e-9);
    }
}

/// The location `transform` shows at `pixel`.
fn shown_at(transform: &Transform, pixel: ScreenCoordinate) -> LatLng {
    transform.screen_coordinate_to_lat_lng(&pixel, WrapMode::Unwrapped).unwrap()
}

fn assert_same_place(expected: LatLng, actual: LatLng) {
    assert_abs_diff_eq!(expected.latitude(), actual.latitude(), epsilon = 1e-10);
    assert_abs_diff_eq!(expected.longitude(), actual.longitude(), epsilon = 1e-10);
}

/// By default, a change of the viewport's padding keeps the center, which
/// moves to the new focal point, and the picture moves with it, in both
/// perspective and oblique views.
#[rstest]
#[case::perspective(CameraProjection::Perspective)]
#[case::oblique(CameraProjection::oblique(0.4, -0.75))]
fn a_padding_change_keeps_the_center_by_default(#[case] camera_projection: CameraProjection) {
    let mut transform = sized(1000, 1000);
    transform.set_camera_projection(camera_projection);
    let target = ll(10.0, -100.0);
    transform.jump_to(&CameraOptions { center: Some(target), zoom: Some(10.0), ..Default::default() });
    let (middle, upper) = (shown_at(&transform, sc(500.0, 500.0)), shown_at(&transform, sc(500.0, 250.0)));

    transform.set_padding(&insets(500.0, 0.0, 0.0, 0.0), PaddingKeep::default());
    assert_ulps_eq!(10.0, center(&transform).latitude());
    assert_ulps_eq!(-100.0, center(&transform).longitude());
    let drawn = transform.lat_lng_to_screen_coordinate(&target);
    assert_abs_diff_eq!(500.0, drawn.x, epsilon = 1e-9);
    assert_abs_diff_eq!(750.0, drawn.y, epsilon = 1e-9);
    assert_same_place(middle, shown_at(&transform, sc(500.0, 750.0)));
    assert_same_place(upper, shown_at(&transform, sc(500.0, 500.0)));
}

/// A change of the viewport's padding that keeps the picture moves nothing
/// on the screen of an unpitched flat map: the location at the new focal
/// point becomes the center.
#[rstest]
#[case::north_up(0.0)]
#[case::turned(30.0)]
fn a_padding_change_that_keeps_the_picture_moves_nothing_on_screen(#[case] bearing: f64) {
    let mut transform = sized(1000, 800);
    transform.jump_to(&CameraOptions {
        center: Some(ll(10.0, -100.0)),
        zoom: Some(10.0),
        bearing: Some(bearing),
        ..Default::default()
    });
    transform.set_padding(&insets(0.0, 100.0, 0.0, 0.0), PaddingKeep::Center);
    let pixels = [sc(550.0, 400.0), sc(120.0, 700.0), sc(900.0, 60.0)];
    let before = pixels.map(|pixel| shown_at(&transform, pixel));
    let focal = sc(200.0 + 0.5 * 600.0, 100.0 + 0.5 * 400.0);
    let at_focal_point = shown_at(&transform, focal);

    transform.set_padding(&insets(100.0, 200.0, 300.0, 200.0), PaddingKeep::Picture);
    assert_same_place(at_focal_point, unwrapped_center(&transform));
    for (pixel, location) in pixels.into_iter().zip(before) {
        assert_same_place(location, shown_at(&transform, pixel));
    }
}

/// A change of the viewport's padding that keeps the picture of a pitched
/// view, flat or on the globe, makes the location drawn at the new focal
/// point the center, and it stays where it drew.
#[rstest]
#[case::flat(sized(800, 600), 10.0)]
#[case::globe(globe(ll(0.0, 0.0), 0.0, 0.0, 0.0), 5.0)]
fn a_pitched_padding_change_that_keeps_the_picture_keeps_the_location_at_the_new_focal_point(
    #[case] mut transform: Transform,
    #[case] zoom: f64,
) {
    transform.jump_to(&CameraOptions {
        center: Some(ll(10.0, -100.0)),
        zoom: Some(zoom),
        bearing: Some(30.0),
        pitch: Some(50.0),
        ..Default::default()
    });
    let focal = sc(200.0 + 0.5 * 400.0, 100.0 + 0.5 * 200.0);
    let at_focal_point = shown_at(&transform, focal);

    transform.set_padding(&insets(100.0, 200.0, 300.0, 200.0), PaddingKeep::Picture);
    assert_same_place(at_focal_point, unwrapped_center(&transform));
    let drawn = transform.lat_lng_to_screen_coordinate(&at_focal_point);
    assert_abs_diff_eq!(focal.x, drawn.x, epsilon = 1e-6);
    assert_abs_diff_eq!(focal.y, drawn.y, epsilon = 1e-6);
}

/// A change of the viewport's padding that keeps the picture keeps the
/// center where the new focal point, 10 pixels from the top of the view,
/// shows no location: in the sky above a pitched map, and in the space
/// around the globe.
#[rstest]
#[case::sky(sized(800, 600), 12.0, 85.0)]
#[case::space(globe(ll(0.0, 0.0), 0.0, 0.0, 0.0), 0.0, 0.0)]
fn a_padding_change_that_keeps_the_picture_keeps_the_center_where_the_focal_point_shows_no_location(
    #[case] mut transform: Transform,
    #[case] zoom: f64,
    #[case] pitch: f64,
) {
    limit(&mut transform, |limits| limits.max_pitch = crate::camera::PitchLimit::Fixed(85.0)).unwrap();
    let camera =
        CameraOptions { center: Some(ll(10.0, 20.0)), zoom: Some(zoom), pitch: Some(pitch), ..Default::default() };
    transform.jump_to(&camera);
    let before = unwrapped_center(&transform);
    let padding = insets(0.0, 0.0, 580.0, 0.0);

    transform.set_padding(&padding, PaddingKeep::Picture);
    assert_eq!(padding, transform.view().padding());
    assert_eq!(before, unwrapped_center(&transform));
}

/// A viewport padding with an inset that is negative or not finite leaves
/// the padding as it was.
#[test]
fn an_invalid_padding_is_ignored() {
    let mut transform = sized(800, 600);
    let padding = insets(0.0, 0.0, 200.0, 0.0);
    transform.set_padding(&padding, PaddingKeep::Center);

    transform.set_padding(&insets(f64::NAN, 0.0, 0.0, 0.0), PaddingKeep::Center);
    assert_eq!(padding, transform.view().padding());
    transform.set_padding(&insets(0.0, -10.0, 0.0, 0.0), PaddingKeep::Picture);
    assert_eq!(padding, transform.view().padding());
}

/// A move by an offset brings the location that offset from the middle to
/// it, step after step.
#[test]
fn a_move_brings_the_location_at_its_offset_to_the_middle() {
    let mut transform = sized(1000, 1000);
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(10.0), ..Default::default() });
    for step in 0u8..20 {
        let x = if step % 2 != 0 { 100.0 } else { -100.0 };
        let y = if step % 10 != 0 { 100.0 } else { -100.0 };
        let location = transform.screen_coordinate_to_lat_lng(&sc(500.0 - x, 500.0 - y), WrapMode::Wrapped).unwrap();
        transform.move_by(&sc(x, y), &AnimationOptions::default()).unwrap();
        assert_abs_diff_eq!(location.latitude(), center(&transform).latitude(), epsilon = 1e-8);
        assert_abs_diff_eq!(location.longitude(), center(&transform).longitude(), epsilon = 1e-8);
    }
}

/// On a pitched map an offset toward the horizon moves the center on, at
/// least as far as a shorter one, however large, but stops short of the
/// horizon instead of reversing.
#[test]
fn a_large_move_toward_the_horizon_stops_short_of_it() {
    let mut transform = sized(1000, 1000);
    let start = CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(10.0), pitch: Some(60.0), ..Default::default() };
    let moved = |transform: &mut Transform, offset: f64| {
        transform.jump_to(&start);
        transform.move_by(&sc(0.0, offset), &AnimationOptions::default()).unwrap();
        center(transform).latitude()
    };
    let moderate = moved(&mut transform, 300.0);
    let fling = moved(&mut transform, 100_000.0);
    assert!(moderate > 0.0, "{moderate}");
    assert!(fling >= moderate, "{fling} {moderate}");
    assert!(fling < LATITUDE_MAX, "{fling}");
}

/// A point without a location is an error, and a move to it changes
/// nothing; an anchor without one is ignored.
#[test]
fn a_nan_point_has_no_location() {
    let mut transform = sized(1000, 1000);
    let nan = sc(f64::NAN, 500.0);
    let error = transform.screen_coordinate_to_lat_lng(&nan, WrapMode::Wrapped).unwrap_err();
    assert_eq!(error.kind(), mln_style::error::ErrorKind::InvalidArgument);
    assert!(error.message().ends_with("NaN, NaN"), "{error}");
    let before = center(&transform);
    assert!(transform.move_by(&nan, &AnimationOptions::default()).is_err());
    assert_eq!(before, center(&transform));
    transform.jump_to(&CameraOptions { anchor: Some(nan), zoom: Some(2.0), ..Default::default() });
    assert_eq!(2.0, transform.view().zoom());
    assert_eq!(before, center(&transform));
}

/// On Mercator a move across the antimeridian during a gesture keeps the
/// center on the world copy it moved to, and the camera reports that copy,
/// which draws in the middle of the view.
#[test]
fn a_gestures_camera_reports_the_world_copy_it_moved_to() {
    let mut transform = sized(800, 600);
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 179.0)), zoom: Some(5.0), ..Default::default() });
    let degree = 512.0 * 32.0 / 360.0;
    transform.set_gesture_in_progress(true);
    let start = start_clock(&mut transform);
    transform.move_by(&sc(-2.0 * degree, 0.0), &AnimationOptions::new(Duration::from_secs(10))).unwrap();
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(181.0, unwrapped_center(&transform).longitude(), epsilon = 1e-6);
    let reported = transform.camera_options().center.unwrap();
    assert_abs_diff_eq!(unwrapped_center(&transform).longitude(), reported.longitude(), epsilon = 1e-9);
    let point = transform.lat_lng_to_screen_coordinate(&reported);
    assert_abs_diff_eq!(400.0, point.x, epsilon = 1e-6);
    assert_abs_diff_eq!(300.0, point.y, epsilon = 1e-6);
}

/// A tile's matrix takes its corners to their world pixels, its world copy
/// included, and the projection data draws it through the projection
/// matrix, with the tile's place in the world square.
#[test]
fn a_tiles_matrix_places_it_in_the_world() {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions {
        center: Some(ll(10.0, 20.0)),
        zoom: Some(5.0),
        pitch: Some(20.0),
        bearing: Some(30.0),
        roll: Some(15.0),
        ..Default::default()
    });
    let view = transform.view();
    let world_size = world_size(view.scale());
    for tile_id in [
        UnwrappedTileID::new(0, 0, 0),
        UnwrappedTileID::new(3, 5, 2),
        UnwrappedTileID::new(14, 16000, 8000),
        UnwrappedTileID::with_wrap(-1, CanonicalTileID::new(2, 1, 1)),
    ] {
        let tiles = f64::from(1u32 << tile_id.canonical.z);
        let x = f64::from(tile_id.canonical.x) + f64::from(tile_id.wrap) * tiles;
        let y = f64::from(tile_id.canonical.y);
        let matrix = view.tile_matrix(&tile_id);
        for (corner, (cx, cy)) in [(0.0, (x, y)), (f64::from(EXTENT), (x + 1.0, y + 1.0))] {
            let world = matrix.transform_point3(dvec3(corner, corner, 0.0));
            assert_relative_eq!(cx / tiles * world_size, world.x, max_relative = 1e-12);
            assert_relative_eq!(cy / tiles * world_size, world.y, max_relative = 1e-12);
        }

        let data = view.projection_data(&tile_id);
        assert_eq!(view.projection_matrix() * matrix, data.main_matrix);
        assert_eq!(data.main_matrix, data.fallback_matrix);
        let aligned = view.projection_matrix_with(1.0, true);
        assert_eq!(aligned * matrix, view.projection_data_with(&tile_id, &aligned).main_matrix);
        assert_eq!(f64::from(tile_id.canonical.x) / tiles, data.tile_mercator_coords[0]);
        assert_eq!(y / tiles, data.tile_mercator_coords[1]);
        assert_eq!(1.0 / tiles / f64::from(EXTENT), data.tile_mercator_coords[2]);
        assert_eq!(1.0 / tiles / f64::from(EXTENT), data.tile_mercator_coords[3]);
        assert_eq!(DVec4::ZERO, data.clipping_plane);
        assert_eq!(0.0, data.projection_transition);
    }
}

/// On Mercator the tile projector draws a point where the tile's projection
/// data does, nothing is occluded, and sizes need no correction.
#[test]
fn the_mercator_tile_projector_draws_through_the_tile_matrix() {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(1.0),
        bearing: Some(30.0),
        pitch: Some(20.0),
        ..Default::default()
    });
    let view = transform.view();
    assert!(!view.is_globe());

    // The bottom-right corner of tile 1/0/0 is lat 0, lng 0: the map center.
    let tile_id = UnwrappedTileID::new(1, 0, 0);
    let projector = TileProjector::new(view, &tile_id);
    let corner = Point::new(f64::from(EXTENT), f64::from(EXTENT));
    let pos = view.projection_data(&tile_id).main_matrix * DVec4::new(corner.x, corner.y, 0.0, 1.0);
    let projected = projector.project(&corner, 0.0);
    assert_abs_diff_eq!(pos.x / pos.w, projected.point.x, epsilon = 1e-9);
    assert_abs_diff_eq!(pos.y / pos.w, projected.point.y, epsilon = 1e-9);
    assert_abs_diff_eq!(0.0, projected.point.x, epsilon = 1e-6);
    assert_abs_diff_eq!(0.0, projected.point.y, epsilon = 1e-6);
    assert_ulps_eq!(pos.w, projected.signed_distance_from_camera);
    assert!(!projected.occluded);
    assert!(!projector.project(&Point::new(0.0, 0.0), 0.0).occluded);
    assert_ulps_eq!(1.0, projector.map_aligned_scale());
    assert_ulps_eq!(1.0, projector.map_aligned_scale_at(&Point::new(100.0, 100.0)));
    assert_ulps_eq!(1.0, view.projection().pixel_scale(view));
}

/// The answers of the Mercator transform on three cameras, each labeled by
/// its camera and what it answers, for [`mercator_keeps_its_answers`].
fn mercator_answers() -> Vec<(String, f64)> {
    let cameras = [
        ("San Francisco", Size::new(512, 512), ll(37.7749, -122.4194), 12.5, 30.0, 45.0, EdgeInsets::default()),
        ("Sydney", Size::new(800, 600), ll(-33.8688, 151.2093), 3.2, -110.0, 0.0, insets(10.0, 20.0, 30.0, 40.0)),
        ("Arctic", Size::new(1024, 768), ll(79.5, 170.25), 1.7, 10.0, 60.0, EdgeInsets::default()),
    ];
    let mut answers = Vec::new();
    for (name, size, center_ll, zoom, bearing, pitch, padding) in cameras {
        let mut add = |label: &str, value: f64| answers.push((format!("{name} {label}"), value));
        let mut transform = new_transform();
        transform.set_limits(CameraLimits::fixed()).unwrap();
        transform.resize(size).unwrap();
        transform.set_padding(&padding, PaddingKeep::Center);
        let options = CameraOptions {
            center: Some(center_ll),
            zoom: Some(zoom),
            bearing: Some(bearing),
            pitch: Some(pitch),
            ..CameraOptions::default()
        };
        transform.jump_to(&options);
        let state = transform.state().clone();
        let view = state.view();
        add("center latitude", view.center(WrapMode::Unwrapped).latitude());
        add("center longitude", view.center(WrapMode::Unwrapped).longitude());
        let position = view.free_camera_options().position.unwrap();
        add("camera x", position.x);
        add("camera y", position.y);
        add("camera z", position.z);
        let screen =
            view.lat_lng_to_screen_coordinate(&ll(center_ll.latitude() + 0.001, center_ll.longitude() - 0.002));
        add("screen x", screen.x);
        add("screen y", screen.y);
        let at_screen =
            view.screen_coordinate_to_lat_lng(&sc(50.0, f64::from(size.height) - 60.0), WrapMode::Unwrapped).unwrap();
        add("at screen latitude", at_screen.latitude());
        add("at screen longitude", at_screen.longitude());
        add("max pitch scale factor", view.max_pitch_scale_factor());

        let mut moved = state.clone();
        moved
            .move_lat_lng(
                &ll(center_ll.latitude() + 0.01, center_ll.longitude() + 0.02),
                &sc(100.0, f64::from(size.height) - 150.0),
            )
            .unwrap();
        add("moved latitude", moved.view().center(WrapMode::Unwrapped).latitude());
        add("moved longitude", moved.view().center(WrapMode::Unwrapped).longitude());

        let mut from_camera = state.clone();
        from_camera.set_free_camera_options(&view.free_camera_options());
        add("from camera latitude", from_camera.view().center(WrapMode::Unwrapped).latitude());
        add("from camera longitude", from_camera.view().center(WrapMode::Unwrapped).longitude());
        add("from camera zoom", from_camera.view().zoom());

        let target = CameraOptions {
            center: Some(ll(center_ll.latitude() + 2.0, center_ll.longitude() - 3.0)),
            zoom: Some(zoom + 1.5),
            bearing: Some(bearing + 20.0),
            pitch: Some(10.0),
            ..CameraOptions::default()
        };
        let second = AnimationOptions::new(Duration::from_secs(1));
        let start = start_clock(&mut transform);
        transform.ease_to(&target, &second);
        transform.update_transitions(Some(start + Duration::from_millis(500)));
        add("eased latitude", transform.view().center(WrapMode::Unwrapped).latitude());
        add("eased longitude", transform.view().center(WrapMode::Unwrapped).longitude());
        add("eased zoom", transform.view().zoom());
        transform.update_transitions(Some(start + Duration::from_secs(1)));

        transform.jump_to(&options);
        let start = start + Duration::from_secs(10);
        transform.frame_clock().hold(Some(start));
        transform.fly_to(&target, &second, false);
        transform.update_transitions(Some(start + Duration::from_millis(500)));
        add("flown latitude", transform.view().center(WrapMode::Unwrapped).latitude());
        add("flown longitude", transform.view().center(WrapMode::Unwrapped).longitude());
        add("flown zoom", transform.view().zoom());
        transform.update_transitions(Some(start + Duration::from_secs(1)));
    }
    answers
}

/// The Mercator transform's answers on three cameras: its center, free
/// camera, conversions, moves, and an ease's and a flight's middle. The
/// tolerances take in libm and fused multiply-add differences between
/// platforms, not a change to the math: an answer that goes through the
/// screen passes through the projection matrix or its inverse, which
/// magnifies them 1e3 to 1e4 times.
#[test]
fn mercator_keeps_its_answers() {
    const MERCATOR: f64 = 1e-12;
    const THROUGH_SCREEN: f64 = 1e-10;
    // The max pitch scale factor is up to 1.5e-8 off on these cameras.
    const MAX_PITCH_SCALE_FACTOR: f64 = 2e-8;
    let expected = [
        ("San Francisco center latitude", 37.7749, MERCATOR),
        ("San Francisco center longitude", -122.4194, MERCATOR),
        ("San Francisco camera x", 0.159_854_558_376_736_15, MERCATOR),
        ("San Francisco camera y", 0.386_679_510_709_237_56, MERCATOR),
        ("San Francisco camera z", 0.000_183_105_468_75, MERCATOR),
        ("San Francisco screen x", 236.533_398_455_225_52, THROUGH_SCREEN),
        ("San Francisco screen y", 255.443_174_204_506_14, THROUGH_SCREEN),
        ("San Francisco at screen latitude", 37.764_423_616_805_36, THROUGH_SCREEN),
        ("San Francisco at screen longitude", -122.450_054_415_613_64, THROUGH_SCREEN),
        ("San Francisco max pitch scale factor", 1.5, MAX_PITCH_SCALE_FACTOR),
        ("San Francisco moved latitude", 37.789_268_353_564_324, THROUGH_SCREEN),
        ("San Francisco moved longitude", -122.376_995_417_827_84, THROUGH_SCREEN),
        ("San Francisco from camera latitude", 37.7749, MERCATOR),
        ("San Francisco from camera longitude", -122.4194, MERCATOR),
        ("San Francisco from camera zoom", 12.5, MERCATOR),
        ("San Francisco eased latitude", 39.700_872_193_482_97, MERCATOR),
        ("San Francisco eased longitude", -125.306_835_595_921_81, MERCATOR),
        ("San Francisco eased zoom", 13.734_648_613_495_04, MERCATOR),
        ("San Francisco flown latitude", 39.774_242_507_916_44, MERCATOR),
        ("San Francisco flown longitude", -125.418_399_705_294_96, MERCATOR),
        ("San Francisco flown zoom", 11.258_193_199_328_915, MERCATOR),
        ("Sydney center latitude", -33.868_800_000_000_02, MERCATOR),
        ("Sydney center longitude", 151.209_299_999_999_98, MERCATOR),
        ("Sydney camera x", 0.920_025_833_333_333_2, MERCATOR),
        ("Sydney camera y", 0.600_092_251_458_776_2, MERCATOR),
        ("Sydney camera z", 0.191_283_082_755_496_02, MERCATOR),
        ("Sydney screen x", 390.023_731_355_705_93, THROUGH_SCREEN),
        ("Sydney screen y", 289.980_820_677_516_9, THROUGH_SCREEN),
        ("Sydney at screen latitude", -47.379_211_768_724_836, THROUGH_SCREEN),
        ("Sydney at screen longitude", 178.081_512_635_435_4, THROUGH_SCREEN),
        ("Sydney max pitch scale factor", 1.0, MAX_PITCH_SCALE_FACTOR),
        ("Sydney moved latitude", -18.999_444_839_858_203, THROUGH_SCREEN),
        ("Sydney moved longitude", 132.136_443_484_529_14, THROUGH_SCREEN),
        ("Sydney from camera latitude", -33.868_800_000_000_02, MERCATOR),
        ("Sydney from camera longitude", 151.209_299_999_999_98, MERCATOR),
        ("Sydney from camera zoom", 3.2, MERCATOR),
        ("Sydney eased latitude", -31.944_653_580_490_49, MERCATOR),
        ("Sydney eased longitude", 148.321_864_404_078_1, MERCATOR),
        ("Sydney eased zoom", 4.434_648_613_495_041, MERCATOR),
        ("Sydney flown latitude", -31.996_632_184_023_433, MERCATOR),
        ("Sydney flown longitude", 148.399_052_722_951_35, MERCATOR),
        ("Sydney flown zoom", 4.431_189_851_753_509, MERCATOR),
        ("Arctic center latitude", 69.115_018_594_564_19, MERCATOR),
        ("Arctic center longitude", 170.25, MERCATOR),
        ("Arctic camera x", 0.868_773_114_374_953_6, MERCATOR),
        ("Arctic camera y", 0.821_467_012_244_570_4, MERCATOR),
        ("Arctic camera z", 0.346_259_366_253_257_8, MERCATOR),
        ("Arctic screen x", 483.831_518_150_223_64, THROUGH_SCREEN),
        ("Arctic screen y", 304.147_715_904_699_1, THROUGH_SCREEN),
        ("Arctic at screen latitude", 15.513_337_760_683_484, THROUGH_SCREEN),
        ("Arctic at screen longitude", 87.665_272_005_597_84, THROUGH_SCREEN),
        ("Arctic max pitch scale factor", 1.169_744_133_949_279_8, MAX_PITCH_SCALE_FACTOR),
        ("Arctic moved latitude", 69.115_018_594_564_19, THROUGH_SCREEN),
        ("Arctic moved longitude", 248.234_696_374_541_24, THROUGH_SCREEN),
        ("Arctic from camera latitude", 69.115_018_594_564_19, MERCATOR),
        ("Arctic from camera longitude", 170.25, MERCATOR),
        ("Arctic from camera zoom", 1.7, MERCATOR),
        ("Arctic eased latitude", 80.847_775_144_839_19, MERCATOR),
        ("Arctic eased longitude", 167.362_564_404_078_1, MERCATOR),
        ("Arctic eased zoom", 2.934_648_613_495_041, MERCATOR),
        ("Arctic flown latitude", 80.691_007_366_241_85, MERCATOR),
        ("Arctic flown longitude", 167.431_466_191_662_6, MERCATOR),
        ("Arctic flown zoom", 2.895_264_021_176_888, MERCATOR),
    ];
    let answers = mercator_answers();
    assert_eq!(expected.len(), answers.len());
    let mut off = Vec::new();
    for ((label, value, relative), (answer_label, answer)) in expected.into_iter().zip(answers) {
        assert_eq!(label, answer_label);
        if (value - answer).abs() > relative * value.abs() {
            off.push(format!("{label}: {answer} is not {value}"));
        }
    }
    assert!(off.is_empty(), "{off:#?}");
}
