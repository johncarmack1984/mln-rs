//! The globe: its projection and transition, its matrices, conversions and
//! occlusion, how it keeps the planet's size, its limits, and its eases,
//! flights and fits.

use std::sync::Arc;

use approx::{assert_abs_diff_eq, assert_relative_eq, assert_ulps_eq};
use glam::DVec3;
use mln_style::MapProjection;
use mln_style::constants::{EXTENT, LATITUDE_MAX};
use mln_style::geo::LatLngBounds;
use mln_style::geometry::Point;
use mln_style::math::deg2rad;
use rstest::rstest;

use super::*;
use crate::camera::{CameraDelta, GesturePhase, TileProjector};
use crate::tile::UnwrappedTileID;

#[test]
fn the_globe_is_how_far_the_projection_has_gone_toward_it() {
    let mut transform = new_transform();
    assert!(!transform.state().view().is_globe());
    assert_ulps_eq!(0.0, transform.state().view().projection_transition());
    transform.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.5).unwrap(),
    );
    assert!(transform.state().view().is_globe());
    assert_ulps_eq!(0.5, transform.state().view().projection_transition());
    // The transition is how far the globe has gone, whichever way the
    // definition reads.
    transform.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 0.25).unwrap(),
    );
    assert_ulps_eq!(0.75, transform.state().view().projection_transition());
    transform.set_projection(
        ViewProjection::between(MapProjection::mercator(), MapProjection::vertical_perspective(), 0.25).unwrap(),
    );
    assert_ulps_eq!(0.25, transform.state().view().projection_transition());
    transform.set_projection(ViewProjection::mercator());
    assert!(!transform.state().view().is_globe());
    assert_ulps_eq!(0.0, transform.state().view().projection_transition());
}

// A transition past either end, from a literal or an overshooting curve,
// holds at that end's projection.
#[test]
fn globe_projection_transition_past_either_end() {
    let mut transform = sized(512, 512);
    transform.set_projection(
        ViewProjection::between(MapProjection::mercator(), MapProjection::vertical_perspective(), 1.5).unwrap(),
    );
    assert_ulps_eq!(1.0, transform.state().view().projection_transition());
    transform.jump_to(&CameraOptions { zoom: Some(1.0), ..Default::default() });
    for step in 1..=3 {
        transform
            .jump_to(&CameraOptions { center: Some(ll(0.0, 40.0 + 120.0 * f64::from(step))), ..Default::default() });
    }
    assert_abs_diff_eq!(400.0, transform.state().view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
    // Past Mercator the globe leaves as it does at 0, and the center keeps
    // its world copy.
    transform.set_projection(
        ViewProjection::between(MapProjection::vertical_perspective(), MapProjection::mercator(), 1.5).unwrap(),
    );
    assert!(!transform.state().view().is_globe());
    assert_ulps_eq!(0.0, transform.state().view().projection_transition());
    assert_abs_diff_eq!(400.0, transform.state().view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
}

// An animation that crosses into the globe ends where a jump to its camera
// would, at a zoom only the globe allows.
#[test]
fn animation_into_the_globe_takes_the_globes_minimum_zoom() {
    let projection = |zoom: f64| {
        if zoom < 3.0 { ViewProjection::vertical_perspective() } else { ViewProjection::mercator() }
    };
    // A viewport taller than the world raises Mercator's minimum zoom, which
    // the globe does not have.
    for size in [Size::new(512, 512), Size::new(512, 1024)] {
        for (center, zoom) in [(ll(60.0, 0.0), -0.5), (ll(0.0, 0.0), 0.0)] {
            for fly in [false, true] {
                let mut transform = new_transform();
                transform.resize(size).unwrap();
                transform.set_projection_resolver(ProjectionResolver::ByZoom(Arc::new(projection)));
                transform.jump_to(&CameraOptions { center: Some(center), zoom: Some(5.0), ..Default::default() });
                let camera = CameraOptions { center: Some(center), zoom: Some(zoom), ..Default::default() };
                let animation = AnimationOptions::new(Duration::from_millis(1000));
                let start = start_clock(&mut transform);
                if fly {
                    transform.fly_to(&camera, &animation, false);
                } else {
                    transform.ease_to(&camera, &animation);
                }
                // As the map does each frame, the projection follows the zoom.
                for frame in 1..=20 {
                    transform.update_transitions(Some(start + Duration::from_millis(50 * frame)));
                    assert_eq!(
                        transform.view().is_globe(),
                        transform.state().is_globe_at_zoom(transform.view().zoom())
                    );
                }
                assert!(transform.state().view().is_globe());
                assert_abs_diff_eq!(zoom, transform.view().zoom(), epsilon = 1e-9);
            }
        }
    }
}

#[test]
fn tile_coordinates_map_onto_the_unit_sphere() {
    let world = UnwrappedTileID::new(0, 0, 0);
    let half = f64::from(EXTENT) / 2.0;
    // (0°, 0°) is the +Z axis; the equator runs through ±X; latitude is Y.
    assert_abs_diff_eq!(
        DVec3::Z,
        VerticalPerspectiveProjection::tile_coordinates_to_sphere(&Point::new(half, half), &world),
        epsilon = 1e-9
    );
    assert_abs_diff_eq!(
        DVec3::X,
        VerticalPerspectiveProjection::tile_coordinates_to_sphere(&Point::new(half * 1.5, half), &world),
        epsilon = 1e-9
    );
    assert_abs_diff_eq!(
        DVec3::NEG_X,
        VerticalPerspectiveProjection::tile_coordinates_to_sphere(&Point::new(half * 0.5, half), &world),
        epsilon = 1e-9
    );
    let north = VerticalPerspectiveProjection::tile_coordinates_to_sphere(&Point::new(half, 0.0), &world);
    assert!(north[1] > 0.99);
    let south = VerticalPerspectiveProjection::tile_coordinates_to_sphere(&Point::new(half, f64::from(EXTENT)), &world);
    assert!(south[1] < -0.99);
}

#[test]
fn the_center_draws_at_the_middle_of_the_globe_view() {
    let transform = globe(ll(37.0, -122.0), 3.0, 20.0, 30.0);
    let state = transform.state();
    assert!(state.view().is_globe());

    let radius = state.view().globe_radius();
    let m = VerticalPerspectiveProjection::globe_view_projection_matrix(state.view(), radius);
    let center = VerticalPerspectiveProjection::surface_vector(&state.view().center(WrapMode::Unwrapped));
    let surface = center.extend(1.0);
    let clip = m * surface;
    assert_abs_diff_eq!(0.0, clip[0] / clip[3], epsilon = 1e-6);
    assert_abs_diff_eq!(0.0, clip[1] / clip[3], epsilon = 1e-6);

    let plane = VerticalPerspectiveProjection::clipping_plane(state.view(), radius);
    assert!(plane.dot(surface) > 0.0);
    assert!(plane.dot((-center).extend(1.0)) < 0.0);
}

#[test]
fn the_globes_matrices_follow_the_camera() {
    let mut transform = globe(ll(20.0, -40.0), 2.5, 35.0, 25.0);
    let check = |state: &TransformState| {
        let radius = state.view().globe_radius();
        let expected = VerticalPerspectiveProjection::globe_view_projection_matrix(state.view(), radius);
        let plane = VerticalPerspectiveProjection::clipping_plane(state.view(), radius);
        let camera = VerticalPerspectiveProjection::camera_position(state.view(), radius);
        let actual = state.view().globe_view_projection_matrix().to_cols_array();
        for (i, &value) in expected.to_cols_array().iter().enumerate() {
            assert_ulps_eq!(value, actual[i]);
        }
        for (i, &value) in plane.to_array().iter().enumerate() {
            assert_ulps_eq!(value, state.view().globe_clipping_plane()[i]);
        }
        for (i, &value) in camera.to_array().iter().enumerate() {
            assert_ulps_eq!(value, state.view().globe_camera_position()[i]);
        }
        let round_trip =
            state.view().globe_view_projection_matrix() * state.view().inverse_globe_view_projection_matrix();
        for (i, value) in round_trip.to_cols_array().iter().enumerate() {
            assert_abs_diff_eq!(if i % 5 == 0 { 1.0 } else { 0.0 }, *value, epsilon = 1e-9);
        }
    };
    check(transform.state());
    transform.jump_to(&CameraOptions {
        center: Some(ll(-30.0, 100.0)),
        zoom: Some(4.0),
        pitch: Some(50.0),
        bearing: Some(-80.0),
        ..Default::default()
    });
    check(transform.state());
    transform.resize(Size::new(1024, 300)).unwrap();
    check(transform.state());
}

#[test]
fn globe_points_convert_to_locations_and_back() {
    let transform = globe(ll(20.0, -40.0), 2.5, 35.0, 25.0);
    for point in [sc(400.0, 300.0), sc(300.0, 200.0), sc(500.0, 420.0)] {
        let lat_lng = transform.screen_coordinate_to_lat_lng(&point, WrapMode::Wrapped).unwrap();
        let back = transform.lat_lng_to_screen_coordinate(&lat_lng);
        assert_abs_diff_eq!(point.x, back.x, epsilon = 1e-6);
        assert_abs_diff_eq!(point.y, back.y, epsilon = 1e-6);
    }
    let center = transform.screen_coordinate_to_lat_lng(&sc(400.0, 300.0), WrapMode::Wrapped).unwrap();
    assert_abs_diff_eq!(20.0, center.latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(-40.0, center.longitude(), epsilon = 1e-9);
}

#[test]
fn off_globe_pixels_snap_to_the_horizon() {
    let transform = globe(ll(0.0, 0.0), 0.5, 0.0, 0.0);
    // Zoom 0.5 shows the whole globe with room around it; a corner pixel is
    // off the planet.
    let corner = transform.screen_coordinate_to_lat_lng(&sc(0.0, 0.0), WrapMode::Wrapped).unwrap();
    assert!(corner.latitude() < 90.0);
    assert!(corner.latitude() > 0.0);
    assert!(corner.longitude() < 0.0);
    // The snap lands on the horizon: from a camera `d` radii out, that circle
    // is acos(1 / d) from the center.
    let camera = transform.state().view().globe_camera_position();
    let horizon = (1.0 / camera.length()).acos();
    let angle = (deg2rad(corner.latitude()).cos() * deg2rad(corner.longitude()).cos()).acos();
    assert_abs_diff_eq!(horizon, angle, epsilon = 1e-6);
}

#[test]
fn poles_are_reachable_and_zoom_follows_latitude() {
    let mut transform = globe(ll(0.0, 0.0), 0.0, 0.0, 0.0);
    let radius_at_equator = transform.view().globe_radius();
    transform.jump_to(&CameraOptions { center: Some(ll(80.0, 0.0)), ..Default::default() });
    assert_abs_diff_eq!(80.0, transform.view().center(WrapMode::Wrapped).latitude(), epsilon = 1e-9);
    // Moving the center towards the pole lowers the zoom by log2(cos 80),
    // below the map's minimum zoom of 0, so the planet keeps its size on
    // screen.
    assert_abs_diff_eq!(deg2rad(80.0).cos().log2(), transform.view().zoom(), epsilon = 1e-9);
    assert_abs_diff_eq!(radius_at_equator, transform.view().globe_radius(), epsilon = 1e-6);
    transform.jump_to(&CameraOptions { center: Some(ll(80.0, 0.0)), zoom: Some(3.0), ..Default::default() });
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), ..Default::default() });
    assert_abs_diff_eq!(3.0 - deg2rad(80.0).cos().log2(), transform.view().zoom(), epsilon = 1e-9);

    // Past the Mercator range the center goes as far toward the pole as the
    // zoom it lands on allows, and the zoom follows the edge of the range:
    // the planet keeps its size. A drag over the pole stops where the zoom
    // lets the center go.
    let radius_before = transform.view().globe_radius();
    transform.jump_to(&CameraOptions { center: Some(ll(89.0, 0.0)), ..Default::default() });
    assert_abs_diff_eq!(89.0, transform.view().center(WrapMode::Wrapped).latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(1.990_708_980_535_593_3, transform.view().zoom(), epsilon = 1e-6);
    assert_abs_diff_eq!(radius_before, transform.view().globe_radius(), epsilon = 1e-6);
    transform.move_by(&sc(0.0, 300.0), &AnimationOptions::default()).unwrap();
    assert_abs_diff_eq!(89.506_324_079_436_35, transform.view().center(WrapMode::Wrapped).latitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(radius_before, transform.view().globe_radius(), epsilon = 1e-6);
}

#[rstest]
#[case::height_only(ConstrainMode::HeightOnly)]
#[case::width_and_height(ConstrainMode::WidthAndHeight)]
#[case::screen(ConstrainMode::Screen)]
fn bounds_keep_the_center_inside(#[case] mode: ConstrainMode) {
    let bounds = LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0));
    let mut transform = globe(ll(56.0, 11.0), 4.0, 0.0, 0.0);
    limit(&mut transform, |limits| {
        limits.constrain_mode = mode;
        limits.bounds = Some(bounds);
    })
    .unwrap();
    assert_abs_diff_eq!(56.0, transform.view().center(WrapMode::Wrapped).latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(11.0, transform.view().center(WrapMode::Wrapped).longitude(), epsilon = 1e-9);
    for outside in [ll(56.0, -65.0), ll(80.0, 11.0), ll(56.0, 50.0), ll(30.0, 11.0)] {
        transform.jump_to(&CameraOptions { center: Some(outside), zoom: Some(4.0), ..Default::default() });
        // The center comes back from the world square, so one clamped to
        // an edge can land a unit in the last place outside it.
        let center = transform.view().center(WrapMode::Wrapped);
        let inside = bounds.constrain(&center);
        assert_ulps_eq!(center.latitude(), inside.latitude());
        assert_ulps_eq!(center.longitude(), inside.longitude());
    }
    // A center the whole screen fits around stays where it was asked for.
    transform.jump_to(&CameraOptions { center: Some(ll(55.0, 15.0)), zoom: Some(4.0), ..Default::default() });
    assert_abs_diff_eq!(55.0, transform.view().center(WrapMode::Wrapped).latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(15.0, transform.view().center(WrapMode::Wrapped).longitude(), epsilon = 1e-9);
    if mode == ConstrainMode::Screen {
        // The screen has to fit inside the bounds, so zooming out is
        // stopped short.
        transform.jump_to(&CameraOptions { center: Some(ll(56.0, 11.0)), zoom: Some(1.0), ..Default::default() });
        assert!(transform.view().zoom() > 1.0);
        assert!(bounds.contains(&transform.view().center(WrapMode::Wrapped)));
    }
}

#[test]
fn min_zoom_follows_latitude() {
    let mut transform = globe(ll(0.0, 0.0), 2.0, 0.0, 0.0);
    assert_ulps_eq!(0.0, transform.state().min_zoom());
    assert_ulps_eq!(0.0, transform.state().domain().zoom(0.0, false).rest_min);
    assert_abs_diff_eq!(-1.0, transform.state().domain().zoom(60.0, false).rest_min, epsilon = 1e-12);
    assert_abs_diff_eq!(
        deg2rad(80.0).cos().log2(),
        transform.state().domain().zoom(80.0, false).rest_min,
        epsilon = 1e-12
    );

    // Zoom requests clamp to the floor at the requested center, not at the
    // equator's.
    transform.jump_to(&CameraOptions { center: Some(ll(80.0, 0.0)), zoom: Some(-5.0), ..Default::default() });
    assert_abs_diff_eq!(transform.state().domain().zoom(80.0, false).rest_min, transform.view().zoom(), epsilon = 1e-9);
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(-1.0), ..Default::default() });
    assert_ulps_eq!(0.0, transform.view().zoom());
    assert_eq!(0, transform.state().view().integer_zoom());

    // Integer zoom never wraps below zero.
    transform.jump_to(&CameraOptions { center: Some(ll(80.0, 0.0)), zoom: Some(-2.0), ..Default::default() });
    assert_abs_diff_eq!(-2.0, transform.view().zoom(), epsilon = 1e-9);
    assert_eq!(0, transform.state().view().integer_zoom());

    // Mercator keeps the plain minimum.
    transform.set_projection(ViewProjection::mercator());
    assert_ulps_eq!(transform.state().min_zoom(), transform.state().domain().zoom(80.0, false).rest_min);
    transform.jump_to(&CameraOptions { center: Some(ll(80.0, 0.0)), zoom: Some(-2.0), ..Default::default() });
    assert!(transform.view().zoom() >= 0.0);
}

#[test]
fn camera_follows_the_globe_below_the_minimum_scale() {
    let mut transform = globe(ll(80.0, 0.0), 8.0, 0.0, 0.0);
    limit(&mut transform, |limits| limits.min_zoom = 6.0).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(80.0, 90.0)), zoom: Some(0.0), ..Default::default() });
    assert_abs_diff_eq!(transform.state().domain().zoom(80.0, false).rest_min, transform.view().zoom(), epsilon = 1e-9);
    assert!(transform.view().zoom() < 6.0);
    assert!(transform.state().is_valid());
    let position = transform.view().free_camera_options().position.unwrap();
    assert_abs_diff_eq!(0.75, position[0], epsilon = 1e-12);
    assert_abs_diff_eq!(
        0.5 - (std::f64::consts::FRAC_PI_4 + deg2rad(80.0) / 2.0).tan().ln() / std::f64::consts::TAU,
        position[1],
        epsilon = 1e-12
    );
}

#[test]
fn the_globes_scale_stops_changing_at_the_mercator_limit() {
    assert_eq!(
        VerticalPerspectiveProjection::planet_scale(LATITUDE_MAX),
        VerticalPerspectiveProjection::planet_scale(90.0)
    );
}

/// An ease or a flight on the globe keeps the planet's size as the center's
/// latitude changes: without a zoom it ends at the zoom that keeps it, and
/// its frames follow the globe's path, here halfway on a linear easing.
#[rstest]
#[case::ease_north_at_low_zoom(false, 1.0, ll(40.0, 0.0), None, None, 0.615_499_999_622_363_8)]
#[case::fly_north_at_low_zoom(
    true, 1.0, ll(40.0, 0.0), None, Some((20.0, 0.0, 0.874_931_581_462_772_6)), 0.615_499_999_622_363_8
)]
#[case::ease_north(false, 3.0, ll(60.0, 0.0), None, Some((30.0, 0.0, 2.792_481_250_360_578)), 2.0)]
#[case::ease_diagonally(
    false, 3.0, ll(60.0, 60.0), None, Some((30.0, 25.026_136_930_423_718, 2.792_481_250_360_578)), 2.0
)]
#[case::ease_and_zoom(
    false, 3.0, ll(60.0, 0.0), Some(5.0), Some((42.426_406_871_192_85, 0.0, 4.061_975_143_542_488_5)), 5.0
)]
#[case::fly_diagonally(
    true, 3.0, ll(60.0, 60.0), None, Some((30.0, 25.026_136_930_425_196, 1.817_620_920_971_708_5)), 2.0
)]
#[case::fly_and_zoom(
    true, 3.0, ll(60.0, 60.0), Some(6.0),
    Some((56.470_588_235_293_114, 54.663_652_625_664_554, 2.404_575_237_295_786)), 6.0
)]
fn globe_eases_and_flights_keep_the_planets_size(
    #[case] fly: bool,
    #[case] start_zoom: f64,
    #[case] target: LatLng,
    #[case] target_zoom: Option<f64>,
    #[case] halfway: Option<(f64, f64, f64)>,
    #[case] end_zoom: f64,
) {
    let mut transform = square_globe(ll(0.0, 0.0), start_zoom);
    let radius = transform.view().globe_radius();
    let camera = CameraOptions { center: Some(target), zoom: target_zoom, ..Default::default() };
    let start = start_clock(&mut transform);
    if fly {
        transform.fly_to(&camera, &linear_second(), false);
    } else {
        transform.ease_to(&camera, &linear_second());
    }
    if let Some((latitude, longitude, zoom)) = halfway {
        run_to(&mut transform, start, 0.5);
        assert_abs_diff_eq!(latitude, center(&transform).latitude(), epsilon = 1e-8);
        assert_abs_diff_eq!(longitude, center(&transform).longitude(), epsilon = 1e-8);
        assert!((zoom - transform.view().zoom()).abs() < 1e-9, "halfway at zoom {}", transform.view().zoom());
    }
    run_to(&mut transform, start, 1.0);
    assert!(!transform.in_transition());
    assert_abs_diff_eq!(target.latitude(), center(&transform).latitude(), epsilon = 1e-8);
    assert_abs_diff_eq!(target.longitude(), center(&transform).longitude(), epsilon = 1e-8);
    assert_abs_diff_eq!(end_zoom, transform.view().zoom(), epsilon = 1e-9);
    if target_zoom.is_none() {
        assert_abs_diff_eq!(radius, transform.view().globe_radius(), epsilon = 1e-6);
    }
}

#[test]
fn fly_stays_above_the_minimum_zoom() {
    let mut transform = square_globe(ll(0.0, 0.0), 20.0);
    let mut animation = linear_second();
    animation.min_zoom = Some(10.0);
    let start = start_clock(&mut transform);
    transform.fly_to(
        &CameraOptions { center: Some(ll(0.0, 1.0)), zoom: Some(20.0), ..Default::default() },
        &animation,
        false,
    );
    let mut lowest = 20.0;
    for frame in 1..=10 {
        run_to(&mut transform, start, f64::from(frame) / 10.0);
        lowest = f64::min(lowest, transform.view().zoom());
    }
    assert!(lowest >= 10.0 - 1e-5, "{lowest}");
    assert!(lowest <= 10.01, "{lowest}");
    assert_abs_diff_eq!(20.0, transform.view().zoom(), epsilon = 1e-9);
}

#[test]
fn a_pan_keeps_the_new_planet_size_after_another_command_takes_over_zoom() {
    let mut transform = square_globe(ll(0.0, 0.0), 3.0);
    let start = start_clock(&mut transform);
    transform.ease_to(
        &CameraOptions { center: Some(ll(60.0, 0.0)), zoom: Some(3.0), ..Default::default() },
        &linear_second(),
    );
    run_to(&mut transform, start, 0.5);
    assert_abs_diff_eq!(transform.view().zoom(), 3.0, epsilon = 1e-9);

    transform.jump_to(&CameraOptions { zoom: Some(4.0), ..Default::default() });
    let radius = transform.view().globe_radius();
    run_to(&mut transform, start, 1.0);
    assert_abs_diff_eq!(center(&transform).latitude(), 60.0, epsilon = 1e-9);
    assert_abs_diff_eq!(transform.view().globe_radius(), radius, epsilon = 1e-9);
}

#[test]
fn a_pan_keeps_the_globe_size_at_the_latitude_the_bounds_allow() {
    let mut transform = square_globe(ll(0.0, 0.0), 5.0);
    limit(&mut transform, |limits| {
        limits.bounds = Some(LatLngBounds::hull(ll(-30.0, -10.0), ll(30.0, 10.0)));
    })
    .unwrap();
    let radius = transform.view().globe_radius();
    transform.jump_to(&CameraOptions { center: Some(ll(70.0, 0.0)), ..Default::default() });
    assert_abs_diff_eq!(30.0, center(&transform).latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(radius, transform.view().globe_radius(), epsilon = 1e-9);
}

#[test]
fn a_globe_flight_uses_the_apparent_floor_once_at_high_latitude() {
    let mut transform = square_globe(ll(60.0, -90.0), 12.0);
    limit(&mut transform, |limits| limits.min_zoom = 5.0).unwrap();
    let start = start_clock(&mut transform);
    transform.fly_to(&CameraOptions { center: Some(ll(60.0, 90.0)), ..Default::default() }, &linear_second(), false);
    run_to(&mut transform, start, 0.5);
    assert_abs_diff_eq!(transform.view().apparent_zoom().as_f64(), 5.0, epsilon = 1e-4);
}

/// A globe fit whose zoom is capped below the minimum takes the minimum,
/// which the camera can take.
#[test]
fn a_globe_fit_capped_below_the_minimum_zoom_takes_the_minimum() {
    let transform = square_globe(ll(0.0, 0.0), 0.0);
    let bounds = LatLngBounds::hull(ll(16.0, -133.0), ll(50.0, -68.0));
    let corners = [bounds.northwest(), bounds.southwest(), bounds.southeast(), bounds.northeast()];
    let fit =
        crate::camera::fit::camera_for_lat_lngs(&corners, &transform, &EdgeInsets::default(), None, -1.0).unwrap();
    assert_abs_diff_eq!(transform.state().min_zoom(), fit.zoom.unwrap(), epsilon = 1e-9);
}

/// A globe fit around a center zooms in only as far as keeps the area on the
/// side of the planet the camera sees, and takes the lowest zoom for an area
/// that is never on that side.
#[test]
fn a_globe_fit_around_a_center_keeps_the_area_in_front_of_the_horizon() {
    let transform = square_globe(ll(0.0, 0.0), 0.0);
    let center = ll(0.0, 0.0);
    let fitted_zoom = |location: LatLng| {
        let margin = EdgeInsets::default();
        let fit =
            crate::camera::fit::camera_for_lat_lngs(&[location], &transform, &margin, Some(center), f64::INFINITY);
        fit.unwrap().zoom.unwrap()
    };
    let at = |zoom: f64| {
        let mut shown = Transform::from_state(transform.state().clone());
        shown.jump_to(&CameraOptions { center: Some(center), zoom: Some(zoom), ..Default::default() });
        shown
    };

    for longitude in [76.0, 78.0, 80.0, 82.0, 84.0] {
        let near_the_horizon = ll(0.0, longitude);
        let zoom = fitted_zoom(near_the_horizon);
        assert!(!at(zoom).is_location_occluded(&near_the_horizon), "{longitude} at {zoom}");
        assert!(at(zoom + 1e-4).is_location_occluded(&near_the_horizon), "{longitude} past {zoom}");
    }

    assert_abs_diff_eq!(transform.state().min_zoom(), fitted_zoom(ll(0.0, 120.0)), epsilon = 1e-9);
    assert_abs_diff_eq!(transform.state().min_zoom(), fitted_zoom(ll(0.0, 180.0)), epsilon = 1e-9);
}

#[test]
fn globe_occludes_the_far_side_and_corrects_for_latitude() {
    let transform = globe(ll(40.0, 0.0), 1.0, 0.0, 0.0);
    let state = transform.state();
    let tile_id = UnwrappedTileID::new(1, 0, 0);
    let projector = TileProjector::new(state.view(), &tile_id);

    // The bottom-right corner (lat 0, lng 0) faces the camera; the bottom-left
    // one (lng -180, lat 0) is behind it.
    assert!(!projector.project(&Point::new(f64::from(EXTENT), f64::from(EXTENT)), 0.0).occluded);
    assert!(projector.project(&Point::new(0.0, f64::from(EXTENT)), 0.0).occluded);

    let cos40 = deg2rad(40.0).cos();
    assert_abs_diff_eq!(cos40, projector.map_aligned_scale(), epsilon = 1e-12);
    assert_abs_diff_eq!(1.0 / cos40, state.view().projection().pixel_scale(state.view()), epsilon = 1e-12);
    // Tile y of latitude 60 in tile 1/0/0.
    let tile_y = MERCATOR.world_from_lat_lng(&ll(60.0, 0.0)).y * 2.0 * f64::from(EXTENT);
    assert_abs_diff_eq!(
        cos40 / deg2rad(60.0).cos(),
        projector.map_aligned_scale_at(&Point::new(100.0, tile_y)),
        epsilon = 1e-6
    );
    assert_abs_diff_eq!(cos40, projector.map_aligned_scale_at(&Point::new(100.0, f64::from(EXTENT))), epsilon = 1e-6);
}

// Through the projection transition, map-aligned circles keep the globe's
// size, which the shaders blend with Mercator's geometry, while pitched text
// and line widths blend their globe size with Mercator's.
#[rstest]
#[case::mid_latitude(52.499_167, 0.5, 0.608_772_963_185_440_3, 1.321_324_254_256_826, 1.263_760_008_806_9)]
#[case::partway_to_globe(60.0, 0.25, 0.5, 1.25, 1.063_647_309_832_257_2)]
#[case::fully_globe(60.0, 1.0, 0.5, 2.0, 1.254_589_239_329_028_3)]
#[case::equator(0.0, 0.5, 1.0, 1.0, 1.754_589_239_329_027_9)]
fn globe_size_corrections_through_the_transition(
    #[case] latitude: f64,
    #[case] transition: f64,
    #[case] circle: f64,
    #[case] pixel: f64,
    #[case] pitched: f64,
) {
    let mut transform = sized(256, 256);
    transform.set_projection(
        ViewProjection::between(MapProjection::mercator(), MapProjection::vertical_perspective(), transition).unwrap(),
    );
    transform.jump_to(&CameraOptions {
        center: Some(ll(latitude, 13.418_056)),
        zoom: Some(11.5),
        ..Default::default()
    });
    let state = transform.state();
    let projection = state.view().projection();
    assert_abs_diff_eq!(circle, projection.map_aligned_scale(state.view()), epsilon = 1e-9);
    assert_abs_diff_eq!(pixel, projection.pixel_scale(state.view()), epsilon = 1e-9);
    // An anchor a quarter of the way down the zoom 0 tile, at 66.5 degrees
    // north.
    assert_abs_diff_eq!(
        pitched,
        projection.map_aligned_scale_at(state.view(), &Point::new(4096.0, 2048.0), &UnwrappedTileID::new(0, 0, 0)),
        epsilon = 1e-9
    );
}

/// A query on the globe is padded by the flat map's pitch factor, taken at
/// the screen corner's unclamped Mercator position.
#[rstest]
#[case::mid_latitude(ll(20.0, 30.0), 1.0, 50.0, 1.659_065_925_812_732)]
#[case::equator(ll(0.0, 0.0), 1.0, 60.0, 2.366_025_403_784_242_5)]
#[case::zoomed_in(ll(20.0, 30.0), 2.0, 50.0, 1.659_065_925_812_257_8)]
fn globe_max_pitch_scale_factor(#[case] center: LatLng, #[case] zoom: f64, #[case] pitch: f64, #[case] factor: f64) {
    let mut transform = fixed_sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    transform.jump_to(&CameraOptions {
        center: Some(center),
        zoom: Some(zoom),
        pitch: Some(pitch),
        ..Default::default()
    });
    assert_abs_diff_eq!(factor, transform.state().view().max_pitch_scale_factor(), epsilon = 1e-4);
}

#[test]
fn globe_location_occlusion() {
    let mut transform = globe(ll(0.0, 0.0), 1.0, 0.0, 0.0);
    assert!(!transform.is_location_occluded(&ll(0.0, 0.0)));
    assert!(!transform.is_location_occluded(&ll(0.0, 60.0)));
    assert!(!transform.is_location_occluded(&ll(-60.0, 0.0)));
    assert!(transform.is_location_occluded(&ll(0.0, 100.0)));
    assert!(transform.is_location_occluded(&ll(0.0, 180.0)));
    assert!(transform.is_location_occluded(&ll(-30.0, -120.0)));

    transform = globe(ll(0.0, 180.0), 1.0, 0.0, 0.0);
    assert!(transform.is_location_occluded(&ll(0.0, 0.0)));
    assert!(!transform.is_location_occluded(&ll(0.0, 180.0)));

    transform.set_projection(ViewProjection::mercator());
    assert!(!transform.is_location_occluded(&ll(0.0, 0.0)));

    let mut unsized_transform = new_transform();
    unsized_transform.set_projection(ViewProjection::vertical_perspective());
    assert!(!unsized_transform.is_location_occluded(&ll(0.0, 180.0)));
}

/// A globe's camera keeps the world copy its center is given in, reports it,
/// and converts the screen in it, and a pan across the antimeridian carries
/// the center on into the next copy.
#[test]
fn a_globe_center_keeps_its_world_copy() {
    let mut transform = globe(ll(0.0, 179.0), 1.0, 0.0, 0.0);
    for longitude in [-179.0, 181.0] {
        transform.jump_to(&CameraOptions { center: Some(ll(0.0, longitude)), ..Default::default() });
        assert_abs_diff_eq!(longitude, transform.camera_options().center.unwrap().longitude(), epsilon = 1e-9);
        let middle = transform.lat_lng_to_screen_coordinate(&ll(0.0, longitude));
        let under = transform.screen_coordinate_to_lat_lng(&middle, WrapMode::Unwrapped).unwrap();
        assert_abs_diff_eq!(longitude, under.longitude(), epsilon = 1e-6);
    }
    transform.move_by(&sc(-40.0, 0.0), &AnimationOptions::default()).unwrap();
    assert!(transform.view().center(WrapMode::Unwrapped).longitude() > 181.0);
}

// Leaving the globe applies Mercator's limits again, its lowest zoom for the
// view's height, and keeps the center.
#[test]
fn leaving_the_globe_constrains_the_camera() {
    let mut transform = sized(400, 800);
    transform.set_projection(ViewProjection::vertical_perspective());
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(0.3), ..Default::default() });
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 120.0)), ..Default::default() });
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, -150.0)), ..Default::default() });
    assert_abs_diff_eq!(0.3, transform.view().zoom(), epsilon = 1e-9);

    transform.set_projection(ViewProjection::mercator());
    assert_abs_diff_eq!((800.0f64 / 512.0).log2(), transform.view().zoom(), epsilon = 1e-9);
    assert_abs_diff_eq!(-150.0, transform.view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
}

#[test]
fn zooming_off_the_globe_keeps_the_visible_longitude() {
    let make = || {
        let mut transform = globe(ll(0.0, 210.0), 10.0, 0.0, 0.0);
        limit(&mut transform, |limits| limits.constrain_mode = ConstrainMode::WidthAndHeight).unwrap();
        transform.set_projection_resolver(ProjectionResolver::ByZoom(Arc::new(|z| {
            if z < 12.0 { ViewProjection::vertical_perspective() } else { ViewProjection::mercator() }
        })));
        transform
    };

    // Immediate jump off the globe from copy +1 (210° == -150°) keeps the visible meridian.
    let mut jumped = make();
    jumped.jump_to(&CameraOptions { zoom: Some(14.0), ..Default::default() });
    assert_abs_diff_eq!(-150.0, unwrapped_center(&jumped).longitude(), epsilon = 1e-9);

    // A center-and-zoom ease off the globe carries the whole-turn rebase into
    // later flat frames and the endpoint.
    let mut eased = make();
    let start = start_clock(&mut eased);
    eased.ease_to(
        &CameraOptions { center: Some(ll(0.0, 220.0)), zoom: Some(14.0), ..Default::default() },
        &linear_second(),
    );
    let mut prev = -150.0;
    for frac in [0.6, 0.8] {
        run_to(&mut eased, start, frac);
        assert!(!eased.view().is_globe(), "frac {frac}");
        let lon = unwrapped_center(&eased).longitude();
        assert!(prev < lon && lon < -140.0, "frac {frac}: {lon} (prev {prev})");
        prev = lon;
    }
    run_to_end(&mut eased, start);
    assert_abs_diff_eq!(-140.0, unwrapped_center(&eased).longitude(), epsilon = 1e-6);

    // An anchored zoom off the globe shifts the held coordinate with the rebase
    // so neither the handoff frame nor later flat frames jump to the east wall.
    let mut anchored = make();
    let middle = anchored.lat_lng_to_screen_coordinate(&ll(0.0, 210.0));
    let start = start_clock(&mut anchored);
    anchored.ease_to(&CameraOptions { zoom: Some(14.0), anchor: Some(middle), ..Default::default() }, &linear_second());
    for frac in [0.6, 0.8, 1.0] {
        run_to(&mut anchored, start, frac);
        assert!(!anchored.view().is_globe(), "frac {frac}");
        assert_abs_diff_eq!(-150.0, unwrapped_center(&anchored).longitude(), epsilon = 1e-4);
    }

    // Switching projection directly mid-ease shifts the surviving path into copy 0.
    let mut switched = make();
    switched.set_projection(ViewProjection::vertical_perspective());
    let start = start_clock(&mut switched);
    switched.ease_to(&CameraOptions { center: Some(ll(0.0, 220.0)), ..Default::default() }, &linear_second());
    run_to(&mut switched, start, 0.25);
    switched.set_projection(ViewProjection::mercator());
    run_to(&mut switched, start, 0.75);
    let mid = unwrapped_center(&switched).longitude();
    assert!(-150.0 < mid && mid < -140.0, "mid: {mid}");
    run_to_end(&mut switched, start);
    assert_abs_diff_eq!(-140.0, unwrapped_center(&switched).longitude(), epsilon = 1e-6);

    // An active latitude pan spring started on the globe at 210° stays at
    // -150° after switching to walled Mercator instead of undoing the rebase.
    let mut sprung = make();
    sprung.set_projection(ViewProjection::vertical_perspective());
    limit(&mut sprung, |limits| limits.elasticity = crate::camera::CameraElasticity::default()).unwrap();
    sprung.jump_to(&CameraOptions { center: Some(ll(85.0, 210.0)), zoom: Some(6.0), ..Default::default() });
    let start = start_clock(&mut sprung);
    sprung
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 200.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    sprung.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(sprung.in_transition());
    sprung.set_projection(ViewProjection::mercator());
    run_to(&mut sprung, start, 0.1);
    assert_abs_diff_eq!(-150.0, unwrapped_center(&sprung).longitude(), epsilon = 1e-4);
    run_to_end(&mut sprung, start);
    assert_abs_diff_eq!(-150.0, unwrapped_center(&sprung).longitude(), epsilon = 1e-4);
}

/// On a bounded globe, an ease between two longitudes travels inside the bounds
/// instead of crossing the antimeridian outside them.
#[test]
fn a_bounded_globe_ease_travels_inside_its_bounds() {
    let mut transform = globe(ll(0.0, 160.0), 3.0, 0.0, 0.0);
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(-60.0, -170.0), ll(60.0, 170.0))))
        .unwrap();
    let start = start_clock(&mut transform);
    transform.ease_to(&CameraOptions { center: Some(ll(0.0, -160.0)), ..Default::default() }, &linear_second());
    run_to(&mut transform, start, 0.5);
    assert_abs_diff_eq!(0.0, unwrapped_center(&transform).longitude(), epsilon = 1e-6);
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(-160.0, unwrapped_center(&transform).longitude(), epsilon = 1e-6);
}

// Bounds across the antimeridian keep a globe center past 180 degrees, which
// the globe hands over wrapped.
#[test]
fn globe_bounds_across_the_antimeridian() {
    let mut transform = globe(ll(0.0, 150.0), 3.0, 0.0, 0.0);
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(-10.0, 120.0), ll(10.0, 240.0))))
        .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 175.0)), ..Default::default() });
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, -175.0)), ..Default::default() });
    assert_abs_diff_eq!(185.0, transform.view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);

    // A drag east across the antimeridian.
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 179.0)), ..Default::default() });
    transform.move_by(&sc(-100.0, 0.0), &AnimationOptions::default()).unwrap();
    assert!(transform.view().center(WrapMode::Unwrapped).longitude() > 180.0);
    assert!(transform.view().center(WrapMode::Unwrapped).longitude() < 240.0);
}

// Bounds across the antimeridian keep the center in their own range, past 180
// degrees: the camera reports it there, so jumping back to the reported camera
// does not move the map, on either projection.
#[test]
fn camera_round_trips_inside_bounds_across_the_antimeridian() {
    for globe in [false, true] {
        let mut transform = sized(800, 600);
        if globe {
            transform.set_projection(ViewProjection::vertical_perspective());
        }
        transform.jump_to(&CameraOptions { center: Some(ll(0.0, 180.0)), zoom: Some(5.0), ..Default::default() });
        limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(-10.0, 170.0), ll(10.0, 190.0))))
            .unwrap();
        transform.jump_to(&CameraOptions { center: Some(ll(0.0, 185.0)), ..Default::default() });
        assert_abs_diff_eq!(185.0, transform.view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
        let camera = transform.camera_options();
        transform.jump_to(&camera);
        assert_abs_diff_eq!(185.0, transform.view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
        if globe {
            transform.set_projection(ViewProjection::mercator());
            assert_abs_diff_eq!(185.0, transform.view().center(WrapMode::Unwrapped).longitude(), epsilon = 1e-9);
        }
    }
}

// The globe returns the errors Mercator does for a NaN point, immediate or
// animated, and ignores a NaN anchor.
#[test]
fn nan_screen_coordinates_are_errors_on_the_globe() {
    let mut transform = square_globe(ll(10.0, 10.0), 3.0);
    let nan = sc(f64::NAN, 0.0);
    let error = transform.screen_coordinate_to_lat_lng(&nan, WrapMode::Wrapped).unwrap_err();
    assert_eq!(error.kind(), mln_style::error::ErrorKind::InvalidArgument);
    assert!(error.message().ends_with("must not be NaN"), "{error}");
    let center = transform.view().center(WrapMode::Wrapped);
    assert!(transform.move_by(&nan, &AnimationOptions::default()).is_err());
    assert!(transform.move_by(&nan, &AnimationOptions::new(Duration::from_secs(1))).is_err());
    assert!(transform.move_by(&sc(f64::INFINITY, 0.0), &AnimationOptions::default()).is_err());
    assert_eq!(transform.view().center(WrapMode::Wrapped), center);
    // A NaN anchor is off the planet: the drag turns it around the center.
    transform.move_by_with_anchor(&sc(10.0, 0.0), Some(nan), &AnimationOptions::default()).unwrap();
    assert_ne!(transform.view().center(WrapMode::Wrapped), center);
    let center = transform.view().center(WrapMode::Wrapped);
    transform.jump_to(&CameraOptions { anchor: Some(nan), zoom: Some(2.0), ..Default::default() });
    assert_eq!(transform.view().zoom(), 2.0);
    assert_eq!(transform.view().center(WrapMode::Wrapped), center);
}

// Before its first resize a globe map moves and answers as Mercator does.
#[test]
fn unsized_globe_moves_as_mercator() {
    let mut transform = new_transform();
    transform.set_projection(ViewProjection::vertical_perspective());
    let mercator = new_transform();
    assert_eq!(
        transform.screen_coordinate_to_lat_lng(&sc(1.0, 1.0), WrapMode::Wrapped),
        mercator.screen_coordinate_to_lat_lng(&sc(1.0, 1.0), WrapMode::Wrapped),
    );
    transform.move_by(&sc(10.0, 0.0), &AnimationOptions::default()).unwrap();
    transform.jump_to(&CameraOptions { anchor: Some(sc(5.0, 5.0)), zoom: Some(2.0), ..Default::default() });
    assert_eq!(transform.view().zoom(), 2.0);
}

#[test]
fn idle_free_camera_and_resize_sync_zoom_dependent_projection() {
    let mut transform = sized(512, 512);
    transform.set_projection_resolver(ProjectionResolver::ByZoom(Arc::new(|z| {
        if z < 3.0 { ViewProjection::vertical_perspective() } else { ViewProjection::mercator() }
    })));
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(5.0), ..Default::default() });
    assert!(!transform.view().is_globe());

    // Idle free-camera placement dropping below z = 3 must switch to globe
    // immediately without requiring a running track.
    let mut free = transform.view().free_camera_options();
    free.position = Some(DVec3::new(0.5, 0.5, 0.5));
    transform.set_free_camera_options(&free);
    assert!(transform.view().zoom() < 3.0);
    assert!(transform.view().is_globe());

    // Idle resize on a Mercator map that raises zoom across the boundary must
    // switch projection immediately without requiring a running track.
    let mut transform = sized(256, 256);
    transform.set_projection_resolver(ProjectionResolver::ByZoom(Arc::new(|z| {
        if z < 0.5 { ViewProjection::mercator() } else { ViewProjection::vertical_perspective() }
    })));
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(0.0), ..Default::default() });
    assert!(!transform.view().is_globe());
    transform.resize(Size::new(256, 1024)).unwrap();
    assert!(transform.view().zoom() >= 0.5);
    assert!(transform.view().is_globe());
}

// Panning on the globe at a fixed planet size keeps `meters_per_pixel_at`
// constant across latitudes—including at the pole where public Mercator zoom
// drops below 0—and matches what the globe projection actually draws on screen.
#[test]
fn meters_per_pixel_stays_constant_when_panning_to_the_poles_on_the_globe() {
    let mut transform = square_globe(ll(0.0, 0.0), 1.2);
    let equator_mpp = transform.view().meters_per_pixel_at(&ll(0.0, 0.0));
    let expected = VerticalPerspectiveProjection::GLOBE_RADIUS_METERS / transform.view().globe_radius();
    assert_relative_eq!(expected, equator_mpp, max_relative = 1e-12);

    transform.jump_to(&CameraOptions { center: Some(ll(90.0, 15.0)), ..Default::default() });
    let view = transform.view();
    assert!(view.zoom() < 0.0);
    let pole = view.center(WrapMode::Wrapped);
    let pole_mpp = view.meters_per_pixel_at(&pole);
    assert_relative_eq!(equator_mpp, pole_mpp, max_relative = 1e-9);
    assert_relative_eq!(equator_mpp, view.camera_context().meters_per_pixel, max_relative = 1e-9);

    // Off-center queries on the full globe report the same spherical scale,
    // without Mercator's cos(lat) distortion.
    assert_relative_eq!(equator_mpp, view.meters_per_pixel_at(&ll(0.0, 15.0)), max_relative = 1e-9);

    // Cross-check against the actual rendered globe projection at the pole.
    let step_deg = 0.01;
    let p0 = view.lat_lng_to_screen_coordinate(&pole);
    let p1 = view.lat_lng_to_screen_coordinate(&ll(pole.latitude() - step_deg, pole.longitude()));
    let px_dist = (p1.x - p0.x).hypot(p1.y - p0.y);
    let ground_m = VerticalPerspectiveProjection::GLOBE_RADIUS_METERS * deg2rad(step_deg);
    assert_relative_eq!(ground_m / px_dist, pole_mpp, max_relative = 1e-5);
}

// Across a Mercator-to-globe transition at zooms both projections support,
// `meters_per_pixel_at` blends smoothly between flat Mercator and the sphere;
// at negative globe zooms during a transition it avoids clamping zoom to 0.
#[test]
fn meters_per_pixel_blends_across_the_globe_transition() {
    let view_at = |center: LatLng, zoom: f64, t: f64| {
        let mut transform = sized(512, 512);
        let projection = if t == 0.0 {
            ViewProjection::mercator()
        } else {
            ViewProjection::between(MapProjection::mercator(), MapProjection::vertical_perspective(), t).unwrap()
        };
        transform.set_projection(projection);
        transform.jump_to(&CameraOptions { center: Some(center), zoom: Some(zoom), ..Default::default() });
        transform.view().clone()
    };

    // Off-center at 60°N while centered at the equator: flat Mercator is half
    // the equator's scale, full globe is the sphere's uniform scale, and t = 0.5
    // lies strictly between them at the harmonic midpoint (linear in px/m).
    let flat = view_at(ll(0.0, 0.0), 5.0, 0.0).meters_per_pixel_at(&ll(60.0, 0.0));
    let mid = view_at(ll(0.0, 0.0), 5.0, 0.5).meters_per_pixel_at(&ll(60.0, 0.0));
    let globe = view_at(ll(0.0, 0.0), 5.0, 1.0).meters_per_pixel_at(&ll(60.0, 0.0));
    assert_relative_eq!(2.0 / (1.0 / flat + 1.0 / globe), mid, max_relative = 1e-9);
    assert!(flat < mid && mid < globe);

    // Mid-transition at a pole with negative Mercator zoom (apparent zoom 0):
    // must stay close to the full-globe scale rather than clamping zoom to 0.
    let polar_zoom = ViewProjection::vertical_perspective()
        .zoom_for_apparent(crate::camera::ApparentZoom::from_limit(0.0), 89.0)
        .as_f64();
    assert!(polar_zoom < 0.0);
    let polar_mid = view_at(ll(89.0, 0.0), polar_zoom, 0.5).meters_per_pixel_at(&ll(89.0, 0.0));
    let polar_globe = view_at(ll(89.0, 0.0), polar_zoom, 1.0).meters_per_pixel_at(&ll(89.0, 0.0));
    assert_relative_eq!(polar_globe, polar_mid, max_relative = 2e-3);
}
