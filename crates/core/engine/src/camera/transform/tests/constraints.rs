//! The camera's limits: the values it ignores or clamps, its bounds, its
//! constrain modes and its size.

use approx::{assert_abs_diff_eq, assert_ulps_eq};
use mln_style::constants::{LATITUDE_MAX, LONGITUDE_MAX};
use mln_style::geo::LatLngBounds;
use mln_style::math::deg2rad;
use rstest::rstest;

use super::*;
use crate::camera::CameraUpdateMode;
use crate::camera::constants::MAX_ZOOM;
use crate::geo::NorthOrientation;

#[rstest]
#[case::zoom(CameraOptions { zoom: Some(f64::NAN), ..Default::default() })]
#[case::zoom_with_center(CameraOptions { center: Some(LatLng::default()), zoom: Some(f64::NAN), ..Default::default() })]
#[case::bearing(CameraOptions { bearing: Some(f64::NAN), ..Default::default() })]
#[case::pitch(CameraOptions { pitch: Some(f64::NAN), ..Default::default() })]
fn nan_camera_values_change_nothing(#[case] camera: CameraOptions) {
    let mut transform = fixed_sized(1, 1);
    transform.jump_to(&CameraOptions { zoom: Some(1.0), bearing: Some(2.0), pitch: Some(45.0), ..Default::default() });
    transform.jump_to(&camera);
    assert_eq!(LatLng::default(), center(&transform), "{camera:?}");
    assert_ulps_eq!(1.0, transform.view().zoom());
    assert_ulps_eq!(deg2rad(2.0), transform.view().bearing_rad());
    assert_ulps_eq!(deg2rad(45.0), transform.view().pitch());
}

/// A jump or a flight past the maximum zoom lands on it, on a map a pixel
/// wide too, where a flight's frames have no zoom of their own.
#[test]
fn zoom_past_the_maximum_lands_on_it() {
    let mut transform = sized(1, 1);
    let max_zoom = transform.state().limits().max_zoom;
    transform.jump_to(&CameraOptions { zoom: Some(max_zoom + 0.1), ..Default::default() });
    assert_ulps_eq!(max_zoom, transform.view().zoom());

    for size in [Size::new(1, 1), Size::new(100, 100)] {
        transform.resize(size).unwrap();
        let start = start_clock(&mut transform);
        transform.fly_to(
            &CameraOptions {
                center: Some(ll(LATITUDE_MAX, LONGITUDE_MAX)),
                zoom: Some(max_zoom),
                ..Default::default()
            },
            &AnimationOptions::default(),
            false,
        );
        run_to_end(&mut transform, start);
        assert!(!transform.in_transition());
        assert!(transform.state().is_valid());
        assert_ulps_eq!(max_zoom, transform.view().zoom());
    }
}

#[rstest]
#[case::above_maximum(0.0, 60.0, 70.0, 60.0)]
#[case::at_maximum(0.0, 70.0, 70.0, 70.0)]
#[case::lowered_maximum(0.0, 45.0, 60.0, 45.0)]
#[case::at_minimum(0.0, 45.0, 0.0, 0.0)]
#[case::negative_minimum(-10.0, 45.0, -10.0, 0.0)]
#[case::raised_minimum(15.0, 45.0, 0.0, 15.0)]
#[case::locked_pitch(45.0, 45.0, 0.0, 45.0)]
fn pitch_lands_within_its_limits(#[case] min: f64, #[case] max: f64, #[case] requested: f64, #[case] expected: f64) {
    let mut transform = sized(1, 1);
    limit(&mut transform, |limits| {
        limits.min_pitch = min;
        limits.max_pitch = crate::camera::PitchLimit::Fixed(max);
    })
    .unwrap();
    transform.jump_to(&CameraOptions { pitch: Some(requested), ..Default::default() });
    assert_ulps_eq!(deg2rad(expected), transform.view().pitch());
}

#[test]
fn crossed_pitch_limits_are_refused() {
    let mut transform = sized(1, 1);
    limit(&mut transform, |limits| limits.min_pitch = 45.0).unwrap();
    assert!(limit(&mut transform, |limits| limits.max_pitch = crate::camera::PitchLimit::Fixed(10.0)).is_err());
    limit(&mut transform, |limits| limits.max_pitch = crate::camera::PitchLimit::Fixed(45.0)).unwrap();
    assert!(limit(&mut transform, |limits| limits.min_pitch = 60.0).is_err());
    assert_ulps_eq!(45.0, transform.state().limits().min_pitch);
    assert_ulps_eq!(45.0, transform.state().limits().max_pitch.max());
}

/// Padding and a resize leave the pitch at its minimum: padding that moves
/// the center down the view doesn't raise it.
#[test]
fn padding_keeps_the_minimum_pitch() {
    for (size, min_pitch) in [(1, 0.0), (64, 0.0), (64, 15.0)] {
        let mut transform = sized(size, size);
        limit(&mut transform, |limits| limits.min_pitch = min_pitch).unwrap();
        transform.jump_to(&CameraOptions {
            center: Some(ll(40.7128, -74.006)),
            zoom: Some(9.5),
            pitch: Some(min_pitch),
            ..Default::default()
        });
        for top in [28.0, 24.0] {
            let padding = insets(f64::from(size) * top, 392.0, 0.0, 0.0);
            transform.set_padding(&padding, PaddingKeep::Center);
            assert_ulps_eq!(deg2rad(min_pitch), transform.view().pitch());
        }
        transform.resize(Size::new(800, 600)).unwrap();
        assert_ulps_eq!(deg2rad(min_pitch), transform.view().pitch());
    }
}

/// Both constrain modes stop the center at the world's top and bottom edges,
/// keeping the center's longitude at each edge without wrapping `+180°` to
/// `-180°`.
#[test]
fn the_center_stops_at_the_worlds_edges() {
    for mode in [ConstrainMode::HeightOnly, ConstrainMode::WidthAndHeight] {
        let mut transform = Transform::new(mode);
        transform.resize(Size::new(2, 2)).unwrap();
        for (requested, latitude, longitude) in [
            (LatLngBounds::world().southwest(), -LATITUDE_MAX, -LONGITUDE_MAX),
            (LatLngBounds::world().northeast(), LATITUDE_MAX, LONGITUDE_MAX),
        ] {
            transform.jump_to(&CameraOptions { center: Some(requested), zoom: Some(MAX_ZOOM), ..Default::default() });
            assert_abs_diff_eq!(latitude, center(&transform).latitude(), epsilon = 1e-7);
            assert_abs_diff_eq!(longitude, unwrapped_center(&transform).longitude(), epsilon = 1e-6);
        }
    }
}

/// Under `WidthAndHeight`, flat jumps, pans, and eases past the east edge stop
/// on the east wall rather than wrapping to the west wall; enabling the mode
/// from another world copy keeps the visible meridian.
#[test]
fn width_and_height_stops_at_the_east_wall_without_wrapping() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.constrain_mode = ConstrainMode::WidthAndHeight).unwrap();
    // At zoom 2 (world_size = 2048) with a 512 px viewport, the east wall is at +135°.
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 200.0)), zoom: Some(2.0), ..Default::default() });
    assert_abs_diff_eq!(135.0, unwrapped_center(&transform).longitude(), epsilon = 1e-6);

    // Dragging eastward against the east wall stays on the east wall.
    transform.move_by(&sc(-400.0, 0.0), &AnimationOptions::default()).unwrap();
    assert_abs_diff_eq!(135.0, unwrapped_center(&transform).longitude(), epsilon = 1e-6);

    // Easing eastward past 180° stays on the east wall throughout and at the end.
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 10.0)), zoom: Some(2.0), ..Default::default() });
    let start = start_clock(&mut transform);
    transform.ease_to(&CameraOptions { center: Some(ll(0.0, 200.0)), ..Default::default() }, &linear_second());
    for frac in [0.25, 0.5, 0.9, 1.0] {
        run_to(&mut transform, start, frac);
        assert!(unwrapped_center(&transform).longitude() > 0.0, "frac {frac}");
    }
    assert_abs_diff_eq!(135.0, unwrapped_center(&transform).longitude(), epsilon = 1e-6);

    // Entering `WidthAndHeight` from another world copy keeps the visible meridian.
    let mut from_copy = sized(512, 512);
    from_copy.jump_to(&CameraOptions { center: Some(ll(0.0, 370.0)), zoom: Some(2.0), ..Default::default() });
    limit(&mut from_copy, |limits| limits.constrain_mode = ConstrainMode::WidthAndHeight).unwrap();
    assert_abs_diff_eq!(10.0, unwrapped_center(&from_copy).longitude(), epsilon = 1e-6);
}

/// A jump below a fractional minimum zoom lands on it, and the free camera
/// stands over the center it asked for.
#[test]
fn a_jump_below_a_fractional_minimum_zoom_keeps_its_center() {
    let mercator_y =
        0.5 - (std::f64::consts::FRAC_PI_4 + deg2rad(10.0) / 2.0).tan().ln() / (2.0 * std::f64::consts::PI);
    for min_zoom in [1.525_373_023_184_723, 1.55, 3.1, 6.2] {
        let mut transform = sized(512, 512);
        limit(&mut transform, |limits| limits.min_zoom = min_zoom).unwrap();
        transform.jump_to(&CameraOptions {
            center: Some(ll(0.0, 0.0)),
            zoom: Some(min_zoom + 2.0),
            ..Default::default()
        });
        transform.jump_to(&CameraOptions { center: Some(ll(10.0, 20.0)), zoom: Some(0.0), ..Default::default() });
        assert!(transform.state().is_valid());
        assert_ulps_eq!(min_zoom, transform.view().zoom());
        let position = transform.view().free_camera_options().position.unwrap();
        assert_abs_diff_eq!(200.0 / 360.0, position[0], epsilon = 1e-12);
        assert_abs_diff_eq!(mercator_y, position[1], epsilon = 1e-12);
    }
}

#[test]
fn bounds_are_refused_when_empty_and_hold_a_single_location() {
    let san_francisco = ll(37.7749, -122.4194);
    let mut transform = sized(1000, 1000);
    transform.jump_to(&CameraOptions { center: Some(san_francisco), zoom: Some(MAX_ZOOM), ..Default::default() });
    assert_eq!(None, transform.state().limits().bounds);
    assert!(limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::empty())).is_err());
    assert_eq!(None, transform.state().limits().bounds);

    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::singleton(san_francisco))).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), ..Default::default() });
    assert_ulps_eq!(san_francisco.latitude(), center(&transform).latitude());
    assert_ulps_eq!(san_francisco.longitude(), center(&transform).longitude());
}

#[test]
fn infinite_bounds_lift_the_bounds() {
    let mut transform = sized(1000, 1000);
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0)))).unwrap();
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::infinite())).unwrap();
    assert_eq!(None, transform.state().limits().bounds);
}

/// Bounds keep the center inside them, from wherever a jump asks for it, on
/// either side of the antimeridian and across it: each case jumps to the
/// first location of its bounds, then to the requested one. Bounds narrower
/// than a full turn take a longitude in whichever copy, a whole turn east or
/// west, is nearest them, so one inside them stays and one outside goes to
/// the nearer edge; bounds a full turn wide keep the center in one world
/// copy.
#[test]
fn bounds_keep_the_center_inside() {
    let san_francisco = ll(37.7749, -122.4194);
    let cases = [
        // The southern half of the world.
        ((ll(-90.0, -180.0), ll(0.0, 180.0)), ll(-45.0, 0.0), san_francisco, (0.0, -122.4194)),
        ((ll(-90.0, -180.0), ll(0.0, 180.0)), ll(-45.0, 0.0), ll(0.0, -200.0), (0.0, -180.0)),
        ((ll(-90.0, -180.0), ll(0.0, 180.0)), ll(-45.0, 0.0), ll(0.0, 200.0), (0.0, -180.0)),
        // The eastern half.
        ((ll(-90.0, 0.0), ll(90.0, 180.0)), ll(0.0, 90.0), san_francisco, (37.7749, -180.0)),
        // The south-eastern quarter.
        ((ll(-90.0, 0.0), ll(0.0, 180.0)), ll(-45.0, 90.0), san_francisco, (0.0, -180.0)),
        // North, across the antimeridian from 120 E to 120 W.
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(45.0, 150.0), (45.0, 150.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(0.0, 140.0), (0.0, 140.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(-45.0, 150.0), (0.0, 150.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(45.0, 181.0), (45.0, -179.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(45.0, 250.0), (45.0, -120.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(45.0, 119.0), (45.0, 120.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(45.0, 241.0), (45.0, -120.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(45.0, -150.0), (45.0, -150.0)),
        ((ll(0.0, 120.0), ll(90.0, 240.0)), ll(45.0, 150.0), ll(45.0, -10.0), (45.0, -120.0)),
        // South, across the antimeridian from 120 E to 120 W, west of it.
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(-45.0, -150.0), (-45.0, -150.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(0.0, -160.0), (0.0, -160.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(45.0, -150.0), (0.0, -150.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(-45.0, -181.0), (-45.0, 179.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(-45.0, -250.0), (-45.0, 120.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(-45.0, -119.0), (-45.0, -120.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(-45.0, -241.0), (-45.0, 120.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(-45.0, 150.0), (-45.0, 150.0)),
        ((ll(-90.0, -240.0), ll(0.0, -120.0)), ll(-45.0, -150.0), ll(-45.0, 10.0), (-45.0, 120.0)),
    ];
    for ((southwest, northeast), start, requested, (latitude, longitude)) in cases {
        let mut transform = sized(1000, 1000);
        transform.jump_to(&CameraOptions { zoom: Some(MAX_ZOOM), ..Default::default() });
        limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(southwest, northeast))).unwrap();
        transform.jump_to(&CameraOptions { center: Some(start), ..Default::default() });
        transform.jump_to(&CameraOptions { center: Some(requested), ..Default::default() });
        let case = format!("{requested:?} in {southwest:?} to {northeast:?}");
        assert_abs_diff_eq!(latitude, center(&transform).latitude(), epsilon = 1e-8);
        assert!((longitude - center(&transform).longitude()).abs() < 1e-8, "{case}: {:?}", center(&transform));
    }
}

/// A wrapped center, as the map reports it, inside bounds across the
/// antimeridian stays where it was asked for, whether the bounds hold the
/// center or the whole screen: a jump lands on it, an ease heads straight
/// for it, and a flight stays inside the bounds on its way there.
#[rstest]
#[case::constrain_center(ConstrainMode::HeightOnly)]
#[case::constrain_screen(ConstrainMode::Screen)]
fn a_wrapped_center_inside_bounds_across_the_antimeridian_stays(#[case] mode: ConstrainMode) {
    let bounds = LatLngBounds::hull(ll(-40.0, 170.0), ll(40.0, 210.0));
    let target = CameraOptions { center: Some(ll(0.0, -165.0)), zoom: Some(4.0), ..Default::default() };
    let start = || {
        let mut transform = sized(512, 512);
        limit(&mut transform, |limits| {
            limits.constrain_mode = mode;
            limits.bounds = Some(bounds);
        })
        .unwrap();
        transform.jump_to(&CameraOptions { center: Some(ll(0.0, 185.0)), zoom: Some(4.0), ..Default::default() });
        transform
    };

    let mut jumped = start();
    jumped.jump_to(&target);
    assert_abs_diff_eq!(195.0, unwrapped_center(&jumped).longitude(), epsilon = 1e-9);

    let mut eased = start();
    let clock = start_clock(&mut eased);
    eased.ease_to(&target, &linear_second());
    for eighth in 0..=8 {
        let k = f64::from(eighth) / 8.0;
        run_to(&mut eased, clock, k);
        let longitude = unwrapped_center(&eased).longitude();
        assert_abs_diff_eq!(185.0 + 10.0 * k, longitude, epsilon = 1e-3);
    }

    let mut flown = start();
    let clock = start_clock(&mut flown);
    flown.fly_to(&target, &AnimationOptions::new(Duration::from_secs(1)), false);
    for eighth in 0..=8 {
        run_to(&mut flown, clock, f64::from(eighth) / 8.0);
        let longitude = unwrapped_center(&flown).longitude();
        assert!((170.0..=210.0).contains(&longitude), "{mode:?} flight at {eighth}/8: {longitude}");
    }
    assert_abs_diff_eq!(195.0, unwrapped_center(&flown).longitude(), epsilon = 1e-9);
}

/// A pan, immediate or animated, can't take the center past the edge of the
/// bounds it stands on.
#[test]
fn a_pan_at_the_edge_of_the_bounds_stays_there() {
    let mut transform = sized(1000, 1000);
    transform.jump_to(&CameraOptions { zoom: Some(MAX_ZOOM), ..Default::default() });
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(0.0, 120.0), ll(90.0, 240.0)))).unwrap();
    for (edge, offset, longitude) in [(119.0, -500.0, 120.0), (241.0, 500.0, -120.0)] {
        transform.jump_to(&CameraOptions { center: Some(ll(45.0, edge)), ..Default::default() });
        transform.move_by(&sc(offset, 0.0), &AnimationOptions::default()).unwrap();
        assert_abs_diff_eq!(longitude, center(&transform).longitude(), epsilon = 1e-4);

        transform.jump_to(&CameraOptions { center: Some(ll(45.0, edge)), ..Default::default() });
        let start = start_clock(&mut transform);
        transform.move_by(&sc(offset, offset), &AnimationOptions::new(Duration::from_secs(1))).unwrap();
        for quarter in 0..=4 {
            run_to(&mut transform, start, f64::from(quarter) / 4.0);
            assert_abs_diff_eq!(longitude, center(&transform).longitude(), epsilon = 1e-4);
        }
    }
}

/// With the screen constrained to bounds, the zoom can't go below the one at
/// which the bounds fill the view, wherever the center is; the width decides
/// on a square view and the height on a tall one. Without the screen mode or
/// bounds there is no such floor.
#[test]
fn screen_bounds_set_a_floor_under_the_zoom() {
    let mut transform = sized(500, 500);
    assert_eq!(None, transform.state().domain().screen_floor());
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0)))).unwrap();
    assert_eq!(None, transform.state().domain().screen_floor());
    limit(&mut transform, |limits| limits.constrain_mode = ConstrainMode::Screen).unwrap();
    for (size, floor) in [(Size::new(500, 500), 2.81378), (Size::new(500, 1000), 3.65750)] {
        transform.resize(size).unwrap();
        let min_zoom = transform.state().domain().screen_floor().unwrap();
        assert_abs_diff_eq!(min_zoom, floor, epsilon = 1e-4);
        for center in [ll(56.0, 11.0), ll(45.0, -5.0)] {
            transform.ease_to(
                &CameraOptions { center: Some(center), zoom: Some(1.0), ..Default::default() },
                &AnimationOptions::default(),
            );
            assert_abs_diff_eq!(transform.view().zoom(), min_zoom, epsilon = 1e-9);
        }
    }
}

/// With the screen constrained to bounds, a center that would show past
/// them moves in until the view's edge meets theirs, beside an anchor too.
#[rstest]
#[case::west(ll(56.0, -65.0), None, (56.0, 0.98632))]
#[case::west_with_anchor(ll(56.0, -65.0), Some(sc(250.0, 250.0)), (56.0, 0.98632))]
#[case::north(ll(80.0, 11.0), None, (65.88603, 11.0))]
#[case::east(ll(56.0, 50.0), None, (56.0, 29.01367))]
#[case::south(ll(30.0, 11.0), None, (47.89217, 11.0))]
fn screen_bounds_keep_the_view_inside_them(
    #[case] requested: LatLng,
    #[case] anchor: Option<ScreenCoordinate>,
    #[case] expected: (f64, f64),
) {
    let (latitude, longitude) = expected;
    let mut transform = sized(500, 500);
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0)))).unwrap();
    limit(&mut transform, |limits| limits.constrain_mode = ConstrainMode::Screen).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(56.0, 11.0)), zoom: Some(4.0), ..Default::default() });
    transform.ease_to(
        &CameraOptions { center: Some(requested), anchor, zoom: Some(4.0), ..Default::default() },
        &AnimationOptions::default(),
    );
    let at = center(&transform);
    assert!(
        (latitude - at.latitude()).abs() < 1e-4 && (longitude - at.longitude()).abs() < 1e-4,
        "{requested:?} around {anchor:?}: {at:?}"
    );
}

#[test]
fn an_anchor_cannot_pull_the_view_past_screen_bounds() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.constrain_mode = ConstrainMode::Screen;
        limits.bounds = Some(LatLngBounds::hull(ll(-80.0, -90.0), ll(80.0, 90.0)));
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 45.0)), zoom: Some(2.0), ..Default::default() });
    transform.jump_to(&CameraOptions { anchor: Some(sc(0.0, 256.0)), zoom: Some(1.0), ..Default::default() });
    assert_abs_diff_eq!(0.0, center(&transform).longitude(), epsilon = 1e-9);
}

/// An empty size is refused; a new size reports one camera change, the same
/// size none.
#[test]
fn a_resize_refuses_an_empty_size_and_reports_a_change_once() {
    let changes = |transform: &mut Transform| take_changes(transform).len();
    let mut transform = new_transform();
    assert!(!transform.state().is_valid());
    for size in [Size::default(), Size::new(0, 65535), Size::new(65535, 0)] {
        assert!(transform.resize(size).is_err(), "{size:?}");
    }
    assert_eq!(0, changes(&mut transform));
    transform.resize(Size::new(65535, 65535)).unwrap();
    assert!(transform.state().is_valid());
    assert_eq!(2, changes(&mut transform));
    transform.resize(Size::new(65535, 65535)).unwrap();
    assert_eq!(0, changes(&mut transform));
}

/// A resize while the screen is constrained to bounds stops the transition
/// and constrains the camera to the new size at once: the whole view shows
/// the inside of the bounds.
#[test]
fn a_resize_under_screen_bounds_stops_the_transition() {
    let mut transform = sized(1000, 500);
    transform.jump_to(&CameraOptions { zoom: Some(7.0), ..Default::default() });
    limit(&mut transform, |limits| limits.bounds = Some(LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0)))).unwrap();
    limit(&mut transform, |limits| limits.constrain_mode = ConstrainMode::Screen).unwrap();
    let start = start_clock(&mut transform);
    transform.ease_to(
        &CameraOptions { center: Some(ll(56.0, 11.0)), zoom: Some(1.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(1)),
    );
    run_to(&mut transform, start, 0.25);
    assert!(transform.in_transition());

    transform.resize(Size::new(500, 1000)).unwrap();
    assert!(!transform.in_transition());
    assert_abs_diff_eq!(center(&transform).longitude(), 8.22103, epsilon = 1e-4);
    assert_abs_diff_eq!(center(&transform).latitude(), 46.6905, epsilon = 1e-4);
    for corner in [sc(0.0, 0.0), sc(500.0, 0.0), sc(0.0, 1000.0), sc(500.0, 1000.0)] {
        let at = transform.screen_coordinate_to_lat_lng(&corner, WrapMode::Wrapped).unwrap();
        let inside = (40.0 - 1e-6..=70.0 + 1e-6).contains(&at.latitude())
            && (-10.0 - 1e-6..=40.0 + 1e-6).contains(&at.longitude());
        assert!(inside, "{corner:?} shows {at:?}");
    }
}

/// Dynamic pitch ceiling scales with apparent zoom on both Mercator and globe
/// projections, and zooming out while pitched pulls pitch down smoothly along
/// the curve.
#[test]
fn dynamic_pitch_curve_clamps_by_apparent_zoom() {
    let mut transform = sized(512, 512);
    // Orbital zoom clamps pitch to 0°, street zoom allows 60°, mid-zoom sits
    // strictly in between.
    transform.jump_to(&CameraOptions { zoom: Some(2.0), pitch: Some(50.0), ..Default::default() });
    assert_abs_diff_eq!(pitch_degrees(&transform), 0.0, epsilon = 1e-9);

    transform.jump_to(&CameraOptions { zoom: Some(16.0), pitch: Some(60.0), ..Default::default() });
    assert_abs_diff_eq!(pitch_degrees(&transform), 60.0, epsilon = 1e-9);

    // Zooming out from street zoom clamps pitch down to the ceiling at z=10.
    let expected_z10 = crate::camera::PitchLimit::DEFAULT.at(10.0);
    assert!(expected_z10 > 10.0 && expected_z10 < 55.0);
    transform.jump_to(&CameraOptions { zoom: Some(10.0), ..Default::default() });
    assert_abs_diff_eq!(pitch_degrees(&transform), expected_z10, epsilon = 1e-6);

    // On the globe, apparent zoom is equator-normalized: at lat 60°, raw zoom
    // 9.0 has apparent zoom 10.0 (+1.0 adjustment), so it gets the same pitch
    // ceiling as zoom 10.0 at the equator.
    transform.set_projection(ViewProjection::vertical_perspective());
    transform.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(9.0),
        pitch: Some(60.0),
        ..Default::default()
    });
    let expected_globe = crate::camera::PitchLimit::DEFAULT.at(ViewProjection::vertical_perspective()
        .apparent_zoom(crate::camera::MercatorZoom::from_public(9.0), 60.0)
        .as_f64());
    assert_abs_diff_eq!(pitch_degrees(&transform), expected_globe, epsilon = 1e-6);
}

/// A cross-continent flight between two pitched, rotated street views dips its
/// pitch and locks bearing to north at the low-zoom apex and restores both on
/// descent.
#[test]
fn fly_to_dips_pitch_at_low_zoom_apex_and_restores_on_descent() {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions {
        center: Some(ll(37.7749, -122.4194)),
        zoom: Some(16.0),
        bearing: Some(45.0),
        pitch: Some(55.0),
        ..Default::default()
    });
    assert_abs_diff_eq!(pitch_degrees(&transform), 55.0, epsilon = 1e-9);
    assert_abs_diff_eq!(bearing_degrees(&transform), 45.0, epsilon = 1e-9);

    let start = start_clock(&mut transform);
    // Omit pitch and bearing so the destination inherits both while the arc
    // climbs out to orbital zoom across the country.
    transform.fly_to(
        &CameraOptions { center: Some(ll(40.7128, -74.0060)), zoom: Some(16.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(2)),
        false,
    );

    let mut min_pitch_seen = f64::INFINITY;
    let mut min_zoom_seen = f64::INFINITY;
    let mut saw_apex_locked = false;
    let mut saw_ascent_blend = false;
    let mut saw_descent_blend = false;
    let mut prev_bearing = bearing_degrees(&transform);
    let mut max_bearing_step = 0.0f64;
    for step in 1..120 {
        let elapsed = f64::from(step) / 60.0;
        run_to(&mut transform, start, elapsed);
        let z = transform.view().zoom();
        let p = pitch_degrees(&transform);
        let b = bearing_degrees(&transform);
        let ceiling = crate::camera::PitchLimit::DEFAULT.at(z);
        assert!(p <= ceiling + 1e-6, "step {step} (z={z}): pitch {p} exceeded ceiling {ceiling}");
        if z < crate::camera::BearingLimit::DEFAULT_LOCKED_BELOW_ZOOM {
            assert_abs_diff_eq!(b, 0.0, epsilon = 1e-6);
            saw_apex_locked = true;
        } else if b > 1.0 && b < 44.0 {
            if saw_apex_locked {
                saw_descent_blend = true;
            } else {
                saw_ascent_blend = true;
            }
        }
        max_bearing_step = max_bearing_step.max((b - prev_bearing).abs());
        prev_bearing = b;
        min_pitch_seen = min_pitch_seen.min(p);
        min_zoom_seen = min_zoom_seen.min(z);
    }
    assert!(min_zoom_seen < 6.0, "flight should climb to low zoom, got {min_zoom_seen}");
    assert!(min_pitch_seen < 10.0, "pitch should dip at apex, got {min_pitch_seen}");
    assert!(saw_apex_locked, "flight apex should cross below bearing lock threshold");
    assert!(saw_ascent_blend && saw_descent_blend, "flight should blend bearing smoothly on both sides of z=5.5");
    assert!(
        max_bearing_step < 25.0,
        "bearing should ease smoothly across z=5.5 instead of jumping, max step={max_bearing_step}"
    );

    run_to(&mut transform, start, 2.0);
    assert_abs_diff_eq!(transform.view().zoom(), 16.0, epsilon = 1e-6);
    assert_abs_diff_eq!(pitch_degrees(&transform), 55.0, epsilon = 1e-6);
    assert_abs_diff_eq!(bearing_degrees(&transform), 45.0, epsilon = 1e-6);

    // A straight flight staying above z=5.5 throughout (5.6 -> 6.2 at 45°)
    // must keep 45° on every frame with no band dip.
    let stay_start = start_clock(&mut transform);
    transform.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(5.6),
        bearing: Some(45.0),
        ..Default::default()
    });
    transform.fly_to(
        &CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(6.2), bearing: Some(45.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(1)),
        false,
    );
    for step in 1..=10 {
        run_to(&mut transform, stay_start, f64::from(step) * 0.1);
        assert_abs_diff_eq!(bearing_degrees(&transform), 45.0, epsilon = 1e-6);
    }

    // Even if a concurrent bearing-only ease takes `BEARING` from an active
    // flight, frames at an apex below the lock threshold still lock bearing.
    transform.jump_to(&CameraOptions {
        center: Some(ll(37.7749, -121.0)),
        zoom: Some(16.0),
        bearing: Some(45.0),
        ..Default::default()
    });
    let start2 = start_clock(&mut transform);
    transform.fly_to(
        &CameraOptions { center: Some(ll(37.7749, -122.4194)), zoom: Some(16.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(2)),
        false,
    );
    transform.ease_to(
        &CameraOptions { bearing: Some(30.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(2)),
    );
    for step in 1..20 {
        run_to(&mut transform, start2, f64::from(step) * 0.1);
        if transform.view().zoom() < crate::camera::BearingLimit::DEFAULT_LOCKED_BELOW_ZOOM {
            assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);
        }
    }
    run_to(&mut transform, start2, 2.0);
    assert_abs_diff_eq!(bearing_degrees(&transform), 30.0, epsilon = 1e-6);
}

/// Bearing locks below `min_zoom` on commands, eases smoothly back to the
/// locked bearing when interactive zoom crosses below `min_zoom`, and applies
/// hysteresis before unlocking interactive rotation again.
#[test]
fn bearing_limit_locks_eases_back_and_applies_hysteresis() {
    use crate::camera::{BearingLimit, CameraDelta, GesturePhase};

    let mut transform = sized(512, 512);
    // Command below default min_zoom (5.5) clamps bearing to 0°.
    transform.jump_to(&CameraOptions { zoom: Some(4.0), bearing: Some(45.0), ..Default::default() });
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-9);

    // Command above min_zoom allows free bearing.
    transform.jump_to(&CameraOptions { zoom: Some(7.0), bearing: Some(45.0), ..Default::default() });
    assert_abs_diff_eq!(bearing_degrees(&transform), 45.0, epsilon = 1e-9);

    // Interactive zoom-out below 5.5 triggers a smooth return ease toward 0°
    // instead of snapping instantaneously.
    let start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(-2.0)), // z 7.0 -> 5.0
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert_abs_diff_eq!(transform.view().zoom(), 5.0, epsilon = 1e-6);
    // Mid-ease (at 250ms of ~600ms): bearing is moving toward 0° but not snapped yet.
    run_to(&mut transform, start, 0.25);
    let mid_bearing = bearing_degrees(&transform);
    assert!(mid_bearing > 1.0 && mid_bearing < 44.0, "expected smooth return ease, got {mid_bearing}");
    run_to(&mut transform, start, 0.7);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);

    // With a hard lock and no resistance, the turn is either blocked or
    // applied in full. Zooming to 5.6 (above 5.5, below 5.5 + 0.25) keeps it locked.
    limit(&mut transform, |limits| {
        limits.elasticity = crate::camera::CameraElasticity::NONE;
    })
    .unwrap();
    transform.set_detents(CameraDetents::NONE).unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(0.6)), // z 5.0 -> 5.6
            bearing: Some(30.0),
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);

    // Zooming past the hysteresis band (5.6 -> 6.0 > 5.75) unlocks rotation.
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(0.4)), // z 5.6 -> 6.0
            bearing: Some(30.0),
            phase: GesturePhase::End,
            ..Default::default()
        })
        .unwrap();
    assert_abs_diff_eq!(bearing_degrees(&transform), 30.0, epsilon = 1e-6);

    // Always-locked bearing holds at every zoom level.
    limit(&mut transform, |limits| limits.bearing = BearingLimit::Locked { bearing: 90.0 }).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(15.0), bearing: Some(15.0), ..Default::default() });
    assert_abs_diff_eq!(bearing_degrees(&transform), 90.0, epsilon = 1e-9);

    // Absolute gesture updates follow the same return-ease and hysteresis rules.
    limit(&mut transform, |limits| limits.bearing = BearingLimit::DEFAULT).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(7.0), bearing: Some(45.0), ..Default::default() });
    let g_start = start_clock(&mut transform);
    transform.update_camera(&crate::camera::CameraUpdate {
        mode: CameraUpdateMode::Jump,
        camera: CameraOptions { zoom: Some(5.0), ..Default::default() },
        phase: GesturePhase::Update,
        ..Default::default()
    });
    run_to(&mut transform, g_start, 0.7);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);
    // Rotation in the hysteresis band (5.6 < 5.75) is ignored on absolute gestures too.
    transform.update_camera(&crate::camera::CameraUpdate {
        mode: CameraUpdateMode::Jump,
        camera: CameraOptions { zoom: Some(5.6), bearing: Some(25.0), ..Default::default() },
        phase: GesturePhase::End,
        ..Default::default()
    });
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);

    // Installing a bearing limit while an earlier bearing ease is already in
    // flight at low zoom keeps the composed frames locked to north.
    limit(&mut transform, |limits| limits.bearing = BearingLimit::Free).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(5.0), bearing: Some(0.0), ..Default::default() });
    let s10_start = start_clock(&mut transform);
    transform.ease_to(
        &CameraOptions { bearing: Some(45.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(1)),
    );
    limit(&mut transform, |limits| limits.bearing = BearingLimit::DEFAULT).unwrap();
    run_to(&mut transform, s10_start, 0.5);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);
    run_to(&mut transform, s10_start, 1.0);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);
}

/// A zoom momentum glide crossing below the bearing-lock threshold while an
/// earlier bearing ease is running starts the return ease safely after all
/// momentum write-backs complete, without corrupting transition indices.
#[test]
fn zoom_glide_crossing_bearing_lock_with_concurrent_bearing_ease_completes_cleanly() {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions { zoom: Some(6.0), bearing: Some(40.0), ..Default::default() });
    let start = start_clock(&mut transform);
    // Earlier bearing ease sits at index 0.
    transform.ease_to(
        &CameraOptions { bearing: Some(80.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(2)),
    );
    // Zoom-out momentum glide sits at index 1 and crosses below 5.5.
    let mut momentum = MomentumPlan::default();
    momentum.zoom.glide = Some(MomentumGlide {
        velocity: -6.0,
        decay: MomentumDecay {
            model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 0.05 },
            max_distance: 3.0,
            ..MomentumDecay::DEFAULT
        },
    });
    transform.start_momentum(&momentum, &AnimationOptions::default());

    for step in 1..=20 {
        run_to(&mut transform, start, f64::from(step) * 0.1);
    }
    assert!(transform.view().zoom() < 5.5, "zoom glide should cross below 5.5, got {}", transform.view().zoom());
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);
}

/// On the globe, `GlobePanMode::Trackball` turns the bearing only when
/// `BearingLimit` allows free bearing at the current apparent zoom; otherwise
/// it falls back to `Turntable`.
#[test]
fn globe_trackball_respects_bearing_limit() {
    use crate::camera::{BearingLimit, GlobePanMode};

    let drag_globe = |bearing_limit: BearingLimit| {
        let mut transform = sized(512, 512);
        transform.set_projection(ViewProjection::vertical_perspective());
        limit(&mut transform, |limits| {
            limits.globe_pan_mode = GlobePanMode::Trackball;
            limits.bearing = bearing_limit;
        })
        .unwrap();
        transform.jump_to(&CameraOptions { center: Some(ll(40.0, 0.0)), zoom: Some(1.5), ..Default::default() });
        transform.move_by_with_anchor(&sc(60.0, 40.0), Some(sc(300.0, 220.0)), &AnimationOptions::default()).unwrap();
        bearing_degrees(&transform)
    };

    assert_abs_diff_eq!(drag_globe(BearingLimit::DEFAULT), 0.0, epsilon = 1e-9);
    assert!(drag_globe(BearingLimit::Free).abs() > 0.5, "trackball should turn bearing when bearing is free");
}

/// `set_free_camera_options` enforces the dynamic pitch ceiling and bearing
/// limit at the landed zoom.
#[test]
fn free_camera_enforces_dynamic_pitch_and_bearing_limits() {
    use glam::{DQuat, DVec3, dvec3};

    let mut transform = sized(512, 512);
    // High altitude (low zoom ~ 1.0) with 45° pitch and 30° bearing requested.
    let orientation =
        DQuat::from_axis_angle(DVec3::Z, deg2rad(-30.0)) * DQuat::from_axis_angle(DVec3::X, deg2rad(45.0));
    transform.set_free_camera_options(&crate::camera::FreeCameraOptions {
        position: Some(dvec3(0.5, 0.5, 0.5)),
        orientation: Some(orientation),
    });
    assert!(transform.view().zoom() < 3.0);
    assert_abs_diff_eq!(pitch_degrees(&transform), 0.0, epsilon = 1e-6);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);
}

/// An animated absolute gesture zooming across the bearing-lock threshold with
/// bearing omitted starts the smooth 300 ms return ease on crossing instead of
/// snapping north on the first frame below the threshold.
#[test]
fn animated_gesture_crossing_bearing_lock_eases_back_instead_of_snapping() {
    use crate::camera::{CameraUpdate, GesturePhase};

    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions { zoom: Some(7.0), bearing: Some(45.0), ..Default::default() });

    let start = start_clock(&mut transform);
    transform.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { zoom: Some(5.0), ..Default::default() },
        animation: AnimationOptions {
            duration: Some(Duration::from_millis(400)),
            easing: Some(UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        },
        phase: GesturePhase::Begin,
    });

    // At 320 ms (80% of 400 ms linear ease), zoom is 5.4 (< 5.5): bearing has
    // NOT snapped to 0° on the crossing frame, and the return ease has started.
    run_to(&mut transform, start, 0.32);
    assert!(transform.view().zoom() < 5.5, "expected zoom < 5.5, got {}", transform.view().zoom());
    assert_abs_diff_eq!(bearing_degrees(&transform), 45.0, epsilon = 1e-6);

    // 250 ms later (at 570 ms), the return ease is partway toward 0°.
    run_to(&mut transform, start, 0.57);
    let mid = bearing_degrees(&transform);
    assert!(mid > 1.0 && mid < 44.0, "expected smooth bearing return, got {mid}");

    // After the ~600 ms return ease completes (at 950 ms), bearing rests at 0°.
    run_to(&mut transform, start, 0.95);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-6);
}

/// On the globe, an absolute gesture panning from high latitude to the equator
/// with zoom omitted preserves apparent size by adjusting zoom upward; its
/// bearing filter and timed ease/flight target clamping both evaluate against
/// that resolved target zoom and latitude.
#[rstest]
#[case::jump(CameraUpdateMode::Jump)]
#[case::ease(CameraUpdateMode::Ease)]
#[case::flight(CameraUpdateMode::Fly)]
fn absolute_globe_gesture_evaluates_bearing_lock_at_resolved_target_zoom(#[case] mode: CameraUpdateMode) {
    use crate::camera::{CameraUpdate, GesturePhase};

    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    // At 60° latitude, z=5.2 has apparent zoom 6.2 (> 5.5). Panning to the
    // equator with zoom omitted adjusts target zoom to 6.2, so 45° bearing
    // stays legal on Jump, timed Ease, and Fly alike.
    transform.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(5.2),
        bearing: Some(0.0),
        ..Default::default()
    });
    let start = start_clock(&mut transform);
    transform.update_camera(&CameraUpdate {
        mode,
        camera: CameraOptions { center: Some(ll(0.0, 0.0)), bearing: Some(45.0), ..Default::default() },
        animation: AnimationOptions::new(Duration::from_millis(400)),
        phase: GesturePhase::Update,
    });
    run_to(&mut transform, start, 0.5);
    assert_abs_diff_eq!(transform.view().zoom(), 6.2, epsilon = 1e-2);
    assert_abs_diff_eq!(bearing_degrees(&transform), 45.0, epsilon = 1e-6);
}

/// A flight whose bearing passes opposite the locked bearing (±180° vs 0°)
/// inside a blend band stays continuous without jumping across the ±π wrap cut.
#[test]
fn flight_bearing_blend_is_continuous_across_antipodal_angle() {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(7.0),
        bearing: Some(175.0),
        ..Default::default()
    });
    let start = start_clock(&mut transform);
    transform.fly_to(
        &CameraOptions { center: Some(ll(0.0, 10.0)), zoom: Some(7.0), bearing: Some(-145.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(2)),
        false,
    );
    let mut prev = bearing_degrees(&transform);
    let mut max_step = 0.0f64;
    for step in 1..=1000 {
        run_to(&mut transform, start, f64::from(step) * 0.002);
        let curr = bearing_degrees(&transform);
        let diff = mln_style::math::wrap(curr - prev, -180.0, 180.0).abs();
        max_step = max_step.max(diff);
        prev = curr;
    }
    assert!(max_step < 6.0, "bearing jumped across ±180° during flight blend: max_step={max_step}°");
    assert_abs_diff_eq!(bearing_degrees(&transform), -145.0, epsilon = 1e-6);
}

/// Pan-only globe momentum toward the equator when `max_zoom` caps latitude
/// compensation reduces apparent zoom and enforces the dynamic pitch ceiling.
#[test]
fn globe_pan_momentum_enforces_dynamic_pitch_limit() {
    use crate::camera::{BearingLimit, PitchLimit};

    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    limit(&mut transform, |limits| {
        limits.max_zoom = 5.0;
        limits.bearing = BearingLimit::Free;
        limits.max_pitch = PitchLimit::Curve {
            low_zoom: 5.0,
            high_zoom: 6.0,
            low_pitch: 0.0,
            high_pitch: 60.0,
            curve: mln_style::expression::CubicBezierInterpolator::EASE_IN_OUT,
        };
    })
    .unwrap();
    // At lat=60°, z=5.0 has apparent zoom 6.0, so 60° pitch is legal.
    transform.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(5.0),
        pitch: Some(60.0),
        ..Default::default()
    });
    assert_abs_diff_eq!(pitch_degrees(&transform), 60.0, epsilon = 1e-6);

    let start = start_clock(&mut transform);
    let momentum = MomentumPlan {
        // Pan southward toward the equator (negative screen dy moves center south).
        pan: Some(MomentumGlide {
            velocity: ScreenCoordinate::new(0.0, -3000.0),
            decay: MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 1.0 },
                max_distance: 3000.0,
                ..MomentumDecay::DEFAULT
            },
        }),
        ..Default::default()
    };
    transform.start_momentum(&momentum, &AnimationOptions::default());
    for step in 1..=20 {
        run_to(&mut transform, start, f64::from(step) * 0.1);
    }
    let lat = transform.view().center(WrapMode::Unwrapped).latitude();
    assert!(lat < 55.0, "expected southward globe pan, got lat={lat}");
    let max_pitch_deg = transform.state().limits().max_pitch_at(transform.view().apparent_zoom().as_f64());
    assert!(max_pitch_deg < 59.0, "expected apparent zoom drop to tighten pitch ceiling, got {max_pitch_deg}");
    assert!(
        pitch_degrees(&transform) <= max_pitch_deg + 1e-6,
        "pitch {} exceeded dynamic ceiling {max_pitch_deg} at lat={lat}",
        pitch_degrees(&transform)
    );
}

/// A short center-only flight whose arc never dips below the dynamic pitch
/// ceiling leaves an independent running pitch animation alone.
#[test]
fn short_flight_above_pitch_ceiling_preserves_independent_pitch_ease() {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(16.0),
        pitch: Some(10.0),
        ..Default::default()
    });
    let start = start_clock(&mut transform);
    transform.ease_to(
        &CameraOptions { pitch: Some(50.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_secs(1)),
    );
    run_to(&mut transform, start, 0.25);
    let mid_pitch = pitch_degrees(&transform);
    assert!(mid_pitch > 12.0 && mid_pitch < 48.0, "expected pitch ease mid-flight, got {mid_pitch}");

    // Short center-only flight (~0.001° ≈ 15 px at z16): apex stays well above
    // the z16 pitch ceiling, so the flight should not claim PITCH.
    transform.fly_to(
        &CameraOptions { center: Some(ll(0.0, 0.001)), ..Default::default() },
        &AnimationOptions::new(Duration::from_millis(500)),
        false,
    );
    run_to(&mut transform, start, 1.1);
    assert_abs_diff_eq!(pitch_degrees(&transform), 50.0, epsilon = 1e-6);
    assert_abs_diff_eq!(transform.view().center(WrapMode::Unwrapped).longitude(), 0.001, epsilon = 1e-5);
}

/// A zero-duration `update_camera` switching from Mercator to globe syncs the
/// destination projection before clamping pitch so high-latitude globe apparent
/// zoom permits the requested pitch.
#[test]
fn immediate_update_camera_syncs_projection_before_clamping_pitch() {
    use std::sync::Arc;

    use crate::camera::{CameraUpdate, GesturePhase, PitchLimit};

    let mut transform = sized(512, 512);
    transform.set_projection_resolver(ProjectionResolver::ByZoom(Arc::new(|z| {
        if z < 5.0 { ViewProjection::vertical_perspective() } else { ViewProjection::mercator() }
    })));
    limit(&mut transform, |limits| {
        limits.max_pitch = PitchLimit::Curve {
            low_zoom: 5.0,
            high_zoom: 6.0,
            low_pitch: 0.0,
            high_pitch: 60.0,
            curve: mln_style::expression::CubicBezierInterpolator::LINEAR,
        };
    })
    .unwrap();
    transform.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(6.0),
        pitch: Some(0.0),
        ..Default::default()
    });
    assert!(!transform.view().is_globe());

    // Jumping to z=4.9 at lat=60° switches to globe (apparent zoom ≈ 5.9,
    // pitch ceiling ≈ 54°), so pitch=30° must be preserved.
    transform.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Jump,
        camera: CameraOptions { center: Some(ll(60.0, 0.0)), zoom: Some(4.9), pitch: Some(30.0), ..Default::default() },
        animation: AnimationOptions::default(),
        phase: GesturePhase::None,
    });
    assert!(transform.view().is_globe());
    assert_abs_diff_eq!(pitch_degrees(&transform), 30.0, epsilon = 1e-6);
}

/// Pinching out past `min_zoom` evaluates bearing lock against the clamped
/// landing zoom so simultaneous rotation still works when `min_zoom` is above
/// the bearing lock threshold.
#[test]
fn delta_zoom_below_min_zoom_preserves_rotation_when_clamped_zoom_is_free() {
    use crate::camera::{CameraDelta, GesturePhase};

    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.min_zoom = 6.0;
        limits.elasticity = crate::camera::CameraElasticity::NONE;
    })
    .unwrap();
    transform.set_detents(CameraDetents::NONE).unwrap();
    transform.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(6.0),
        bearing: Some(0.0),
        ..Default::default()
    });

    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(0.5),
            bearing: Some(15.0),
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    assert_abs_diff_eq!(transform.view().zoom(), 6.0, epsilon = 1e-6);
    assert_abs_diff_eq!(bearing_degrees(&transform), 15.0, epsilon = 1e-6);
}

/// On the globe with geographic bounds outside `ConstrainMode::Screen`, both
/// immediate jumps and timed eases clamp pitch against the spatially
/// constrained landing latitude rather than the requested latitude.
#[test]
fn bounded_globe_jump_and_ease_clamp_pitch_at_constrained_latitude() {
    use mln_style::geo::LatLngBounds;

    use crate::camera::{ConstrainMode, PitchLimit};

    for animated in [false, true] {
        let mut transform = sized(512, 512);
        transform.set_projection(ViewProjection::vertical_perspective());
        limit(&mut transform, |limits| {
            limits.bounds = Some(LatLngBounds::hull(ll(-1.0, -10.0), ll(1.0, 10.0)));
            limits.constrain_mode = ConstrainMode::HeightOnly;
            limits.max_pitch = PitchLimit::Curve {
                low_zoom: 5.0,
                high_zoom: 6.0,
                low_pitch: 0.0,
                high_pitch: 60.0,
                curve: mln_style::expression::CubicBezierInterpolator::LINEAR,
            };
        })
        .unwrap();

        let target =
            CameraOptions { center: Some(ll(60.0, 0.0)), zoom: Some(5.0), pitch: Some(60.0), ..Default::default() };
        if animated {
            let start = start_clock(&mut transform);
            transform.ease_to(&target, &AnimationOptions::new(Duration::from_millis(300)));
            run_to(&mut transform, start, 0.3);
        } else {
            transform.jump_to(&target);
        }
        let lat = transform.view().center(WrapMode::Unwrapped).latitude();
        assert!(lat.abs() <= 1.0 + 1e-6, "expected constrained latitude, got {lat}");
        let max_pitch_deg = transform.state().limits().max_pitch_at(transform.view().apparent_zoom().as_f64());
        assert!(
            pitch_degrees(&transform) <= max_pitch_deg + 1e-6,
            "animated={animated}: pitch {} exceeded constrained ceiling {max_pitch_deg} at lat={lat}",
            pitch_degrees(&transform)
        );
    }
}

/// Zoom momentum crossing from globe to Mercator reconstrains a high-latitude
/// globe center into Mercator's valid viewport instead of leaving it outside
/// the Mercator world.
#[test]
fn zoom_momentum_crossing_globe_to_mercator_reconstrains_high_latitude() {
    use std::sync::Arc;

    use crate::camera::AnchoredMomentum;

    let mut transform = sized(512, 512);
    transform.set_projection_resolver(ProjectionResolver::ByZoom(Arc::new(|z| {
        if z < 2.0 { ViewProjection::vertical_perspective() } else { ViewProjection::mercator() }
    })));
    transform.jump_to(&CameraOptions { center: Some(ll(87.0, 0.0)), zoom: Some(1.9), ..Default::default() });
    assert!(transform.view().is_globe());
    assert!(transform.view().center(WrapMode::Unwrapped).latitude() > 85.0);

    let start = start_clock(&mut transform);
    let momentum = MomentumPlan {
        zoom: AnchoredMomentum {
            glide: Some(MomentumGlide {
                velocity: 4.0,
                decay: MomentumDecay {
                    model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 0.05 },
                    max_distance: 2.0,
                    ..MomentumDecay::DEFAULT
                },
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    transform.start_momentum(&momentum, &AnimationOptions::default());
    for step in 1..=20 {
        run_to(&mut transform, start, f64::from(step) * 0.05);
    }
    assert!(!transform.view().is_globe(), "expected momentum to cross into Mercator");
    let lat = transform.view().center(WrapMode::Unwrapped).latitude();
    assert!(lat < 85.0, "expected Mercator HeightOnly constraint on latitude, got {lat}");
}

/// Anchored pitch and bearing momentum on the globe recheck dynamic limits
/// after `hold_momentum_anchor` moves the center toward lower latitudes.
#[test]
fn anchored_pivot_momentum_enforces_dynamic_pitch_limit() {
    use crate::camera::{AnchoredMomentum, BearingLimit, PitchLimit};

    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    limit(&mut transform, |limits| {
        limits.max_zoom = 5.0;
        limits.bearing = BearingLimit::Free;
        limits.max_pitch = PitchLimit::Curve {
            low_zoom: 5.5,
            high_zoom: 6.0,
            low_pitch: 0.0,
            high_pitch: 60.0,
            curve: mln_style::expression::CubicBezierInterpolator::LINEAR,
        };
        limits.elasticity = crate::camera::CameraElasticity::NONE;
    })
    .unwrap();
    // At lat=60°, z=5.0 has apparent zoom 6.0 (ceiling 60°). Pivoting around a
    // northern screen point pulls the center south, reducing apparent zoom.
    transform.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(5.0),
        pitch: Some(30.0),
        ..Default::default()
    });
    let start = start_clock(&mut transform);
    let momentum = MomentumPlan {
        pitch: AnchoredMomentum {
            anchor: Some(ScreenCoordinate::new(256.0, 120.0)),
            glide: Some(MomentumGlide {
                velocity: 120.0,
                decay: MomentumDecay {
                    model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 1.0 },
                    max_distance: 60.0,
                    ..MomentumDecay::DEFAULT
                },
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    transform.start_momentum(&momentum, &AnimationOptions::default());
    for step in 1..=20 {
        run_to(&mut transform, start, f64::from(step) * 0.05);
        let max_pitch_deg = transform.state().limits().max_pitch_at(transform.view().apparent_zoom().as_f64());
        assert!(
            pitch_degrees(&transform) <= max_pitch_deg + 1e-6,
            "step {step}: pitch {} exceeded dynamic ceiling {max_pitch_deg}",
            pitch_degrees(&transform)
        );
    }
}

/// Zooming back into the unlocked band while the interactive return-to-north
/// ease is still running cancels it instead of continuing to pull north.
#[test]
fn zooming_back_above_hysteresis_cancels_bearing_return_ease() {
    use crate::camera::{CameraDelta, GesturePhase};

    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions { zoom: Some(7.0), bearing: Some(90.0), ..Default::default() });
    let start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(-2.0)), // z 7.0 -> 5.0
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    // Advance partway through the ~700 ms return ease.
    run_to(&mut transform, start, 0.25);
    let mid = bearing_degrees(&transform);
    assert!(mid > 20.0 && mid < 85.0, "expected bearing mid-return, got {mid}");

    // Zoom back above 5.5 + 0.25: the return ease cancels and bearing stays put.
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(1.0)), // z 5.0 -> 6.0
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    run_to(&mut transform, start, 1.5);
    assert_abs_diff_eq!(bearing_degrees(&transform), mid, epsilon = 1e-6);
}

/// On a bounded globe outside `ConstrainMode::Screen`, gesture bearing
/// filtering evaluates against the spatially constrained landing latitude
/// rather than the requested out-of-bounds latitude.
#[test]
fn bounded_globe_gesture_filters_bearing_at_constrained_latitude() {
    use mln_style::geo::LatLngBounds;

    use crate::camera::{CameraUpdate, ConstrainMode, GesturePhase};

    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    limit(&mut transform, |limits| {
        limits.bounds = Some(LatLngBounds::hull(ll(59.0, -10.0), ll(61.0, 10.0)));
        limits.constrain_mode = ConstrainMode::HeightOnly;
    })
    .unwrap();
    transform.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(5.0),
        bearing: Some(0.0),
        ..Default::default()
    });
    // Requesting lat=0°, z=5.0, bearing=45° lands at lat=59° (apparent zoom
    // ~5.96 > 5.5), so the 45° rotation must be preserved.
    transform.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Jump,
        camera: CameraOptions {
            center: Some(ll(0.0, 0.0)),
            zoom: Some(5.0),
            bearing: Some(45.0),
            ..Default::default()
        },
        phase: GesturePhase::Update,
        ..Default::default()
    });
    assert_abs_diff_eq!(transform.view().center(WrapMode::Unwrapped).latitude(), 59.0, epsilon = 1e-4);
    assert_abs_diff_eq!(bearing_degrees(&transform), 45.0, epsilon = 1e-6);
}

/// Under `ConstrainMode::Screen`, an off-center focal point (from `focus` or
/// viewport padding) insets each side by its distance to that edge of the
/// whole view, across all four `NorthOrientation` values and simultaneous
/// `focus` + `center` updates.
#[rstest]
#[case::off_center_focus(
    Size::new(500, 500),
    insets(0.0, 0.0, 0.0, 0.0),
    Focus::new(0.25, 0.75),
    NorthOrientation::Upwards
)]
#[case::asymmetric_padding(
    Size::new(500, 500),
    insets(0.0, 0.0, 200.0, 100.0),
    Focus::default(),
    NorthOrientation::Upwards
)]
#[case::north_down(
    Size::new(500, 300),
    insets(0.0, 0.0, 0.0, 0.0),
    Focus::new(0.25, 0.75),
    NorthOrientation::Downwards
)]
#[case::north_right(
    Size::new(500, 300),
    insets(0.0, 0.0, 0.0, 0.0),
    Focus::new(0.25, 0.75),
    NorthOrientation::Rightwards
)]
#[case::north_left(
    Size::new(500, 300),
    insets(0.0, 0.0, 0.0, 0.0),
    Focus::new(0.25, 0.75),
    NorthOrientation::Leftwards
)]
fn off_center_screen_bounds_keep_the_whole_view_inside(
    #[case] size: Size,
    #[case] padding: EdgeInsets,
    #[case] focus: Focus,
    #[case] north: NorthOrientation,
) {
    let bounds = LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0));
    let mut transform = sized(size.width, size.height);
    transform.set_north_orientation(north);
    transform.set_padding(&padding, PaddingKeep::Center);
    limit(&mut transform, |limits| {
        limits.bounds = Some(bounds);
        limits.constrain_mode = ConstrainMode::Screen;
    })
    .unwrap();

    let (w, h) = (f64::from(size.width), f64::from(size.height));
    let corners = [sc(0.0, 0.0), sc(w, 0.0), sc(0.0, h), sc(w, h)];
    let view_extents = |t: &Transform| {
        let mut west = f64::INFINITY;
        let mut east = f64::NEG_INFINITY;
        let mut south = f64::INFINITY;
        let mut north_lat = f64::NEG_INFINITY;
        for c in corners {
            let p = t.screen_coordinate_to_lat_lng(&c, WrapMode::Unwrapped).unwrap();
            west = west.min(p.longitude());
            east = east.max(p.longitude());
            south = south.min(p.latitude());
            north_lat = north_lat.max(p.latitude());
        }
        (west, east, south, north_lat)
    };

    // Jump with `focus` and `center` together to every extreme.
    for (req, check_edge) in [(ll(56.0, -65.0), 0usize), (ll(56.0, 65.0), 1), (ll(20.0, 15.0), 2), (ll(85.0, 15.0), 3)]
    {
        transform.jump_to(&CameraOptions {
            center: Some(req),
            zoom: Some(5.0),
            focus: Some(focus),
            ..Default::default()
        });
        let (west, east, south, north_lat) = view_extents(&transform);
        assert!(west >= -10.0 - 1e-4 && east <= 40.0 + 1e-4, "{req:?}: lon [{west}, {east}]");
        assert!(south >= 40.0 - 1e-4 && north_lat <= 70.0 + 1e-4, "{req:?}: lat [{south}, {north_lat}]");
        match check_edge {
            0 => assert_abs_diff_eq!(west, -10.0, epsilon = 1e-4),
            1 => assert_abs_diff_eq!(east, 40.0, epsilon = 1e-4),
            2 => assert_abs_diff_eq!(south, 40.0, epsilon = 1e-4),
            _ => assert_abs_diff_eq!(north_lat, 70.0, epsilon = 1e-4),
        }
    }

    // At the screen floor zoom, the whole view still fits inside the bounds.
    transform.jump_to(&CameraOptions {
        center: Some(ll(56.0, 15.0)),
        zoom: Some(0.0),
        focus: Some(focus),
        ..Default::default()
    });
    let (west, east, south, north_lat) = view_extents(&transform);
    assert!(west >= -10.0 - 1e-4 && east <= 40.0 + 1e-4, "floor lon [{west}, {east}]");
    assert!(south >= 40.0 - 1e-4 && north_lat <= 70.0 + 1e-4, "floor lat [{south}, {north_lat}]");
}

/// Shifting only `focus` while resting on a `Screen` bound slides the center so
/// the view stays inside the bounds, and changing viewport padding with
/// `PaddingKeep::Picture` leaves the picture stationary on an edge.
#[test]
fn focus_and_picture_padding_changes_respect_screen_bounds() {
    let bounds = LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0));
    let mut transform = sized(500, 500);
    limit(&mut transform, |limits| {
        limits.bounds = Some(bounds);
        limits.constrain_mode = ConstrainMode::Screen;
    })
    .unwrap();

    // Rest against the east edge with centered focus, then shift focus left.
    transform.jump_to(&CameraOptions { center: Some(ll(56.0, 65.0)), zoom: Some(5.0), ..Default::default() });
    transform.jump_to(&CameraOptions { focus: Some(Focus::new(0.25, 0.5)), ..Default::default() });
    let east = transform.screen_coordinate_to_lat_lng(&sc(500.0, 250.0), WrapMode::Unwrapped).unwrap().longitude();
    assert_abs_diff_eq!(east, 40.0, epsilon = 1e-4);

    // Rest against the north edge, then add bottom padding with PaddingKeep::Picture:
    // the world at the top edge stays put instead of jumping back.
    transform.jump_to(&CameraOptions {
        center: Some(ll(85.0, 15.0)),
        zoom: Some(5.0),
        focus: Some(Focus::default()),
        ..Default::default()
    });
    let top_before = transform.screen_coordinate_to_lat_lng(&sc(250.0, 0.0), WrapMode::Unwrapped).unwrap();
    transform.set_padding(&insets(0.0, 0.0, 200.0, 0.0), PaddingKeep::Picture);
    let top_after = transform.screen_coordinate_to_lat_lng(&sc(250.0, 0.0), WrapMode::Unwrapped).unwrap();
    assert_abs_diff_eq!(top_before.latitude(), top_after.latitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(top_after.latitude(), 70.0, epsilon = 1e-4);

    // On the globe, `ConstrainMode::Screen` applies the same asymmetric insets.
    let mut globe = globe(ll(56.0, 15.0), 5.0, 0.0, 0.0);
    limit(&mut globe, |limits| {
        limits.bounds = Some(bounds);
        limits.constrain_mode = ConstrainMode::Screen;
    })
    .unwrap();
    globe.jump_to(&CameraOptions {
        center: Some(ll(56.0, 65.0)),
        zoom: Some(5.0),
        focus: Some(Focus::default()),
        ..Default::default()
    });
    let centered_east = center(&globe).longitude();
    globe.jump_to(&CameraOptions {
        center: Some(ll(56.0, 65.0)),
        zoom: Some(5.0),
        focus: Some(Focus::new(0.25, 0.5)),
        ..Default::default()
    });
    let left_focus_east = center(&globe).longitude();
    assert!(
        left_focus_east < centered_east - 1.0,
        "expected left focus to pull globe east limit west: centered={centered_east}, left={left_focus_east}"
    );
    globe.jump_to(&CameraOptions {
        center: Some(ll(56.0, -65.0)),
        zoom: Some(5.0),
        focus: Some(Focus::default()),
        ..Default::default()
    });
    let centered_west = center(&globe).longitude();
    globe.jump_to(&CameraOptions {
        center: Some(ll(56.0, -65.0)),
        zoom: Some(5.0),
        focus: Some(Focus::new(0.25, 0.5)),
        ..Default::default()
    });
    let left_focus_west = center(&globe).longitude();
    assert!(
        left_focus_west < centered_west - 1.0,
        "expected left focus to let globe west limit move further west: centered={centered_west}, left={left_focus_west}"
    );
}

/// Under `HeightOnly` and `WidthAndHeight`, world-edge clamping uses the
/// focal point's distance to each edge of the view, and `PaddingKeep::Picture`
/// stays stationary on the north edge.
#[rstest]
#[case::height_only(ConstrainMode::HeightOnly)]
#[case::width_and_height(ConstrainMode::WidthAndHeight)]
fn off_center_world_edges_keep_the_whole_view_inside(#[case] mode: ConstrainMode) {
    let mut transform = sized(500, 500);
    limit(&mut transform, |limits| limits.constrain_mode = mode).unwrap();
    let focus = Focus::new(0.25, 0.25);

    transform.jump_to(&CameraOptions {
        center: Some(ll(-89.0, 0.0)),
        zoom: Some(2.0),
        focus: Some(focus),
        ..Default::default()
    });
    assert_abs_diff_eq!(transform.view().screen_coordinate_to_world_at(&sc(250.0, 500.0), 0.0).y, 1.0, epsilon = 1e-6);

    transform.jump_to(&CameraOptions {
        center: Some(ll(89.0, 0.0)),
        zoom: Some(2.0),
        focus: Some(focus),
        ..Default::default()
    });
    assert_abs_diff_eq!(transform.view().screen_coordinate_to_world_at(&sc(250.0, 0.0), 0.0).y, 0.0, epsilon = 1e-6);

    if mode == ConstrainMode::WidthAndHeight {
        transform.jump_to(&CameraOptions {
            center: Some(ll(0.0, -179.0)),
            zoom: Some(2.0),
            focus: Some(focus),
            ..Default::default()
        });
        assert_abs_diff_eq!(
            transform.view().screen_coordinate_to_world_at(&sc(0.0, 250.0), 0.0).x,
            0.0,
            epsilon = 1e-6
        );
        transform.jump_to(&CameraOptions {
            center: Some(ll(0.0, 179.0)),
            zoom: Some(2.0),
            focus: Some(focus),
            ..Default::default()
        });
        assert_abs_diff_eq!(
            transform.view().screen_coordinate_to_world_at(&sc(500.0, 250.0), 0.0).x,
            1.0,
            epsilon = 1e-6
        );
    }

    // Opening a bottom sheet with PaddingKeep::Picture at the north edge keeps the picture still.
    transform.jump_to(&CameraOptions {
        center: Some(ll(89.0, 0.0)),
        zoom: Some(2.0),
        focus: Some(Focus::default()),
        ..Default::default()
    });
    let top_before = transform.view().screen_coordinate_to_world_at(&sc(250.0, 0.0), 0.0).y;
    transform.set_padding(&insets(0.0, 0.0, 200.0, 0.0), PaddingKeep::Picture);
    assert_abs_diff_eq!(
        transform.view().screen_coordinate_to_world_at(&sc(250.0, 0.0), 0.0).y,
        top_before,
        epsilon = 1e-6
    );
}

/// Singleton screen bounds keep the center on the singleton even when the
/// focal point is off center.
#[test]
fn singleton_screen_bounds_keep_center_inside_when_off_center() {
    let sf = ll(37.7749, -122.4194);
    let mut transform = sized(500, 500);
    limit(&mut transform, |limits| {
        limits.constrain_mode = ConstrainMode::Screen;
        limits.bounds = Some(LatLngBounds::singleton(sf));
    })
    .unwrap();
    transform.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(5.0),
        focus: Some(Focus::new(0.25, 0.75)),
        ..Default::default()
    });
    assert_abs_diff_eq!(center(&transform).latitude(), sf.latitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(center(&transform).longitude(), sf.longitude(), epsilon = 1e-6);
}

/// Anchored zoom + focus updates near a `Screen` edge keep the anchor when the
/// anchored center fits, focus-only commands do not cancel a running pan, and
/// changing padding together with `NorthOrientation` constrains against the
/// final frame rather than an intermediate one.
#[test]
fn screen_bounds_preserve_anchors_running_pans_and_atomic_viewport_frames() {
    let bounds = LatLngBounds::hull(ll(40.0, -10.0), ll(70.0, 40.0));

    // S1: anchored zoom + left focus move from east edge keeps the anchor location.
    let mut anchored = sized(500, 500);
    limit(&mut anchored, |limits| {
        limits.bounds = Some(bounds);
        limits.constrain_mode = ConstrainMode::Screen;
    })
    .unwrap();
    anchored.jump_to(&CameraOptions { center: Some(ll(56.0, 65.0)), zoom: Some(5.0), ..Default::default() });
    let anchor = sc(125.0, 250.0);
    let before = anchored.screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    anchored.jump_to(&CameraOptions {
        zoom: Some(5.2),
        focus: Some(Focus::new(0.25, 0.5)),
        anchor: Some(anchor),
        ..Default::default()
    });
    let after = anchored.screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    assert_abs_diff_eq!(after.longitude(), before.longitude(), epsilon = 1e-4);
    assert_abs_diff_eq!(after.latitude(), before.latitude(), epsilon = 1e-4);

    // S2: a focus-only ease tightening the east edge does not cancel a running pan heading west.
    let mut panning = sized(500, 500);
    limit(&mut panning, |limits| {
        limits.bounds = Some(bounds);
        limits.constrain_mode = ConstrainMode::Screen;
    })
    .unwrap();
    panning.jump_to(&CameraOptions { center: Some(ll(56.0, 65.0)), zoom: Some(5.0), ..Default::default() });
    let start = start_clock(&mut panning);
    panning.ease_to(&CameraOptions { center: Some(ll(56.0, 15.0)), ..Default::default() }, &linear_second());
    panning.ease_to(&CameraOptions { focus: Some(Focus::new(0.25, 0.5)), ..Default::default() }, &linear_second());
    run_to(&mut panning, start, 1.0);
    assert_abs_diff_eq!(center(&panning).longitude(), 15.0, epsilon = 1e-4);
    assert_eq!(panning.view().focus(), Focus::new(0.25, 0.5));

    // S3: adding bottom padding while flipping north downwards at the south edge keeps the center.
    let mut reframed = sized(500, 500);
    limit(&mut reframed, |limits| {
        limits.bounds = Some(bounds);
        limits.constrain_mode = ConstrainMode::Screen;
    })
    .unwrap();
    reframed.jump_to(&CameraOptions { center: Some(ll(20.0, 15.0)), zoom: Some(5.0), ..Default::default() });
    let before_lat = center(&reframed).latitude();
    reframed.set_frame(&insets(0.0, 0.0, 200.0, 0.0), PaddingKeep::Center, NorthOrientation::Downwards);
    assert_abs_diff_eq!(center(&reframed).latitude(), before_lat, epsilon = 1e-6);
}
