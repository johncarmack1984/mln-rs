//! The cameras that fit an area in the map's view: which padding a fit
//! keeps, how its margin, maximum zoom and pitch limits frame the area, and
//! the area that a camera shows.

use std::time::Duration;

use approx::assert_abs_diff_eq;
use geo_types::{Geometry, GeometryCollection, LineString, MultiPoint, Point, Polygon};
use mln_style::error::ErrorKind;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::size::Size;

use crate::camera::{
    AnimationOptions, CameraFitArea, CameraFitOptions, CameraFitUpdate, CameraOptions, CameraSettingsOptions,
    CameraUpdate, CameraUpdateMode, LogicalExtent, TransitionOutcome,
};
use crate::exec::queue::Queue;
use crate::geo::{EdgeInsets, ScreenCoordinate};
use crate::map::{Map, MapOptions};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};

fn map(run_loop: &Queue<()>) -> Map {
    let file_source = StubFileSource::on_queue(run_loop, ResponseType::Asynchronous);
    let options = MapOptions { size: Size::new(512, 512), ..Default::default() };
    super::test_map(file_source, options)
}

fn ll(lat: f64, lon: f64) -> LatLng {
    LatLng::new(lat, lon).expect("LatLng")
}

fn insets(top: f64, left: f64, bottom: f64, right: f64) -> EdgeInsets {
    EdgeInsets::new(top, left, bottom, right)
}

fn route() -> LatLngBounds {
    LatLngBounds::hull(ll(35.0, -125.0), ll(39.0, -115.0))
}

/// Asserts that `map`, moved to `camera`, shows `bounds` inside the view inset
/// by `frame`, touching at least one of its edges.
fn assert_framed(map: &mut Map, camera: &CameraOptions, bounds: &LatLngBounds, frame: &EdgeInsets) {
    map.jump_to(camera);
    let corners = [bounds.northwest(), bounds.northeast(), bounds.southeast(), bounds.southwest()];
    let pixels = corners.map(|corner| map.pixel_for_lat_lng(&corner));
    let (left, top) = (frame.left(), frame.top());
    let (right, bottom) = (512.0 - frame.right(), 512.0 - frame.bottom());
    let inside = |pixel: &ScreenCoordinate| {
        (left - 1e-6..=right + 1e-6).contains(&pixel.x) && (top - 1e-6..=bottom + 1e-6).contains(&pixel.y)
    };
    assert!(pixels.iter().all(inside), "{pixels:?} outside {frame:?}");
    let touches = |value: f64, edge: f64| (value - edge).abs() < 1e-6;
    let touching = pixels.iter().any(|pixel| {
        touches(pixel.x, left) || touches(pixel.x, right) || touches(pixel.y, top) || touches(pixel.y, bottom)
    });
    assert!(touching, "{pixels:?} touch no edge of {frame:?}");
}

/// A bottom sheet's 200 pixels of padding stay the camera's, and the area
/// fits inside them and the margin.
#[test]
fn a_fit_keeps_the_padding_and_frames_the_area_inside_it_and_the_margin() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let sheet = insets(200.0, 0.0, 0.0, 0.0);
    map.jump_to(&CameraOptions { padding: Some(sheet), ..Default::default() });

    for margin in [insets(20.0, 20.0, 20.0, 20.0), insets(0.0, 80.0, 30.0, 10.0)] {
        let options = CameraFitOptions { margin, ..CameraFitOptions::default() };
        let camera = map.camera_for_lat_lng_bounds(&route(), &options).unwrap();
        assert_eq!(camera.padding, Some(sheet), "{margin:?}");
        let frame = insets(sheet.top + margin.top, margin.left, margin.bottom, margin.right);
        assert_framed(&mut map, &camera, &route(), &frame);
    }
}

/// Padding in the options becomes the camera's, and the area fits inside it,
/// whatever padding the map had.
#[test]
fn a_fit_with_padding_gives_the_camera_that_padding() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.jump_to(&CameraOptions { padding: Some(insets(200.0, 0.0, 0.0, 0.0)), ..Default::default() });

    let padding = insets(20.0, 30.0, 40.0, 50.0);
    let options = CameraFitOptions { padding: Some(padding), ..CameraFitOptions::default() };
    let camera = map.camera_for_lat_lng_bounds(&route(), &options).unwrap();
    assert_eq!(camera.padding, Some(padding));
    assert_framed(&mut map, &camera, &route(), &padding);
}

/// An empty area, and padding and margin that leave no room in the view,
/// fit no camera, and a fit of them leaves the camera where it is.
#[test]
fn a_fit_of_no_area_or_into_no_room_fails() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let crowded = CameraFitOptions {
        padding: Some(insets(0.0, 256.0, 0.0, 0.0)),
        margin: insets(0.0, 0.0, 0.0, 256.0),
        ..CameraFitOptions::default()
    };
    let empty_geometry = CameraFitArea::Geometry(Geometry::GeometryCollection(GeometryCollection(Vec::new())));
    let before = map.snapshot().view.camera;
    for (area, options) in [
        (CameraFitArea::Bounds(route()), crowded),
        (CameraFitArea::Coordinates(Vec::new()), CameraFitOptions::default()),
        (empty_geometry, CameraFitOptions::default()),
    ] {
        let what = format!("{area:?} {options:?}");
        assert_eq!(ErrorKind::InvalidArgument, map.camera_for(&area, &options).unwrap_err().kind, "{what}");
        let update = CameraFitUpdate { fit: options, ..CameraFitUpdate::default() };
        assert_eq!(ErrorKind::InvalidArgument, map.fit_camera(&area, &update).unwrap_err().kind, "{what}");
        assert_eq!(map.snapshot().view.camera, before, "{what}");
    }
}

/// A fit keeps the padding that a running animation heads for, and leaves
/// the animations of the fields it keeps running. An anchored animation's
/// padding goes with its center, which the fit takes, so the fit replaces
/// the animation and carries the padding to its end itself.
#[test]
fn a_fit_keeps_the_padding_that_an_animation_ends_at() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let sheet = insets(100.0, 0.0, 0.0, 0.0);
    let area = [ll(37.0, -120.0), ll(38.0, -119.0)];
    let fit = CameraFitOptions { margin: insets(10.0, 0.0, 0.0, 0.0), ..CameraFitOptions::default() };
    let sliding = CameraOptions { padding: Some(sheet), ..Default::default() };
    let turning = CameraOptions { bearing: Some(90.0), pitch: Some(30.0), ..Default::default() };
    let anchored = CameraOptions {
        padding: Some(sheet),
        zoom: Some(4.0),
        anchor: Some(ScreenCoordinate::new(10.0, 10.0)),
        ..Default::default()
    };
    // A flight couples only its center and zoom, so its padding keeps going.
    let flying =
        CameraOptions { center: Some(ll(10.0, 10.0)), zoom: Some(3.0), padding: Some(sheet), ..Default::default() };
    for (camera, expected, replaced) in [
        (sliding, sheet, false),
        (flying, sheet, false),
        (turning, EdgeInsets::default(), false),
        (anchored, sheet, true),
    ] {
        let what = format!("{camera:?}");
        let mode = if camera.center.is_some() { CameraUpdateMode::Fly } else { CameraUpdateMode::Ease };
        let animation = AnimationOptions::new(Duration::from_secs(60));
        let animating = map.update_camera(&CameraUpdate { mode, camera, animation, ..CameraUpdate::default() });
        assert_eq!(map.camera_for_lat_lngs(&area, &fit).unwrap().padding, Some(expected), "{what}");

        map.fit_camera(&CameraFitArea::Coordinates(area.to_vec()), &CameraFitUpdate { fit, ..Default::default() })
            .unwrap();
        let ended: Vec<_> =
            map.drain_command_ends().filter(|end| end.command == animating).map(|end| end.end.outcome).collect();
        if replaced {
            assert_eq!(ended, [TransitionOutcome::Replaced], "{what}");
            // The fit jumped, so the padding is already at the end.
            assert_eq!(map.snapshot().view.camera.padding, sheet, "{what}");
        } else {
            assert_eq!(ended, [], "{what}");
        }
        map.cancel_transitions();
        map.jump_to(&CameraOptions { padding: Some(EdgeInsets::default()), ..Default::default() });
        map.drain_command_ends();
    }
}

/// The fitted camera sets every field that decides what it shows, so that
/// moving to it later shows the same view.
#[test]
fn a_fit_sets_the_bearing_and_pitch_it_fits_at() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions { bearing: Some(30.0), pitch: Some(10.0), ..Default::default() });

    let camera = map.camera_for_lat_lng_bounds(&route(), &CameraFitOptions::default()).unwrap();
    assert_abs_diff_eq!(camera.bearing.unwrap(), 30.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.pitch.unwrap(), 10.0, epsilon = 1e-9);
    assert_eq!(camera.padding, Some(EdgeInsets::default()));
}

/// One point has no extent to fill the view with, so its fit stops at the
/// maximum zoom of the options, or else of the map.
#[test]
fn a_fit_of_one_point_stops_at_the_maximum_zoom() {
    let run_loop = Queue::<()>::new();
    let map = map(&run_loop);
    let point = [ll(37.0, -120.0)];

    let unbounded = map.camera_for_lat_lngs(&point, &CameraFitOptions::default()).unwrap();
    assert_eq!(unbounded.zoom, Some(map.transform_state().limits().max_zoom));

    let options = CameraFitOptions { max_zoom: Some(15.0), ..CameraFitOptions::default() };
    let capped = map.camera_for_lat_lngs(&point, &options).unwrap();
    assert_eq!(capped.zoom, Some(15.0));
    let center = capped.center.unwrap();
    assert_abs_diff_eq!(center.latitude(), 37.0, epsilon = 1e-9);
    assert_abs_diff_eq!(center.longitude(), -120.0, epsilon = 1e-9);

    // The map's limits still apply.
    let below = CameraFitOptions { max_zoom: Some(-5.0), ..CameraFitOptions::default() };
    let zoom = map.camera_for_lat_lngs(&point, &below).unwrap().zoom.unwrap();
    assert_eq!(zoom, map.transform_state().min_zoom());
}

/// A fit at a pitch outside the map's pitch limits is the fit at the nearest
/// limit.
#[test]
fn a_fit_takes_the_pitch_within_the_maps_limits() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    for ((min, max), asked, limit) in [((0.0, 0.0), 45.0, 0.0), ((20.0, 60.0), 0.0, 20.0)] {
        map.set_camera_settings(&CameraSettingsOptions {
            min_pitch: Some(min),
            max_pitch: Some(crate::camera::PitchLimit::Fixed(max)),
            ..Default::default()
        })
        .unwrap();
        let fit = |pitch| CameraFitOptions { pitch: Some(pitch), ..CameraFitOptions::default() };
        let camera = map.camera_for_lat_lng_bounds(&route(), &fit(asked)).unwrap();
        assert_eq!(camera.pitch, Some(limit));
        assert_eq!(camera, map.camera_for_lat_lng_bounds(&route(), &fit(limit)).unwrap());
    }
}

/// A geometry fits as its points do, wherever they sit in it, and one with a
/// point past the pole fits nowhere.
#[test]
fn a_geometry_fits_as_its_points() {
    let run_loop = Queue::<()>::new();
    let map = map(&run_loop);
    let points = [ll(40.7, 74.0), ll(15.7, 73.5), ll(30.8, 83.4)];
    let line: LineString<f64> = points.iter().map(|point| (point.longitude(), point.latitude())).collect();
    let geometry = Geometry::GeometryCollection(GeometryCollection(vec![
        Geometry::Point(line.0[0].into()),
        Geometry::Polygon(Polygon::new(LineString(vec![line.0[1], line.0[2], line.0[1]]), vec![])),
        Geometry::GeometryCollection(GeometryCollection(Vec::new())),
    ]));
    let options = CameraFitOptions { bearing: Some(23.0), pitch: Some(20.0), ..CameraFitOptions::default() };
    assert_eq!(
        map.camera_for_lat_lngs(&points, &options).unwrap(),
        map.camera_for_geometry(&geometry, &options).unwrap()
    );

    let past_the_pole = Geometry::MultiPoint(MultiPoint(vec![Point::new(0.0, 0.0), Point::new(0.0, 91.0)]));
    assert_eq!(ErrorKind::InvalidArgument, map.camera_for_geometry(&past_the_pole, &options).unwrap_err().kind);
}

/// The area that a globe's camera shows, near the poles too, and looking
/// away from a pole behind the camera with the top of the view in the sky.
#[test]
fn the_globe_gives_the_area_a_camera_shows() {
    // The center's longitude and latitude, the zoom, bearing and pitch, and
    // the west, south, east and north of the area.
    let cases: [[f64; 9]; 9] = [
        [0.0, 0.0, 1.0, 0.0, 0.0, -79.917_960, -79.917_960, 79.917_960, 79.917_960],
        [30.0, 20.0, 1.5, 30.0, 30.0, -56.805_976, -56.895_025, 94.307_727, 73.433_065],
        [0.0, 75.0, 1.0, 0.0, 0.0, -180.0, 32.709_225, 180.0, 90.0],
        [0.0, 75.0, 2.5, 0.0, 0.0, -54.890_623, 64.728_839, 54.890_623, 83.474_994],
        [10.0, 10.0, 3.0, 0.0, 0.0, -25.902_645, -19.587_774, 45.902_645, 36.437_840],
        [170.0, -10.0, 2.0, 45.0, 40.0, 90.751_539, -71.205_726, 267.178_009, 42.321_226],
        [0.0, 80.0, 3.0, 180.0, 75.0, -27.136_825, 69.572_707, 27.136_825, 86.227_340],
        [0.0, 84.5, 5.0, 180.0, 84.0, -9.769_091, 81.424_541, 9.769_091, 85.708_481],
        [0.0, 85.0, 6.0, 180.0, 85.0, -7.124_132, 82.925_903, 7.124_132, 85.578_001],
    ];

    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(85.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.load_style_json(r#"{"version":8,"projection":{"type":"vertical-perspective"},"sources":{},"layers":[]}"#);
    map.process_events();
    for [lng, lat, zoom, bearing, pitch, west, south, east, north] in cases {
        let camera = CameraOptions {
            center: Some(ll(lat, lng)),
            zoom: Some(zoom),
            bearing: Some(bearing),
            pitch: Some(pitch),
            ..Default::default()
        };
        let area = map.lat_lng_bounds_for_camera_unwrapped(&camera).unwrap();
        assert_abs_diff_eq!(west, area.west(), epsilon = 1e-5);
        assert_abs_diff_eq!(south, area.south(), epsilon = 1e-5);
        assert_abs_diff_eq!(east, area.east(), epsilon = 1e-5);
        assert_abs_diff_eq!(north, area.north(), epsilon = 1e-5);
    }
}

/// Box zoom at extreme tilt ignores boxes drawn entirely in the sky (never
/// falling back to the near plane), clips boxes straddling the horizon to
/// visible ground, accounts for perspective foreshortening between distant and
/// foreground boxes, and respects roll and globe projection.
#[test]
fn camera_for_box_handles_extreme_tilt_sky_and_globe() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.resize(LogicalExtent { size: Size::new(800, 600), scale_factor: 1.0 }).unwrap();
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(85.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions {
        center: Some(ll(35.0, 139.0)),
        zoom: Some(12.0),
        pitch: Some(85.0),
        ..Default::default()
    });

    // At 85° pitch on 800×600 (`d = 900`), the horizon sits around `y ≈ 221`.
    // A box drawn entirely in the sky produces no move instead of jumping to
    // the near plane behind the view center.
    let proj = map.view_converter();
    assert_eq!(proj.camera_for_box(ScreenCoordinate::new(200.0, 20.0), ScreenCoordinate::new(600.0, 150.0)), None);

    // A box straddling the horizon clips to visible ground ahead of center
    // (north of 35°) with finite zoom.
    let (straddle_center, straddle_zoom) =
        proj.camera_for_box(ScreenCoordinate::new(300.0, 100.0), ScreenCoordinate::new(500.0, 320.0)).unwrap();
    assert!(straddle_center.latitude() > 35.0, "center={straddle_center:?}");
    assert!(straddle_zoom.is_finite());

    // Two equal-sized 100×80 screen boxes: foreground covers far less ground
    // than near-horizon, so perspective-aware box zoom zooms deeper on the
    // foreground box and keeps the boxed corners inside the viewport.
    let fg_box = (ScreenCoordinate::new(350.0, 460.0), ScreenCoordinate::new(450.0, 540.0));
    let far_box = (ScreenCoordinate::new(350.0, 240.0), ScreenCoordinate::new(450.0, 320.0));
    let (fg_center, fg_zoom) = proj.camera_for_box(fg_box.0, fg_box.1).unwrap();
    let (far_center, far_zoom) = proj.camera_for_box(far_box.0, far_box.1).unwrap();
    assert!(fg_center.latitude() < 35.0);
    assert!(far_center.latitude() > 35.0);
    assert!(fg_zoom > far_zoom + 1.5, "fg_zoom={fg_zoom}, far_zoom={far_zoom}");

    // Verify the foreground boxed ground corners land inside the viewport after
    // applying the returned camera.
    let fg_corners = [
        proj.lat_lng_for_pixel(&fg_box.0, WrapMode::Unwrapped).unwrap(),
        proj.lat_lng_for_pixel(&ScreenCoordinate::new(fg_box.1.x, fg_box.0.y), WrapMode::Unwrapped).unwrap(),
        proj.lat_lng_for_pixel(&fg_box.1, WrapMode::Unwrapped).unwrap(),
        proj.lat_lng_for_pixel(&ScreenCoordinate::new(fg_box.0.x, fg_box.1.y), WrapMode::Unwrapped).unwrap(),
    ];
    map.jump_to(&CameraOptions { center: Some(fg_center), zoom: Some(fg_zoom), ..Default::default() });
    let after = map.view_converter();
    for corner in fg_corners {
        let px = after.pixel_for_lat_lng(&corner);
        assert!(px.x >= -1.0 && px.x <= 801.0 && px.y >= -1.0 && px.y <= 601.0, "corner {px:?} outside viewport");
    }

    // Rolled 90° at 85° pitch puts the sky on one side of the viewport.
    map.jump_to(&CameraOptions {
        center: Some(ll(35.0, 139.0)),
        zoom: Some(12.0),
        pitch: Some(85.0),
        roll: Some(90.0),
        ..Default::default()
    });
    let rolled = map.view_converter();
    let left_box = (ScreenCoordinate::new(10.0, 200.0), ScreenCoordinate::new(120.0, 400.0));
    let right_box = (ScreenCoordinate::new(680.0, 200.0), ScreenCoordinate::new(790.0, 400.0));
    let left_res = rolled.camera_for_box(left_box.0, left_box.1);
    let right_res = rolled.camera_for_box(right_box.0, right_box.1);
    assert!(
        left_res.is_none() ^ right_res.is_none(),
        "rolled horizon should reject sky side and accept ground side: {left_res:?} {right_res:?}"
    );

    // On the globe, a box in empty space (at whole-planet zoom or above the
    // horizon at city zoom / 85° pitch) produces no move, while a ground box fits.
    map.load_style_json(r#"{"version":8,"projection":{"type":"globe"},"sources":{},"layers":[]}"#);
    map.process_events();
    map.jump_to(&CameraOptions {
        center: Some(ll(35.0, 139.0)),
        zoom: Some(1.0),
        pitch: Some(0.0),
        roll: Some(0.0),
        ..Default::default()
    });
    assert_eq!(
        map.view_converter().camera_for_box(ScreenCoordinate::new(5.0, 5.0), ScreenCoordinate::new(60.0, 60.0)),
        None
    );

    map.jump_to(&CameraOptions {
        center: Some(ll(35.0, 139.0)),
        zoom: Some(12.0),
        pitch: Some(85.0),
        ..Default::default()
    });
    let globe_proj = map.view_converter();
    assert_eq!(
        globe_proj.camera_for_box(ScreenCoordinate::new(200.0, 20.0), ScreenCoordinate::new(600.0, 140.0)),
        None
    );
    let (g_fg_center, g_fg_zoom) = globe_proj.camera_for_box(fg_box.0, fg_box.1).unwrap();
    let (g_far_center, g_far_zoom) = globe_proj.camera_for_box(far_box.0, far_box.1).unwrap();
    assert!(g_fg_center.latitude() < 35.0);
    assert!(g_far_center.latitude() > 35.0);
    assert!(g_fg_zoom > g_far_zoom + 1.5, "g_fg_zoom={g_fg_zoom}, g_far_zoom={g_far_zoom}");

    // Non-right-angle roll (45°) at 60° pitch fits every selected corner inside
    // the actual rotated viewport rather than its axis-aligned bounding box.
    map.load_style_json(r#"{"version":8,"sources":{},"layers":[]}"#);
    map.process_events();
    map.jump_to(&CameraOptions {
        center: Some(ll(35.0, 139.0)),
        zoom: Some(12.0),
        pitch: Some(60.0),
        roll: Some(45.0),
        ..Default::default()
    });
    let diag_proj = map.view_converter();
    let diag_box = (ScreenCoordinate::new(350.0, 250.0), ScreenCoordinate::new(450.0, 350.0));
    let diag_corners = [
        diag_proj.lat_lng_for_pixel(&diag_box.0, WrapMode::Unwrapped).unwrap(),
        diag_proj.lat_lng_for_pixel(&ScreenCoordinate::new(diag_box.1.x, diag_box.0.y), WrapMode::Unwrapped).unwrap(),
        diag_proj.lat_lng_for_pixel(&diag_box.1, WrapMode::Unwrapped).unwrap(),
        diag_proj.lat_lng_for_pixel(&ScreenCoordinate::new(diag_box.0.x, diag_box.1.y), WrapMode::Unwrapped).unwrap(),
    ];
    let (diag_center, diag_zoom) = diag_proj.camera_for_box(diag_box.0, diag_box.1).unwrap();
    map.jump_to(&CameraOptions { center: Some(diag_center), zoom: Some(diag_zoom), ..Default::default() });
    let after_diag = map.view_converter();
    for corner in diag_corners {
        let px = after_diag.pixel_for_lat_lng(&corner);
        assert!(px.x >= -1.0 && px.x <= 801.0 && px.y >= -1.0 && px.y <= 601.0, "rolled corner {px:?} outside");
    }

    // Whole-planet globe disk contained inside a box where all four corners and
    // edge midpoints miss still detects the planet and fits it.
    map.load_style_json(r#"{"version":8,"projection":{"type":"globe"},"sources":{},"layers":[]}"#);
    map.process_events();
    map.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(0.0),
        pitch: Some(0.0),
        roll: Some(0.0),
        ..Default::default()
    });
    let (disk_center, disk_zoom) = map
        .view_converter()
        .camera_for_box(ScreenCoordinate::new(300.0, 200.0), ScreenCoordinate::new(600.0, 500.0))
        .unwrap();
    assert!(disk_center.latitude().abs() < 5.0 && disk_center.longitude().abs() < 5.0, "center={disk_center:?}");
    assert!(disk_zoom > 0.5, "disk_zoom={disk_zoom}");

    // Regional tilted globe preserves spherical depth so foreground box corners
    // stay inside the viewport after applying the returned camera.
    for roll in [0.0, 45.0] {
        map.jump_to(&CameraOptions {
            center: Some(ll(0.0, 0.0)),
            zoom: Some(3.0),
            pitch: Some(60.0),
            roll: Some(roll),
            ..Default::default()
        });
        let tilted_proj = map.view_converter();
        let box_min = ScreenCoordinate::new(300.0, 300.0);
        let box_max = ScreenCoordinate::new(500.0, 500.0);
        let box_corners = [
            tilted_proj.lat_lng_for_pixel(&box_min, WrapMode::Unwrapped).unwrap(),
            tilted_proj.lat_lng_for_pixel(&ScreenCoordinate::new(box_max.x, box_min.y), WrapMode::Unwrapped).unwrap(),
            tilted_proj.lat_lng_for_pixel(&box_max, WrapMode::Unwrapped).unwrap(),
            tilted_proj.lat_lng_for_pixel(&ScreenCoordinate::new(box_min.x, box_max.y), WrapMode::Unwrapped).unwrap(),
        ];
        let (tilted_center, tilted_zoom) = tilted_proj.camera_for_box(box_min, box_max).unwrap();
        map.jump_to(&CameraOptions { center: Some(tilted_center), zoom: Some(tilted_zoom), ..Default::default() });
        let after_tilted = map.view_converter();
        for corner in box_corners {
            let px = after_tilted.pixel_for_lat_lng(&corner);
            assert!(
                px.x >= -1.0 && px.x <= 801.0 && px.y >= -1.0 && px.y <= 601.0,
                "roll={roll}: tilted globe corner {px:?} outside viewport"
            );
        }
    }

    // High-zoom globe (zoom 24) preserves small angular separations cleanly.
    map.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(24.0),
        pitch: Some(0.0),
        roll: Some(0.0),
        ..Default::default()
    });
    let (_, z24_zoom) = map
        .view_converter()
        .camera_for_box(ScreenCoordinate::new(390.0, 290.0), ScreenCoordinate::new(410.0, 310.0))
        .unwrap();
    assert!(z24_zoom > 24.5, "z24_zoom={z24_zoom}");
}

/// Fitting a wide area clamps pitch and bearing to the dynamic limits at the
/// fitted zoom, and still frames the entire area under the clamped orientation.
#[test]
fn camera_fit_clamps_pitch_and_bearing_at_fitted_zoom() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let continent = LatLngBounds::hull(ll(25.0, -125.0), ll(50.0, -65.0));
    let options = CameraFitOptions { bearing: Some(45.0), pitch: Some(55.0), ..CameraFitOptions::default() };
    let camera = map.camera_for_lat_lng_bounds(&continent, &options).unwrap();
    let zoom = camera.zoom.unwrap();
    assert!(zoom < 5.5, "continental fit should land at low zoom, got {zoom}");
    assert_abs_diff_eq!(camera.bearing.unwrap(), 0.0, epsilon = 1e-9);
    assert!(
        camera.pitch.unwrap() <= crate::camera::PitchLimit::DEFAULT.at(zoom) + 1e-6,
        "pitch {:?} exceeded ceiling at z={zoom}",
        camera.pitch
    );
    assert_framed(&mut map, &camera, &continent, &EdgeInsets::default());

    // A pitched north-south segment whose flattening lowers the fitted zoom
    // still returns a pitch legal at the returned zoom, is a fixed point of
    // fitting at its returned orientation, and isn't clamped further on jump.
    let north_south = LatLngBounds::hull(ll(37.0, -122.0), ll(39.0, -122.0));
    let ns_fit = map
        .camera_for_lat_lng_bounds(&north_south, &CameraFitOptions { pitch: Some(58.0), ..CameraFitOptions::default() })
        .unwrap();
    let ns_zoom = ns_fit.zoom.unwrap();
    assert!(
        ns_fit.pitch.unwrap() <= crate::camera::PitchLimit::DEFAULT.at(ns_zoom) + 1e-6,
        "pitch {:?} exceeded ceiling at z={ns_zoom}",
        ns_fit.pitch
    );
    let refit = map
        .camera_for_lat_lng_bounds(
            &north_south,
            &CameraFitOptions { pitch: ns_fit.pitch, bearing: ns_fit.bearing, ..CameraFitOptions::default() },
        )
        .unwrap();
    assert_abs_diff_eq!(refit.zoom.unwrap(), ns_zoom, epsilon = 1e-6);
    assert_abs_diff_eq!(refit.center.unwrap().latitude(), ns_fit.center.unwrap().latitude(), epsilon = 1e-6);
    map.jump_to(&ns_fit);
    let landed = map.snapshot().view.camera;
    assert_abs_diff_eq!(landed.pitch, ns_fit.pitch.unwrap(), epsilon = 1e-6);
    assert_abs_diff_eq!(landed.zoom, ns_zoom, epsilon = 1e-6);

    // A steep curve where flattening a pitched north-south segment lowers the
    // fitted zoom all the way into the flat band: the returned camera must
    // refit at the clamped orientation so the segment projects inside the view.
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Curve {
            low_zoom: 7.2,
            high_zoom: 8.5,
            low_pitch: 0.0,
            high_pitch: 60.0,
            curve: mln_style::expression::CubicBezierInterpolator::EASE_IN_OUT,
        }),
        ..Default::default()
    })
    .unwrap();
    let steep_fit = map
        .camera_for_lat_lng_bounds(&north_south, &CameraFitOptions { pitch: Some(58.0), ..CameraFitOptions::default() })
        .unwrap();
    assert_abs_diff_eq!(steep_fit.pitch.unwrap(), 0.0, epsilon = 1e-6);
    assert_framed(&mut map, &steep_fit, &north_south, &EdgeInsets::default());
    let landed = map.snapshot().view.camera;
    assert_abs_diff_eq!(landed.pitch, steep_fit.pitch.unwrap(), epsilon = 1e-6);
    assert_abs_diff_eq!(landed.zoom, steep_fit.zoom.unwrap(), epsilon = 1e-6);

    // On the globe at a zoom where nonzero pitch is legal, a pitched north-
    // south fit solves containment at the returned nonzero pitch so every
    // corner projects inside the viewport after `jump_to`.
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::DEFAULT),
        ..Default::default()
    })
    .unwrap();
    map.load_style_json(r#"{"version":8,"projection":{"type":"vertical-perspective"},"sources":{},"layers":[]}"#);
    map.process_events();
    let globe_pitched = map
        .camera_for_lat_lng_bounds(&north_south, &CameraFitOptions { pitch: Some(58.0), ..CameraFitOptions::default() })
        .unwrap();
    let globe_pitch = globe_pitched.pitch.unwrap();
    assert!(globe_pitch > 1.0, "expected nonzero clamped pitch on tight globe fit, got {globe_pitch}");
    map.jump_to(&globe_pitched);
    let landed = map.snapshot().view.camera;
    assert_abs_diff_eq!(landed.pitch, globe_pitch, epsilon = 1e-6);
    assert_abs_diff_eq!(landed.zoom, globe_pitched.zoom.unwrap(), epsilon = 1e-6);
    for corner in [north_south.northwest(), north_south.southwest()] {
        let px = map.pixel_for_lat_lng(&corner);
        assert!(
            (-1e-3..=512.0 + 1e-3).contains(&px.x) && (-1e-3..=512.0 + 1e-3).contains(&px.y),
            "globe pitched corner {corner:?} projected outside viewport: {px:?}"
        );
    }

    // On the globe, a wide pitched north-south fit flattens and locks bearing,
    // and projects inside the viewport after `jump_to`.
    let wide_ns = LatLngBounds::hull(ll(0.0, -122.0), ll(60.0, -122.0));
    let globe_ns = map
        .camera_for_lat_lng_bounds(
            &wide_ns,
            &CameraFitOptions { bearing: Some(45.0), pitch: Some(58.0), ..CameraFitOptions::default() },
        )
        .unwrap();
    assert_abs_diff_eq!(globe_ns.bearing.unwrap(), 0.0, epsilon = 1e-6);
    assert_abs_diff_eq!(globe_ns.pitch.unwrap(), 0.0, epsilon = 1e-6);
    map.jump_to(&globe_ns);
    let landed = map.snapshot().view.camera;
    assert_abs_diff_eq!(landed.bearing, globe_ns.bearing.unwrap(), epsilon = 1e-6);
    assert_abs_diff_eq!(landed.pitch, globe_ns.pitch.unwrap(), epsilon = 1e-6);
    assert_abs_diff_eq!(landed.zoom, globe_ns.zoom.unwrap(), epsilon = 1e-6);
    for corner in [wide_ns.northwest(), wide_ns.southwest()] {
        let px = map.pixel_for_lat_lng(&corner);
        assert!(
            (-1e-3..=512.0 + 1e-3).contains(&px.x) && (-1e-3..=512.0 + 1e-3).contains(&px.y),
            "globe corner {corner:?} projected outside viewport: {px:?}"
        );
    }
}

#[test]
fn bounds_predict_the_view_across_the_globe_transition() {
    let queue = Queue::new();
    let mut map = map(&queue);
    map.set_style_json(r#"{"version":8,"projection":{"type":"globe"},"sources":{},"layers":[]}"#).unwrap();
    map.jump_to(&CameraOptions { center: Some(ll(40.0, 0.0)), zoom: Some(0.0), ..Default::default() });
    for zoom in [13.0, 2.0, 11.5, 12.0] {
        let destination = CameraOptions { zoom: Some(zoom), ..Default::default() };
        let predicted = map.lat_lng_bounds_for_camera(&destination).unwrap();
        map.jump_to(&destination);
        assert_abs_diff_eq!(40.0, map.snapshot().view.camera.center.latitude(), epsilon = 1e-9);
        assert_eq!(predicted, map.lat_lng_bounds_for_camera(&CameraOptions::default()).unwrap());
    }
}

#[test]
fn a_fit_from_mercator_to_the_globe_contains_both_points() {
    let queue = Queue::new();
    let mut map = map(&queue);
    map.set_style_json(r#"{"version":8,"projection":{"type":"globe"},"sources":{},"layers":[]}"#).unwrap();
    map.jump_to(&CameraOptions { zoom: Some(13.0), ..Default::default() });
    let points = [ll(40.0, -10.0), ll(50.0, 10.0)];
    map.fit_camera(&CameraFitArea::Coordinates(points.to_vec()), &CameraFitUpdate::default()).unwrap();
    for point in points {
        let pixel = map.pixel_for_lat_lng(&point);
        assert!([pixel.x, pixel.y].iter().all(|p| (-1e-6..=512.000_001).contains(p)), "{pixel:?}");
    }
}
