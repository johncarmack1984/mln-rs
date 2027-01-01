//! The cameras that fit an area in the map's view: where the focal point
//! puts the area, how its margin, maximum zoom and pitch limits frame it,
//! and the area that a camera shows.

use std::time::Duration;

use approx::assert_abs_diff_eq;
use geo_types::{Geometry, GeometryCollection, LineString, MultiPoint, Point, Polygon};
use glam::DVec2;
use mln_style::error::ErrorKind;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::size::Size;
use rstest::rstest;

use crate::camera::{
    AnimationOptions, CameraFitArea, CameraFitOptions, CameraFitUpdate, CameraOptions, CameraSettingsOptions,
    CameraUpdate, CameraUpdateMode, LogicalExtent, NorthOrientation, ViewportOptions,
};
use crate::exec::queue::Queue;
use crate::geo::{EdgeInsets, Focus, ScreenCoordinate};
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

fn set_padding(map: &mut Map, padding: EdgeInsets) {
    map.set_viewport_options(&ViewportOptions { padding: Some(padding), ..ViewportOptions::default() });
}

const MERCATOR: &str = "mercator";
const GLOBE: &str = "vertical-perspective";

/// A map in `projection` whose camera may tilt to 60° and turn freely, with
/// a bottom sheet's padding.
fn map_in(run_loop: &Queue<()>, projection: &str) -> Map {
    let mut map = map(run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.load_style_json(&format!(
        r#"{{"version":8,"projection":{{"type":"{projection}"}},"sources":{{}},"layers":[]}}"#
    ));
    map.process_events();
    set_padding(&mut map, insets(0.0, 0.0, 200.0, 0.0));
    map
}

/// The corners of `bounds` and the middles of its edges. On the flat map
/// its edges draw straight, inside the box of its corners; on the globe, a
/// fit keeps these inside its frame.
fn outline(bounds: &LatLngBounds) -> [LatLng; 8] {
    let (middle_latitude, middle_longitude) =
        (f64::midpoint(bounds.south(), bounds.north()), f64::midpoint(bounds.west(), bounds.east()));
    [
        bounds.northwest(),
        bounds.northeast(),
        bounds.southeast(),
        bounds.southwest(),
        ll(bounds.north(), middle_longitude),
        ll(bounds.south(), middle_longitude),
        ll(middle_latitude, bounds.west()),
        ll(middle_latitude, bounds.east()),
    ]
}

/// Where `map` draws its center: its camera's focus of the way across the
/// visible area.
fn focal_point(map: &Map) -> ScreenCoordinate {
    let view = map.snapshot().view;
    let (padding, focus) = (view.viewport.padding, view.camera.focus);
    ScreenCoordinate::new(
        padding.left + focus.x * (512.0 - padding.left - padding.right),
        padding.top + focus.y * (512.0 - padding.top - padding.bottom),
    )
}

/// The middle of the box around `pixels`.
fn middle(pixels: &[ScreenCoordinate]) -> ScreenCoordinate {
    let (xs, ys) = (pixels.iter().map(|pixel| pixel.x), pixels.iter().map(|pixel| pixel.y));
    let (left, right) = (xs.clone().fold(f64::INFINITY, f64::min), xs.fold(f64::NEG_INFINITY, f64::max));
    let (top, bottom) = (ys.clone().fold(f64::INFINITY, f64::min), ys.fold(f64::NEG_INFINITY, f64::max));
    ScreenCoordinate::new(f64::midpoint(left, right), f64::midpoint(top, bottom))
}

/// Asserts that `map`, moved to `camera`, draws every place of `area` inside
/// the visible area less `margin`, and that zoomed in any further it doesn't.
fn assert_fills_the_frame(map: &mut Map, camera: &CameraOptions, area: &[LatLng], margin: &EdgeInsets) {
    let padding = map.snapshot().view.viewport.padding;
    let (left, top) = (padding.left + margin.left, padding.top + margin.top);
    let (right, bottom) = (512.0 - padding.right - margin.right, 512.0 - padding.bottom - margin.bottom);
    let outside = |pixel: &ScreenCoordinate| {
        [left - pixel.x, pixel.x - right, top - pixel.y, pixel.y - bottom].into_iter().fold(f64::NEG_INFINITY, f64::max)
    };
    map.jump_to(&CameraOptions { zoom: camera.zoom.map(|zoom| zoom + 1e-4), ..*camera });
    let closer: Vec<_> = area.iter().map(|place| map.pixel_for_lat_lng(place).point).collect();
    assert!(closer.iter().any(|pixel| outside(pixel) > 1e-6), "{closer:?} inside {left}, {top}, {right}, {bottom}");
    map.jump_to(camera);
    let pixels: Vec<_> = area.iter().map(|place| map.pixel_for_lat_lng(place).point).collect();
    assert!(pixels.iter().all(|pixel| outside(pixel) <= 1e-6), "{pixels:?} outside {left}, {top}, {right}, {bottom}");
}

/// Asserts that `map` draws the middle of the box around `area` at its focal
/// point.
fn assert_centered(map: &Map, area: &[LatLng]) {
    let pixels: Vec<_> = area.iter().map(|place| map.pixel_for_lat_lng(place).point).collect();
    let (middle, focal) = (middle(&pixels), focal_point(map));
    assert_abs_diff_eq!(middle.x, focal.x, epsilon = 1e-6);
    assert_abs_diff_eq!(middle.y, focal.y, epsilon = 1e-6);
}

/// Asserts that `map`, moved to `camera`, fills the visible area less
/// `margin` with `bounds` ([`assert_fills_the_frame`]) around the middle a
/// fit gives it: on the flat map, the middle of the box around where it
/// draws, at the focal point ([`assert_centered`]), and on the globe its
/// center, which the camera looks at.
fn assert_framed(map: &mut Map, camera: &CameraOptions, bounds: &LatLngBounds, margin: &EdgeInsets) {
    assert_fills_the_frame(map, camera, &outline(bounds), margin);
    if map.transform_state().view().is_globe() {
        let (center, middle) = (camera.center.unwrap(), bounds.center());
        assert_abs_diff_eq!(center.latitude(), middle.latitude(), epsilon = 1e-9);
        assert_abs_diff_eq!(center.longitude(), middle.longitude(), epsilon = 1e-9);
        return;
    }
    assert_centered(map, &outline(bounds));
}

/// The fitted camera has the focus of the options, or else the map's, and
/// draws the area's middle at its focal point, with the area in the visible
/// area left by a bottom sheet's padding and the margin, off the frame's
/// middle when the focus or the margin is, on the flat map, tilted and
/// turned, and on the globe.
#[rstest]
#[case::the_map_s_focus(MERCATOR, Focus::default(), None, insets(20.0, 20.0, 20.0, 20.0), 0.0, 0.0)]
#[case::an_uneven_margin(MERCATOR, Focus::default(), None, insets(0.0, 80.0, 30.0, 10.0), 0.0, 0.0)]
#[case::the_map_s_focus_off_center(MERCATOR, Focus::new(0.25, 0.5), None, insets(20.0, 20.0, 20.0, 20.0), 0.0, 0.0)]
#[case::the_options_focus(
    MERCATOR,
    Focus::default(),
    Some(Focus::new(0.5, 0.75)),
    insets(10.0, 0.0, 0.0, 0.0),
    0.0,
    0.0
)]
#[case::tilted_and_turned(
    MERCATOR,
    Focus::default(),
    Some(Focus::new(0.4, 0.7)),
    insets(0.0, 30.0, 10.0, 0.0),
    30.0,
    50.0
)]
#[case::on_the_globe(GLOBE, Focus::default(), Some(Focus::new(0.4, 0.7)), insets(0.0, 30.0, 10.0, 0.0), 30.0, 0.0)]
#[case::tilted_on_the_globe(
    GLOBE,
    Focus::default(),
    Some(Focus::new(0.5, 0.6)),
    insets(20.0, 20.0, 20.0, 20.0),
    -20.0,
    40.0
)]
fn a_fit_puts_the_area_s_middle_at_the_focal_point_inside_the_visible_area_and_margin(
    #[case] projection: &str,
    #[case] map_focus: Focus,
    #[case] focus: Option<Focus>,
    #[case] margin: EdgeInsets,
    #[case] bearing: f64,
    #[case] pitch: f64,
) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, projection);
    map.jump_to(&CameraOptions { focus: Some(map_focus), ..Default::default() });

    let options = CameraFitOptions { margin, focus, bearing: Some(bearing), pitch: Some(pitch), ..Default::default() };
    let camera = map.camera_for_lat_lng_bounds(&route(), &options).unwrap();
    assert_eq!(camera.focus, Some(focus.unwrap_or(map_focus)));
    assert_abs_diff_eq!(camera.bearing.unwrap(), bearing, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.pitch.unwrap(), pitch, epsilon = 1e-9);
    assert_framed(&mut map, &camera, &route(), &margin);
}

/// A town deeper than it is wide: 2 km from south to north and 530 m across.
fn town() -> LatLngBounds {
    LatLngBounds::hull(ll(47.0, 8.0), ll(47.018, 8.007))
}

/// A tilted camera draws the nearer half of an area larger. Its fit still
/// draws the middle of the box around the area at the focal point and fills
/// the frame, whether the frame's top and bottom or its sides stop the area,
/// and whichever way the camera is turned.
#[rstest]
#[case::deeper_than_the_frame(town(), 0.0, 60.0)]
#[case::less_tilted(town(), 0.0, 45.0)]
#[case::wider_than_the_frame(LatLngBounds::hull(ll(47.0, 8.0), ll(47.006, 8.03)), 0.0, 60.0)]
#[case::turned(LatLngBounds::hull(ll(47.0, 8.0), ll(47.01, 8.0147)), 30.0, 50.0)]
fn a_tilted_fit_centers_the_area_s_picture_and_fills_the_frame(
    #[case] area: LatLngBounds,
    #[case] bearing: f64,
    #[case] pitch: f64,
) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, MERCATOR);

    let options = CameraFitOptions { bearing: Some(bearing), pitch: Some(pitch), ..Default::default() };
    let camera = map.camera_for_lat_lng_bounds(&area, &options).unwrap();
    assert_abs_diff_eq!(camera.pitch.unwrap(), pitch, epsilon = 1e-9);
    assert_framed(&mut map, &camera, &area, &EdgeInsets::default());
}

/// A fit centers the picture along the screen's axes, also where the
/// nearer half of the area isn't the lower one: with the camera rolled, and
/// with north to a side of the screen or down it.
#[rstest]
#[case::rolled(25.0, NorthOrientation::Upwards)]
#[case::rolled_past_a_quarter_turn(-110.0, NorthOrientation::Upwards)]
#[case::north_to_the_right(0.0, NorthOrientation::Rightwards)]
#[case::north_down(0.0, NorthOrientation::Downwards)]
fn a_tilted_fit_centers_the_picture_of_a_rolled_or_reoriented_view(#[case] roll: f64, #[case] north: NorthOrientation) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, MERCATOR);
    map.set_viewport_options(&ViewportOptions { north_orientation: Some(north), ..ViewportOptions::default() });
    map.jump_to(&CameraOptions { roll: Some(roll), ..Default::default() });

    let options = CameraFitOptions { bearing: Some(20.0), pitch: Some(60.0), ..Default::default() };
    let camera = map.camera_for_lat_lng_bounds(&town(), &options).unwrap();
    assert_framed(&mut map, &camera, &town(), &EdgeInsets::default());
}

/// A tilted fit that the maximum zoom stops short of filling the frame
/// still draws the middle of the area's picture at the focal point, at that
/// zoom, rolled too.
#[rstest]
#[case::upright(0.0)]
#[case::rolled(25.0)]
fn a_tilted_fit_stopped_by_the_maximum_zoom_centers_the_area_s_picture(#[case] roll: f64) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, MERCATOR);
    map.jump_to(&CameraOptions { roll: Some(roll), ..Default::default() });

    let options = CameraFitOptions { pitch: Some(60.0), max_zoom: Some(13.0), ..Default::default() };
    let camera = map.camera_for_lat_lng_bounds(&town(), &options).unwrap();
    assert_eq!(camera.zoom, Some(13.0));
    map.jump_to(&camera);
    assert_centered(&map, &outline(&town()));
}

/// A fit with a center, as a navigation camera follows its location with
/// the route ahead in view, draws that location at the focal point and the
/// area around it inside the visible area less the margin, at the highest
/// zoom that keeps it there, on the flat map, tilted and turned, on the
/// globe, and with the focal point on the frame's edge and the area ahead.
#[rstest]
#[case::flat(MERCATOR, Focus::default(), EdgeInsets::default(), 0.0, 0.0, ll(35.5, -124.0))]
#[case::low_in_the_margin(MERCATOR, Focus::new(0.5, 0.75), insets(40.0, 10.0, 0.0, 10.0), 0.0, 0.0, ll(35.5, -124.0))]
#[case::following(MERCATOR, Focus::new(0.5, 0.75), insets(40.0, 10.0, 0.0, 10.0), 30.0, 50.0, ll(35.5, -124.0))]
#[case::on_the_globe(GLOBE, Focus::new(0.5, 0.75), insets(40.0, 10.0, 0.0, 10.0), 30.0, 0.0, ll(35.5, -124.0))]
#[case::following_on_the_globe(
    GLOBE,
    Focus::new(0.5, 0.75),
    insets(40.0, 10.0, 0.0, 10.0),
    -20.0,
    40.0,
    ll(35.5, -124.0)
)]
#[case::on_the_frame_s_edge(MERCATOR, Focus::new(0.5, 1.0), insets(40.0, 10.0, 0.0, 10.0), 0.0, 40.0, ll(34.0, -120.0))]
fn a_fit_with_a_center_draws_it_at_the_focal_point_with_the_area_inside(
    #[case] projection: &str,
    #[case] focus: Focus,
    #[case] margin: EdgeInsets,
    #[case] bearing: f64,
    #[case] pitch: f64,
    #[case] center: LatLng,
) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, projection);
    let fit = CameraFitOptions {
        margin,
        focus: Some(focus),
        center: Some(center),
        bearing: Some(bearing),
        pitch: Some(pitch),
        ..Default::default()
    };

    map.fit_camera(&CameraFitArea::Bounds(route()), &CameraFitUpdate { fit, ..CameraFitUpdate::default() }).unwrap();
    let camera = map.snapshot().view.camera;
    assert_eq!(camera.focus, focus);
    assert_abs_diff_eq!(camera.center.latitude(), center.latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(camera.center.longitude(), center.longitude(), epsilon = 1e-9);
    let (drawn, focal) = (map.pixel_for_lat_lng(&center).point, focal_point(&map));
    assert_abs_diff_eq!(drawn.x, focal.x, epsilon = 1e-6);
    assert_abs_diff_eq!(drawn.y, focal.y, epsilon = 1e-6);
    let fitted = CameraOptions::from(camera);
    assert_fills_the_frame(&mut map, &fitted, &outline(&route()), &margin);
}

/// An empty area, a focus or a margin that isn't valid, and a margin that
/// leaves no frame or the focal point outside it, with a center or without,
/// fit no camera, and a fit of them leaves the camera where it is.
#[test]
fn a_fit_of_no_area_or_into_no_room_fails() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    set_padding(&mut map, insets(0.0, 256.0, 0.0, 0.0));
    let crowded = CameraFitOptions { margin: insets(0.0, 0.0, 0.0, 256.0), ..CameraFitOptions::default() };
    let crowded_around = CameraFitOptions { center: Some(ll(37.0, -120.0)), ..crowded };
    let past_the_margin = CameraFitOptions {
        focus: Some(Focus::new(0.1, 0.5)),
        margin: insets(0.0, 30.0, 0.0, 0.0),
        ..CameraFitOptions::default()
    };
    let past_the_margin_around = CameraFitOptions { center: Some(ll(37.0, -120.0)), ..past_the_margin };
    let outside = CameraFitOptions { focus: Some(Focus::new(0.5, 1.5)), ..CameraFitOptions::default() };
    let no_margin = CameraFitOptions { margin: insets(f64::NAN, 0.0, 0.0, 0.0), ..CameraFitOptions::default() };
    let empty_geometry = CameraFitArea::Geometry(Geometry::GeometryCollection(GeometryCollection(Vec::new())));
    let before = map.snapshot().view.camera;
    for (area, options) in [
        (CameraFitArea::Bounds(route()), crowded),
        (CameraFitArea::Bounds(route()), crowded_around),
        (CameraFitArea::Bounds(route()), past_the_margin),
        (CameraFitArea::Bounds(route()), past_the_margin_around),
        (CameraFitArea::Bounds(route()), outside),
        (CameraFitArea::Bounds(route()), no_margin),
        (CameraFitArea::Coordinates(Vec::new()), CameraFitOptions::default()),
        (empty_geometry, CameraFitOptions::default()),
    ] {
        let what = format!("{area:?} {options:?}");
        assert_eq!(ErrorKind::InvalidArgument, map.camera_for(&area, &options).unwrap_err().kind(), "{what}");
        let update = CameraFitUpdate { fit: options, ..CameraFitUpdate::default() };
        assert_eq!(ErrorKind::InvalidArgument, map.fit_camera(&area, &update).unwrap_err().kind(), "{what}");
        assert_eq!(map.snapshot().view.camera, before, "{what}");
    }
}

/// A fit without a focus leaves the running changes of the focus alone,
/// also one that goes with an anchored zoom, whose center the fit takes.
#[rstest]
#[case::an_ease(None)]
#[case::an_anchored_zoom(Some(ScreenCoordinate::new(10.0, 10.0)))]
fn a_fit_without_a_focus_leaves_a_running_change_of_the_focus_running(#[case] anchor: Option<ScreenCoordinate>) {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    let focus = Focus::new(0.5, 0.75);
    let zoom = anchor.map(|_| 4.0);
    let camera = CameraOptions { focus: Some(focus), zoom, anchor, ..Default::default() };
    let animation = AnimationOptions::new(Duration::from_secs(60));
    let mode = CameraUpdateMode::Ease;
    let sliding = map.update_camera(&CameraUpdate { mode, camera, animation, ..CameraUpdate::default() });

    let area = CameraFitArea::Coordinates(vec![ll(37.0, -120.0), ll(38.0, -119.0)]);
    map.fit_camera(&area, &CameraFitUpdate::default()).unwrap();
    assert!(map.drain_command_ends().all(|end| end.command != sliding));
    map.cancel_transitions();
    assert!(map.drain_command_ends().any(|end| end.command == sliding));
}

/// The fitted camera sets every field that decides what it shows, so that
/// moving to it later shows the same view.
#[test]
fn a_fit_sets_the_focus_bearing_and_pitch_it_fits_at() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    let focus = Focus::new(0.4, 0.7);
    map.jump_to(&CameraOptions { focus: Some(focus), bearing: Some(30.0), pitch: Some(10.0), ..Default::default() });

    let camera = map.camera_for_lat_lng_bounds(&route(), &CameraFitOptions::default()).unwrap();
    assert_abs_diff_eq!(camera.bearing.unwrap(), 30.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.pitch.unwrap(), 10.0, epsilon = 1e-9);
    assert_eq!(camera.focus, Some(focus));
}

/// One point has no extent to fill the view with, so its fit stops at the
/// maximum zoom of the options, or else of the map, also with the point as
/// its center.
#[rstest]
#[case::its_middle(None, 0.0)]
#[case::its_middle_tilted(None, 50.0)]
#[case::a_center_on_it(Some(ll(37.0, -120.0)), 0.0)]
fn a_fit_of_one_point_stops_at_the_maximum_zoom(#[case] center: Option<LatLng>, #[case] pitch: f64) {
    let run_loop = Queue::<()>::new();
    let map = map(&run_loop);
    let point = [ll(37.0, -120.0)];
    let fit = CameraFitOptions { center, pitch: Some(pitch), ..Default::default() };

    let unbounded = map.camera_for_lat_lngs(&point, &fit).unwrap();
    assert_eq!(unbounded.zoom, Some(map.transform_state().limits().max_zoom));

    let options = CameraFitOptions { max_zoom: Some(15.0), ..fit };
    let capped = map.camera_for_lat_lngs(&point, &options).unwrap();
    assert_eq!(capped.zoom, Some(15.0));
    let fitted = capped.center.unwrap();
    assert_abs_diff_eq!(fitted.latitude(), 37.0, epsilon = 1e-9);
    assert_abs_diff_eq!(fitted.longitude(), -120.0, epsilon = 1e-9);

    // The map's limits still apply.
    let below = CameraFitOptions { max_zoom: Some(-5.0), ..fit };
    let zoom = map.camera_for_lat_lngs(&point, &below).unwrap().zoom.unwrap();
    assert_eq!(zoom, map.transform_state().min_zoom());
}

/// An area that needs a lower zoom than the map's limits allow, whether it
/// spans the world, lies far from the fit's center, or reaches past a center
/// on the frame's edge, as its own middle is there, gets the lowest zoom
/// they do, tilted too.
#[rstest]
#[case::its_middle(LatLngBounds::hull(ll(-60.0, -170.0), ll(70.0, 170.0)), None, Focus::default(), 0.0)]
#[case::its_middle_tilted(LatLngBounds::hull(ll(-60.0, -170.0), ll(70.0, 170.0)), None, Focus::default(), 50.0)]
#[case::its_middle_on_the_frame_s_edge(route(), None, Focus::new(0.0, 0.5), 0.0)]
#[case::its_middle_on_the_frame_s_edge_tilted(route(), None, Focus::new(0.0, 0.5), 50.0)]
#[case::a_center_far_from_it(route(), Some(ll(-30.0, 100.0)), Focus::default(), 0.0)]
#[case::past_a_center_on_the_frame_s_edge(route(), Some(ll(37.0, -120.0)), Focus::new(0.5, 1.0), 0.0)]
fn a_fit_that_needs_a_zoom_below_the_limits_gets_the_lowest(
    #[case] area: LatLngBounds,
    #[case] center: Option<LatLng>,
    #[case] focus: Focus,
    #[case] pitch: f64,
) {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        min_zoom: Some(5.0),
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        ..Default::default()
    })
    .unwrap();

    let options = CameraFitOptions { center, focus: Some(focus), pitch: Some(pitch), ..Default::default() };
    let camera = map.camera_for_lat_lng_bounds(&area, &options).unwrap();
    assert_abs_diff_eq!(camera.zoom.unwrap(), 5.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.pitch.unwrap(), pitch, epsilon = 1e-9);
    if let Some(center) = center {
        assert_eq!(camera.center, Some(center));
    }
}

/// A tilted fit frames an area behind the camera, also where the map's
/// minimum zoom is above the zoom that would bring the area in front of the
/// camera where it stands.
#[test]
fn a_tilted_fit_frames_an_area_behind_the_camera() {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, MERCATOR);
    map.set_camera_settings(&CameraSettingsOptions { min_zoom: Some(10.0), ..Default::default() }).unwrap();
    map.jump_to(&CameraOptions {
        center: Some(ll(45.0, 0.0)),
        zoom: Some(14.0),
        pitch: Some(60.0),
        ..Default::default()
    });
    // A town 150 km south of the center, which at zoom 10 is behind the
    // camera.
    let town = LatLngBounds::hull(ll(43.56, -0.13), ll(43.74, 0.13));

    let camera = map.camera_for_lat_lng_bounds(&town, &CameraFitOptions::default()).unwrap();
    assert_abs_diff_eq!(camera.pitch.unwrap(), 60.0, epsilon = 1e-9);
    assert_framed(&mut map, &camera, &town, &EdgeInsets::default());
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
    assert_eq!(ErrorKind::InvalidArgument, map.camera_for_geometry(&past_the_pole, &options).unwrap_err().kind());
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

/// Box zoom draws the box's middle at the focal point, as large as the
/// visible area's edge nearer the focal point allows on each axis, and makes
/// no move where the focal point is on the visible area's edge.
#[test]
fn a_box_zoom_fits_the_box_around_the_focal_point() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    // The visible area runs from x = 112 to 512, so the focal point is 100
    // px from its left edge.
    set_padding(&mut map, insets(0.0, 112.0, 0.0, 0.0));
    map.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(4.0),
        focus: Some(Focus::new(0.25, 0.5)),
        ..Default::default()
    });
    let (a, b) = (ScreenCoordinate::new(180.0, 231.0), ScreenCoordinate::new(230.0, 281.0));
    let (_, zoom) = map.view_converter().camera_for_box(a, b).unwrap();
    assert_abs_diff_eq!(6.0, zoom, epsilon = 1e-9);

    map.jump_to(&CameraOptions { focus: Some(Focus::new(0.0, 0.5)), ..Default::default() });
    assert_eq!(None, map.view_converter().camera_for_box(a, b));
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
        let px = after.pixel_for_lat_lng(&corner).point;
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
        let px = after_diag.pixel_for_lat_lng(&corner).point;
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
            let px = after_tilted.pixel_for_lat_lng(&corner).point;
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
            high_zoom: 9.0,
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
        let px = map.pixel_for_lat_lng(&corner).point;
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
        let px = map.pixel_for_lat_lng(&corner).point;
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

/// Where `map` draws `place`: its pixel, and whether the view draws the
/// ground there, in front of the camera, nearer than the far plane, and on
/// the globe on the side of the planet the camera sees.
fn drawn(map: &Map, place: &LatLng) -> (ScreenCoordinate, bool) {
    let view = map.transform_state().view();
    let (pixel, clip) = view.lat_lng_to_screen_coordinate_with_clip(place);
    (pixel, clip.w > 0.0 && clip.z / clip.w <= 1.0 + 1e-9 && !view.is_location_occluded(place))
}

/// A map in `projection` whose camera may tilt to 85°.
fn steep_map_in(run_loop: &Queue<()>, projection: &str) -> Map {
    let mut map = map(run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(85.0)),
        ..Default::default()
    })
    .unwrap();
    map.load_style_json(&format!(
        r#"{{"version":8,"projection":{{"type":"{projection}"}},"sources":{{}},"layers":[]}}"#
    ));
    map.process_events();
    map
}

/// A tilted fit with a center low in the view, as a navigation camera
/// follows its location, with the horizon inside the frame, puts a place
/// far ahead on the horizon, where the view draws it, from any zoom.
#[rstest]
#[case::from_afar(2.0)]
#[case::from_near_the_ground(20.0)]
fn a_tilted_fit_keeps_the_area_under_the_horizon(#[case] from: f64) {
    let run_loop = Queue::<()>::new();
    let mut map = steep_map_in(&run_loop, MERCATOR);
    map.jump_to(&CameraOptions { zoom: Some(from), ..Default::default() });
    let ahead = ll(1.0, 0.0);
    let options = CameraFitOptions {
        center: Some(ll(0.0, 0.0)),
        focus: Some(Focus::new(0.5, 0.9)),
        pitch: Some(60.0),
        ..Default::default()
    };

    let camera = map.camera_for_lat_lngs(&[ahead], &options).unwrap();
    map.jump_to(&camera);
    let (pixel, drawn) = drawn(&map, &ahead);
    assert!(drawn, "not drawn by {camera:?}");
    let horizon = focal_point(&map).y - map.transform_state().view().sea_level_reach();
    assert!(horizon > 0.0, "the horizon is above the view");
    assert_abs_diff_eq!(pixel.y, horizon, epsilon = 1e-6);
}

/// A fit without a center, with the flat map's horizon inside the frame,
/// draws every point inside the frame and nearer than the far plane.
#[test]
fn a_fit_under_the_horizon_draws_every_point_inside_the_frame() {
    let run_loop = Queue::<()>::new();
    let mut map = steep_map_in(&run_loop, MERCATOR);
    let points = [ll(30.0, 0.0), ll(45.0, 0.0)];

    let camera =
        map.camera_for_lat_lngs(&points, &CameraFitOptions { pitch: Some(85.0), ..Default::default() }).unwrap();
    map.jump_to(&camera);
    for point in points {
        let (pixel, drawn) = drawn(&map, &point);
        assert!(drawn, "{point:?} not drawn by {camera:?}");
        assert!([pixel.x, pixel.y].iter().all(|p| (-1e-6..=512.000_001).contains(p)), "{point:?} at {pixel:?}");
    }
}

/// A steep fit of an area that reaches the horizon before it fills the
/// frame draws the area's far end on the horizon and the middle of its
/// picture at the focal point, rolled too.
#[rstest]
#[case::upright(0.0)]
#[case::rolled(20.0)]
fn a_steep_fit_centers_the_area_s_picture_under_the_horizon(#[case] roll: f64) {
    let run_loop = Queue::<()>::new();
    let mut map = steep_map_in(&run_loop, MERCATOR);
    map.jump_to(&CameraOptions { roll: Some(roll), ..Default::default() });
    let points = [ll(0.0, 0.0), ll(1.0, 0.0)];

    let camera =
        map.camera_for_lat_lngs(&points, &CameraFitOptions { pitch: Some(75.0), ..Default::default() }).unwrap();
    map.jump_to(&camera);
    assert_centered(&map, &points);
    let (view, focal) = (map.transform_state().view(), focal_point(&map));
    let up_the_map = |point: &LatLng| {
        let pixel = map.pixel_for_lat_lng(point).point;
        view.up_the_map().dot(DVec2::new(pixel.x - focal.x, focal.y - pixel.y))
    };
    let farthest = points.iter().map(up_the_map).fold(f64::NEG_INFINITY, f64::max);
    assert_abs_diff_eq!(farthest, view.sea_level_reach(), epsilon = 1e-6);
}

/// A steep fit whose focal point is near the top of the view still has room
/// under the horizon, which moves up with the focal point.
#[test]
fn a_steep_fit_with_a_high_focal_point_draws_every_point() {
    let run_loop = Queue::<()>::new();
    let mut map = steep_map_in(&run_loop, MERCATOR);
    let points = [ll(0.0, 0.0), ll(1.0, 0.0)];

    let camera = map
        .camera_for_lat_lngs(
            &points,
            &CameraFitOptions { pitch: Some(85.0), focus: Some(Focus::new(0.5, 0.05)), ..Default::default() },
        )
        .unwrap();
    assert!(camera.zoom.unwrap() > map.transform_state().min_zoom(), "{camera:?}");
    map.jump_to(&camera);
    for point in points {
        let (pixel, drawn) = drawn(&map, &point);
        assert!(drawn, "{point:?} not drawn by {camera:?}");
        assert!([pixel.x, pixel.y].iter().all(|p| (-1e-6..=512.000_001).contains(p)), "{point:?} at {pixel:?}");
    }
}

/// A fit around a center on the frame's edge fits a route that starts at
/// the center as it fits the rest of the route: the center itself needs no
/// room.
#[rstest]
#[case::flat(MERCATOR)]
#[case::on_the_globe(GLOBE)]
fn a_fit_around_a_center_on_the_frame_s_edge_fits_a_route_from_the_center(#[case] projection: &str) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, projection);
    set_padding(&mut map, EdgeInsets::default());
    map.jump_to(&CameraOptions { zoom: Some(10.0), ..Default::default() });
    let (here, ahead) = (ll(2.1, -122.0), ll(2.2, -122.0));
    let options = CameraFitOptions { center: Some(here), focus: Some(Focus::new(0.5, 1.0)), ..Default::default() };

    let from_here = map.camera_for_lat_lngs(&[here, ahead], &options).unwrap();
    let ahead_alone = map.camera_for_lat_lngs(&[ahead], &options).unwrap();
    assert_abs_diff_eq!(from_here.zoom.unwrap(), ahead_alone.zoom.unwrap(), epsilon = 1e-6);
    assert!(from_here.zoom.unwrap() > 10.0, "{from_here:?}");
}

/// A fit around a center at the bottom of a visible area that fractional
/// padding leaves, as a sheet sliding up does, has its focal point inside the
/// frame.
#[test]
fn a_fit_around_a_center_on_the_edge_of_a_fractional_visible_area_fits() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    set_padding(&mut map, insets(100.1, 0.0, 50.2, 0.0));
    let options =
        CameraFitOptions { center: Some(ll(34.0, -120.0)), focus: Some(Focus::new(0.5, 1.0)), ..Default::default() };

    let camera = map.camera_for_lat_lng_bounds(&route(), &options).unwrap();
    assert_fills_the_frame(&mut map, &camera, &outline(&route()), &EdgeInsets::default());
}

/// A fit on the globe looks at points spread over one side of the planet
/// from the middle of them, which shows them all, though most of them crowd
/// at one end, the middle of their latitudes and longitudes looks away from
/// one, or one between the ends lies off their middle.
#[rstest]
#[case::crowded_at_one_end(&[ll(0.0, 0.0), ll(0.0, 1.0), ll(0.0, 2.0), ll(0.0, 120.0)])]
#[case::far_apart_across_latitudes(&[ll(-40.0, -75.0), ll(80.0, 75.0)])]
#[case::one_off_the_middle(&[ll(0.0, -45.0), ll(0.0, 0.0), ll(0.0, 115.0)])]
fn a_globe_fit_shows_points_spread_over_one_side_of_the_planet(#[case] points: &[LatLng]) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, GLOBE);

    let camera = map.camera_for_lat_lngs(points, &CameraFitOptions::default()).unwrap();
    map.jump_to(&camera);
    for point in points {
        assert!(drawn(&map, point).1, "{point:?} not drawn by {camera:?}");
    }
}

/// A fit of a place at sea level above a center under it, which no side of
/// the frame keeps from the camera, keeps the place where the view draws
/// it, past its near plane.
#[rstest]
#[case::flat(MERCATOR)]
#[case::on_the_globe(GLOBE)]
fn a_fit_over_a_center_under_sea_level_keeps_the_area_in_front_of_the_near_plane(#[case] projection: &str) {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, projection);
    map.jump_to(&CameraOptions { center_altitude: Some(-100.0), ..Default::default() });
    let above = ll(0.0, 0.0);

    let camera = map.camera_for_lat_lngs(&[above], &CameraFitOptions::default()).unwrap();
    map.jump_to(&camera);
    let (_, clip) = map.transform_state().view().lat_lng_to_screen_coordinate_with_clip(&above);
    assert!(clip.w > 0.0 && clip.z >= -1e-6, "{clip:?} at {camera:?}");
}

/// A tilted fit over a center under sea level that the near plane stops
/// short of filling the frame still keeps every point in front of the near
/// plane and draws the middle of their picture at the focal point.
#[test]
fn a_tilted_fit_stopped_by_the_near_plane_centers_the_area_s_picture() {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, MERCATOR);
    set_padding(&mut map, EdgeInsets::default());
    map.jump_to(&CameraOptions { center_altitude: Some(-100.0), ..Default::default() });
    let points = [ll(-3e-6, 0.0), ll(3e-6, 0.0)];

    let camera =
        map.camera_for_lat_lngs(&points, &CameraFitOptions { pitch: Some(60.0), ..Default::default() }).unwrap();
    assert!(camera.zoom.unwrap() < map.transform_state().limits().max_zoom);
    map.jump_to(&camera);
    for point in &points {
        let (_, clip) = map.transform_state().view().lat_lng_to_screen_coordinate_with_clip(point);
        assert!(clip.w > 0.0 && clip.z >= -1e-6, "{clip:?} at {camera:?}");
    }
    let pixels = points.map(|place| map.pixel_for_lat_lng(&place).point);
    let (middle, focal) = (middle(&pixels), focal_point(&map));
    assert_abs_diff_eq!(middle.x, focal.x, epsilon = 1e-4);
    assert_abs_diff_eq!(middle.y, focal.y, epsilon = 1e-4);
}

/// A tilted fit whose zoom lowers the pitch that the map's limits allow,
/// which changes the zoom that fits, settles at the pitch its own zoom
/// allows, as a navigation camera's does with its location low in the view
/// and the route far ahead.
#[rstest]
#[case::a_place_ahead(Focus::default(), 0.1)]
#[case::a_route_far_ahead_of_a_location_low_in_the_view(Focus::new(0.5, 0.75), 0.25)]
fn a_tilted_fit_settles_at_the_pitch_its_zoom_allows(#[case] focus: Focus, #[case] ahead: f64) {
    let run_loop = Queue::<()>::new();
    let map = map(&run_loop);
    let options =
        CameraFitOptions { center: Some(ll(0.0, 0.0)), focus: Some(focus), pitch: Some(60.0), ..Default::default() };

    let camera = map.camera_for_lat_lngs(&[ll(ahead, 0.0)], &options).unwrap();
    let limit = crate::camera::PitchLimit::DEFAULT.at(camera.zoom.unwrap());
    assert!(limit > 30.0, "{camera:?}");
    assert_abs_diff_eq!(camera.pitch.unwrap(), limit, epsilon = 1e-3);
}

/// A fit under a center raised above the ground fills the frame as one at
/// sea level does.
#[test]
fn a_fit_under_a_raised_center_fills_the_frame() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.jump_to(&CameraOptions { center_altitude: Some(100.0), ..Default::default() });
    let points = [ll(0.0, -0.0004), ll(0.0, 0.0004)];

    let camera = map.camera_for_lat_lngs(&points, &CameraFitOptions::default()).unwrap();
    assert_fills_the_frame(&mut map, &camera, &points, &EdgeInsets::default());
}

/// A tilted fit under a raised center fills the frame too, and draws the
/// middle of the area's picture within a twentieth of a pixel of the focal
/// point: a center's altitude is more pixels the nearer the pole it stands,
/// so the map doesn't move quite rigidly under a camera that moves north.
#[test]
fn a_tilted_fit_under_a_raised_center_fills_the_frame() {
    let run_loop = Queue::<()>::new();
    let mut map = map_in(&run_loop, MERCATOR);
    map.jump_to(&CameraOptions { center_altitude: Some(300.0), ..Default::default() });

    let camera =
        map.camera_for_lat_lng_bounds(&town(), &CameraFitOptions { pitch: Some(60.0), ..Default::default() }).unwrap();
    assert_fills_the_frame(&mut map, &camera, &outline(&town()), &EdgeInsets::default());
    let pixels = outline(&town()).map(|place| map.pixel_for_lat_lng(&place).point);
    let (middle, focal) = (middle(&pixels), focal_point(&map));
    assert_abs_diff_eq!(middle.x, focal.x, epsilon = 0.05);
    assert_abs_diff_eq!(middle.y, focal.y, epsilon = 0.05);
}

/// A fit on the globe of an area more than half way around the planet looks
/// at its middle, not at the middle of the rest of the planet, wherever on
/// the planet the area is.
#[rstest]
#[case::coordinates(CameraFitArea::Coordinates(vec![ll(0.0, -100.0), ll(0.0, 0.0), ll(0.0, 100.0)]), 0.0)]
#[case::coordinates_farther_east(
    CameraFitArea::Coordinates(vec![ll(0.0, -55.0), ll(0.0, 45.0), ll(0.0, 145.0)]),
    45.0
)]
#[case::bounds(CameraFitArea::Bounds(LatLngBounds::hull(ll(-10.0, -100.0), ll(10.0, 100.0))), 0.0)]
fn a_globe_fit_of_an_area_more_than_half_way_around_looks_at_its_middle(
    #[case] area: CameraFitArea,
    #[case] longitude: f64,
) {
    let run_loop = Queue::<()>::new();
    let map = map_in(&run_loop, GLOBE);

    let center = map.camera_for(&area, &CameraFitOptions::default()).unwrap().center.unwrap();
    assert_abs_diff_eq!(center.latitude(), 0.0, epsilon = 1e-9);
    assert_abs_diff_eq!(center.longitude(), longitude, epsilon = 1e-9);
}

/// A fit on the globe keeps every point it is given inside the frame, not
/// only the corners of their bounds.
#[test]
fn a_globe_fit_keeps_every_point_inside_the_frame() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.load_style_json(&format!(r#"{{"version":8,"projection":{{"type":"{GLOBE}"}},"sources":{{}},"layers":[]}}"#));
    map.process_events();
    map.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        focus: Some(Focus::new(0.75, 0.5)),
        ..Default::default()
    });
    let points = [ll(-20.0, 30.0), ll(0.0, 30.0), ll(60.0, 30.0)];

    let camera = map.camera_for_lat_lngs(&points, &CameraFitOptions::default()).unwrap();
    assert_fills_the_frame(&mut map, &camera, &points, &EdgeInsets::default());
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
        let pixel = map.pixel_for_lat_lng(&point).point;
        assert!([pixel.x, pixel.y].iter().all(|p| (-1e-6..=512.000_001).contains(p)), "{pixel:?}");
    }
}
