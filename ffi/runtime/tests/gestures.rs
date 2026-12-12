//! A runtime map over terrain as the camera that `mln_engine::gestures`'
//! recognizer moves, reading the ground published beside its snapshot after a
//! rendered still image.

use mln_engine::geo::ScreenCoordinate;
use mln_engine::gestures::{DragAction, GestureCamera, GestureRecognizer, Input, PointerFlags, PointerKind};
use mln_style::geo::{LatLng, WrapMode};

use crate::support::{level_terrain_map, runtime, serve_level_dem, wait};

fn at(x: f64, y: f64) -> ScreenCoordinate {
    ScreenCoordinate::new(x, y)
}

/// A box zoom over terrain centers on the ground under the box's middle,
/// which the map publishes beside its snapshot for the recognizer's reads:
/// here ground 1000 m high under a center that the terrain doesn't clamp,
/// at sea level. The map's projection converts on that ground too.
#[test]
fn a_box_zoom_over_terrain_centers_on_the_boxed_ground() {
    let runtime = runtime();
    serve_level_dem(&runtime);
    let map = level_terrain_map(&runtime);
    // The still draws the terrain, and the map publishes its ground.
    wait(|r| map.request_still_image(r));
    let snapshot = map.snapshot().unwrap();
    assert_eq!(0.0, snapshot.view.camera.center_altitude);

    // The box from (78, 150) to (178, 250) lies in the foreground on the
    // 1000 m terrain plateau. Because the map is pitched 60°, the ground
    // footprint is centered on the midpoint of the 1000 m ground bounds
    // (distinct from sea level) and zooms deeper than flat 2D screen ratios.
    let middle = at(128.0, 200.0);
    let state = snapshot.view.to_state().unwrap();
    let view = state.view();
    let at_height = |pt: ScreenCoordinate, h: f64| {
        let up = ScreenCoordinate::new(pt.x, f64::from(view.size().height) - pt.y);
        view.screen_coordinate_to_lat_lng_at(&up, h, WrapMode::Unwrapped).unwrap()
    };
    let ground = at_height(middle, 1000.0);
    let sea_level = at_height(middle, 0.0);
    let near = |a: LatLng, b: LatLng, tolerance: f64| {
        (a.latitude() - b.latitude()).abs() <= tolerance && (a.longitude() - b.longitude()).abs() <= tolerance
    };
    assert!(!near(ground, sea_level, 1e-3), "{ground:?} {sea_level:?}");
    let under = GestureCamera::lat_lng_for_pixel(&map, middle).unwrap();
    assert!(near(under, ground, 1e-6), "{under:?}, not {ground:?}");
    let projected = map.view_converter(None).unwrap().lat_lng_for_pixel(&middle, WrapMode::Unwrapped).unwrap();
    assert_eq!(under, projected);

    let corners = [at(78.0, 150.0), at(178.0, 150.0), at(178.0, 250.0), at(78.0, 250.0)];
    let ground_corners = corners.map(|pt| at_height(pt, 1000.0));
    let sea_corners = corners.map(|pt| at_height(pt, 0.0));
    let bounds_mid = |pts: &[LatLng; 4]| {
        let min_lat = pts.iter().map(LatLng::latitude).fold(f64::INFINITY, f64::min);
        let max_lat = pts.iter().map(LatLng::latitude).fold(f64::NEG_INFINITY, f64::max);
        let min_lon = pts.iter().map(LatLng::longitude).fold(f64::INFINITY, f64::min);
        let max_lon = pts.iter().map(LatLng::longitude).fold(f64::NEG_INFINITY, f64::max);
        LatLng::new(f64::midpoint(min_lat, max_lat), f64::midpoint(min_lon, max_lon)).unwrap()
    };
    let ground_mid = bounds_mid(&ground_corners);
    let sea_mid = bounds_mid(&sea_corners);
    assert!(!near(ground_mid, sea_mid, 1e-3), "{ground_mid:?} {sea_mid:?}");

    let mut gestures = GestureRecognizer::new(map.clone());
    gestures.handle(
        Input::PointerDown {
            id: 1,
            kind: PointerKind::Mouse,
            position: at(78.0, 150.0),
            drag_action: DragAction::BoxZoom,
            flags: PointerFlags::default(),
        },
        0.0,
    );
    gestures.handle(Input::PointerMove { id: 1, position: at(178.0, 250.0) }, 16.0);
    gestures.handle(Input::PointerUp { id: 1, position: at(178.0, 250.0) }, 32.0);
    // A still map's ease ends with the next still.
    wait(|r| map.request_still_image(r));
    let boxed = wait(|r| map.camera(r)).camera;
    assert!(near(boxed.center, ground_mid, 1e-4), "{:?}, not {ground_mid:?}", boxed.center);
    assert!(!near(boxed.center, sea_mid, 1e-3), "{:?} fell back to sea level", boxed.center);
    // The foreground terrain box covers less ground per pixel than the map
    // center, so perspective-aware box zoom zooms deeper than flat `log2(2.56)`.
    assert!(boxed.zoom > 12.0 + 2.56f64.log2(), "zoom={}", boxed.zoom);

    wait(|r| map.release(r));
}
