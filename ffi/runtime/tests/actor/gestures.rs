//! A runtime map as the camera that `mln_engine::gestures`' recognizer moves
//! without drawing: its reads come from the published snapshot, and its
//! commands go out without waiting.

use approx::assert_abs_diff_eq;
use mln_engine::camera::{CameraOptions, CameraUpdate};
use mln_engine::geo::ScreenCoordinate;
use mln_engine::gestures::{DragAction, GestureCamera, GestureRecognizer, Input, PointerFlags, PointerKind};
use mln_style::geo::LatLng;
use mln_style::size::Size;

use crate::support::{map, runtime, wait};

fn at(x: f64, y: f64) -> ScreenCoordinate {
    ScreenCoordinate::new(x, y)
}

#[test]
fn the_recognizer_reads_and_moves_a_runtime_map() {
    let runtime = runtime();
    let map = map(&runtime);
    let center = LatLng::new(10.0, 20.0).unwrap();
    let update = CameraUpdate {
        camera: CameraOptions { center: Some(center), zoom: Some(4.0), ..Default::default() },
        ..Default::default()
    };
    wait(|r| map.update_camera(update, r));

    // The reads are the snapshot's: the map is 256 pixels square.
    assert_eq!(GestureCamera::viewport(&map), Size::new(256, 256));
    assert_eq!(GestureCamera::camera(&map).zoom, Some(4.0));
    let range = GestureCamera::zoom_range(&map);
    assert!(range.min <= 4.0 && 4.0 <= range.max, "{range:?}");
    let under = GestureCamera::lat_lng_for_pixel(&map, at(128.0, 128.0)).unwrap();
    assert_abs_diff_eq!(under.latitude(), 10.0, epsilon = 1e-6);
    assert_abs_diff_eq!(under.longitude(), 20.0, epsilon = 1e-6);

    // A drag to the right moves the map's content right: the center goes west.
    let mut gestures = GestureRecognizer::new(map.clone());
    let down = Input::PointerDown {
        id: 1,
        kind: PointerKind::Mouse,
        position: at(100.0, 128.0),
        drag_action: DragAction::Pan,
        flags: PointerFlags::default(),
    };
    gestures.handle(down, 0.0);
    for step in 1..=10 {
        let position = at(100.0 + 10.0 * f64::from(step), 128.0);
        gestures.handle(Input::PointerMove { id: 1, position }, 16.0 * f64::from(step));
    }
    // Held still past the release window, so no glide follows.
    gestures.handle(Input::PointerUp { id: 1, position: at(200.0, 128.0) }, 1000.0);
    let moved = wait(|r| map.camera(r)).camera;
    assert!(moved.center.longitude() < 20.0, "{:?}", moved.center);
    assert_abs_diff_eq!(moved.zoom, 4.0, epsilon = 1e-9);

    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}

/// A map of [`map`]'s, in the identity projection, whose square spans lng
/// -90 to 90 and lat -90 to 90, centered on `[lng, lat]` at `zoom`.
fn identity_map(runtime: &mln_runtime::Runtime, [lng, lat]: [f64; 2], zoom: f64) -> mln_runtime::Map {
    let map = map(runtime);
    wait(|r| {
        map.set_style_json(
            format!(
                r#"{{"version":8,"projection":{{"type":"identity"}},"center":[{lng},{lat}],"zoom":{zoom},"sources":{{}},"layers":[]}}"#
            ),
            r,
        )
    });
    map
}

/// The recognizer reads a runtime map's points in the projection it draws
/// in: at zoom 1 the identity's 180 degrees are 1024 pixels, so 64 pixels
/// right of and above the center are 11.25 degrees east and north of it.
#[test]
fn the_recognizer_reads_a_runtime_map_in_its_registered_projection() {
    let runtime = runtime();
    let map = identity_map(&runtime, [45.0, 45.0], 1.0);

    let under = GestureCamera::lat_lng_for_pixel(&map, at(192.0, 64.0)).unwrap();
    assert_abs_diff_eq!(56.25, under.latitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(56.25, under.longitude(), epsilon = 1e-6);
    let projected = map.view_converter(None).unwrap().pixel_for_lat_lng(&LatLng::new(56.25, 56.25).unwrap());
    assert_abs_diff_eq!(192.0, projected.x, epsilon = 1e-6);
    assert_abs_diff_eq!(64.0, projected.y, epsilon = 1e-6);
    let range = GestureCamera::zoom_range(&map);
    assert!(range.min <= 1.0 && 1.0 <= range.max, "{range:?}");

    wait(|r| map.release(r));
}
