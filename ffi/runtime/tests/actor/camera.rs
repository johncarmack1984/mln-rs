//! Camera commands through the runtime: when their ends report and on which
//! thread, how a fit that fails ends, and the viewport and tile settings
//! that keep what a command leaves out.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use approx::assert_abs_diff_eq;
use mln_engine::camera::{
    AnimationOptions, CameraOptions, CameraUpdate, CameraUpdateMode, NorthOrientation, TransitionEnd, TransitionOutcome,
};
use mln_engine::geo::EdgeInsets;
use mln_runtime::{
    CameraFitArea, CameraFitOptions, CameraFitUpdate, ErrorKind, EventMask, Reply, TileOptions, ViewportOptions,
};
use mln_style::geo::{LatLng, LatLngBounds};

use crate::support::{map, runtime, wait, wait_err};

fn animation(duration: Duration) -> AnimationOptions {
    AnimationOptions { duration: Some(duration), ..AnimationOptions::default() }
}

/// An end callback that sends the end, and where it arrives.
fn end_channel() -> (impl FnOnce(Result<TransitionEnd, mln_runtime::Error>) + Send + 'static, Receiver<TransitionEnd>) {
    let (sender, receiver): (Sender<TransitionEnd>, _) = channel();
    (move |end: Result<TransitionEnd, mln_runtime::Error>| sender.send(end.expect("an end")).unwrap(), receiver)
}

fn zoom_to(zoom: f64, animation: AnimationOptions) -> CameraUpdate {
    CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { zoom: Some(zoom), ..Default::default() },
        animation,
        ..CameraUpdate::default()
    }
}

#[test]
fn an_end_reports_the_snapshot_that_shows_it_before_its_completion() {
    let runtime = runtime();
    let map = map(&runtime);

    // The end arrives before the command's completion.
    let (on_end, ended) = end_channel();
    let jumped = wait(|r| map.update_camera_then(zoom_to(3.0, animation(Duration::ZERO)), on_end, r));
    let end = ended.try_recv().expect("the end, before the completion");
    assert_eq!((end.outcome, end.generation), (TransitionOutcome::Completed, jumped.generation));
    assert_eq!(jumped.generation, map.snapshot().unwrap().generation);

    let (on_end, ended) = end_channel();
    map.update_camera_then(zoom_to(9.0, animation(Duration::from_secs(60))), on_end, Reply::ignore()).unwrap();
    let cancelled = wait(|r| map.cancel_camera_transitions(r));
    let end = ended.try_recv().expect("the end, before the cancel's completion");
    assert_eq!((end.outcome, end.generation), (TransitionOutcome::Cancelled, cancelled.generation));

    let (on_end, ended) = end_channel();
    map.update_camera_then(zoom_to(9.0, animation(Duration::from_secs(60))), on_end, Reply::ignore()).unwrap();
    wait(|r| map.release(r));
    let end = ended.recv().unwrap();
    assert_eq!((end.outcome, end.generation), (TransitionOutcome::Closed, 0));
    wait(|r| runtime.release(r));
}

/// A fit that finds no camera fails its command, ends its animation as
/// cancelled, and leaves the camera where it is; one that does moves the
/// camera to the one that [`Map::camera_for`](mln_runtime::Map::camera_for)
/// finds.
#[test]
fn a_fit_moves_the_camera_where_the_query_fits_or_ends_cancelled() {
    let runtime = runtime();
    let map = map(&runtime);
    let area = CameraFitArea::Bounds(LatLngBounds::hull(
        LatLng::new(35.0, -125.0).unwrap(),
        LatLng::new(39.0, -115.0).unwrap(),
    ));
    let fit = CameraFitOptions::default();
    let camera = wait(|r| map.camera_for(area.clone(), fit, r));
    wait(|r| map.fit_camera(area.clone(), &CameraFitUpdate { fit, ..CameraFitUpdate::default() }, r));
    let moved = wait(|r| map.camera(r)).camera;
    assert_abs_diff_eq!(moved.zoom, camera.zoom.unwrap(), epsilon = 1e-9);

    // The padding and the margin together leave no room.
    let crowded = CameraFitOptions {
        padding: Some(EdgeInsets { left: 128.0, ..EdgeInsets::default() }),
        margin: EdgeInsets { right: 128.0, ..EdgeInsets::default() },
        ..fit
    };
    let refused = CameraFitUpdate { fit: crowded, animation: animation(Duration::from_secs(1)), ..Default::default() };
    let (on_end, ended) = end_channel();
    let error = wait_err(|r| map.fit_camera_then(area, &refused, on_end, r));
    assert_eq!(error.kind, ErrorKind::InvalidArgument);
    assert_eq!(ended.try_recv().unwrap().outcome, TransitionOutcome::Cancelled);
    assert_eq!(wait(|r| map.camera(r)).camera, moved);
    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}

#[test]
fn viewport_and_tile_options_keep_what_they_leave_out() {
    let runtime = runtime();
    let map = map(&runtime);
    wait(|r| {
        map.set_viewport_options(
            ViewportOptions { north_orientation: Some(NorthOrientation::Rightwards), ..ViewportOptions::default() },
            r,
        )
    });
    wait(|r| {
        map.set_viewport_options(
            ViewportOptions {
                frustum_offset: Some(EdgeInsets { top: 4.0, ..EdgeInsets::default() }),
                ..ViewportOptions::default()
            },
            r,
        )
    });
    let viewport = map.snapshot().unwrap().view.viewport;
    assert_eq!(viewport.north_orientation, NorthOrientation::Rightwards);
    assert_eq!(viewport.frustum_offset.top, 4.0);

    let set = wait(|r| {
        map.set_tile_options(
            TileOptions { prefetch_zoom_delta: Some(2), lod_zoom_tolerance: Some(1.5), ..TileOptions::default() },
            r,
        )
    });
    let tile = map.snapshot().unwrap().tile;
    assert_eq!((tile.prefetch_zoom_delta, tile.lod_zoom_tolerance), (2, 1.5));
    // Sending back the tolerance that the snapshot reports changes nothing.
    let again = wait(|r| {
        map.set_tile_options(
            TileOptions { lod_zoom_tolerance: Some(tile.lod_zoom_tolerance), ..TileOptions::default() },
            r,
        )
    });
    assert_eq!(set.generation, again.generation);
    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}

#[test]
fn an_event_mask_change_is_a_new_generation() {
    let runtime = runtime();
    let map = map(&runtime);
    let before = map.snapshot().unwrap().generation;
    let changed = wait(|r| map.set_event_mask(EventMask::NONE, r));
    assert!(changed.generation > before);
    assert_eq!(changed.generation, wait(|r| map.set_event_mask(EventMask::NONE, r)).generation);
    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}

#[test]
fn a_jumps_end_callback_runs_on_the_runtimes_thread() {
    let runtime = runtime();
    let map = map(&runtime);
    let (sender, ended) = channel();
    for _ in 0..20 {
        let sender = sender.clone();
        wait(|r| {
            map.update_camera_then(
                zoom_to(3.0, animation(Duration::ZERO)),
                move |end| {
                    sender.send((end.map(|end| end.outcome), std::thread::current().id())).unwrap();
                },
                r,
            )
        });
    }
    let here = std::thread::current().id();
    for _ in 0..20 {
        let (outcome, thread) = ended.recv().unwrap();
        assert_eq!(outcome, Ok(TransitionOutcome::Completed));
        assert_ne!(thread, here);
    }
    wait(|r| map.release(r));
    wait(|r| runtime.release(r));
}
