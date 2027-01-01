//! `Map::snapshot`, the map's generation counters, and projections from a
//! snapshot's view.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use approx::assert_abs_diff_eq;
use glam::DVec2;
use mln_style::error::ErrorKind;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::size::Size;
use mln_style::sources::GeoJsonSourceType;
use mln_style::types::ProjectionDefinition;

use crate::UpdateReader;
use crate::camera::{
    AnimationOptions, CameraDelta, CameraDetents, CameraMomentum, CameraOptions, CameraProjection,
    CameraSettingsOptions, CameraUpdate, CameraUpdateMode, ConstrainMode, FreeCameraOptions, GesturePhase, MapView,
    NorthOrientation, ViewConverter, ViewProjection, Viewport, ViewportOptions,
};
use crate::exec::queue::Queue;
use crate::geo::{EdgeInsets, Focus, ScreenCoordinate};
use crate::map::snapshot::{CameraSettings, FreeCamera, TileSettings};
use crate::map::{Map, MapMode, MapOptions};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};

fn map(options: MapOptions, run_loop: &Queue<()>) -> Map {
    super::test_map(StubFileSource::on_queue(run_loop, ResponseType::Asynchronous), options)
}

fn ll(lat: f64, lon: f64) -> LatLng {
    LatLng::new(lat, lon).expect("LatLng")
}

fn insets(top: f64, left: f64, bottom: f64, right: f64) -> EdgeInsets {
    EdgeInsets::new(top, left, bottom, right)
}

#[test]
fn changing_detents_preserves_held_overscroll_and_its_return() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(512, 512), ..Default::default() }, &run_loop);
    map.set_camera_settings(&CameraSettingsOptions { max_zoom: Some(10.0), ..Default::default() }).unwrap();
    map.jump_to(&CameraOptions { zoom: Some(10.0), ..Default::default() });
    map.apply_camera_delta(&CameraDelta { scale: Some(2.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    let held = map.camera().zoom;
    assert!(held > 10.0);
    map.set_camera_settings(&CameraSettingsOptions {
        detents: Some(CameraDetents::NONE),
        momentum: Some(CameraMomentum::NONE),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(map.camera_settings().detents, CameraDetents::NONE);
    assert_eq!(map.camera_settings().momentum, CameraMomentum::NONE);
    assert_eq!(map.camera().zoom, held);
    assert!(map.snapshot().gesture_in_progress);

    map.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    map.set_camera_settings(&CameraSettingsOptions {
        detents: Some(CameraDetents::DEFAULT),
        momentum: Some(CameraMomentum::DEFAULT),
        ..Default::default()
    })
    .unwrap();
    assert!(map.snapshot().transition_in_progress);
    assert_eq!(map.camera().zoom, held);
}

#[test]
fn snapshot_reports_every_member() {
    let run_loop = Queue::<()>::new();
    let mut map = map(
        MapOptions {
            size: Size::new(512, 256),
            scale_factor: 2.0,
            constrain_mode: ConstrainMode::WidthAndHeight,
            ..Default::default()
        },
        &run_loop,
    );

    let snapshot = map.snapshot();
    assert!(!snapshot.fully_loaded);
    assert!(!snapshot.gesture_in_progress);
    assert!(!snapshot.transition_in_progress);
    assert_eq!(snapshot.camera_settings.bounds, None);
    assert_eq!(snapshot.tile.prefetch_zoom_delta, 4);
    assert_eq!(snapshot.tile.lod_zoom_tolerance, 2.5);

    let bounds = LatLngBounds::hull(ll(-10.0, -20.0), ll(30.0, 40.0));
    map.set_camera_settings(&CameraSettingsOptions {
        bounds: Some(bounds),
        min_zoom: Some(1.0),
        max_zoom: Some(18.0),
        min_pitch: Some(5.0),
        max_pitch: Some(crate::camera::PitchLimit::Fixed(50.0)),
        ..Default::default()
    })
    .unwrap();
    map.set_tile_settings(&TileSettings { prefetch_zoom_delta: 2, lod_zoom_tolerance: 1.5, lod_zoom_shift: -0.5 });
    map.set_viewport(&Viewport {
        padding: insets(10.0, 20.0, 30.0, 40.0),
        north_orientation: NorthOrientation::Rightwards,
        frustum_offset: insets(1.0, 2.0, 3.0, 4.0),
        center_clamped_to_ground: false,
        camera_projection: CameraProjection::Oblique { height_offset: DVec2::new(0.25, -0.5) },
    });
    map.apply_camera_delta(&CameraDelta { phase: GesturePhase::Begin, ..CameraDelta::default() }).unwrap();
    let camera = CameraOptions {
        center: Some(ll(10.0, 20.0)),
        focus: Some(Focus::new(0.25, 0.6)),
        zoom: Some(6.0),
        bearing: Some(30.0),
        pitch: Some(20.0),
        roll: Some(5.0),
        fov: Some(40.0),
        ..Default::default()
    };
    map.jump_to(&camera);
    // On the held clock, the ease starts and is sampled at the same time, so
    // the snapshot shows its start.
    map.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { zoom: Some(7.0), ..Default::default() },
        animation: AnimationOptions { duration: Some(Duration::from_secs(10)), ..AnimationOptions::default() },
        ..CameraUpdate::default()
    });

    let snapshot = map.snapshot();
    assert!(snapshot.gesture_in_progress);
    assert!(snapshot.transition_in_progress);
    assert!(!snapshot.fully_loaded);

    let tile = snapshot.tile;
    assert_eq!(tile.prefetch_zoom_delta, 2);
    assert_eq!(tile.lod_zoom_tolerance, 1.5);
    assert_eq!(tile.lod_zoom_shift, -0.5);

    assert_eq!(
        snapshot.camera_settings,
        CameraSettings {
            bounds: Some(bounds),
            constrain_mode: ConstrainMode::WidthAndHeight,
            min_zoom: 1.0,
            max_zoom: 18.0,
            min_pitch: 5.0,
            max_pitch: crate::camera::PitchLimit::Fixed(50.0),
            bearing: crate::camera::BearingLimit::DEFAULT,
            globe_pan_mode: crate::camera::GlobePanMode::Turntable,
            elasticity: crate::camera::CameraElasticity::DEFAULT,
            detents: CameraDetents::DEFAULT,
            notches: Arc::default(),
            momentum: CameraMomentum::DEFAULT,
        }
    );

    let free_camera = map.transform_state().view().free_camera_options();
    assert_eq!(
        snapshot.free_camera,
        FreeCamera { position: free_camera.position.unwrap(), orientation: free_camera.orientation.unwrap() }
    );
    assert_eq!(FreeCameraOptions::from(snapshot.free_camera), free_camera);

    let view = snapshot.view;
    let camera = view.camera;
    assert_abs_diff_eq!(camera.center.latitude(), 10.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.center.longitude(), 20.0, epsilon = 1e-9);
    assert_eq!(camera.focus, Focus::new(0.25, 0.6));
    assert_abs_diff_eq!(camera.zoom, 6.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.bearing, 30.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.pitch, 20.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.roll, 5.0, epsilon = 1e-9);
    assert_abs_diff_eq!(camera.fov, 40.0, epsilon = 1e-9);
    assert_eq!(CameraOptions::from(camera), CameraOptions::from(map.snapshot().view.camera));
    assert_eq!(view.extent.size, Size::new(512, 256));
    assert_eq!(view.extent.scale_factor, 2.0);
    assert_eq!(view.viewport.camera_projection, CameraProjection::Oblique { height_offset: DVec2::new(0.25, -0.5) });
    assert_eq!(view.viewport.north_orientation, NorthOrientation::Rightwards);
    assert_eq!(snapshot.camera_settings.constrain_mode, ConstrainMode::WidthAndHeight);
    assert_eq!(view.viewport.padding, insets(10.0, 20.0, 30.0, 40.0));
    assert_eq!(view.viewport.frustum_offset, insets(1.0, 2.0, 3.0, 4.0));
    assert!(!view.viewport.center_clamped_to_ground);
    assert!(!map.center_clamped_to_ground());

    map.cancel_transitions();
    map.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..CameraDelta::default() }).unwrap();
    let snapshot = map.snapshot();
    assert!(!snapshot.transition_in_progress);
    assert!(!snapshot.gesture_in_progress);
}

#[test]
fn bounds_that_cross_the_current_limits_change_nothing() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(256, 256), ..Default::default() }, &run_loop);
    map.set_camera_settings(&CameraSettingsOptions { min_zoom: Some(2.0), max_zoom: Some(10.0), ..Default::default() })
        .unwrap();
    let generation = map.generation();

    // A minimum above the maximum that stays.
    assert!(map.set_camera_settings(&CameraSettingsOptions { min_zoom: Some(12.0), ..Default::default() }).is_err());
    let bounds = map.snapshot().camera_settings;
    assert_eq!((2.0, 10.0), (bounds.min_zoom, bounds.max_zoom));
    assert_eq!(generation, map.generation());

    // Both at once move the range, which lifts the zoom to its new minimum.
    map.set_camera_settings(&CameraSettingsOptions {
        min_zoom: Some(12.0),
        max_zoom: Some(14.0),
        ..Default::default()
    })
    .unwrap();
    let bounds = map.snapshot().camera_settings;
    assert_eq!((12.0, 14.0), (bounds.min_zoom, bounds.max_zoom));
    assert_abs_diff_eq!(12.0, map.snapshot().view.camera.zoom, epsilon = 1e-9);
}

/// Tightening limits with `CameraSettingsOptions.animation` eases the camera into the
/// new limits instead of snapping immediately, while omitting `animation`
/// clamps at once.
#[test]
fn set_bounds_animation_eases_into_tightened_limits() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(512, 512), ..Default::default() }, &run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions { zoom: Some(14.0), pitch: Some(55.0), bearing: Some(60.0), ..Default::default() });

    let start = crate::tests::hold_clock(&map.frame_clock());
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(20.0)),
        bearing: Some(crate::camera::BearingLimit::NORTH_UP),
        animation: Some(AnimationOptions {
            duration: Some(Duration::from_millis(400)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();

    // Immediately after calling set_bounds, limits are stored in the snapshot
    // while the camera is still easing from its previous pose.
    let mid_snap = map.snapshot();
    assert_eq!(mid_snap.camera_settings.max_pitch, crate::camera::PitchLimit::Fixed(20.0));
    assert_eq!(mid_snap.camera_settings.bearing, crate::camera::BearingLimit::NORTH_UP);

    // Halfway through the 400ms linear ease, pitch and bearing are midway.
    super::set_time(&mut map, start + Duration::from_millis(200));
    let half = map.snapshot().view.camera;
    assert!(half.pitch > 25.0 && half.pitch < 50.0, "expected mid-ease pitch, got {}", half.pitch);
    assert!(half.bearing > 10.0 && half.bearing < 50.0, "expected mid-ease bearing, got {}", half.bearing);

    // At the end of the ease, camera rests inside the tightened limits.
    super::set_time(&mut map, start + Duration::from_millis(400));
    let end = map.snapshot().view.camera;
    assert_abs_diff_eq!(end.pitch, 20.0, epsilon = 1e-6);
    assert_abs_diff_eq!(end.bearing, 0.0, epsilon = 1e-6);

    // An unrelated bearing-only ease started mid-way through a pitch-settling
    // ease preserves the settling pitch animation instead of snapping it.
    let p_start = start + Duration::from_millis(400);
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions { zoom: Some(14.0), pitch: Some(55.0), bearing: Some(0.0), ..Default::default() });
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(20.0)),
        animation: Some(AnimationOptions {
            duration: Some(Duration::from_millis(400)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    super::set_time(&mut map, p_start + Duration::from_millis(200));
    map.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { bearing: Some(30.0), ..Default::default() },
        animation: AnimationOptions {
            duration: Some(Duration::from_millis(200)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        },
        ..Default::default()
    });
    // Pitch must not snap to 20° when the bearing ease starts.
    let mid_p = map.snapshot().view.camera.pitch;
    assert!(mid_p > 30.0 && mid_p < 45.0, "bearing ease snapped settling pitch to {mid_p}");
    super::set_time(&mut map, p_start + Duration::from_millis(400));
    assert_abs_diff_eq!(map.snapshot().view.camera.pitch, 20.0, epsilon = 1e-6);
    assert_abs_diff_eq!(map.snapshot().view.camera.bearing, 30.0, epsilon = 1e-6);

    // Non-animated spatial tightening publishes a renderer update (via jump_to)
    // when it moves an out-of-bounds center.
    map.set_camera_settings(&CameraSettingsOptions { bounds: Some(LatLngBounds::world()), ..Default::default() })
        .unwrap();
    map.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(12.0), ..Default::default() });
    let gen_before = map.snapshot().update_generation;
    map.set_camera_settings(&CameraSettingsOptions {
        bounds: Some(LatLngBounds::hull(ll(10.0, 10.0), ll(20.0, 20.0))),
        ..Default::default()
    })
    .unwrap();
    let after_spatial = map.snapshot();
    assert!(after_spatial.view.camera.center.latitude() >= 10.0 - 1e-6);
    assert!(
        after_spatial.update_generation > gen_before,
        "immediate spatial set_bounds must publish a renderer update"
    );
    map.set_camera_settings(&CameraSettingsOptions { bounds: Some(LatLngBounds::world()), ..Default::default() })
        .unwrap();

    // Tightening geographic bounds in default HeightOnly mode eases an
    // out-of-bounds center smoothly instead of snapping, and cancelling an
    // animated limit tightening settles the camera inside the stored limits.
    let start2 = p_start + Duration::from_millis(400);
    map.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(12.0), ..Default::default() });
    map.set_camera_settings(&CameraSettingsOptions {
        bounds: Some(LatLngBounds::hull(ll(10.0, 10.0), ll(20.0, 20.0))),
        min_zoom: Some(14.0),
        animation: Some(AnimationOptions {
            duration: Some(Duration::from_millis(400)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    super::set_time(&mut map, start2 + Duration::from_millis(200));
    let mid_bounds = map.snapshot().view.camera;
    assert!(
        mid_bounds.center.latitude() > 1.0 && mid_bounds.center.latitude() < 9.5,
        "expected mid-ease latitude, got {}",
        mid_bounds.center.latitude()
    );
    assert!(mid_bounds.zoom > 12.1 && mid_bounds.zoom < 13.9, "expected mid-ease zoom, got {}", mid_bounds.zoom);
    map.cancel_transitions();
    let settled = map.snapshot().view.camera;
    assert!(settled.center.latitude() >= 10.0 - 1e-6, "lat={}", settled.center.latitude());
    assert!(settled.zoom >= 14.0 - 1e-6, "zoom={}", settled.zoom);

    // Animated limit tightening cancels stale in-flight animations rather than
    // letting them compose alongside the settling ease outside the new limits.
    let start3 = start2 + Duration::from_millis(200);
    map.set_camera_settings(&CameraSettingsOptions {
        bounds: Some(LatLngBounds::world()),
        min_zoom: Some(0.0),
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        bearing: Some(crate::camera::BearingLimit::Free),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions {
        center: Some(ll(0.0, 0.0)),
        zoom: Some(5.0),
        pitch: Some(40.0),
        bearing: Some(0.0),
        ..Default::default()
    });
    map.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { zoom: Some(8.0), bearing: Some(45.0), ..Default::default() },
        animation: AnimationOptions {
            duration: Some(Duration::from_millis(600)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        },
        ..Default::default()
    });
    map.set_camera_settings(&CameraSettingsOptions {
        max_zoom: Some(5.0),
        max_pitch: Some(crate::camera::PitchLimit::Fixed(20.0)),
        bearing: Some(crate::camera::BearingLimit::NORTH_UP),
        animation: Some(AnimationOptions {
            duration: Some(Duration::from_millis(400)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    for step in 1..=6 {
        super::set_time(&mut map, start3 + Duration::from_millis(step * 100));
        let cam = map.snapshot().view.camera;
        assert!(cam.zoom <= 5.0 + 1e-6, "step {step}: stale zoom ease leaked: {}", cam.zoom);
        assert_abs_diff_eq!(cam.bearing, 0.0, epsilon = 1e-6);
        if step == 2 {
            assert!(cam.pitch > 25.0 && cam.pitch < 35.0, "expected mid-ease pitch, got {}", cam.pitch);
        }
    }
    assert_abs_diff_eq!(map.snapshot().view.camera.pitch, 20.0, epsilon = 1e-6);

    // Animated `WidthAndHeight` from another world copy rebases to copy 0
    // without starting a 360° animation and still publishes a renderer update.
    map.set_camera_settings(&CameraSettingsOptions {
        bounds: Some(LatLngBounds::infinite()),
        constrain_mode: Some(ConstrainMode::HeightOnly),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions { center: Some(ll(0.0, 370.0)), zoom: Some(3.0), ..Default::default() });
    let gen_before = map.snapshot().update_generation;
    map.set_camera_settings(&CameraSettingsOptions {
        constrain_mode: Some(ConstrainMode::WidthAndHeight),
        animation: Some(AnimationOptions { duration: Some(Duration::from_millis(400)), ..Default::default() }),
        ..Default::default()
    })
    .unwrap();
    let after_rebase = map.snapshot();
    assert_abs_diff_eq!(after_rebase.view.camera.center.longitude(), 10.0, epsilon = 1e-6);
    assert!(!after_rebase.transition_in_progress);
    assert!(after_rebase.update_generation > gen_before);

    // Enabling `WidthAndHeight` with animation mid-ease shifts the surviving path too.
    map.set_camera_settings(&CameraSettingsOptions {
        constrain_mode: Some(ConstrainMode::HeightOnly),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions { center: Some(ll(0.0, 370.0)), zoom: Some(3.0), ..Default::default() });
    let start4 = start3 + Duration::from_millis(800);
    super::set_time(&mut map, start4);
    map.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { center: Some(ll(0.0, 380.0)), ..Default::default() },
        animation: AnimationOptions { duration: Some(Duration::from_millis(400)), ..Default::default() },
        ..CameraUpdate::default()
    });
    map.set_camera_settings(&CameraSettingsOptions {
        constrain_mode: Some(ConstrainMode::WidthAndHeight),
        animation: Some(AnimationOptions { duration: Some(Duration::from_millis(400)), ..Default::default() }),
        ..Default::default()
    })
    .unwrap();
    super::set_time(&mut map, start4 + Duration::from_millis(400));
    assert_abs_diff_eq!(map.snapshot().view.camera.center.longitude(), 20.0, epsilon = 1e-6);
}

/// Tightening `min_zoom` with animation across a globe-to-Mercator projection
/// switch preserves a legal negative high-latitude globe zoom at the start
/// instead of snapping to Mercator's z=0 floor.
#[test]
fn set_bounds_animation_preserves_negative_zoom_across_projection_change() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(512, 512), ..Default::default() }, &run_loop);
    map.load_style_json(
        r#"{"version":8,"sources":{},"layers":[],"projection":{"type":["step",["zoom"],"vertical-perspective",5,"mercator"]}}"#,
    );
    map.process_events();
    map.jump_to(&CameraOptions { center: Some(ll(60.0, 0.0)), zoom: Some(-0.75), ..Default::default() });
    assert_abs_diff_eq!(map.snapshot().view.camera.zoom, -0.75, epsilon = 1e-6);

    let start = crate::tests::hold_clock(&map.frame_clock());
    map.set_camera_settings(&CameraSettingsOptions {
        min_zoom: Some(8.0),
        animation: Some(AnimationOptions {
            duration: Some(Duration::from_millis(400)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();

    // Immediately after starting, zoom stays near -0.75 instead of snapping to 0.
    assert!(map.snapshot().view.camera.zoom < -0.5, "snapped at start: {}", map.snapshot().view.camera.zoom);
    super::set_time(&mut map, start + Duration::from_millis(20));
    let early = map.snapshot().view.camera.zoom;
    assert!(early < 0.0, "early settling frame snapped past 0: {early}");
    super::set_time(&mut map, start + Duration::from_millis(200));
    let mid = map.snapshot().view.camera.zoom;
    assert!(mid > 1.0 && mid < 7.0, "expected mid-ease zoom, got {mid}");
    super::set_time(&mut map, start + Duration::from_millis(400));
    let end = map.snapshot();
    assert!(!end.globe_rendering);
    assert_abs_diff_eq!(end.view.camera.zoom, 8.0, epsilon = 1e-6);
}

/// Tightening `max_zoom` across a Mercator-to-globe projection switch resolves
/// the destination projection before clamping pitch so high-latitude globe
/// apparent zoom preserves a legal pitch (both immediately and animated).
#[test]
fn set_bounds_mercator_to_globe_preserves_legal_globe_pitch() {
    for animated in [false, true] {
        let run_loop = Queue::<()>::new();
        let mut map = map(MapOptions { size: Size::new(512, 512), ..Default::default() }, &run_loop);
        map.load_style_json(
            r#"{"version":8,"sources":{},"layers":[],"projection":{"type":["step",["zoom"],"vertical-perspective",5,"mercator"]}}"#,
        );
        map.process_events();
        map.set_camera_settings(&CameraSettingsOptions {
            max_pitch: Some(crate::camera::PitchLimit::Curve {
                low_zoom: 5.0,
                high_zoom: 6.0,
                low_pitch: 0.0,
                high_pitch: 60.0,
                curve: mln_style::expression::CubicBezierInterpolator::LINEAR,
            }),
            ..Default::default()
        })
        .unwrap();
        map.jump_to(&CameraOptions {
            center: Some(ll(60.0, 0.0)),
            zoom: Some(6.0),
            pitch: Some(30.0),
            ..Default::default()
        });
        assert!(!map.snapshot().globe_rendering);
        assert_abs_diff_eq!(map.snapshot().view.camera.pitch, 30.0, epsilon = 1e-6);

        let start = crate::tests::hold_clock(&map.frame_clock());
        map.set_camera_settings(&CameraSettingsOptions {
            max_zoom: Some(4.9),
            animation: animated.then(|| AnimationOptions::new(Duration::from_millis(300))),
            ..Default::default()
        })
        .unwrap();
        if animated {
            super::set_time(&mut map, start + Duration::from_millis(300));
        }
        let end = map.snapshot();
        assert!(end.globe_rendering);
        assert_abs_diff_eq!(end.view.camera.zoom, 4.9, epsilon = 1e-6);
        assert_abs_diff_eq!(end.view.camera.pitch, 30.0, epsilon = 1e-6);
    }
}

/// Tightening geographic bounds on a globe moves the center without applying
/// latitude-compensation zoom inflation (both immediately and animated).
#[test]
fn set_bounds_moving_globe_center_preserves_resolved_zoom() {
    for animated in [false, true] {
        let run_loop = Queue::<()>::new();
        let mut map = map(MapOptions { size: Size::new(512, 512), ..Default::default() }, &run_loop);
        map.load_style_json(r#"{"version":8,"sources":{},"layers":[],"projection":{"type":"vertical-perspective"}}"#);
        map.process_events();
        map.jump_to(&CameraOptions { center: Some(ll(60.0, 0.0)), zoom: Some(5.0), ..Default::default() });
        assert!(map.snapshot().globe_rendering);

        let start = crate::tests::hold_clock(&map.frame_clock());
        map.set_camera_settings(&CameraSettingsOptions {
            bounds: Some(LatLngBounds::hull(ll(-1.0, -10.0), ll(1.0, 10.0))),
            animation: animated.then(|| AnimationOptions::new(Duration::from_millis(300))),
            ..Default::default()
        })
        .unwrap();
        if animated {
            super::set_time(&mut map, start + Duration::from_millis(300));
        }
        let end = map.snapshot();
        assert_abs_diff_eq!(end.view.camera.center.latitude(), 1.0, epsilon = 1e-4);
        assert_abs_diff_eq!(end.view.camera.zoom, 5.0, epsilon = 1e-5);
    }
}

/// `Map::jump_to` crossing from globe to Mercator preserves bearing and pitch
/// that are legal at the destination zoom instead of discarding them at the
/// pre-jump zoom during projection installation.
#[test]
fn jump_to_globe_to_mercator_preserves_legal_destination_orientation() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(512, 512), ..Default::default() }, &run_loop);
    map.load_style_json(
        r#"{"version":8,"sources":{},"layers":[],"projection":{"type":["step",["zoom"],"vertical-perspective",5,"mercator"]}}"#,
    );
    map.process_events();
    // At lat=60°, z=4.9 on globe has apparent zoom ~5.9 (> 5.5, pitch ceiling
    // ~6.1°), so 45° bearing and 5° pitch are legal (whereas Mercator z=4.9
    // would lock bearing to 0° and clamp pitch to ~2.5°).
    map.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(4.9),
        bearing: Some(45.0),
        pitch: Some(5.0),
        ..Default::default()
    });
    assert!(map.snapshot().globe_rendering);
    assert_abs_diff_eq!(map.snapshot().view.camera.bearing, 45.0, epsilon = 1e-6);
    assert_abs_diff_eq!(map.snapshot().view.camera.pitch, 5.0, epsilon = 1e-6);

    // Jumping to Mercator z=6.0 with only `zoom` specified preserves both 45°
    // bearing and 5° pitch (both legal at Mercator z=6.0).
    map.jump_to(&CameraOptions { zoom: Some(6.0), ..Default::default() });
    let after = map.snapshot();
    assert!(!after.globe_rendering);
    assert_abs_diff_eq!(after.view.camera.zoom, 6.0, epsilon = 1e-6);
    assert_abs_diff_eq!(after.view.camera.bearing, 45.0, epsilon = 1e-6);
    assert_abs_diff_eq!(after.view.camera.pitch, 5.0, epsilon = 1e-6);
}

/// Leaving the globe for Mercator mid-animation drops apparent zoom at high
/// latitude; `on_update` enforces the new projection's bearing limit before
/// publishing the Mercator frame.
#[test]
fn projection_switch_to_mercator_enforces_bearing_limit_on_published_frame() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(512, 512), ..Default::default() }, &run_loop);
    map.load_style_json(
        r#"{"version":8,"sources":{},"layers":[],"projection":{"type":["step",["zoom"],"vertical-perspective",5,"mercator"]}}"#,
    );
    map.process_events();
    // At 60° latitude, z=4.9 on the globe has apparent zoom ~5.9 (> 5.5), so
    // 45° bearing is legal before the switch to Mercator at z=5.0.
    map.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(4.9),
        bearing: Some(45.0),
        ..Default::default()
    });
    assert!(map.snapshot().globe_rendering);
    assert_abs_diff_eq!(map.snapshot().view.camera.bearing, 45.0, epsilon = 1e-6);

    let start = crate::tests::hold_clock(&map.frame_clock());
    map.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { zoom: Some(6.0), bearing: Some(45.0), ..Default::default() },
        animation: AnimationOptions {
            duration: Some(Duration::from_millis(1100)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        },
        ..Default::default()
    });
    let mut saw_mercator_below_lock = false;
    for step in 1..=11 {
        super::set_time(&mut map, start + Duration::from_millis(step * 100));
        let snap = map.snapshot();
        if !snap.globe_rendering && snap.view.camera.zoom < crate::camera::BearingLimit::DEFAULT_LOCKED_BELOW_ZOOM {
            saw_mercator_below_lock = true;
            assert_abs_diff_eq!(snap.view.camera.bearing, 0.0, epsilon = 1e-6);
        }
    }
    assert!(saw_mercator_below_lock, "expected Mercator frames below z=5.5");
    assert_abs_diff_eq!(map.snapshot().view.camera.bearing, 45.0, epsilon = 1e-6);

    // An interactive ease ending right on the globe-to-Mercator switch at
    // z=5.0 starts the 300 ms smooth return ease instead of snapping north.
    let gest_start = start + Duration::from_millis(1200);
    super::set_time(&mut map, gest_start);
    map.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(4.9),
        bearing: Some(45.0),
        ..Default::default()
    });
    map.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { zoom: Some(5.0), ..Default::default() },
        animation: AnimationOptions {
            duration: Some(Duration::from_millis(200)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        },
        phase: GesturePhase::Begin,
    });
    super::set_time(&mut map, gest_start + Duration::from_millis(200));
    let at_switch = map.snapshot();
    assert!(!at_switch.globe_rendering);
    assert_abs_diff_eq!(at_switch.view.camera.bearing, 45.0, epsilon = 1e-6);

    super::set_time(&mut map, gest_start + Duration::from_millis(450));
    let mid_return = map.snapshot().view.camera.bearing;
    assert!(mid_return > 1.0 && mid_return < 44.0, "expected smooth bearing return on Mercator, got {mid_return}");

    super::set_time(&mut map, gest_start + Duration::from_millis(850));
    assert_abs_diff_eq!(map.snapshot().view.camera.bearing, 0.0, epsilon = 1e-6);

    // Reverse direction: easing interactively from Mercator z=5.6 to globe
    // z=5.4 at latitude 60° (style switching at z=5.5) lands on globe with
    // apparent zoom ~6.4 (> 5.5), so no northward return ease starts.
    map.load_style_json(
        r#"{"version":8,"sources":{},"layers":[],"projection":{"type":["step",["zoom"],"vertical-perspective",5.5,"mercator"]}}"#,
    );
    map.process_events();
    let rev_start = gest_start + Duration::from_millis(900);
    super::set_time(&mut map, rev_start);
    map.jump_to(&CameraOptions {
        center: Some(ll(60.0, 0.0)),
        zoom: Some(5.6),
        bearing: Some(45.0),
        ..Default::default()
    });
    assert!(!map.snapshot().globe_rendering);
    map.update_camera(&CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { zoom: Some(5.4), ..Default::default() },
        animation: AnimationOptions {
            duration: Some(Duration::from_millis(200)),
            easing: Some(mln_style::unitbezier::UnitBezier::new(0.0, 0.0, 1.0, 1.0)),
            ..Default::default()
        },
        phase: GesturePhase::Begin,
    });
    super::set_time(&mut map, rev_start + Duration::from_millis(200));
    let landed = map.snapshot();
    assert!(landed.globe_rendering);
    assert_abs_diff_eq!(landed.view.camera.bearing, 45.0, epsilon = 1e-6);
    super::set_time(&mut map, rev_start + Duration::from_millis(550));
    assert_abs_diff_eq!(map.snapshot().view.camera.bearing, 45.0, epsilon = 1e-6);
}

/// A minimum zoom on the globe keeps a lower zoom that the center's latitude
/// allows, where the globe shows more of the world at each zoom.
#[test]
fn a_globes_minimum_zoom_keeps_a_lower_zoom_its_latitude_allows() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(256, 256), ..Default::default() }, &run_loop);
    map.load_style_json(r#"{"version":8,"projection":{"type":"vertical-perspective"},"sources":{},"layers":[]}"#);
    map.process_events();
    map.jump_to(&CameraOptions { center: Some(ll(70.0, 0.0)), zoom: Some(-1.5), ..Default::default() });
    assert_abs_diff_eq!(-1.5, map.snapshot().view.camera.zoom, epsilon = 1e-9);

    map.set_camera_settings(&CameraSettingsOptions { min_zoom: Some(0.0), ..Default::default() }).unwrap();
    assert_abs_diff_eq!(-1.5, map.snapshot().view.camera.zoom, epsilon = 1e-9);
}

#[test]
fn generation_grows_with_each_change() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(256, 256), ..Default::default() }, &run_loop);

    let mut last = map.generation();
    let mut assert_changed = |map: &Map, changed: bool, what: &str| {
        let generation = map.generation();
        assert_eq!(map.snapshot().generation, generation);
        if changed {
            assert!(generation > last, "{what} kept the generation");
        } else {
            assert_eq!(generation, last, "{what} changed the generation");
        }
        last = generation;
    };

    let _ = map.snapshot();
    assert_changed(&map, false, "reading");

    map.jump_to(&CameraOptions { zoom: Some(3.0), ..Default::default() });
    assert_changed(&map, true, "jump_to");
    let tile = TileSettings { lod_zoom_tolerance: 2.0, ..map.snapshot().tile };
    map.set_tile_settings(&tile);
    assert_changed(&map, true, "set_tile_settings");
    map.set_tile_settings(&tile);
    assert_changed(&map, false, "set_tile_settings to the same settings");
    map.set_camera_settings(&CameraSettingsOptions { min_pitch: Some(10.0), ..Default::default() }).unwrap();
    assert_changed(&map, true, "set_bounds");
    map.set_camera_settings(&CameraSettingsOptions::default()).unwrap();
    assert_changed(&map, false, "set_bounds with no limits");
    map.load_style_json(r#"{"version":8,"sources":{},"layers":[]}"#);
    assert_changed(&map, true, "load_json");
    map.set_free_camera_options(&FreeCameraOptions { position: Some(glam::dvec3(0.4, 0.4, 0.1)), orientation: None });
    assert_changed(&map, true, "set_free_camera_options");
}

/// A source changes through the style that the map shares, as a host's
/// command changes it: the map counts the change once it handles the
/// style's report.
#[test]
fn a_source_that_reloads_its_description_changes_the_generation() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(256, 256), ..Default::default() }, &run_loop);
    let waker_loop = run_loop.downgrade();
    map.set_waker(Some(Arc::new(move || {
        if let Some(run_loop) = waker_loop.upgrade() {
            run_loop.wake();
        }
    })));
    map.load_style_json(
        r#"{"version":8,"sources":{"points":{"type":"geojson","data":{"type":"FeatureCollection","features":[]}}},"layers":[]}"#,
    );
    // The source indexes its GeoJSON in the background.
    map.process_events();
    while !map.style_loaded() {
        run_loop.park();
        map.process_events();
    }
    let generation = map.generation();

    let edit = GeoJsonSourceType::set_url("points", "http://points");
    map.edit_style(|style| style.apply(edit)).expect("a GeoJSON source");
    assert!(!map.style_loaded());
    assert!(map.generation() > generation);
}

/// A reader of `map`'s updates, and the times that it woke.
fn count_wakes(map: &Map) -> (UpdateReader, Arc<AtomicU64>) {
    let reader = map.update_reader();
    let wakes = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&wakes);
    reader.set_waker(Some(Arc::new(move || {
        counter.fetch_add(1, Ordering::SeqCst);
    })));
    (reader, wakes)
}

#[test]
fn update_generation_counts_the_updates_published() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(256, 256), ..Default::default() }, &run_loop);
    let before = map.update_generation();
    let (_reader, wakes) = count_wakes(&map);

    map.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    map.set_tile_settings(&TileSettings { prefetch_zoom_delta: 1, ..map.snapshot().tile });
    let published = wakes.load(Ordering::SeqCst);
    assert!(published >= 2);
    assert_eq!(map.update_generation(), before + published);
    assert_eq!(map.snapshot().update_generation, map.update_generation());
    let update = map.update_reader().latest().expect("an update");
    assert_eq!(update.generation, map.update_generation());
    assert_eq!(update.parameters.prefetch_zoom_delta, 1);
}

#[test]
fn a_static_map_changes_without_publishing_updates() {
    let run_loop = Queue::<()>::new();
    let mut map =
        map(MapOptions { size: Size::new(256, 256), map_mode: MapMode::Static, ..Default::default() }, &run_loop);
    let (_reader, wakes) = count_wakes(&map);

    let before = map.snapshot();
    map.jump_to(&CameraOptions { zoom: Some(2.0), ..Default::default() });
    let after = map.snapshot();
    assert!(after.generation > before.generation);
    assert_eq!(after.update_generation, 0);
    assert_eq!(wakes.load(Ordering::SeqCst), 0);
    assert!(map.update_reader().latest().is_none());
}

#[test]
fn projection_from_a_view_matches_the_map() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(400, 300), scale_factor: 1.5, ..Default::default() }, &run_loop);
    // Bounds past the antimeridian keep the center's copy of the world, which
    // the view keeps too.
    map.set_camera_settings(&CameraSettingsOptions {
        bounds: Some(LatLngBounds::hull(ll(-20.0, 170.0), ll(20.0, 200.0))),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions {
        center: Some(ll(5.0, 185.0)),
        zoom: Some(4.0),
        bearing: Some(15.0),
        pitch: Some(30.0),
        focus: Some(Focus::new(0.4, 0.6)),
        ..Default::default()
    });
    map.set_viewport_options(&ViewportOptions { padding: Some(insets(0.0, 40.0, 0.0, 0.0)), ..Default::default() });

    let view = map.snapshot().view;
    assert!(view.camera.center.longitude() > 180.0);
    let projection = ViewConverter::from_view(&view).unwrap();
    for lat_lng in [ll(5.0, 185.0), ll(-10.0, 178.0), ll(12.0, -170.0)] {
        let expected = map.pixel_for_lat_lng(&lat_lng).point;
        let actual = projection.pixel_for_lat_lng(&lat_lng).point;
        assert_abs_diff_eq!(actual.x, expected.x, epsilon = 1e-6);
        assert_abs_diff_eq!(actual.y, expected.y, epsilon = 1e-6);
    }

    let round_trip = view.to_view().unwrap().map_view(view.extent.scale_factor);
    assert_eq!(round_trip.extent, view.extent);
    assert_eq!(round_trip.viewport, view.viewport);
    assert_abs_diff_eq!(round_trip.camera.center.latitude(), view.camera.center.latitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(round_trip.camera.center.longitude(), view.camera.center.longitude(), epsilon = 1e-9);
    assert_abs_diff_eq!(round_trip.camera.zoom, view.camera.zoom, epsilon = 1e-9);
    assert_abs_diff_eq!(round_trip.camera.bearing, view.camera.bearing, epsilon = 1e-9);
    assert_abs_diff_eq!(round_trip.camera.pitch, view.camera.pitch, epsilon = 1e-9);
    assert_eq!(round_trip.camera.focus, view.camera.focus);

    let center = ScreenCoordinate::new(220.0, 150.0);
    assert!(projection.lat_lng_for_pixel(&center, WrapMode::Unwrapped).is_ok());
}

#[test]
fn projection_from_a_view_rejects_views_no_map_shows() {
    let run_loop = Queue::<()>::new();
    let map = map(MapOptions { size: Size::new(256, 256), ..Default::default() }, &run_loop);
    let view = map.snapshot().view;
    assert!(ViewConverter::from_view(&view).is_ok());

    let invalid: [fn(&mut MapView); 11] = [
        |view| view.camera.zoom = f64::NAN,
        |view| view.camera.zoom = 26.0,
        |view| view.camera.pitch = -181.0,
        |view| view.camera.fov = 170.0,
        |view| view.camera.focus.x = f64::NAN,
        |view| view.camera.focus.y = 1.5,
        |view| view.viewport.padding.left = -1.0,
        |view| view.viewport.frustum_offset.top = f64::INFINITY,
        |view| view.extent.size = Size::new(0, 256),
        |view| view.extent.scale_factor = 0.0,
        |view| view.viewport.camera_projection = CameraProjection::Oblique { height_offset: DVec2::new(f64::NAN, 0.0) },
    ];
    for (index, change) in invalid.iter().enumerate() {
        let mut changed = view.clone();
        change(&mut changed);
        let error = ViewConverter::from_view(&changed).err();
        assert_eq!(error.map(|error| error.kind()), Some(ErrorKind::InvalidArgument), "view {index}");
    }
}

#[test]
fn projection_from_a_globe_view_matches_the_map() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(400, 300), ..Default::default() }, &run_loop);
    map.load_style_json(r#"{"version":8,"sources":{},"layers":[],"projection":{"type":"globe"}}"#);
    map.process_events();
    // The globe lets the zoom fall below 0 toward a pole, and the center past
    // Mercator's latitudes.
    map.jump_to(&CameraOptions {
        center: Some(ll(87.0, 40.0)),
        zoom: Some(-0.5),
        bearing: Some(20.0),
        pitch: Some(10.0),
        ..Default::default()
    });
    map.set_globe_pan_mode(crate::camera::GlobePanMode::Trackball);

    let snapshot = map.snapshot();
    assert!(snapshot.globe_rendering);
    assert_eq!(snapshot.camera_settings.globe_pan_mode, crate::camera::GlobePanMode::Trackball);
    let view = snapshot.view;
    assert_eq!(view.projection, ViewProjection::vertical_perspective());
    assert!(view.camera.zoom < 0.0 && view.camera.center.latitude() > 85.0, "{:?}", view.camera);

    let projection = ViewConverter::from_view(&view).unwrap();
    assert_eq!(projection.camera(), view.camera);
    let far_side = ll(-60.0, -140.0);
    assert!(map.is_location_occluded(&far_side));
    for lat_lng in [ll(87.0, 40.0), ll(60.0, 100.0), far_side] {
        let expected = map.pixel_for_lat_lng(&lat_lng).point;
        let actual = projection.pixel_for_lat_lng(&lat_lng).point;
        assert_abs_diff_eq!(actual.x, expected.x, epsilon = 1e-6);
        assert_abs_diff_eq!(actual.y, expected.y, epsilon = 1e-6);
        assert_eq!(projection.is_location_occluded(&lat_lng), map.is_location_occluded(&lat_lng), "{lat_lng:?}");
    }

    // Resolving a `globe` definition against the registry at the view's zoom
    // matches the map.
    let named_projection =
        ViewProjection::from_definition(&ProjectionDefinition::new("globe"), view.camera.zoom, map.style().registry())
            .unwrap();
    let named = MapView { projection: named_projection, ..view };
    assert_eq!(
        ViewConverter::from_view(&named).unwrap().pixel_for_lat_lng(&far_side).point,
        projection.pixel_for_lat_lng(&far_side).point
    );
    let flat = MapView { projection: ViewProjection::mercator(), ..view };
    assert!(ViewConverter::from_view(&flat).is_err(), "Mercator has no zoom below 0");
    let nan = ViewProjection::from_definition(
        &ProjectionDefinition::between("vertical-perspective", "mercator", f64::NAN),
        view.camera.zoom,
        map.style().registry(),
    );
    assert_eq!(nan.err().map(|error| error.kind()), Some(ErrorKind::InvalidArgument));
}

/// Clamping a globe's center latitude to `Screen` bounds re-evaluates the
/// local zoom floor at the clamped latitude, and the published view
/// round-trips through `ViewConverter::from_view`.
#[test]
fn screen_bounded_globe_view_round_trips_through_converter() {
    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(96, 96), ..Default::default() }, &run_loop);
    map.load_style_json(r#"{"version":8,"sources":{},"layers":[],"projection":{"type":"globe"}}"#);
    map.process_events();
    map.set_camera_settings(&CameraSettingsOptions {
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        ..Default::default()
    })
    .unwrap();
    map.jump_to(&CameraOptions {
        center: Some(ll(70.0, 0.0)),
        zoom: Some(-1.0),
        pitch: Some(60.0),
        ..Default::default()
    });
    let free = map.transform_state().view().free_camera_options();
    map.set_camera_settings(&CameraSettingsOptions {
        bounds: Some(LatLngBounds::hull(ll(-80.0, -150.0), ll(80.0, 150.0))),
        constrain_mode: Some(ConstrainMode::Screen),
        max_pitch: Some(crate::camera::PitchLimit::Fixed(60.0)),
        ..Default::default()
    })
    .unwrap();
    map.set_free_camera_options(&free);
    let view = map.snapshot().view;
    let local_min = map.transform_state().domain().zoom(view.camera.center.latitude(), true).rest_min;
    assert!(
        view.camera.zoom >= local_min - 1e-9,
        "expected zoom {} >= local floor {local_min} at {:?}",
        view.camera.zoom,
        view.camera
    );
    let converter = ViewConverter::from_view(&view).unwrap();
    assert_eq!(converter.camera(), view.camera);
}

#[test]
fn feel_only_set_camera_settings_succeeds_when_resized_viewport_exceeds_max_zoom() {
    use crate::camera::{CameraDetents, CameraMomentum, CameraNotches, ConstrainMode, Detent, LogicalExtent, Notch};

    let run_loop = Queue::<()>::new();
    let mut map = map(MapOptions { size: Size::new(256, 256), ..Default::default() }, &run_loop);
    map.set_camera_settings(&CameraSettingsOptions {
        constrain_mode: Some(ConstrainMode::HeightOnly),
        max_zoom: Some(0.0),
        ..Default::default()
    })
    .unwrap();
    // Resizing taller raises the Mercator HeightOnly screen-zoom floor above 0.0.
    map.resize(LogicalExtent::new(Size::new(1024, 1024), 1.0)).unwrap();

    let detents = CameraDetents { zoom: Detent::ZOOM, pitch: Detent::PITCH, ..CameraDetents::DEFAULT };
    let notches = CameraNotches { zoom: vec![Notch { spacing: 1.0, offset: 0.0, kind: 3 }], ..CameraNotches::NONE };
    map.set_camera_settings(&CameraSettingsOptions {
        detents: Some(detents),
        notches: Some(notches.clone()),
        momentum: Some(CameraMomentum::NONE),
        ..Default::default()
    })
    .unwrap();

    let settings = map.snapshot().camera_settings;
    assert_eq!(settings.detents, detents);
    assert_eq!(*settings.notches, notches);
    assert_eq!(settings.momentum, CameraMomentum::NONE);
}
