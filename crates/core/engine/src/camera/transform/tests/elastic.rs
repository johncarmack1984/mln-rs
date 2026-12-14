use approx::assert_abs_diff_eq;

use super::*;
use crate::camera::{BearingLimit, CameraDelta, CameraElasticity, GesturePhase, PitchLimit};

#[test]
fn zoom_rubber_band_is_invertible_preserves_anchor_and_springs_back() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.min_zoom = 4.0;
        limits.max_zoom = 10.0;
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(10.0), ..Default::default() });
    let start = start_clock(&mut transform);
    let anchor = sc(160.0, 140.0);
    let anchor_ll = transform.view().screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();

    // Pinch past max_zoom around anchor: rubber-bands inside (10.0, 10.75) and
    // holds anchor_ll under anchor.
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0), // +1.0 zoom raw pull
            anchor: Some(anchor),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    let overscrolled = transform.view().zoom();
    assert!(overscrolled > 10.2 && overscrolled < 10.75, "expected rubber-banded zoom, got {overscrolled}");
    assert!(transform.view().map_view(1.0).to_state().is_ok());
    let under_during = transform.view().screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    assert_abs_diff_eq!(under_during.latitude(), anchor_ll.latitude(), epsilon = 1e-4);
    assert_abs_diff_eq!(under_during.longitude(), anchor_ll.longitude(), epsilon = 1e-4);

    // Pull back by -0.5 raw zoom -> moves smoothly back toward 10.0 without dead zone.
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(-0.5)),
            anchor: Some(anchor),
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    let pulled_back = transform.view().zoom();
    assert!(pulled_back > 10.0 && pulled_back < overscrolled, "got {pulled_back} vs {overscrolled}");

    // Release -> springs smoothly back to 10.0 while keeping anchor pinned and
    // gesture in progress until settled.
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(transform.is_gesture_in_progress());
    assert!(transform.in_transition());

    run_to(&mut transform, start, 0.08);
    let mid = transform.view().zoom();
    assert!(mid > 10.0 && mid < pulled_back, "expected mid-spring decay, got {mid}");
    let under_mid = transform.view().screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    assert_abs_diff_eq!(under_mid.latitude(), anchor_ll.latitude(), epsilon = 1e-4);
    assert_abs_diff_eq!(under_mid.longitude(), anchor_ll.longitude(), epsilon = 1e-4);

    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-6);
    assert!(!transform.in_transition());
    assert!(!transform.is_gesture_in_progress());
    let under_end = transform.view().screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    assert_abs_diff_eq!(under_end.latitude(), anchor_ll.latitude(), epsilon = 1e-4);
    assert_abs_diff_eq!(under_end.longitude(), anchor_ll.longitude(), epsilon = 1e-4);

    // Lower bound: rubber-band below min_zoom = 4.0 and spring back on Cancel.
    transform.jump_to(&CameraOptions { zoom: Some(4.0), ..Default::default() });
    let cancel_start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(0.5), // -1.0 zoom raw pull
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    let under_min = transform.view().zoom();
    assert!(under_min < 3.8 && under_min > 3.25, "expected rubber-band below min_zoom, got {under_min}");
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::Cancel, ..Default::default() }).unwrap();
    assert!(transform.in_transition());
    run_to_end(&mut transform, cancel_start);
    assert_abs_diff_eq!(transform.view().zoom(), 4.0, epsilon = 1e-6);
}

#[test]
fn crossing_a_projection_boundary_keeps_zoom_elastic_until_release() {
    use std::sync::Arc;

    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 4.0).unwrap();
    transform.set_projection_resolver(ProjectionResolver::ByZoom(Arc::new(|zoom| {
        if zoom < 4.1 { ViewProjection::vertical_perspective() } else { ViewProjection::mercator() }
    })));
    transform.jump_to(&CameraOptions { zoom: Some(4.0), ..Default::default() });
    let start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta { scale: Some(2.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    assert!(transform.view().zoom() > 4.1);
    assert!(!transform.view().is_globe());

    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, start);
    assert_eq!(transform.view().zoom(), 4.0);
    assert!(transform.view().is_globe());
}

#[test]
fn mid_bounce_catch_resumes_with_zero_jump() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(37.77, -122.42)), zoom: Some(10.0), ..Default::default() });
    let start = start_clock(&mut transform);
    let anchor = sc(384.0, 160.0);
    let anchored_ground = transform.screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();

    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(4.0),
            anchor: Some(anchor),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();

    // Advance partway through the spring-back, then catch with an empty Begin
    // and lift without moving: the carried anchor must hold the ground steady.
    run_to(&mut transform, start, 0.06);
    let caught = transform.view().zoom();
    assert!(caught > 10.05 && caught < 10.75, "expected mid-bounce zoom, got {caught}");

    transform.frame_clock().hold(Some(start + Duration::from_millis(60)));
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::Begin, ..Default::default() }).unwrap();
    assert_abs_diff_eq!(transform.view().zoom(), caught, epsilon = 1e-6);
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to(&mut transform, start + Duration::from_millis(60), 0.04);
    let after_re_release = transform.lat_lng_to_screen_coordinate(&anchored_ground);
    assert!(
        (after_re_release.x - anchor.x).hypot(after_re_release.y - anchor.y) < 1.0,
        "caught spring lost anchor on lift: expected {anchor:?}, got {after_re_release:?}"
    );

    // Catch again mid-bounce, pull further smoothly, and release to settle at 10.0.
    let caught_again = transform.view().zoom();
    let t_second = start + Duration::from_millis(100);
    transform.frame_clock().hold(Some(t_second));
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(1.0),
            anchor: Some(anchor),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert_abs_diff_eq!(transform.view().zoom(), caught_again, epsilon = 1e-6);

    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(0.5)),
            anchor: Some(anchor),
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    let pulled = transform.view().zoom();
    assert!(pulled > caught_again && pulled < 10.75, "expected smooth continuation above {caught_again}, got {pulled}");

    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, t_second);
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-6);
    let landed = transform.lat_lng_to_screen_coordinate(&anchored_ground);
    assert!(
        (landed.x - anchor.x).hypot(landed.y - anchor.y) < 1.0,
        "resumed spring drifted from anchor: expected {anchor:?}, got {landed:?}"
    );
}

#[test]
fn pitch_rubber_band_respects_physical_cap_and_springs_back() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.min_pitch = 10.0;
        limits.max_pitch = PitchLimit::Fixed(82.0);
    })
    .unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(16.0), pitch: Some(82.0), ..Default::default() });
    let start = start_clock(&mut transform);

    // Extreme tilt past 82° must stay strictly below the 88° Envelope 1 cap.
    transform
        .apply_camera_delta(&CameraDelta { pitch: Some(50.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    let pitched = pitch_degrees(&transform);
    assert!(pitched > 82.0 && pitched < 88.0, "expected elastic pitch in (82, 88), got {pitched}");
    assert!(transform.view().map_view(1.0).to_state().is_ok());

    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(pitch_degrees(&transform), 82.0, epsilon = 1e-5);

    // Lower pitch limit: tilt below min_pitch = 10° rubber-bands and springs back.
    transform.jump_to(&CameraOptions { zoom: Some(16.0), pitch: Some(10.0), ..Default::default() });
    let low_start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta { pitch: Some(-30.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    let low_pitch = pitch_degrees(&transform);
    assert!((0.0..10.0).contains(&low_pitch), "expected elastic pitch in [0, 10), got {low_pitch}");
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, low_start);
    assert_abs_diff_eq!(pitch_degrees(&transform), 10.0, epsilon = 1e-5);
}

/// A flat map is no hard wall: tilting past 0° stretches into a negative
/// pitch, as far as the same pull stretches past the maximum, and springs back.
#[test]
fn pitch_stretches_past_a_flat_map_as_far_as_past_its_maximum() {
    let stretch = |from: f64, pull: f64| {
        let mut transform = sized(512, 512);
        limit(&mut transform, |limits| limits.max_pitch = PitchLimit::Fixed(60.0)).unwrap();
        transform.jump_to(&CameraOptions { zoom: Some(16.0), pitch: Some(from), ..Default::default() });
        let start = start_clock(&mut transform);
        transform
            .apply_camera_delta(&CameraDelta { pitch: Some(pull), phase: GesturePhase::Begin, ..Default::default() })
            .unwrap();
        let stretched = pitch_degrees(&transform);
        assert!(transform.view().map_view(1.0).to_state().is_ok());
        transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
        run_to_end(&mut transform, start);
        (stretched - from, pitch_degrees(&transform))
    };

    let (past_max, max_rest) = stretch(60.0, 20.0);
    let (past_flat, flat_rest) = stretch(0.0, -20.0);
    assert!(past_flat < -1.0, "expected a negative pitch, got {past_flat}");
    assert_abs_diff_eq!(past_flat, -past_max, epsilon = 1e-9);
    assert_abs_diff_eq!(max_rest, 60.0, epsilon = 1e-5);
    assert_abs_diff_eq!(flat_rest, 0.0, epsilon = 1e-5);
}

/// While a drag stretches the pitch past a flat map, a pinch holds the
/// ground under the pointer, on either side of the center.
#[rstest::rstest]
fn pinch_holds_its_anchor_while_pitch_stretches_past_a_flat_map(#[values(100.0, 412.0)] row: f64) {
    let mut transform = sized(512, 512);
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(10.0), ..Default::default() });
    transform
        .apply_camera_delta(&CameraDelta { pitch: Some(-20.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    assert!(pitch_degrees(&transform) < -1.0);
    let anchor = sc(300.0, row);
    let grabbed = transform.view().screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();

    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(1.5),
            anchor: Some(anchor),
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    let held = transform.view().screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    assert_abs_diff_eq!(held.latitude(), grabbed.latitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(held.longitude(), grabbed.longitude(), epsilon = 1e-6);
}

#[test]
fn locked_bearing_rubber_bands_and_springs_back_to_lock() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.bearing = BearingLimit::NORTH_UP).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(4.0), bearing: Some(0.0), ..Default::default() });
    let start = start_clock(&mut transform);

    // Twisting against north-up resists inside (0°, 15°).
    transform
        .apply_camera_delta(&CameraDelta { bearing: Some(25.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    let twisted = bearing_degrees(&transform);
    assert!(twisted > 3.0 && twisted < 15.0, "expected rubber-banded bearing, got {twisted}");

    // Twisting back across zero enters negative overscroll smoothly.
    transform
        .apply_camera_delta(&CameraDelta { bearing: Some(-40.0), phase: GesturePhase::Update, ..Default::default() })
        .unwrap();
    let reversed = bearing_degrees(&transform);
    assert!(reversed < -2.0 && reversed > -15.0, "expected negative rubber-band, got {reversed}");

    // Release springs cleanly back to 0°.
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(transform.in_transition());
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-5);
    assert!(!transform.in_transition());
}

#[test]
fn momentum_wall_hit_cushions_zoom_and_pitch_and_settles_at_limit() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.max_zoom = 10.0;
        limits.max_pitch = PitchLimit::Fixed(60.0);
    })
    .unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(9.8), pitch: Some(58.0), ..Default::default() });
    let start = start_clock(&mut transform);

    let anchor = sc(380.0, 320.0);
    transform
        .set_momentum(&CameraMomentum {
            zoom: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 0.05 },
                max_distance: 4.0,
                ..MomentumDecay::DEFAULT
            }),
            pitch: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 1.0 },
                max_distance: 40.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();

    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease {
                zoom: 6.0,
                zoom_anchor: Some(anchor),
                pitch: 90.0,
                pitch_anchor: Some(anchor),
                ..CameraRelease::default()
            }),
            ..Default::default()
        })
        .unwrap();

    let mut max_seen_zoom = 0.0_f64;
    let mut max_seen_pitch = 0.0_f64;
    for step in 1..=40 {
        run_to(&mut transform, start, f64::from(step) * 0.02);
        max_seen_zoom = max_seen_zoom.max(transform.view().zoom());
        max_seen_pitch = max_seen_pitch.max(pitch_degrees(&transform));
        assert!(transform.view().map_view(1.0).to_state().is_ok());
    }
    assert!(max_seen_zoom > 10.01 && max_seen_zoom < 10.75, "expected zoom wall cushion, got peak {max_seen_zoom}");
    assert!(max_seen_pitch > 60.2 && max_seen_pitch < 72.0, "expected pitch wall cushion, got peak {max_seen_pitch}");

    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-5);
    assert_abs_diff_eq!(pitch_degrees(&transform), 60.0, epsilon = 1e-5);
    assert!(!transform.in_transition());
    assert!(!transform.is_gesture_in_progress());
}

#[test]
fn programmatic_commands_cancel_elastic_spring_and_enforce_strict_limits() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(10.0), ..Default::default() });
    let start = start_clock(&mut transform);

    transform
        .apply_camera_delta(&CameraDelta { scale: Some(4.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to(&mut transform, start, 0.03);
    assert!(transform.view().zoom() > 10.0);

    // Programmatic jump_to cancels the elastic spring and clamps strictly.
    transform.jump_to(&CameraOptions { zoom: Some(12.0), ..Default::default() });
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-9);
    assert!(!transform.in_transition());
}

#[test]
fn disabling_elasticity_restores_hard_walls() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.max_zoom = 10.0;
        limits.max_pitch = PitchLimit::Fixed(60.0);
        limits.bearing = BearingLimit::NORTH_UP;
        limits.elasticity = CameraElasticity::NONE;
    })
    .unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(10.0), pitch: Some(60.0), bearing: Some(0.0), ..Default::default() });

    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(4.0),
            pitch: Some(20.0),
            bearing: Some(30.0),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-9);
    assert_abs_diff_eq!(pitch_degrees(&transform), 60.0, epsilon = 1e-9);
    assert_abs_diff_eq!(bearing_degrees(&transform), 0.0, epsilon = 1e-9);
}

#[test]
fn elastic_pitch_spring_survives_concurrent_bearing_spin_and_north_snap() {
    for (name, bearing_decay, bearing_detent, bearing_vel, bearing_anchor) in [
        (
            "spinning bearing glide",
            Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 1.0 },
                max_distance: 90.0,
                ..MomentumDecay::DEFAULT
            }),
            Detent::BEARING,
            60.0,
            Some(sc(256.0, 256.0)),
        ),
        ("timed north snap near zero bearing", None, Detent::BEARING, 0.0, Some(sc(256.0, 256.0))),
        (
            "instant north snap near zero bearing",
            None,
            Detent { snap_duration: Duration::ZERO, ..Detent::BEARING },
            0.0,
            None,
        ),
    ] {
        let mut transform = sized(512, 512);
        limit(&mut transform, |limits| {
            limits.max_pitch = PitchLimit::Fixed(60.0);
        })
        .unwrap();
        transform.set_momentum(&CameraMomentum { bearing: bearing_decay, ..CameraMomentum::NONE }).unwrap();
        transform.set_detents(CameraDetents { bearing: bearing_detent, ..CameraDetents::NONE }).unwrap();
        transform.jump_to(&CameraOptions {
            zoom: Some(16.0),
            pitch: Some(60.0),
            bearing: Some(3.0),
            ..Default::default()
        });
        let start = start_clock(&mut transform);

        // Tilt past 60° while slightly rotating near 0° bearing so bearing is
        // eligible to glide/snap on release.
        transform
            .apply_camera_delta(&CameraDelta {
                pitch: Some(20.0),
                bearing: Some(1.0),
                anchor: Some(sc(256.0, 256.0)),
                phase: GesturePhase::Begin,
                ..Default::default()
            })
            .unwrap();
        let overscrolled = pitch_degrees(&transform);
        assert!(overscrolled > 64.0, "{name}: expected elastic pitch > 64°, got {overscrolled}");

        transform
            .apply_camera_delta(&CameraDelta {
                phase: GesturePhase::End,
                release: Some(CameraRelease { bearing: bearing_vel, bearing_anchor, ..CameraRelease::default() }),
                ..Default::default()
            })
            .unwrap();

        // Early frame (30 ms): pitch must still be springing back smoothly, NOT
        // snapped instantly to 60°.
        run_to(&mut transform, start, 0.03);
        let mid_pitch = pitch_degrees(&transform);
        assert!(
            mid_pitch > 61.5 && mid_pitch < overscrolled,
            "{name}: expected smooth spring-back at 30ms, got {mid_pitch} (from {overscrolled})"
        );

        run_to_end(&mut transform, start);
        assert_abs_diff_eq!(pitch_degrees(&transform), 60.0, epsilon = 1e-5);
        assert!(!transform.in_transition());
        assert!(!transform.is_gesture_in_progress());
    }
}

#[test]
fn elastic_zoom_spring_survives_concurrent_pan_momentum() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 0.0)), zoom: Some(10.0), ..Default::default() });
    let start = start_clock(&mut transform);

    transform
        .apply_camera_delta(&CameraDelta { scale: Some(4.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    let overscrolled = transform.view().zoom();
    assert!(overscrolled > 10.3);

    transform
        .set_momentum(&CameraMomentum {
            pan: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 5.0 },
                max_distance: 400.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { pan: sc(400.0, 0.0), ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();

    // At 30ms, pan has moved center AND zoom is still smoothly springing back
    // (not snapped to 10.0 by step_pan).
    run_to(&mut transform, start, 0.03);
    assert!(transform.view().zoom() > 10.1, "expected smooth zoom spring, got {}", transform.view().zoom());
    assert!(
        center(&transform).longitude().abs() > 0.002,
        "expected pan momentum to keep gliding, got lon={}",
        center(&transform).longitude()
    );

    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-5);
}

#[test]
fn mid_bounce_pitch_catch_survives_bearing_only_drag() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_pitch = PitchLimit::Fixed(60.0)).unwrap();
    transform.jump_to(&CameraOptions {
        zoom: Some(16.0),
        pitch: Some(60.0),
        bearing: Some(20.0),
        ..Default::default()
    });
    let start = start_clock(&mut transform);

    transform
        .apply_camera_delta(&CameraDelta { pitch: Some(20.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();

    run_to(&mut transform, start, 0.04);
    let caught_pitch = pitch_degrees(&transform);
    assert!(caught_pitch > 62.0);

    // Grab mid-bounce and rotate ONLY bearing (no pitch delta): must not snap
    // pitch back to 60°.
    transform.frame_clock().hold(Some(start + Duration::from_millis(40)));
    transform
        .apply_camera_delta(&CameraDelta { bearing: Some(10.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    assert_abs_diff_eq!(pitch_degrees(&transform), caught_pitch, epsilon = 1e-4);
    assert_abs_diff_eq!(bearing_degrees(&transform), 30.0, epsilon = 1e-4);

    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, start + Duration::from_millis(40));
    assert_abs_diff_eq!(pitch_degrees(&transform), 60.0, epsilon = 1e-5);
}

#[test]
fn screen_bounds_tighter_than_max_zoom_do_not_panic_on_zoom_delta() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.constrain_mode = ConstrainMode::Screen;
        limits.max_zoom = 4.0;
        limits.bounds = Some(mln_style::geo::LatLngBounds::hull(ll(37.7, -122.5), ll(37.8, -122.4)));
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(37.75, -122.45)), zoom: Some(4.0), ..Default::default() });
    let _start = start_clock(&mut transform);

    transform
        .apply_camera_delta(&CameraDelta { scale: Some(0.5), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(transform.view().zoom() <= 4.0 + 1e-6);
}

#[test]
fn sub_epsilon_elastic_release_ends_gesture_synchronously() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(10.0), ..Default::default() });
    let _start = start_clock(&mut transform);

    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0f64.powf(0.001)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();

    assert!(!transform.in_transition());
    assert!(!transform.is_gesture_in_progress());
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-6);
}

#[test]
fn globe_pan_toward_equator_respects_max_zoom() {
    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    limit(&mut transform, |limits| {
        limits.max_zoom = 4.0;
        limits.elasticity.zoom = crate::camera::AxisElasticity::NONE;
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(60.0, 0.0)), zoom: Some(3.8), ..Default::default() });
    let _start = start_clock(&mut transform);

    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, -120.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert!(
        transform.view().zoom() <= 4.0 + 1e-6,
        "ordinary globe pan pushed zoom past max_zoom: {}",
        transform.view().zoom()
    );
}

#[test]
fn cancel_after_off_center_pull_springs_back_around_pull_anchor() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(37.77, -122.42)), zoom: Some(10.0), ..Default::default() });
    let start = start_clock(&mut transform);
    let anchor = sc(384.0, 160.0);
    let anchored_ground = transform.screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();

    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(4.0),
            anchor: Some(anchor),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::Cancel, ..Default::default() }).unwrap();
    run_to_end(&mut transform, start);

    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-6);
    let landed = transform.lat_lng_to_screen_coordinate(&anchored_ground);
    assert!(
        (landed.x - anchor.x).hypot(landed.y - anchor.y) < 1.0,
        "cancel lost pull anchor: expected {anchor:?}, got {landed:?}"
    );
}

#[test]
fn pitched_near_horizon_catch_and_lift_preserves_conditioned_pivot() {
    let near_horizon = sc(256.0, 140.0);
    let setup = || {
        let mut transform = sized(512, 512);
        limit(&mut transform, |limits| {
            limits.max_zoom = 10.0;
            limits.max_pitch = PitchLimit::Fixed(75.0);
            limits.bearing = BearingLimit::NORTH_UP;
            limits.elasticity.bearing = crate::camera::AxisElasticity::NONE;
        })
        .unwrap();
        transform.jump_to(&CameraOptions {
            center: Some(ll(37.77, -122.42)),
            zoom: Some(10.0),
            pitch: Some(75.0),
            ..Default::default()
        });
        let start = start_clock(&mut transform);
        transform
            .apply_camera_delta(&CameraDelta {
                scale: Some(4.0),
                anchor: Some(near_horizon),
                phase: GesturePhase::Begin,
                ..Default::default()
            })
            .unwrap();
        let pulled_center = center(&transform);
        transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
        (transform, start, pulled_center)
    };

    let (mut uninterrupted, u_start, _) = setup();
    run_to_end(&mut uninterrupted, u_start);
    let expected_center = center(&uninterrupted);

    for catch_delta in [
        CameraDelta { phase: GesturePhase::Begin, ..Default::default() },
        CameraDelta { scale: Some(1.0), anchor: Some(near_horizon), phase: GesturePhase::Begin, ..Default::default() },
        CameraDelta { scale: Some(1.0), phase: GesturePhase::Begin, ..Default::default() },
        CameraDelta { bearing: Some(15.0), phase: GesturePhase::Begin, ..Default::default() },
        CameraDelta {
            pitch: Some(0.0),
            animation: AnimationOptions { duration: Some(Duration::from_millis(200)), ..Default::default() },
            phase: GesturePhase::Begin,
            ..Default::default()
        },
    ] {
        let (mut transform, start, pulled_center) = setup();
        run_to(&mut transform, start, 0.06);
        transform.frame_clock().hold(Some(start + Duration::from_millis(60)));
        transform.apply_camera_delta(&catch_delta).unwrap();
        transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
        run_to_end(&mut transform, start + Duration::from_millis(60));

        assert_ne!(pulled_center, expected_center);
        assert_abs_diff_eq!(center(&transform).latitude(), expected_center.latitude(), epsilon = 1e-4);
        assert_abs_diff_eq!(center(&transform).longitude(), expected_center.longitude(), epsilon = 1e-4);
    }
}

#[test]
fn pan_height_only_rubber_bands_north_and_south_catches_and_springs_back() {
    let mut transform = sized(512, 512);
    // At zoom 2, world_size = 2048, viewport height = 512 -> rest_max_y = 768 px.
    let rest_max_y = 768.0;
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 1e-3);
    let start = start_clock(&mut transform);

    // Drag down (offset.y > 0) pulls center north past the top edge.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 100.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    let pulled = transform.view().y();
    assert!(pulled > rest_max_y + 20.0 && pulled < rest_max_y + 120.0, "expected elastic north pull, got y={pulled}");
    assert!(transform.view().map_view(1.0).to_state().is_ok());

    // Dragging back partially returns smoothly without a dead zone.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, -40.0)),
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    let pulled_back = transform.view().y();
    assert!(
        pulled_back > rest_max_y && pulled_back < pulled,
        "expected smooth pullback, got {pulled_back} vs {pulled}"
    );

    // Release -> springs back smoothly; catching mid-bounce has zero jump.
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(transform.in_transition());
    assert!(transform.is_gesture_in_progress());

    run_to(&mut transform, start, 0.06);
    let caught = transform.view().y();
    assert!(caught > rest_max_y + 2.0 && caught < pulled_back, "expected mid-spring y, got {caught}");
    let t_catch = start + Duration::from_millis(60);
    transform.frame_clock().hold(Some(t_catch));
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::Begin, ..Default::default() }).unwrap();
    assert_abs_diff_eq!(transform.view().y(), caught, epsilon = 1e-4);

    // Pull further from the caught pose, then release to settle at rest_max_y.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 80.0)),
            phase: GesturePhase::Update,
            ..Default::default()
        })
        .unwrap();
    assert!(transform.view().y() > caught && transform.view().y() < rest_max_y + 120.0);
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, t_catch);
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 0.5);
    assert!(!transform.in_transition());
    assert!(!transform.is_gesture_in_progress());

    // South edge + Cancel also springs cleanly back to -rest_max_y.
    transform.jump_to(&CameraOptions { center: Some(ll(-85.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    let south_start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, -120.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    let south_pulled = transform.view().y();
    assert!(
        south_pulled < -rest_max_y - 20.0 && south_pulled > -rest_max_y - 120.0,
        "expected elastic south pull, got y={south_pulled}"
    );
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::Cancel, ..Default::default() }).unwrap();
    run_to_end(&mut transform, south_start);
    assert_abs_diff_eq!(transform.view().y(), -rest_max_y, epsilon = 0.5);
}

#[test]
fn pan_width_and_height_corner_rubber_bands_without_antimeridian_wrap() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.constrain_mode = ConstrainMode::WidthAndHeight).unwrap();
    // At zoom 2, world_size = 2048, viewport = 512x512 -> rest_max_x = rest_max_y = 768 px.
    let rest_max = 768.0;
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, -180.0)), zoom: Some(2.0), ..Default::default() });
    assert_abs_diff_eq!(transform.view().x(), rest_max, epsilon = 1e-3);
    assert_abs_diff_eq!(transform.view().y(), rest_max, epsilon = 1e-3);
    let start = start_clock(&mut transform);

    // Drag right+down pulls center past both west and north edges.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(140.0, 140.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    let x = transform.view().x();
    let y = transform.view().y();
    assert!(x > rest_max + 25.0 && x < rest_max + 120.0, "expected west overscroll without wrap, got x={x}");
    assert!(y > rest_max + 25.0 && y < rest_max + 120.0, "expected north overscroll, got y={y}");
    assert!(transform.view().map_view(1.0).to_state().is_ok());

    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().x(), rest_max, epsilon = 0.5);
    assert_abs_diff_eq!(transform.view().y(), rest_max, epsilon = 0.5);
    assert!(!transform.in_transition());
}

#[test]
fn pan_screen_bounds_rubber_bands_and_cushions_momentum_wall_hit() {
    let mut transform = sized(512, 512);
    let bounds = mln_style::geo::LatLngBounds::hull(ll(35.0, -125.0), ll(40.0, -120.0));
    limit(&mut transform, |limits| {
        limits.constrain_mode = ConstrainMode::Screen;
        limits.bounds = Some(bounds);
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(39.5, -120.5)), zoom: Some(8.0), ..Default::default() });
    let resting_ne_x = transform.view().x();
    let resting_ne_y = transform.view().y();
    let start = start_clock(&mut transform);

    // Drag further northeast (content left+down -> center east+north -> x decreases, y increases).
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(-120.0, 120.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert!(transform.view().x() < resting_ne_x - 20.0, "expected east elastic overscroll");
    assert!(transform.view().y() > resting_ne_y + 20.0, "expected north elastic overscroll");
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().x(), resting_ne_x, epsilon = 0.5);
    assert_abs_diff_eq!(transform.view().y(), resting_ne_y, epsilon = 0.5);

    // Fling momentum into the east bound from just inside it -> cushions past
    // resting_ne_x and springs back to rest.
    transform.jump_to(&CameraOptions { center: Some(ll(37.5, -120.8)), zoom: Some(8.0), ..Default::default() });
    let fling_start = start_clock(&mut transform);
    transform
        .set_momentum(&CameraMomentum {
            pan: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(250), stop_speed: 10.0 },
                max_distance: 800.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { pan: sc(-1400.0, 0.0), ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();

    let mut min_x = f64::INFINITY;
    for step in 1..=45 {
        run_to(&mut transform, fling_start, f64::from(step) * 0.02);
        min_x = min_x.min(transform.view().x());
        assert!(transform.view().map_view(1.0).to_state().is_ok());
    }
    assert!(
        min_x < resting_ne_x - 3.0 && min_x > resting_ne_x - 120.0,
        "expected east momentum wall cushion past {resting_ne_x}, got min_x={min_x}"
    );
    run_to_end(&mut transform, fling_start);
    assert_abs_diff_eq!(transform.view().x(), resting_ne_x, epsilon = 0.5);
    assert!(!transform.in_transition());
}

#[test]
fn pan_rotated_map_slides_freely_along_unconstrained_axis_while_rubber_banding_north() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.bearing = BearingLimit::Free).unwrap();
    let rest_max_y = 768.0;
    transform.jump_to(&CameraOptions {
        center: Some(ll(85.0, 0.0)),
        zoom: Some(2.0),
        bearing: Some(45.0),
        ..Default::default()
    });
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 1e-3);
    let start_x = transform.view().x();
    let start = start_clock(&mut transform);

    // At 45° bearing, dragging straight down on screen moves both north (constrained)
    // and west/east (unconstrained).
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 120.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    let pulled_x = transform.view().x();
    let pulled_y = transform.view().y();
    assert!(pulled_y > rest_max_y + 15.0 && pulled_y < rest_max_y + 120.0, "expected north overscroll, got {pulled_y}");
    assert!(
        (pulled_x - start_x).abs() > 50.0,
        "expected free movement along unconstrained axis, dx={}",
        pulled_x - start_x
    );

    // Release with horizontal screen velocity (at 45° bearing, screen +X has
    // both unconstrained world-X and northward world-Y components): Y springs
    // back to rest_max_y while X coasts smoothly rather than stopping dead.
    transform.set_momentum(&CameraMomentum { pan: Some(MomentumDecay::DEFAULT), ..CameraMomentum::NONE }).unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { pan: sc(600.0, 0.0), ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 0.5);
    assert!((transform.view().x() - pulled_x).abs() > 10.0, "expected unconstrained axis to coast on release");
}

#[test]
fn pan_globe_poles_rubber_band_at_high_zoom_and_stay_free_at_low_zoom() {
    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    // At zoom 5, globe max_latitude is ~85.051°.
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, 0.0)), zoom: Some(5.0), ..Default::default() });
    let max_lat =
        VerticalPerspectiveProjection::max_latitude(transform.view().size(), transform.view().apparent_zoom());
    assert!(max_lat < 86.0, "expected Mercator-capped globe pole limit at z5, got {max_lat}");
    let start = start_clock(&mut transform);

    // Drag north past the pole limit -> rubber-bands into (max_lat, 89.9°) and
    // springs back cleanly to max_lat.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 120.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    let pulled_lat = center(&transform).latitude();
    assert!(
        pulled_lat > max_lat + 0.05 && pulled_lat < 89.9,
        "expected elastic globe pole overscroll in ({max_lat}, 89.9), got {pulled_lat}"
    );
    assert!(transform.view().map_view(1.0).to_state().is_ok());

    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(transform.in_transition());
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(center(&transform).latitude(), max_lat, epsilon = 0.05);
    assert!(!transform.in_transition());

    // At low zoom (z1 <= 1.5), globe max_latitude is 90° (no pole wall -> no spring).
    transform.jump_to(&CameraOptions { center: Some(ll(88.0, 0.0)), zoom: Some(1.0), ..Default::default() });
    let _low_start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 80.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(!transform.in_transition(), "low-zoom globe pole should stay free without spring-back");

    // Globe with geographic bounds: dragging past east+north rubber-bands both
    // longitude and latitude and springs back inside bounds.
    let bounds = mln_style::geo::LatLngBounds::hull(ll(20.0, -10.0), ll(40.0, 10.0));
    limit(&mut transform, |limits| limits.bounds = Some(bounds)).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(40.0, 10.0)), zoom: Some(4.0), ..Default::default() });
    let bounded_start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(-100.0, 100.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert!(center(&transform).latitude() > 40.5, "expected globe north bound overscroll");
    assert!(center(&transform).longitude() > 10.5, "expected globe east bound overscroll");
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, bounded_start);
    assert_abs_diff_eq!(center(&transform).latitude(), 40.0, epsilon = 0.05);
    assert_abs_diff_eq!(center(&transform).longitude(), 10.0, epsilon = 0.05);
}

#[test]
fn pan_momentum_wall_hit_cushions_diagonally_and_slides_along_wall() {
    let mut transform = sized(512, 512);
    // At zoom 2, rest_max_y = 768 px. Start 20 px below the north wall.
    let rest_max_y = 768.0;
    let near_north = transform.view().world().unproject_from_center(
        &mln_style::geometry::Point::new(0.0, -(rest_max_y - 20.0)),
        4.0,
        WrapMode::Unwrapped,
    );
    transform.jump_to(&CameraOptions { center: Some(near_north), zoom: Some(2.0), ..Default::default() });
    let start = start_clock(&mut transform);
    let start_x = transform.view().x();

    // Diagonal fling into the north wall: cushions Y past rest_max_y while
    // smoothly coasting X.
    transform
        .set_momentum(&CameraMomentum {
            pan: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(250), stop_speed: 10.0 },
                max_distance: 800.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { pan: sc(800.0, 1200.0), ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();

    let mut max_y = f64::NEG_INFINITY;
    for step in 1..=45 {
        run_to(&mut transform, start, f64::from(step) * 0.02);
        max_y = max_y.max(transform.view().y());
    }
    assert!(max_y > rest_max_y + 5.0 && max_y < rest_max_y + 120.0, "expected north wall cushion, got max_y={max_y}");
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 0.5);
    assert!(transform.view().x() > start_x + 30.0, "expected diagonal fling to coast along X");

    // Near-parallel slide along the north wall (vy <= PAN_VEL_EPS) continues
    // gliding horizontally without prematurely stopping.
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    let slide_start = start_clock(&mut transform);
    let slide_x0 = transform.view().x();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { pan: sc(900.0, 5.0), ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();
    run_to_end(&mut transform, slide_start);
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 0.5);
    assert!(transform.view().x() > slide_x0 + 150.0, "expected wall slide to glide freely along X");
}

#[test]
fn simultaneous_zoom_and_pan_overscroll_lands_in_mutually_legal_pose() {
    let mut transform = sized(512, 512);
    let bounds = mln_style::geo::LatLngBounds::hull(ll(35.0, -125.0), ll(40.0, -120.0));
    limit(&mut transform, |limits| {
        limits.constrain_mode = ConstrainMode::Screen;
        limits.bounds = Some(bounds);
    })
    .unwrap();
    let min_screen_zoom = transform.state.domain().screen_floor().unwrap();
    transform.jump_to(&CameraOptions {
        center: Some(ll(37.5, -122.5)),
        zoom: Some(min_screen_zoom),
        ..Default::default()
    });
    let start = start_clock(&mut transform);

    // Zoom out below screen-bounds min zoom AND pan past the bounds in one gesture.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(120.0, 120.0)),
            scale: Some(0.5),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert!(transform.view().zoom() < min_screen_zoom - 0.1, "expected zoom overscroll below screen min");
    assert!(transform.view().map_view(1.0).to_state().is_ok());

    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to_end(&mut transform, start);

    // Final resting pose must satisfy both zoom and screen-bounds constraints.
    assert!(transform.view().zoom() >= min_screen_zoom - 1e-4);
    let mut check_cam = transform.camera_options(None);
    let landed_center = check_cam.center.unwrap();
    let (_, check) = transform.state.plan_position(&mut check_cam, crate::camera::constraints::AxisRegimes::RESTING);
    assert_abs_diff_eq!(check.as_f64(), transform.view().zoom(), epsilon = 1e-4);
    assert_abs_diff_eq!(check_cam.center.unwrap().latitude(), landed_center.latitude(), epsilon = 1e-3);
    assert_abs_diff_eq!(check_cam.center.unwrap().longitude(), landed_center.longitude(), epsilon = 1e-3);
}

#[test]
fn programmatic_jump_and_disabled_pan_elasticity_enforce_strict_pan_bounds() {
    let mut transform = sized(512, 512);
    let rest_max_y = 768.0;
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    let start = start_clock(&mut transform);

    // Overscroll north, release, and interrupt mid-spring with jump_to.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 120.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    run_to(&mut transform, start, 0.03);
    assert!(transform.view().y() > rest_max_y + 1.0);

    transform.jump_to(&CameraOptions { center: Some(ll(89.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 1e-3);
    assert!(!transform.in_transition());

    // Disabling pan elasticity alone restores hard pan walls while zoom stays elastic.
    limit(&mut transform, |limits| {
        limits.max_zoom = 10.0;
        limits.elasticity.pan = crate::camera::AxisElasticity::NONE;
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 120.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 1e-3);
}

#[test]
fn pan_spring_preserves_in_range_anchored_scalar_momentum() {
    let mut transform = sized(512, 512);
    let rest_max_y = 768.0;
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    let start = start_clock(&mut transform);

    // Overscroll pan north, then release with an in-range anchored zoom glide.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(0.0, 100.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert!(transform.view().y() > rest_max_y + 15.0);

    transform
        .set_momentum(&CameraMomentum {
            zoom: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 0.05 },
                max_distance: 2.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { zoom: 3.0, zoom_anchor: Some(sc(320.0, 200.0)), ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();

    run_to_end(&mut transform, start);
    assert!(
        transform.view().zoom() > 2.3,
        "expected anchored zoom glide to survive pan spring, got zoom={}",
        transform.view().zoom()
    );
    assert!(!transform.in_transition());
}

#[test]
fn globe_screen_bounds_use_inset_resting_edges() {
    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    let bounds = mln_style::geo::LatLngBounds::hull(ll(-10.0, -10.0), ll(10.0, 10.0));
    limit(&mut transform, |limits| {
        limits.constrain_mode = ConstrainMode::Screen;
        limits.bounds = Some(bounds);
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(0.0, 4.375)), zoom: Some(5.0), ..Default::default() });
    let inset_east = center(&transform).longitude();
    assert!(inset_east < 5.0, "expected Screen-inset east edge ~4.375°, got {inset_east}");
    let start = start_clock(&mut transform);

    // Drag east past the Screen-inset edge (still inside geographic 10°):
    // must rubber-band and spring back to the Screen-inset edge on release.
    transform
        .apply_camera_delta(&CameraDelta {
            offset: Some(sc(-100.0, 0.0)),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    assert!(center(&transform).longitude() > inset_east + 0.2, "expected elastic overscroll past inset edge");
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(transform.in_transition(), "expected release spring back to Screen-inset edge");
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(center(&transform).longitude(), inset_east, epsilon = 0.05);
}

#[test]
fn globe_pan_wall_bounce_preserves_concurrent_zoom_glide() {
    let mut transform = sized(512, 512);
    transform.set_projection(ViewProjection::vertical_perspective());
    let bounds = mln_style::geo::LatLngBounds::hull(ll(-20.0, -20.0), ll(20.0, 20.0));
    limit(&mut transform, |limits| limits.bounds = Some(bounds)).unwrap();
    // Start inside the north bound on the globe so momentum glides into the wall.
    transform.jump_to(&CameraOptions { center: Some(ll(18.0, 0.0)), zoom: Some(3.0), ..Default::default() });
    let start = start_clock(&mut transform);

    transform
        .set_momentum(&CameraMomentum {
            pan: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(250), stop_speed: 10.0 },
                max_distance: 600.0,
                ..MomentumDecay::DEFAULT
            }),
            zoom: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(250), stop_speed: 0.05 },
                max_distance: 2.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { pan: sc(0.0, 800.0), zoom: 2.5, ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();

    let mut max_lat = f64::NEG_INFINITY;
    for step in 1..=50 {
        run_to(&mut transform, start, f64::from(step) * 0.02);
        max_lat = max_lat.max(center(&transform).latitude());
    }
    assert!(max_lat > 20.3, "expected globe north wall cushion, got max_lat={max_lat}");
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(center(&transform).latitude(), 20.0, epsilon = 0.05);
    assert!(
        transform.view().zoom() > 3.5,
        "expected unanchored zoom glide to survive globe pan wall bounce, got zoom={}",
        transform.view().zoom()
    );
}

#[test]
fn pan_wall_slide_with_sub_bounce_damped_velocity_keeps_tangential_distance() {
    // Perpendicular velocity 28 px/s exceeds PAN_VEL_EPS (20 px/s) before
    // resistance, but drops to 28 * 0.55 = 15.4 px/s after resistance so no
    // wall bounce triggers; full horizontal travel must be preserved.
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.elasticity = CameraElasticity::DEFAULT;
        limits.constrain_mode = ConstrainMode::HeightOnly;
    })
    .unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(85.0, 0.0)), zoom: Some(2.0), ..Default::default() });
    let rest_max_y = transform.view().y();
    let start = start_clock(&mut transform);
    let x0 = transform.view().x();

    transform
        .set_momentum(&CameraMomentum {
            pan: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(250), stop_speed: 10.0 },
                max_distance: 800.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { pan: sc(900.0, 28.0), ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().y(), rest_max_y, epsilon = 0.5);
    assert!(
        transform.view().x() > x0 + 250.0,
        "sub-bounce damped wall slide dropped tangential pan: dx={}",
        transform.view().x() - x0
    );
}

#[test]
fn finished_pitch_spring_clamps_against_concurrent_zoom_glide_ceiling() {
    use crate::camera::PitchLimit;

    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.elasticity = CameraElasticity::DEFAULT;
        limits.max_pitch = PitchLimit::Curve {
            low_zoom: 4.0,
            high_zoom: 8.0,
            low_pitch: 20.0,
            high_pitch: 60.0,
            curve: mln_style::expression::CubicBezierInterpolator::LINEAR,
        };
    })
    .unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(8.0), pitch: Some(60.0), ..Default::default() });
    let start = start_clock(&mut transform);
    // Pull pitch slightly past the z=8 ceiling (60°), then release with a
    // downward zoom glide so both finish together at a lower zoom ceiling.
    transform
        .apply_camera_delta(&CameraDelta { phase: GesturePhase::Begin, pitch: Some(5.0), ..Default::default() })
        .unwrap();
    assert!(transform.view().pitch().to_degrees() > 60.0);

    transform
        .set_momentum(&CameraMomentum {
            zoom: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(120), stop_speed: 0.05 },
                max_distance: 4.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { zoom: -6.0, ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();
    // Finish both in a single update: the finished pitch spring must not
    // suppress clamping against the lowered zoom ceiling.
    transform.update_transitions(Some(start + Duration::from_secs(5)));
    let legal_max = transform.state().limits().max_pitch_at(transform.view().apparent_zoom().as_f64());
    let landed_pitch = transform.view().pitch().to_degrees();
    assert!(
        landed_pitch <= legal_max + 1e-4,
        "pitch {landed_pitch} exceeded landed max pitch {legal_max} at zoom {}",
        transform.view().zoom()
    );
}

#[test]
fn cancelling_elastic_spring_does_not_poison_surviving_glide_outcome() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| {
        limits.elasticity = CameraElasticity::DEFAULT;
        limits.max_zoom = 8.0;
    })
    .unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(8.0), bearing: Some(0.0), ..Default::default() });
    let start = start_clock(&mut transform);

    // Overscroll zoom past max_zoom, then release with a concurrent bearing
    // glide so the CommandGroup owns both a zoom spring and a bearing glide.
    transform
        .apply_camera_delta(&CameraDelta { phase: GesturePhase::Begin, scale: Some(1.5), ..Default::default() })
        .unwrap();
    assert!(transform.view().zoom() > 8.0);

    let (animation, ended) = record_end();
    transform
        .set_momentum(&CameraMomentum {
            bearing: Some(MomentumDecay {
                model: MomentumDecayModel::Friction { half_life: Duration::from_millis(200), stop_speed: 1.0 },
                max_distance: 90.0,
                ..MomentumDecay::DEFAULT
            }),
            ..CameraMomentum::NONE
        })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { bearing: 120.0, ..CameraRelease::default() }),
            animation,
            ..Default::default()
        })
        .unwrap();

    // A non-overlapping command on pitch cancels the elastic zoom spring while
    // leaving the bearing glide alive; when the glide finishes naturally, the
    // momentum command must still report `Completed`.
    transform.jump_to(&CameraOptions { pitch: Some(15.0), ..Default::default() });
    assert!(ended.get(&transform).is_none());
    run_to_end(&mut transform, start);
    assert_eq!(outcome(&transform, &ended), Some(TransitionOutcome::Completed));
}

/// A resize while a rubber band springs back moves the picture as a resize at
/// rest does, and the spring goes on around its anchor's location at the
/// pixel the resize moved it to.
#[test]
fn a_resize_during_a_spring_back_holds_the_anchor_where_the_resize_moved_it() {
    let mut transform = sized(1000, 800);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { center: Some(ll(10.0, 20.0)), zoom: Some(10.0), ..Default::default() });
    let anchor = sc(200.0, 600.0);
    let held = transform.screen_coordinate_to_lat_lng(&anchor, WrapMode::Unwrapped).unwrap();
    let start = start_clock(&mut transform);
    transform
        .apply_camera_delta(&CameraDelta {
            scale: Some(2.0),
            anchor: Some(anchor),
            phase: GesturePhase::Begin,
            ..Default::default()
        })
        .unwrap();
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, ..Default::default() }).unwrap();
    assert!(transform.in_transition());

    transform.resize(Size::new(600, 500)).unwrap();
    let moved = transform.lat_lng_to_screen_coordinate(&held);
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-6);
    let pixel = transform.lat_lng_to_screen_coordinate(&held);
    assert_abs_diff_eq!(pixel.x, moved.x, epsilon = 1e-6);
    assert_abs_diff_eq!(pixel.y, moved.y, epsilon = 1e-6);
}

#[test]
fn filtered_cancel_preserves_surviving_spring_with_different_transition_id() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(10.0), ..Default::default() });
    let start = start_clock(&mut transform);

    // Overscroll zoom and end with transition ID 77 to start a zoom return spring.
    transform
        .apply_camera_delta(&CameraDelta { scale: Some(2.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    let mut animation = AnimationOptions { transition_id: Some(77), ..Default::default() };
    let ended = EndLog::install(&mut animation);
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, animation, ..Default::default() }).unwrap();
    assert!(transform.view().zoom() > 10.05);
    assert!(transform.in_transition());

    // A filtered Begin + Cancel with another transition ID must leave spring 77
    // untouched rather than replacing it with a second spring.
    transform
        .apply_camera_delta(&CameraDelta { phase: GesturePhase::Begin, interrupt_only: Some(88), ..Default::default() })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::Cancel,
            interrupt_only: Some(88),
            ..Default::default()
        })
        .unwrap();
    assert!(ended.get(&transform).is_none());
    assert!(transform.in_transition());
    assert!(transform.view().zoom() > 10.05);
    run_to_end(&mut transform, start);
    assert_eq!(outcome(&transform, &ended), Some(TransitionOutcome::Completed));
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-6);
}

#[test]
fn filtered_begin_then_end_fling_over_surviving_spring_stays_continuous() {
    let mut transform = sized(512, 512);
    limit(&mut transform, |limits| limits.max_zoom = 10.0).unwrap();
    transform.jump_to(&CameraOptions { zoom: Some(10.0), ..Default::default() });
    let start = start_clock(&mut transform);

    // Overscroll zoom and end with transition ID 77 to start a zoom return spring.
    transform
        .apply_camera_delta(&CameraDelta { scale: Some(2.0), phase: GesturePhase::Begin, ..Default::default() })
        .unwrap();
    let mut animation = AnimationOptions { transition_id: Some(77), ..Default::default() };
    let ended = EndLog::install(&mut animation);
    transform.apply_camera_delta(&CameraDelta { phase: GesturePhase::End, animation, ..Default::default() }).unwrap();
    let overscrolled = transform.view().zoom();
    assert!(overscrolled > 10.05);

    // Filtered Begin preserves spring 77; releasing with an inward zoom fling
    // replaces it with a new spring from the overscrolled zoom rather than
    // clamping immediately to max_zoom.
    transform
        .apply_camera_delta(&CameraDelta { phase: GesturePhase::Begin, interrupt_only: Some(88), ..Default::default() })
        .unwrap();
    transform
        .apply_camera_delta(&CameraDelta {
            phase: GesturePhase::End,
            release: Some(CameraRelease { zoom: -1.0, ..CameraRelease::default() }),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(outcome(&transform, &ended), Some(TransitionOutcome::Replaced));
    assert_abs_diff_eq!(transform.view().zoom(), overscrolled, epsilon = 1e-9);
    assert!(transform.in_transition());
    run_to_end(&mut transform, start);
    assert_abs_diff_eq!(transform.view().zoom(), 10.0, epsilon = 1e-6);
}
