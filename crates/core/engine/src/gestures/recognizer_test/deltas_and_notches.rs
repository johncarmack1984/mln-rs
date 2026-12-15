use super::*;
use crate::camera::CameraElasticity;

#[test]
fn cancelled_deltas_dont_glide_and_a_touch_takes_over() {
    let mut rig = Rig::new();
    for _ in 0..10 {
        rig.now += 16.0;
        rig.pinch(2f64.powf(0.05), 0.0);
    }
    assert!(rig.input.handle(Input::DeltaCancel, rig.now));
    assert_eq!(rig.settle(), 0);
    assert!(!rig.input.camera.is_gesture_in_progress());
    assert_abs_diff_eq!(rig.zoom(), 12.5, epsilon = 1e-9);
    assert!(!rig.input.handle(Input::DeltaCancel, rig.now), "nothing under way");

    // A touch takes the gesture over: the pinch joins it, and ends with it,
    // at the touch's speed.
    rig.pinch(2.0, 0.0);
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.now += 16.0;
    rig.pinch(2.0, 0.0);
    assert_abs_diff_eq!(rig.zoom(), 14.5, epsilon = 1e-9);
    assert!(!rig.delta_end(None));
    assert!(!rig.input.handle(Input::DeltaCancel, rig.now));
    rig.up(1, 300.0, 300.0);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 14.5, epsilon = 1e-9);
}

#[test]
fn cancelled_deltas_leave_a_pending_tap_to_confirm() {
    let mut rig = Rig::new();
    let position = p(200.0, 200.0);
    rig.down(1, PointerKind::Mouse, position.x, position.y);
    rig.up(1, position.x, position.y);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position }]);
    // A trackpad pinch starts inside the double-tap interval of 300 ms, and
    // the platform takes it away.
    rig.now += 50.0;
    rig.pinch(1.1, 0.0);
    assert!(rig.input.handle(Input::DeltaCancel, rig.now));
    rig.now += 250.0;
    rig.input.tick(rig.now);
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 1, position }]);
}

#[test]
fn a_fling_releases_the_deltas_under_way_at_its_speed() {
    use crate::map::CameraChangeSource::{Gesture, Momentum};
    // Scrolls at 10 px per 16 ms, 625 px/s, then the platform's fling at
    // 1000 px/s, as Android Auto sends them.
    let mut rig = Rig::new();
    let ground = rig.unproject(p(400.0, 300.0));
    for _ in 0..8 {
        rig.now += 16.0;
        rig.scroll(10.0);
    }
    assert!(rig.delta_end(Some(Fling { pan: p(1000.0, 0.0), ..Fling::default() })));
    assert!(!rig.input.is_active());
    rig.settle();
    assert_abs_diff_eq!(rig.project(ground).x - 480.0, glide(1000.0), epsilon = 0.01);
    // One gesture, then its glide.
    let seen: Vec<_> = std::mem::take(&mut rig.input.camera.changes).into_iter().map(|change| change.source).collect();
    assert!(seen[..seen.len() - 1].iter().all(|&s| s == Gesture), "{seen:?}");
    assert_eq!(seen.last(), Some(&Momentum));

    // Without a fling, the scrolls glide at their own speed.
    let mut rig = Rig::new();
    let ground = rig.unproject(p(400.0, 300.0));
    for _ in 0..8 {
        rig.now += 16.0;
        rig.scroll(10.0);
    }
    assert!(rig.delta_end(None));
    rig.settle();
    assert_abs_diff_eq!(rig.project(ground).x - 480.0, glide(625.0), epsilon = 0.01);
}

#[test]
fn a_fling_without_deltas_is_a_gesture_of_its_own() {
    let mut rig = Rig::new();
    rig.input.camera.ease_to(
        &CameraOptions { bearing: Some(45.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_millis(500)),
    );
    let ground = rig.unproject(p(200.0, 200.0));
    let fling = Fling { anchor: Some(p(200.0, 200.0)), pan: p(1000.0, 0.0), zoom: 2.0, ..Fling::default() };
    assert!(rig.delta_end(Some(fling)));
    assert!(rig.input.camera.is_gesture_in_progress(), "the gesture lasts through its glide");
    rig.settle();
    assert!(!rig.input.camera.is_gesture_in_progress());
    assert_eq!(rig.bearing(), 0.0, "the fling stopped the camera's animation");
    assert!(rig.zoom() > 12.2, "{}", rig.zoom());
    // The pan glides, and the zoom holds the fling's position.
    let moved = rig.project(ground);
    assert!(moved.x - 200.0 > glide(1000.0) - 1.0, "{moved:?}");

    // A fling of parts that are off, or with no speed, does nothing, and
    // nothing under way has nothing to end.
    let mut off = GestureOptions::default();
    off.axes.pan = false;
    let mut rig = Rig::with(&off);
    assert!(!rig.delta_end(Some(Fling { pan: p(1000.0, 0.0), ..Fling::default() })));
    assert!(!rig.delta_end(Some(Fling::default())));
    assert!(!rig.delta_end(None));
    assert!(!rig.input.camera.is_gesture_in_progress());
}

#[test]
fn discrete_deltas_finish_their_ease_after_they_end() {
    let mut rig = Rig::new();
    rig.send(key(p(0.0, 0.0), 30.0, 0.0));
    rig.frame();
    assert!(rig.delta_end(None));
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), 30.0, epsilon = 1e-9);
    assert!(!rig.input.camera.is_gesture_in_progress());
}

#[test]
fn a_discrete_delta_eases_around_its_position() {
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    let at = p(100.0, 100.0);
    let ground = rig.unproject(at);
    // A detent toward the user zooms in.
    rig.send(detents(at, -1.0));
    assert_eq!(rig.zoom(), zoom, "the delta eases from the next frame");
    let mut steps = Vec::new();
    let mut last = zoom;
    for _ in 0..13 {
        rig.frame();
        steps.push(rig.zoom() - last);
        last = rig.zoom();
        // Each step holds the anchor to within rounding, which adds up.
        let under = rig.project(ground);
        assert!(distance(under, at) < 1e-5, "{under:?}");
    }
    // 200 ms: at 13 frames of 16 ms it has arrived.
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0 / 3.0, epsilon = 1e-9);
    assert!(steps.iter().all(|&step| step >= 0.0), "{steps:?}");
    assert!(steps[0] < 1.0 / 6.0, "it eases in: {steps:?}");
    // Deltas are one gesture until 200 ms after their last input and ease.
    assert!(rig.input.camera.is_gesture_in_progress());
    rig.settle();
    assert!(!rig.input.camera.is_gesture_in_progress());
}

#[test]
fn a_discrete_delta_mid_ease_adds_up_without_slowing() {
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    let at = p(400.0, 300.0);
    rig.send(detents(at, -1.0));
    let mut last = zoom;
    let mut speed = 0.0;
    for _ in 0..6 {
        rig.frame();
        speed = rig.zoom() - last;
        last = rig.zoom();
    }
    // A second detent 96 ms in: the zoom keeps going at least as fast.
    rig.send(detents(at, -1.0));
    rig.frame();
    let after = rig.zoom() - last;
    assert!(after >= speed - 1e-9, "{after} after {speed}");
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom + 2.0 / 3.0, epsilon = 1e-9);
}

/// Spins the wheel at `at` faster than detents ease, 10 detents a frame for
/// a second (`direction` 1 zooms out), then turns back a detent; returns the
/// zoom it reached and the zoom once the detent back settles. Each detent
/// retargets the ease to the limit, which the zoom closes in on.
fn spin_into_a_limit_and_back(rig: &mut Rig, at: ScreenCoordinate, direction: f64) -> (f64, f64) {
    for _ in 0..60 {
        rig.send(detents(at, 10.0 * direction));
        rig.frame();
    }
    let limit = rig.zoom();
    rig.send(detents(at, -direction));
    rig.settle();
    (limit, rig.zoom())
}

#[test]
fn notches_past_a_zoom_limit_dont_hold_the_zoom_there() {
    let at = p(400.0, 300.0);
    for (zoom, direction) in [(2.0, 1.0), (20.0, -1.0)] {
        let mut rig = Rig::new();
        rig.input.camera.jump_to(&CameraOptions { zoom: Some(zoom), ..Default::default() });
        let (limit, back) = spin_into_a_limit_and_back(&mut rig, at, direction);
        let (min, max) = rig.input.camera.zoom_headroom();
        assert_abs_diff_eq!(limit, back + if direction > 0.0 { min } else { max }, epsilon = 1e-6);
        assert_abs_diff_eq!(back, limit + direction / 3.0, epsilon = 1e-6);
    }
}

#[test]
fn notches_on_the_globe_zoom_out_to_the_floor_at_the_center_latitude() {
    let mut rig = Rig::new();
    rig.input.camera.set_projection(ViewProjection::vertical_perspective());
    rig.input.camera.jump_to(&CameraOptions {
        center: Some(LatLng::new(60.0, 20.0).unwrap()),
        zoom: Some(1.0),
        ..Default::default()
    });
    let (limit, back) = spin_into_a_limit_and_back(&mut rig, p(400.0, 300.0), 1.0);
    // The floor at 60° is a level below the plain minimum.
    assert_abs_diff_eq!(limit, rig.input.camera.state().min_zoom() - 1.0, epsilon = 1e-6);
    assert!(limit < rig.input.camera.state().min_zoom() - 0.5, "{limit}");
    assert_abs_diff_eq!(back, limit + 1.0 / 3.0, epsilon = 1e-6);
}

#[test]
fn notches_zoom_out_to_the_floor_screen_bounds_set() {
    let mut rig = Rig::new();
    let bounds = LatLngBounds::hull(LatLng::new(52.3, 4.8).unwrap(), LatLng::new(52.4, 5.0).unwrap());
    let limits = CameraLimits {
        bounds: Some(bounds),
        constrain_mode: ConstrainMode::Screen,
        ..*rig.input.camera.state().limits()
    };
    rig.input.camera.set_limits(limits).unwrap();
    rig.input.camera.jump_to(&CameraOptions {
        center: Some(LatLng::new(52.35, 4.9).unwrap()),
        zoom: Some(14.0),
        ..Default::default()
    });
    let (limit, back) = spin_into_a_limit_and_back(&mut rig, p(400.0, 300.0), 1.0);
    // The bounds fill the 800 px width at about 11.46, far above the plain
    // minimum.
    let floor = rig.input.camera.state().domain().screen_floor().unwrap();
    assert_abs_diff_eq!(limit, floor, epsilon = 1e-6);
    assert!(limit > rig.input.camera.state().min_zoom() + 10.0, "{limit}");
    assert_abs_diff_eq!(back, limit + 1.0 / 3.0, epsilon = 1e-6);
}

#[test]
fn a_continuous_delta_moves_at_once_at_most_a_level_a_step() {
    let mut rig = Rig::new();
    let at = p(100.0, 100.0);
    let zoom = rig.zoom();
    rig.send(pixels(at, -30.0));
    assert_abs_diff_eq!(rig.zoom(), zoom + 0.1, epsilon = 1e-9);
    // One huge delta zooms at most a level.
    let zoom = rig.zoom();
    rig.send(pixels(at, -10_000.0));
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);
}

#[test]
fn continuous_and_discrete_deltas_mix() {
    // Each delta is what its host says, not classified by the first deltas
    // of a scroll.
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    for _ in 0..10 {
        rig.now += 16.0;
        rig.send(pixels(p(400.0, 300.0), -2.0));
    }
    assert_abs_diff_eq!(rig.zoom(), zoom + 20.0 / 300.0, epsilon = 1e-9);
    let zoom = rig.zoom();
    rig.send(detents(p(400.0, 300.0), -1.0));
    assert_eq!(rig.zoom(), zoom, "eased");
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0 / 3.0, epsilon = 1e-9);
}

#[test]
fn deltas_zoom_around_where_the_pointer_is_now() {
    let mut rig = Rig::new();
    rig.send(pixels(p(100.0, 100.0), -30.0));
    let at = p(600.0, 400.0);
    let ground = rig.unproject(at);
    rig.send(pixels(at, -30.0));
    let under = rig.project(ground);
    assert!(distance(under, at) < 1e-6, "{under:?}");
}

#[test]
fn a_delta_stops_the_cameras_animations() {
    let mut rig = Rig::new();
    rig.input.camera.ease_to(
        &CameraOptions { bearing: Some(45.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_millis(500)),
    );
    rig.send(detents(p(400.0, 300.0), 1.0));
    assert!(!rig.input.camera.in_transition());
    assert!(rig.input.camera.is_gesture_in_progress());
}

#[test]
fn discrete_deltas_pan_turn_and_tilt() {
    let mut rig = Rig::new();
    rig.send(key(p(0.0, 0.0), 15.0, 10.0));
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), 15.0, epsilon = 1e-9);
    assert_abs_diff_eq!(rig.pitch(), 10.0, epsilon = 1e-9);
    let ground = rig.unproject(p(400.0, 300.0));
    rig.send(key(p(100.0, 0.0), 0.0, 0.0));
    rig.settle();
    let moved = rig.project(ground);
    assert!(distance(moved, p(500.0, 300.0)) < 1e-6, "{moved:?}");
}

#[test]
fn input_interrupts_animations() {
    let mut rig = Rig::new();
    rig.input.camera.ease_to(
        &CameraOptions { zoom: Some(4.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_millis(500)),
    );
    rig.frame();
    rig.down(1, PointerKind::Mouse, 10.0, 10.0);
    assert!(!rig.input.camera.in_transition());

    // Or only the recognizer's own.
    let mut rig = Rig::with(&GestureOptions { interrupt_animations: false, ..GestureOptions::default() });
    rig.input.camera.ease_to(
        &CameraOptions { zoom: Some(4.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_millis(500)),
    );
    rig.frame();
    rig.down(1, PointerKind::Mouse, 10.0, 10.0);
    assert!(rig.input.camera.in_transition());
}

#[test]
fn a_cancelled_pointer_stops_the_gesture_and_the_cameras_animations() {
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Mouse, 400.0, 300.0);
    rig.now += 16.0;
    rig.to(1, 450.0, 300.0);
    // An animation the app starts mid-gesture.
    rig.input.camera.ease_to(
        &CameraOptions { bearing: Some(45.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_millis(500)),
    );
    rig.send(Input::PointerCancel { id: 1 });
    assert!(!rig.input.camera.is_gesture_in_progress());
    assert!(!rig.input.camera.in_transition(), "no glide, and the animation stopped");
}

#[test]
fn a_delta_during_a_drag_leaves_the_drag_going() {
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    rig.down(1, PointerKind::Mouse, 400.0, 300.0);
    for i in 1..=4 {
        rig.now += 16.0;
        rig.to(1, 400.0 + 10.0 * f64::from(i), 300.0);
    }
    // A key mid-drag eases its delta within the drag's gesture.
    rig.send(zoom_delta(p(400.0, 300.0), true, 1.0));
    assert!(rig.input.camera.is_gesture_in_progress());
    for i in 5..=8 {
        rig.now += 16.0;
        rig.to(1, 400.0 + 10.0 * f64::from(i), 300.0);
        rig.frame();
    }
    assert!(rig.input.camera.is_gesture_in_progress());
    // The release still glides, and the gesture lasts until it ends.
    rig.up(1, 480.0, 300.0);
    assert!(rig.input.camera.in_transition());
    assert!(rig.input.camera.is_gesture_in_progress());
    rig.settle();
    assert!(!rig.input.camera.is_gesture_in_progress());
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);
}

#[test]
fn a_command_through_the_recognizer_stops_its_eases() {
    let mut rig = Rig::new();
    rig.send(key(p(0.0, 0.0), 30.0, 0.0));
    rig.frame();
    let north = CameraUpdate {
        mode: CameraUpdateMode::Ease,
        camera: CameraOptions { bearing: Some(0.0), ..Default::default() },
        animation: AnimationOptions::new(Duration::from_millis(100)),
        phase: GesturePhase::None,
    };
    rig.input.step_to(&north);
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), 0.0, epsilon = 1e-9);
}

/// The notches reported since the last call: the axis, the value, the kind, and
/// whether they fired during active input or post-release momentum.
fn notch_events(rig: &mut Rig) -> Vec<(Axis, f64, u32, NotchSource)> {
    rig.input.camera.notches.drain(..).map(|n| (n.axis, n.value, n.kind, n.source)).collect()
}

/// Twists two fingers `degrees` counterclockwise around (400, 300), a frame
/// per move, holds still, and lifts them.
fn twist(rig: &mut Rig, degrees: f64) {
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    for i in 1..=10 {
        let angle = -(f64::from(i) / 10.0 * degrees).to_radians();
        let (dx, dy) = (angle.cos() * 100.0, angle.sin() * 100.0);
        rig.now += 16.0;
        rig.to(1, 400.0 - dx, 300.0 - dy);
        rig.to(2, 400.0 + dx, 300.0 + dy);
        rig.frame();
    }
    rig.now += 300.0;
    rig.up(1, 0.0, 0.0);
    rig.up(2, 0.0, 0.0);
}

#[test]
fn a_twist_and_its_snap_report_the_notches_they_reach() {
    // The twist starts at north, which is silent, turns away, and the snap
    // settles back on it with `Momentum` source.
    let mut rig = Rig::new();
    twist(&mut rig, 19.5);
    assert_eq!(notch_events(&mut rig), []);
    rig.settle();
    assert_eq!(notch_events(&mut rig), [(Axis::Bearing, 0.0, 0, NotchSource::Momentum)]);

    // A twist across north reports it as `Active` while fingers are down.
    let mut rig = Rig::new();
    rig.input.camera.jump_to(&CameraOptions { bearing: Some(-10.0), ..Default::default() });
    rig.input
        .camera
        .set_notches(CameraNotches {
            bearing: vec![Notch { spacing: 90.0, offset: 0.0, kind: 3 }],
            ..CameraNotches::NONE
        })
        .unwrap();
    twist(&mut rig, 40.0);
    assert_eq!(notch_events(&mut rig), [(Axis::Bearing, 0.0, 3, NotchSource::Active)]);
    rig.settle();
    assert_eq!(notch_events(&mut rig), []);
}

#[test]
fn notch_cooldown_uses_the_maps_clock_even_between_ticks() {
    let mut rig = Rig::new();
    rig.input.camera.detents(CameraDetents::NONE);
    rig.input.camera.jump_to(&CameraOptions { bearing: Some(-5.0), ..Default::default() });
    rig.pinch(1.0, -10.0);
    assert_eq!(notch_events(&mut rig), [(Axis::Bearing, 0.0, 0, NotchSource::Active)]);
    rig.now += 100.0;
    rig.pinch(1.0, 10.0);
    assert_eq!(notch_events(&mut rig), []);
    rig.input.camera.frame_clock().hold(Some(rig.time + Duration::from_millis(50)));
    rig.pinch(1.0, -10.0);
    assert_eq!(notch_events(&mut rig), [(Axis::Bearing, 0.0, 0, NotchSource::Active)]);
}

#[test]
fn editing_notches_preserves_the_cooldown_on_each_axis() {
    let mut rig = Rig::new();
    rig.input.camera.detents(CameraDetents::NONE);
    rig.input.camera.jump_to(&CameraOptions { bearing: Some(-5.0), ..Default::default() });
    rig.pinch(1.0, -10.0);
    assert_eq!(notch_events(&mut rig), [(Axis::Bearing, 0.0, 0, NotchSource::Active)]);
    rig.input
        .camera
        .set_notches(CameraNotches {
            zoom: vec![Notch { spacing: 1.0, offset: 0.5, kind: 7 }],
            ..CameraNotches::default()
        })
        .unwrap();
    rig.input.camera.frame_clock().hold(Some(rig.time + Duration::from_millis(49)));
    rig.pinch(2.0, 10.0);
    assert_eq!(notch_events(&mut rig), [(Axis::Zoom, 12.5, 7, NotchSource::Active)]);
    rig.input
        .camera
        .set_notches(CameraNotches {
            zoom: vec![Notch { spacing: 1.0, offset: 0.5, kind: 8 }],
            ..CameraNotches::default()
        })
        .unwrap();
    rig.input.camera.frame_clock().hold(Some(rig.time + Duration::from_millis(50)));
    rig.pinch(0.5, -10.0);
    assert_eq!(notch_events(&mut rig), [(Axis::Bearing, 0.0, 0, NotchSource::Active)]);
}

#[test]
fn a_notch_crossed_on_the_final_move_before_lift_is_active() {
    let mut rig = Rig::new();
    rig.input.camera.set_momentum(&CameraMomentum { bearing: None, ..CameraMomentum::DEFAULT }).unwrap();
    rig.input.camera.detents(CameraDetents::NONE);
    rig.input.camera.jump_to(&CameraOptions { bearing: Some(-5.0), ..Default::default() });

    // Move across 0° and lift immediately without an intervening frame tick.
    rig.down_action(1, PointerKind::Mouse, 200.0, 200.0, DragAction::Rotate, PointerFlags::default());
    rig.now += 16.0;
    rig.to(1, 220.0, 200.0);
    rig.now += 16.0;
    rig.up(1, 220.0, 200.0);
    assert_eq!(notch_events(&mut rig), [(Axis::Bearing, 0.0, 0, NotchSource::Active)]);
    rig.settle();
    assert_eq!(notch_events(&mut rig), []);
}

#[rstest::rstest]
#[case::from_rest(false)]
#[case::carrying_a_glide(true)]
fn release_inside_detent_scales_inferred_velocity_before_min_speed(#[case] carrying: bool) {
    // Rotate into the ±12° north detent at ~80°/s raw speed (above 60°/s
    // min_speed): inside the well, detent gain halves the velocity to ~40°/s,
    // dropping the glide below `min_speed`.
    let mut rig = Rig::new();
    rig.input
        .camera
        .detents(CameraDetents { bearing: Detent { snap_tolerance: 0.0, ..Detent::BEARING }, ..CameraDetents::NONE });
    rig.input.camera.jump_to(&CameraOptions { bearing: Some(-14.0), ..Default::default() });
    if carrying {
        assert!(rig.delta_end(Some(Fling { bearing: 100.0, ..Fling::default() })));
        rig.frame();
        assert!(rig.input.camera.in_transition());
    }
    for _ in 0..13 {
        rig.now += 16.0;
        rig.send(Input::Delta {
            anchor: None,
            discrete: false,
            pan: p(0.0, 0.0),
            zoom: 0.0,
            bearing: 1.28,
            pitch: 0.0,
        });
    }
    assert!(rig.delta_end(None));
    let bearing = rig.bearing();
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), bearing, epsilon = 1e-9);
}

#[test]
fn idle_deltas_overscrolled_past_elastic_limit_report_momentum_notch_on_rebound() {
    let mut rig = Rig::new();
    rig.input
        .camera
        .set_notches(CameraNotches { zoom: vec![Notch { spacing: 1.0, offset: 0.0, kind: 9 }], ..CameraNotches::NONE })
        .unwrap();
    let mut limits = *rig.input.camera().transform.state().limits();
    limits.max_zoom = 12.0;
    limits.elasticity = CameraElasticity::DEFAULT;
    rig.input.camera_mut().transform.set_limits(limits).unwrap();
    rig.input.camera_mut().transform.jump_to(&CameraOptions { zoom: Some(12.0), ..Default::default() });

    // Overscroll past max_zoom = 12.0 with continuous deltas, then let the
    // delta gesture idle (`end_phase(None)`) so the elastic spring rebounds
    // back to the 12.0 notch.
    for _ in 0..8 {
        rig.now += 16.0;
        rig.send(Input::Delta {
            anchor: None,
            discrete: false,
            pan: p(0.0, 0.0),
            zoom: 0.25,
            bearing: 0.0,
            pitch: 0.0,
        });
        rig.frame();
    }
    assert!(rig.zoom() > 12.2, "expected elastic overscroll past 12.0, got {}", rig.zoom());
    let _ = notch_events(&mut rig);
    // Let the deltas idle and the elastic rebound settle.
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 12.0, epsilon = 0.02);
    assert!(
        notch_events(&mut rig).contains(&(Axis::Zoom, 12.0, 9, NotchSource::Momentum)),
        "elastic rebound after idle deltas should report Momentum notch at 12.0"
    );
}

#[test]
fn bearing_detent_slows_continuous_rotation_near_north_but_not_discrete_deltas() {
    // Continuous delta crossing north feels resistance proportional to strength.
    let bearing_after = |detent: Detent| {
        let mut rig = Rig::new();
        rig.input.camera.set_momentum(&CameraMomentum { bearing: None, ..CameraMomentum::DEFAULT }).unwrap();
        rig.input
            .camera
            .detents(CameraDetents { bearing: Detent { snap_tolerance: 0.0, ..detent }, ..CameraDetents::NONE });
        rig.input.camera.jump_to(&CameraOptions { bearing: Some(-6.0), ..Default::default() });
        for _ in 0..12 {
            rig.now += 16.0;
            rig.send(Input::Delta {
                anchor: None,
                discrete: false,
                pan: p(0.0, 0.0),
                zoom: 0.0,
                bearing: 1.0,
                pitch: 0.0,
            });
        }
        rig.bearing()
    };

    let free = bearing_after(Detent::DISABLED);
    let gentle = bearing_after(Detent::BEARING);
    let full = bearing_after(Detent { strength: 1.0, ..Detent::BEARING });
    assert_abs_diff_eq!(free, 6.0, epsilon = 1e-6);
    assert!(gentle > 0.0 && gentle < free, "gentle={gentle}, free={free}");
    assert!(full > -1.0 && full < gentle, "full={full}, gentle={gentle}");

    // Discrete deltas (e.g. keyboard rotation) bypass the detent completely.
    let mut rig = Rig::new();
    rig.send(Input::Delta { anchor: None, discrete: true, pan: p(0.0, 0.0), zoom: 0.0, bearing: 15.0, pitch: 0.0 });
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), 15.0, epsilon = 1e-6);
}

#[test]
fn a_delta_reports_zoom_notches() {
    let mut rig = Rig::new();
    rig.input
        .camera
        .set_notches(CameraNotches { zoom: vec![Notch { spacing: 1.0, offset: 0.0, kind: 7 }], ..CameraNotches::NONE })
        .unwrap();
    for _ in 0..4 {
        rig.send(pixels(p(400.0, 300.0), -90.0));
        rig.frame();
    }
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 13.2, epsilon = 1e-9);
    assert_eq!(notch_events(&mut rig), [(Axis::Zoom, 13.0, 7, NotchSource::Active)]);
}

#[test]
fn a_pan_reports_no_notches_on_the_zoom_it_carries_along() {
    // A pan on the globe changes the zoom with the center's latitude, to keep
    // the planet's size: here across a whole level, during the drag.
    let mut rig = globe_rig(0.0, 2.5, 0.0);
    rig.input
        .camera
        .set_notches(CameraNotches { zoom: vec![Notch { spacing: 1.0, offset: 0.0, kind: 7 }], ..CameraNotches::NONE })
        .unwrap();
    let path = line(p(400.0, 100.0), p(400.0, 500.0), 8.0);
    rig.down(1, PointerKind::Mouse, path[0].x, path[0].y);
    for at in &path[1..] {
        rig.now += 16.0;
        rig.to(1, at.x, at.y);
        rig.frame();
    }
    assert!(rig.zoom() < 1.9, "the pan carried the zoom to {}", rig.zoom());
    rig.up(1, 400.0, 500.0);
    rig.settle();
    assert_eq!(notch_events(&mut rig), []);
}

#[test]
fn a_zoom_glide_reports_momentum_while_a_discrete_pitch_step_resumes() {
    let mut rig = Rig::new();
    rig.input
        .camera
        .set_notches(CameraNotches {
            zoom: vec![Notch { spacing: 1.0, offset: 0.0, kind: 7 }],
            pitch: vec![Notch { spacing: 90.0, offset: 5.0, kind: 8 }],
            ..CameraNotches::NONE
        })
        .unwrap();
    rig.input.camera.jump_to(&CameraOptions { zoom: Some(11.8), ..Default::default() });
    rig.send(key(p(0.0, 0.0), 0.0, 10.0));
    rig.send(zoom_delta(p(400.0, 300.0), false, 0.1));
    assert!(rig.delta_end(Some(Fling { zoom: 2.0, ..Fling::default() })));
    rig.frame();
    assert!(rig.pitch() > 0.0 && rig.zoom() < 12.0);
    rig.settle();
    let events = notch_events(&mut rig);
    assert!(events.contains(&(Axis::Pitch, 5.0, 8, NotchSource::Active)), "{events:?}");
    assert!(events.contains(&(Axis::Zoom, 12.0, 7, NotchSource::Momentum)), "{events:?}");
}

#[test]
fn a_fling_and_a_command_in_a_gesture_report_the_notches_they_reach() {
    let notches = CameraNotches { zoom: vec![Notch { spacing: 1.0, offset: 0.0, kind: 7 }], ..CameraNotches::NONE };

    // A fling the platform measured moves the zoom in its glide alone.
    let mut rig = Rig::new();
    rig.input.camera.set_notches(notches.clone()).unwrap();
    rig.input.camera.jump_to(&CameraOptions { zoom: Some(11.9), ..Default::default() });
    assert!(rig.delta_end(Some(Fling { zoom: 2.0, ..Fling::default() })));
    rig.settle();
    assert!(rig.zoom() > 12.1, "{}", rig.zoom());
    assert_eq!(notch_events(&mut rig), [(Axis::Zoom, 12.0, 7, NotchSource::Momentum)]);

    // A host's command under a press is an update of the press's gesture.
    let mut rig = Rig::new();
    rig.input.camera.set_notches(notches).unwrap();
    rig.down(1, PointerKind::Mouse, 400.0, 300.0);
    rig.input.step_to(&CameraUpdate {
        mode: CameraUpdateMode::Jump,
        camera: CameraOptions { zoom: Some(13.5), ..Default::default() },
        animation: AnimationOptions::default(),
        phase: GesturePhase::None,
    });
    rig.frame();
    assert_eq!(notch_events(&mut rig), [(Axis::Zoom, 13.0, 7, NotchSource::Active)]);
}

#[test]
fn commands_after_a_gesture_report_no_notches() {
    let mut rig = Rig::new();
    rig.input.camera.jump_to(&CameraOptions { bearing: Some(25.0), ..Default::default() });

    // Once a gesture's snap ends, so do its notches: a command that turns
    // back across north reports nothing.
    twist(&mut rig, 3.0);
    rig.settle();
    rig.input.camera.ease_to(
        &CameraOptions { bearing: Some(-20.0), ..Default::default() },
        &AnimationOptions::new(Duration::from_millis(200)),
    );
    rig.settle();
    assert_eq!(notch_events(&mut rig), []);
}

#[rstest]
#[case::tap_drag_rate(
    |options: &mut GestureOptions| options.gestures.tap_drag.zoom_per_px = f64::NAN,
    InvalidGestureOptions::Rate
)]
#[case::max_step_zoom(
    |options: &mut GestureOptions| options.gestures.deltas.max_step_zoom = 0.0,
    InvalidGestureOptions::MaxStepZoom
)]
#[case::touch_slop(
    |options: &mut GestureOptions| options.metrics.touch_slop = -1.0,
    InvalidGestureOptions::Metric("touch_slop")
)]
#[case::long_press(
    |options: &mut GestureOptions| options.metrics.long_press = Duration::ZERO,
    InvalidGestureOptions::LongPress
)]
fn options_out_of_range_are_rejected(#[case] change: fn(&mut GestureOptions), #[case] error: InvalidGestureOptions) {
    let mut rig = Rig::new();
    let mut options = GestureOptions::default();
    change(&mut options);
    assert_eq!(rig.input.set_options(options), Err(error));
    assert_eq!(rig.input.options(), &GestureOptions::default());
}

#[test]
fn the_next_tick_is_every_frame_only_while_something_moves() {
    let mut rig = Rig::new();
    assert_eq!(rig.input.next_tick(), None);
    // A press held still waits for the long press; a drag waits for input.
    rig.down(1, PointerKind::Mouse, 200.0, 200.0);
    assert_eq!(rig.input.next_tick(), Some(NextTick::At(rig.now + 500.0)));
    rig.now += 16.0;
    rig.to(1, 250.0, 200.0);
    assert_eq!(rig.input.next_tick(), None);
    rig.now += 300.0;
    rig.up(1, 250.0, 200.0);
    rig.settle();
    assert_eq!(rig.input.next_tick(), None);

    // A continuous delta asks only for its idle end.
    let mut rig = Rig::new();
    rig.send(pixels(p(400.0, 300.0), -30.0));
    assert_eq!(rig.input.next_tick(), Some(NextTick::At(rig.now + 200.0)));
    // A discrete one asks for frames while it eases.
    rig.send(detents(p(400.0, 300.0), -1.0));
    assert_eq!(rig.input.next_tick(), Some(NextTick::Frame));
}

#[test]
fn camera_center_anchors_hold_the_camera_center_across_gestures_and_deltas() {
    let mut options = GestureOptions::default();
    options.gestures.pinch.pan = false;
    options.gestures.pinch.zoom_anchor = GestureAnchor::CameraCenter;
    options.gestures.pinch.rotate_anchor = GestureAnchor::CameraCenter;
    options.gestures.double_tap.anchor = GestureAnchor::CameraCenter;
    let mut rig = Rig::with(&options);
    let padding = crate::geo::EdgeInsets { top: 0.0, left: 0.0, bottom: 200.0, right: 0.0 };
    rig.input.camera.set_padding(&padding, crate::camera::PaddingKeep::Center);
    let focus = crate::geo::Focus::new(0.75, 0.25);
    rig.input.camera.jump_to(&CameraOptions { focus: Some(focus), ..Default::default() });
    // The bottom padding leaves 800x400 of the 800x600 view, whose point
    // three quarters across and a quarter down is (600, 100).
    let camera_center = p(600.0, 100.0);
    let ground = rig.unproject(camera_center);

    // Delta with anchor: None holds the camera's center.
    rig.send(Input::Delta { anchor: None, discrete: false, pan: p(0.0, 0.0), zoom: 1.0, bearing: 30.0, pitch: 0.0 });
    assert!(distance(rig.project(ground), camera_center) < 1e-5, "{:?}", rig.project(ground));

    // Off-center pinch with CameraCenter anchors holds the camera's center.
    rig.down(1, PointerKind::Touch, 100.0, 400.0);
    rig.down(2, PointerKind::Touch, 300.0, 400.0);
    for i in 1..=10 {
        let half = 100.0 + 10.0 * f64::from(i);
        let a = f64::from(i) * 0.05;
        rig.now += 16.0;
        rig.to(1, 200.0 - half * a.cos(), 400.0 - half * a.sin());
        rig.to(2, 200.0 + half * a.cos(), 400.0 + half * a.sin());
    }
    rig.now += 300.0;
    rig.up(1, 100.0, 400.0);
    rig.up(2, 300.0, 400.0);
    rig.settle();
    assert!(distance(rig.project(ground), camera_center) < 1e-4, "{:?}", rig.project(ground));

    // Off-center double tap with CameraCenter anchor holds the camera's center.
    rig.now += 1000.0;
    rig.down(1, PointerKind::Touch, 100.0, 500.0);
    rig.up(1, 100.0, 500.0);
    rig.now += 150.0;
    rig.down(1, PointerKind::Touch, 100.0, 500.0);
    rig.up(1, 100.0, 500.0);
    rig.settle();
    assert!(distance(rig.project(ground), camera_center) < 1e-4, "{:?}", rig.project(ground));
}

#[test]
fn mixed_anchor_pinch_without_pan_applies_focal_before_center() {
    let mut options = GestureOptions::default();
    options.gestures.pinch.pan = false;
    options.gestures.pinch.zoom_anchor = GestureAnchor::CameraCenter;
    options.gestures.pinch.rotate_anchor = GestureAnchor::FocalPoint;
    let mut rig = Rig::with(&options);

    rig.input.camera.detents(CameraDetents::NONE);
    // Off-center pinch centered at (200, 400) while camera center is (400, 300).
    let focal = p(200.0, 400.0);
    rig.down(1, PointerKind::Touch, 100.0, 400.0);
    rig.down(2, PointerKind::Touch, 300.0, 400.0);
    // Arm both zoom and rotation, then measure one clean combined step.
    for i in 1..=6 {
        let half = 100.0 + 15.0 * f64::from(i);
        let a = f64::from(i) * 0.1;
        rig.now += 16.0;
        rig.to(1, focal.x - half * a.cos(), focal.y - half * a.sin());
        rig.to(2, focal.x + half * a.cos(), focal.y + half * a.sin());
    }
    let before = rig.input.camera.camera();
    let half0 = 100.0 + 15.0 * 6.0;
    let a0: f64 = 6.0 * 0.1;
    let p1 = DVec2::new(focal.x - half0 * a0.cos(), focal.y - half0 * a0.sin());
    let p2 = DVec2::new(focal.x + half0 * a0.cos(), focal.y + half0 * a0.sin());
    let half1 = 100.0 + 15.0 * 7.0;
    let a1: f64 = 7.0 * 0.1;
    let p1_next = DVec2::new(focal.x - half1 * a1.cos(), focal.y - half1 * a1.sin());
    let mid1 = (p1_next + p2) * 0.5;
    let v0 = p2 - p1;
    let v1 = p2 - p1_next;
    let scale = v1.length() / v0.length();
    let bearing = -(v0.x * v1.y - v0.y * v1.x).atan2(v0.dot(v1)).to_degrees();

    // Expected: focal rotation runs before center zoom.
    let mut expected = Rig::with(&options);
    expected.input.camera.detents(CameraDetents::NONE);
    expected.input.camera.jump_to(&before);
    expected.input.camera.apply_camera_delta(&CameraDelta {
        bearing: Some(bearing),
        anchor: Some(to_screen(mid1)),
        phase: GesturePhase::Update,
        ..CameraDelta::default()
    });
    expected.input.camera.apply_camera_delta(&CameraDelta {
        scale: Some(scale),
        anchor: None,
        phase: GesturePhase::Update,
        ..CameraDelta::default()
    });

    rig.now += 16.0;
    rig.to(1, p1_next.x, p1_next.y);

    let actual_center = rig.input.camera.camera().center.unwrap();
    let expected_center = expected.input.camera.camera().center.unwrap();
    assert_abs_diff_eq!(actual_center.latitude(), expected_center.latitude(), epsilon = 1e-12);
    assert_abs_diff_eq!(actual_center.longitude(), expected_center.longitude(), epsilon = 1e-12);
}

#[test]
fn a_pan_delta_with_an_anchor_does_not_reanchor_an_in_flight_center_zoom_ease() {
    let mut rig = Rig::new();
    let padding = crate::geo::EdgeInsets { top: 0.0, left: 0.0, bottom: 200.0, right: 0.0 };
    rig.input.camera.set_padding(&padding, crate::camera::PaddingKeep::Center);
    let camera_center = p(400.0, 200.0);
    let ground = rig.unproject(camera_center);

    rig.send(Input::Delta { anchor: None, discrete: true, pan: p(0.0, 0.0), zoom: 1.0, bearing: 0.0, pitch: 0.0 });
    rig.frame();
    // Pan-only delta with an off-center cursor anchor must not reanchor the zoom ease.
    rig.send(Input::Delta {
        anchor: Some(p(50.0, 550.0)),
        discrete: false,
        pan: p(20.0, 0.0),
        zoom: 0.0,
        bearing: 0.0,
        pitch: 0.0,
    });
    // Track where the ground moved to after the 20 px pan, then verify the
    // remaining zoom ease holds the camera's center (not (50, 550)).
    let panned_center_ground = rig.unproject(camera_center);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 13.0, epsilon = 1e-6);
    assert!(
        distance(rig.project(panned_center_ground), camera_center) < 1e-4,
        "{:?}",
        rig.project(panned_center_ground)
    );
    assert!(distance(rig.project(ground), camera_center) > 10.0);
}

#[test]
fn non_interrupting_gestures_still_carry_their_own_caught_pan_glide() {
    let options = GestureOptions { interrupt_animations: false, ..Default::default() };

    let mut baseline = Rig::with(&options);
    let alone = baseline.fling(300.0, 10.0);

    let mut rig = Rig::with(&options);
    // Start an app-owned zoom ease with a distinct transition ID.
    rig.input.camera.ease_to(
        &CameraOptions { zoom: Some(14.0), ..Default::default() },
        &AnimationOptions { duration: Some(Duration::from_secs(2)), transition_id: Some(77), ..Default::default() },
    );
    // Flick, glide for 96 ms, then flick again in the same direction.
    rig.down(1, PointerKind::Touch, 100.0, 300.0);
    for step in 1..=6 {
        rig.now += 16.0;
        rig.to(1, 100.0 + f64::from(step) * 10.0, 300.0);
    }
    rig.up(1, 160.0, 300.0);
    for _ in 0..6 {
        rig.frame();
    }
    let carried = rig.fling(300.0, 10.0);
    assert!(carried > alone + 50.0, "expected caught-glide carry ({carried}) > single fling ({alone})");
    // The app's zoom ease survived both gestures and finished at 14.0.
    assert_abs_diff_eq!(rig.zoom(), 14.0, epsilon = 1e-4);
}

#[test]
fn disabling_an_axis_mid_gesture_prevents_snap_and_zeros_its_release() {
    let mut rig = Rig::new();
    rig.input.camera.detents(CameraDetents::NONE);
    // Rotate drag past pointer slop (3 px) to ~4° (inside the 7° north snap
    // tolerance), moving fast enough to have nonzero bearing velocity on lift.
    rig.send(Input::PointerDown {
        id: 1,
        kind: PointerKind::Mouse,
        position: p(400.0, 300.0),
        drag_action: DragAction::Rotate,
        flags: PointerFlags::default(),
    });
    rig.now += 16.0;
    rig.to(1, 408.0, 300.0);
    let bearing_before_lift = rig.bearing();
    assert!(bearing_before_lift.abs() > 1.0 && bearing_before_lift.abs() < 7.0, "{bearing_before_lift}");

    // Disable bearing before lift.
    let mut options = rig.input.options().clone();
    options.axes.bearing = false;
    rig.input.set_options(options).unwrap();

    rig.now += 16.0;
    rig.up(1, 408.0, 300.0);
    let release = rig.input.camera.released.expect("release recorded on lift");
    assert!(!release.axes.bearing);
    assert_eq!(release.bearing, 0.0);
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), bearing_before_lift, epsilon = 1e-6);
}

#[test]
fn non_interrupting_begin_cancels_spring_started_by_own_cancel() {
    let options = GestureOptions { interrupt_animations: false, ..Default::default() };
    let mut rig = Rig::with(&options);
    let mut limits = *rig.input.camera.state().limits();
    limits.max_zoom = 12.0;
    rig.input.camera.set_limits(limits).unwrap();
    rig.input.camera.jump_to(&CameraOptions { zoom: Some(12.0), ..Default::default() });

    // Overscroll zoom past max_zoom, then cancel the gesture to start a return spring.
    rig.send(Input::Delta { anchor: None, discrete: false, pan: p(0.0, 0.0), zoom: 1.0, bearing: 0.0, pitch: 0.0 });
    assert!(rig.zoom() > 12.1);
    rig.send(Input::DeltaCancel);
    assert!(rig.input.camera.in_transition());
    rig.frame();

    // Starting a new gesture before the spring finishes must cancel the
    // recognizer's own cancel-generated return spring.
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.now += 16.0;
    rig.to(1, 220.0, 200.0);
    let held_zoom = rig.zoom();
    assert!(!rig.input.camera.in_transition());
    rig.frame();
    assert_abs_diff_eq!(rig.zoom(), held_zoom, epsilon = 1e-9);
}
