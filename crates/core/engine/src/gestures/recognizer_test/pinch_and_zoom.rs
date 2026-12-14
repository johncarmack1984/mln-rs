use super::*;

#[test]
fn pinching_zooms_and_twisting_rotates_around_the_fingers() {
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    let ground = rig.unproject(p(400.0, 300.0));
    // Spread to twice the distance and turn a quarter clockwise.
    for i in 1..=20 {
        let t = f64::from(i) / 20.0;
        let half = 100.0 * (1.0 + t);
        let angle = t * std::f64::consts::FRAC_PI_2;
        let (dx, dy) = (angle.cos() * half, angle.sin() * half);
        rig.now += 16.0;
        rig.to(1, 400.0 - dx, 300.0 - dy);
        rig.to(2, 400.0 + dx, 300.0 + dy);
        rig.frame();
    }
    // The first 0.1 levels of spread only arm the zoom.
    assert_abs_diff_eq!(rig.zoom(), zoom + 0.93, epsilon = 0.02);
    // Clockwise fingers turn the map clockwise: the bearing decreases, by
    // all but the 14 degrees (25 px of arc) that arm the rotation and the 4°
    // absorbed leaving the default ±12°/0.5 displayed north detent.
    assert_abs_diff_eq!(rig.bearing(), -72.5, epsilon = 1.0);
    let under = rig.project(ground);
    assert!(distance(under, p(400.0, 300.0)) < 1.0, "{under:?}");
}

#[test]
fn platform_pinches_zoom_turn_and_glide_when_they_end() {
    let mut rig = Rig::new();
    let ground = rig.unproject(p(200.0, 200.0));
    for _ in 0..10 {
        rig.now += 16.0;
        rig.pinch(2f64.powf(0.05), -2.0);
    }
    assert!(rig.input.is_active() && rig.input.camera.is_gesture_in_progress());
    // Half a level in, and 20° counterclockwise minus the 4° absorbed leaving
    // the default displayed ±12°/0.5 north detent.
    assert_abs_diff_eq!(rig.zoom(), 12.5, epsilon = 1e-9);
    assert_abs_diff_eq!(rig.bearing(), 16.0, epsilon = 1e-9);
    let under = rig.project(ground);
    assert!(distance(under, p(200.0, 200.0)) < 1e-5, "{under:?}");
    assert!(rig.delta_end(None));
    assert!(!rig.input.is_active());
    assert!(rig.input.camera.is_gesture_in_progress(), "the gesture lasts through its glide");
    rig.settle();
    // 0.05 levels and 2 degrees per 16 ms glide on, as touch pinches do.
    assert!(rig.zoom() > 12.7, "{}", rig.zoom());
    assert!(rig.bearing() > 25.0, "{}", rig.bearing());
    assert!(!rig.input.camera.is_gesture_in_progress());
    let under = rig.project(ground);
    assert!(distance(under, p(200.0, 200.0)) < 1e-3, "the glide holds the center: {under:?}");
}

#[test]
fn a_platform_pinch_held_still_before_it_ends_doesnt_glide() {
    let mut rig = Rig::new();
    for _ in 0..10 {
        rig.now += 16.0;
        rig.pinch(2f64.powf(0.05), 1.5);
    }
    rig.now += 100.0;
    assert!(rig.delta_end(None));
    let (zoom, bearing) = (rig.zoom(), rig.bearing());
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom, epsilon = 1e-9);
    // Only the bearing snap could move it, and ~-11 degrees is past its 7.
    assert_abs_diff_eq!(rig.bearing(), bearing, epsilon = 1e-9);
}

#[test]
fn two_fingers_moving_up_together_tilt() {
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Touch, 300.0, 400.0);
    rig.down(2, PointerKind::Touch, 500.0, 400.0);
    for i in 1..=10 {
        rig.now += 16.0;
        let y = 400.0 - 10.0 * f64::from(i);
        rig.to(1, 300.0, y);
        rig.to(2, 500.0, y);
    }
    assert!(rig.pitch() > 40.0, "{}", rig.pitch());
    assert_abs_diff_eq!(rig.zoom(), 12.0, epsilon = 1e-9);
}

#[test]
fn a_negative_tap_drag_zoom_zooms_in_as_the_drag_moves_up() {
    let mut options = GestureOptions::default();
    options.gestures.tap_drag.zoom_per_px = -1.0 / 128.0;
    let mut rig = Rig::with(&options);
    let zoom = rig.zoom();
    tap_drag(&mut rig, 300.0, 300.0, -128.0, false);
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);
    tap_drag(&mut rig, 300.0, 300.0, 256.0, false);
    assert_abs_diff_eq!(rig.zoom(), zoom - 1.0, epsilon = 1e-9);
}

#[test]
fn a_tap_drag_anchored_on_its_press_holds_the_ground_there() {
    let mut options = GestureOptions::default();
    options.gestures.tap_drag.anchor = GestureAnchor::FocalPoint;
    let mut rig = Rig::with(&options);
    let zoom = rig.zoom();
    rig.input.camera.detents(CameraDetents::NONE);
    let press = p(200.0, 200.0);
    let ground = rig.unproject(press);
    tap_drag(&mut rig, press.x, press.y, 128.0, true);
    assert!(rig.zoom() > zoom + 1.0, "{}", rig.zoom());
    let under = rig.project(ground);
    assert!(distance(under, press) < 1e-6, "{under:?}");
}

#[test]
fn rotate_and_pitch_turn_their_gestures_off() {
    let mut off = GestureOptions::default();
    off.axes.bearing = false;
    off.axes.pitch = false;

    // A rotate drag neither turns nor pitches.
    let mut rig = Rig::with(&off);
    rig.down_with(1, PointerKind::Mouse, 400.0, 300.0, ROTATE);
    for i in 1..=10 {
        rig.now += 16.0;
        rig.to(1, 400.0 + 10.0 * f64::from(i), 300.0 - 10.0 * f64::from(i));
    }
    rig.up(1, 500.0, 200.0);
    rig.settle();
    assert_eq!((rig.bearing(), rig.pitch()), (0.0, 0.0));

    // Two fingers twisting apart zoom without turning.
    let mut rig = Rig::with(&off);
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    for i in 1..=20 {
        let t = f64::from(i) / 20.0;
        let half = 100.0 * (1.0 + t);
        let (dy, dx) = (t * std::f64::consts::FRAC_PI_2).sin_cos();
        rig.now += 16.0;
        rig.to(1, 400.0 - dx * half, 300.0 - dy * half);
        rig.to(2, 400.0 + dx * half, 300.0 + dy * half);
        rig.frame();
    }
    assert!(rig.zoom() > 12.5, "{}", rig.zoom());
    assert_eq!(rig.bearing(), 0.0);

    // Two fingers moving up together pan instead of tilting.
    let mut rig = Rig::with(&off);
    rig.down(1, PointerKind::Touch, 300.0, 400.0);
    rig.down(2, PointerKind::Touch, 500.0, 400.0);
    for i in 1..=10 {
        rig.now += 16.0;
        let y = 400.0 - 10.0 * f64::from(i);
        rig.to(1, 300.0, y);
        rig.to(2, 500.0, y);
    }
    assert_eq!(rig.pitch(), 0.0);

    // A platform pinch zooms without turning.
    let mut rig = Rig::with(&off);
    for _ in 0..10 {
        rig.now += 16.0;
        rig.pinch(2f64.powf(0.05), -2.0);
    }
    rig.delta_end(None);
    rig.settle();
    assert!(rig.zoom() > 12.5, "{}", rig.zoom());
    assert_eq!(rig.bearing(), 0.0);

    // Deltas that only turn or tilt go unhandled.
    let mut rig = Rig::with(&off);
    assert!(!rig.input.handle(key(p(0.0, 0.0), 15.0, 0.0), rig.now));
    assert!(!rig.input.handle(key(p(0.0, 0.0), 0.0, 10.0), rig.now));
    rig.settle();
    assert_eq!((rig.zoom(), rig.bearing(), rig.pitch()), (12.0, 0.0, 0.0));
}

/// Pinches out by about 0.93 levels and tilts by about 5° with two fingers,
/// holds still so nothing glides, and lifts both; returns the zoom and pitch
/// once everything settles.
fn pinch_and_tilt(detents: CameraDetents) -> (f64, f64) {
    let mut rig = Rig::new();
    rig.input.camera.detents(detents);
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    for i in 1..=20 {
        let half = 100.0 * (1.0 + f64::from(i) / 20.0);
        rig.now += 16.0;
        rig.to(1, 400.0 - half, 300.0);
        rig.to(2, 400.0 + half, 300.0);
        rig.frame();
    }
    rig.now += 100.0;
    rig.up(1, 200.0, 300.0);
    rig.up(2, 600.0, 300.0);
    rig.settle();
    rig.down(1, PointerKind::Touch, 300.0, 400.0);
    rig.down(2, PointerKind::Touch, 500.0, 400.0);
    for i in 1..=14 {
        rig.now += 16.0;
        let y = 400.0 - f64::from(i);
        rig.to(1, 300.0, y);
        rig.to(2, 500.0, y);
    }
    rig.now += 100.0;
    rig.up(1, 300.0, 386.0);
    rig.up(2, 500.0, 386.0);
    rig.settle();
    (rig.zoom(), rig.pitch())
}

#[test]
fn zoom_and_pitch_settle_only_when_their_detent_snaps_are_set() {
    // By default zoom and pitch stay where the gesture left them.
    let (zoom, pitch) = pinch_and_tilt(CameraDetents::DEFAULT);
    assert!((zoom - zoom.round()).abs() > 0.05, "{zoom}");
    assert!(pitch > 1.0, "{pitch}");
    // Whole zoom levels and flat pitch within 7°.
    let detents = CameraDetents {
        zoom: Detent { width: 0.0, strength: 0.0, ..Detent::ZOOM },
        pitch: Detent { width: 0.0, strength: 0.0, ..Detent::PITCH },
        ..CameraDetents::DEFAULT
    };
    let (zoom, pitch) = pinch_and_tilt(detents);
    assert_abs_diff_eq!(zoom, zoom.round(), epsilon = 1e-6);
    assert_abs_diff_eq!(pitch, 0.0, epsilon = 1e-6);
}

#[test]
fn lifting_a_finger_out_of_a_pinch_doesnt_fling_the_map() {
    // Two fingers pan right at 625 px/s; one lifts, and the other jerks
    // 45 px down over the next 30 ms, then lifts. The jerk belongs to the
    // lift (motion within 100 ms of a lift is ignored), so the release is
    // the pan's.
    let mut rig = Rig::new();
    let ground = rig.unproject(p(400.0, 300.0));
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    for i in 1..=10 {
        rig.now += 16.0;
        let dx = 10.0 * f64::from(i);
        rig.to(1, 300.0 + dx, 300.0);
        rig.to(2, 500.0 + dx, 300.0);
    }
    rig.up(2, 600.0, 300.0);
    for i in 1..=3 {
        rig.now += 10.0;
        rig.to(1, 400.0, 300.0 + 15.0 * f64::from(i));
    }
    rig.now += 10.0;
    rig.up(1, 400.0, 345.0);
    let lifted = rig.project(ground);
    rig.settle();
    let after = rig.project(ground);
    let moved = p(after.x - lifted.x, after.y - lifted.y);
    // The pan's 625 px/s glides right, and nothing down.
    assert_abs_diff_eq!(moved.x, glide(625.0), epsilon = 1.0);
    assert_abs_diff_eq!(moved.y, 0.0, epsilon = 1e-6);
}

#[test]
fn pan_and_zoom_turn_their_gestures_off() {
    let mut off = GestureOptions::default();
    off.axes.pan = false;
    off.axes.zoom = false;

    // A drag doesn't pan, and a double tap doesn't zoom but still reports.
    let mut rig = Rig::with(&off);
    let ground = rig.unproject(p(400.0, 300.0));
    rig.fling(400.0, 20.0);
    assert!(distance(rig.project(ground), p(400.0, 300.0)) < 1e-6);
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.up(1, 200.0, 200.0);
    rig.now += 100.0;
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.up(1, 200.0, 200.0);
    rig.settle();
    assert_eq!(rig.zoom(), 12.0);
    assert!(rig.input.take_events().contains(&GestureEvent::DoubleTap { id: 1, position: p(200.0, 200.0) }));

    // Spreading and moving two fingers neither zooms nor pans.
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    for i in 1..=10 {
        let half = 100.0 * (1.0 + f64::from(i) / 10.0);
        rig.now += 16.0;
        rig.to(1, 450.0 - half, 300.0);
        rig.to(2, 450.0 + half, 300.0);
    }
    rig.up(1, 250.0, 300.0);
    rig.up(2, 650.0, 300.0);
    rig.settle();
    assert_eq!(rig.zoom(), 12.0);
    assert!(distance(rig.project(ground), p(400.0, 300.0)) < 1e-6);

    // A box-zoom drag pans nothing rather than zooming to a box, and deltas
    // that pan or zoom go unhandled.
    rig.down_with(1, PointerKind::Mouse, 100.0, 100.0, BOX);
    rig.to(1, 500.0, 400.0);
    assert_eq!(rig.input.box_zoom(), None);
    rig.up(1, 500.0, 400.0);
    assert!(!rig.input.handle(key(p(100.0, 0.0), 0.0, 0.0), rig.now));
    assert!(!rig.input.handle(detents(p(100.0, 100.0), -1.0), rig.now));
    rig.settle();
    assert_eq!(rig.zoom(), 12.0);
    assert!(distance(rig.project(ground), p(400.0, 300.0)) < 1e-6);
}

#[test]
fn disabled_tap_drag_falls_through_to_pan_while_double_tap_still_fires() {
    let mut options = GestureOptions::default();
    options.gestures.tap_drag.enabled = false;
    let mut rig = Rig::with(&options);
    let zoom = rig.zoom();
    let grab = p(200.0, 200.0);
    let ground = rig.unproject(grab);

    // Tap, then quickly press and drag: pans instead of quick-zooming.
    rig.down(1, PointerKind::Touch, grab.x, grab.y);
    rig.up(1, grab.x, grab.y);
    rig.now += 150.0;
    rig.down(1, PointerKind::Touch, grab.x, grab.y);
    rig.now += 16.0;
    rig.to(1, grab.x, grab.y + 80.0);
    rig.now += 300.0;
    rig.up(1, grab.x, grab.y + 80.0);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom, epsilon = 1e-9);
    let moved = rig.project(ground);
    assert!(distance(moved, p(grab.x, grab.y + 80.0)) < 1e-6, "{moved:?}");

    // A quick second tap without dragging still fires DoubleTap and zooms.
    rig.now += 1000.0;
    rig.input.take_events();
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.up(1, 300.0, 300.0);
    rig.now += 150.0;
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.up(1, 300.0, 300.0);
    let events = rig.input.take_events();
    assert!(events.contains(&GestureEvent::DoubleTap { id: 1, position: p(300.0, 300.0) }), "{events:?}");
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);
}

#[test]
fn pointer_flags_gate_pinch_and_tap_drag() {
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    // Touch without allow_pinch doesn't transform, but still recognizes TwoFingerTap.
    let no_pinch = PointerFlags { allow_pinch: false, allow_tap_drag: false, zoom_out: false };
    rig.down_action(1, PointerKind::Touch, 300.0, 300.0, DragAction::Pan, no_pinch);
    rig.down_action(2, PointerKind::Touch, 500.0, 300.0, DragAction::Pan, no_pinch);
    rig.now += 16.0;
    rig.to(1, 200.0, 300.0);
    rig.to(2, 600.0, 300.0);
    rig.up(1, 200.0, 300.0);
    rig.up(2, 600.0, 300.0);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom, epsilon = 1e-9);
    assert_eq!(rig.input.take_events(), []);

    rig.now += 1000.0;
    rig.down_action(1, PointerKind::Touch, 300.0, 300.0, DragAction::Pan, no_pinch);
    rig.down_action(2, PointerKind::Touch, 400.0, 300.0, DragAction::Pan, no_pinch);
    rig.now += 60.0;
    rig.up(1, 300.0, 300.0);
    rig.up(2, 400.0, 300.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::TwoFingerTap { position: p(350.0, 300.0) }]);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom - 1.0, epsilon = 1e-9);

    // A Pen pointer with allow_tap_drag can quick-zoom.
    rig.now += 1000.0;
    let pen_tap_drag = PointerFlags { allow_pinch: false, allow_tap_drag: true, zoom_out: false };
    rig.down_action(1, PointerKind::Pen, 200.0, 200.0, DragAction::Pan, pen_tap_drag);
    rig.up(1, 200.0, 200.0);
    rig.now += 150.0;
    rig.down_action(1, PointerKind::Pen, 200.0, 200.0, DragAction::Pan, pen_tap_drag);
    rig.now += 16.0;
    rig.to(1, 200.0, 328.0);
    rig.now += 300.0;
    rig.up(1, 200.0, 328.0);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom, epsilon = 1e-9);
}

#[test]
fn pinch_options_gate_components_and_rotate_during_zoom() {
    // Disabling rotate_during_zoom suppresses rotation once zoom locks in.
    let mut options = GestureOptions::default();
    options.gestures.pinch.rotate_during_zoom = false;
    let mut rig = Rig::with(&options);
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    // Spread first to activate zoom, then twist while continuing to spread.
    for i in 1..=10 {
        let half = 100.0 + 10.0 * f64::from(i);
        rig.now += 16.0;
        rig.to(1, 400.0 - half, 300.0);
        rig.to(2, 400.0 + half, 300.0);
    }
    for i in 1..=10 {
        let angle = (f64::from(i) / 10.0) * std::f64::consts::FRAC_PI_2;
        let r = 200.0;
        rig.now += 16.0;
        rig.to(1, 400.0 - r * angle.cos(), 300.0 - r * angle.sin());
        rig.to(2, 400.0 + r * angle.cos(), 300.0 + r * angle.sin());
    }
    assert!(rig.zoom() > 12.8, "{}", rig.zoom());
    assert_abs_diff_eq!(rig.bearing(), 0.0, epsilon = 1e-9);

    // Disabling pinch.pitch lets vertical two-finger drags pan instead of tilting.
    let mut options = GestureOptions::default();
    options.gestures.pinch.pitch = false;
    let mut rig = Rig::with(&options);
    let ground = rig.unproject(p(400.0, 400.0));
    rig.down(1, PointerKind::Touch, 300.0, 400.0);
    rig.down(2, PointerKind::Touch, 500.0, 400.0);
    for i in 1..=10 {
        rig.now += 16.0;
        let y = 400.0 - 10.0 * f64::from(i);
        rig.to(1, 300.0, y);
        rig.to(2, 500.0, y);
    }
    assert_abs_diff_eq!(rig.pitch(), 0.0, epsilon = 1e-9);
    assert!(rig.project(ground).y < 350.0);
}

#[test]
fn disabling_single_pointer_pan_still_allows_pinch_after_first_touch_moves() {
    for use_drag_none in [false, true] {
        let mut options = GestureOptions::default();
        if !use_drag_none {
            options.gestures.drag.pan = false;
        }
        let mut rig = Rig::with(&options);
        let zoom = rig.zoom();
        let action = if use_drag_none { DragAction::None } else { DragAction::Pan };
        let flags = PointerFlags::for_kind(PointerKind::Touch);
        rig.down_action(1, PointerKind::Touch, 300.0, 300.0, action, flags);
        rig.now += 16.0;
        rig.to(1, 320.0, 300.0); // crosses slop before finger 2 lands
        rig.down_action(2, PointerKind::Touch, 520.0, 300.0, action, flags);
        for i in 1..=10 {
            let half = 100.0 + 10.0 * f64::from(i);
            rig.now += 16.0;
            rig.to(1, 420.0 - half, 300.0);
            rig.to(2, 420.0 + half, 300.0);
        }
        assert!(rig.zoom() > zoom + 0.5, "use_drag_none={use_drag_none}, zoom={}", rig.zoom());
    }
}

#[test]
fn zero_pinch_pitch_slop_still_waits_for_both_fingers_to_move() {
    let mut options = GestureOptions::default();
    options.metrics.pinch_pitch_slop = 0.0;
    let mut rig = Rig::with(&options);
    rig.down(1, PointerKind::Touch, 300.0, 400.0);
    rig.down(2, PointerKind::Touch, 500.0, 400.0);
    for i in 1..=10 {
        rig.now += 16.0;
        let y = 400.0 - 5.0 * f64::from(i);
        rig.to(1, 300.0, y);
        rig.to(2, 500.0, y);
    }
    assert!(rig.pitch() > 20.0, "pitch={}", rig.pitch());
}

#[test]
fn rotate_during_zoom_false_clears_bearing_momentum_when_zoom_takes_over() {
    let mut options = GestureOptions::default();
    options.gestures.pinch.rotate_during_zoom = false;
    let mut rig = Rig::with(&options);
    rig.input
        .camera
        .detents(CameraDetents { bearing: Detent { snap_tolerance: 0.0, ..Detent::BEARING }, ..CameraDetents::NONE });
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    // Twist quickly at constant radius to build bearing velocity.
    for i in 1..=5 {
        let a = f64::from(i) * 0.15;
        rig.now += 16.0;
        rig.to(1, 400.0 - 100.0 * a.cos(), 300.0 - 100.0 * a.sin());
        rig.to(2, 400.0 + 100.0 * a.cos(), 300.0 + 100.0 * a.sin());
    }
    let a: f64 = 5.0 * 0.15;
    // Now spread rapidly past pinch_zoom_threshold and lift immediately.
    rig.now += 16.0;
    rig.to(1, 400.0 - 160.0 * a.cos(), 300.0 - 160.0 * a.sin());
    rig.to(2, 400.0 + 160.0 * a.cos(), 300.0 + 160.0 * a.sin());
    let bearing_before_up = rig.bearing();
    assert!(bearing_before_up.abs() > 10.0, "{bearing_before_up}");
    rig.up(1, 400.0 - 160.0 * a.cos(), 300.0 - 160.0 * a.sin());
    rig.up(2, 400.0 + 160.0 * a.cos(), 300.0 + 160.0 * a.sin());
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), bearing_before_up, epsilon = 1e-6);
}

#[test]
fn pinch_keeps_staged_glide_and_snap_when_single_pointer_pan_is_off() {
    for use_drag_none in [false, true] {
        let mut options = GestureOptions::default();
        if !use_drag_none {
            options.gestures.drag.pan = false;
        }
        let mut rig = Rig::with(&options);
        let action = if use_drag_none { DragAction::None } else { DragAction::Pan };
        let flags = PointerFlags::for_kind(PointerKind::Touch);
        rig.down_action(1, PointerKind::Touch, 300.0, 300.0, action, flags);
        rig.down_action(2, PointerKind::Touch, 500.0, 300.0, action, flags);
        for i in 1..=6 {
            rig.now += 16.0;
            let half = 100.0 + 25.0 * f64::from(i);
            rig.to(1, 400.0 - half, 300.0);
            rig.to(2, 400.0 + half, 300.0);
        }
        let zoom_before_up = rig.zoom();
        // Lift finger 1, then move remaining finger (suppressed), then lift finger 2 within 100 ms.
        rig.up(1, 150.0, 300.0);
        let center_after_first_up = rig.input.camera.camera().center;
        rig.now += 16.0;
        rig.to(2, 680.0, 300.0);
        assert_eq!(rig.input.camera.camera().center, center_after_first_up, "remaining finger must not pan");
        rig.up(2, 680.0, 300.0);
        rig.settle();
        assert!(
            rig.zoom() > zoom_before_up + 0.1,
            "use_drag_none={use_drag_none}: {} -> {}",
            zoom_before_up,
            rig.zoom()
        );

        // Also check staged bearing snap when lifting fingers sequentially.
        let mut rig = Rig::with(&options);
        rig.down_action(1, PointerKind::Touch, 300.0, 300.0, action, flags);
        rig.down_action(2, PointerKind::Touch, 500.0, 300.0, action, flags);
        // Twist past rotate threshold then return within 7 deg of north.
        let past = 0.35_f64;
        rig.now += 16.0;
        rig.to(1, 400.0 - 100.0 * past.cos(), 300.0 - 100.0 * past.sin());
        rig.to(2, 400.0 + 100.0 * past.cos(), 300.0 + 100.0 * past.sin());
        let near = 0.06_f64;
        rig.now += 16.0;
        rig.to(1, 400.0 - 100.0 * near.cos(), 300.0 - 100.0 * near.sin());
        rig.to(2, 400.0 + 100.0 * near.cos(), 300.0 + 100.0 * near.sin());
        assert!(rig.bearing().abs() > 1.0 && rig.bearing().abs() < 7.0, "bearing={}", rig.bearing());
        rig.now += 300.0; // settle velocity so only snap acts on release
        rig.up(1, 400.0 - 100.0 * near.cos(), 300.0 - 100.0 * near.sin());
        rig.now += 16.0;
        rig.up(2, 400.0 + 100.0 * near.cos(), 300.0 + 100.0 * near.sin());
        rig.settle();
        assert_abs_diff_eq!(rig.bearing(), 0.0, epsilon = 1e-6);
    }
}

#[test]
fn allow_tap_drag_takes_precedence_over_drag_action_none() {
    let mut rig = Rig::new();
    let with_tap_drag = PointerFlags { allow_pinch: false, allow_tap_drag: true, zoom_out: false };
    rig.down_action(1, PointerKind::Touch, 200.0, 200.0, DragAction::None, with_tap_drag);
    rig.up(1, 200.0, 200.0);
    rig.now += 150.0;
    rig.down_action(1, PointerKind::Touch, 200.0, 200.0, DragAction::None, with_tap_drag);
    rig.now += 16.0;
    rig.to(1, 200.0, 328.0);
    rig.now += 300.0;
    rig.up(1, 200.0, 328.0);
    rig.settle();
    assert!(rig.zoom() > 12.5, "zoom={}", rig.zoom());

    // Without allow_tap_drag, DragAction::None does not start a tap-drag either.
    let mut rig = Rig::new();
    rig.down_action(1, PointerKind::Touch, 200.0, 200.0, DragAction::None, PointerFlags::default());
    rig.up(1, 200.0, 200.0);
    rig.now += 150.0;
    rig.down_action(1, PointerKind::Touch, 200.0, 200.0, DragAction::None, PointerFlags::default());
    rig.now += 16.0;
    rig.to(1, 200.0, 328.0);
    rig.up(1, 200.0, 328.0);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 12.0, epsilon = 1e-9);
}

#[test]
fn opted_in_second_touch_transitions_rotate_and_box_zoom_into_pinch() {
    for action in [DragAction::Rotate, DragAction::BoxZoom] {
        let mut rig = Rig::new();
        let flags = PointerFlags::for_kind(PointerKind::Touch);
        rig.down_action(1, PointerKind::Touch, 300.0, 300.0, action, flags);
        rig.now += 16.0;
        rig.to(1, 340.0, 320.0);
        if action == DragAction::BoxZoom {
            assert!(rig.input.box_zoom().is_some());
        }
        let zoom_before = rig.zoom();
        rig.down_action(2, PointerKind::Touch, 540.0, 320.0, action, flags);
        assert_eq!(rig.input.box_zoom(), None);
        for i in 1..=8 {
            rig.now += 16.0;
            let half = 100.0 + 15.0 * f64::from(i);
            rig.to(1, 440.0 - half, 320.0);
            rig.to(2, 440.0 + half, 320.0);
        }
        assert!(rig.zoom() > zoom_before + 0.5, "action={action:?}, zoom={}", rig.zoom());
    }
}

#[test]
fn deferred_drag_ends_cleanly_on_lift_cancel_pinch_tap_and_stale_decisions() {
    // Lifting during PendingDrag does not emit Tap and ignores a late DragDecision.
    let mut rig = Rig::new();
    let initial = rig.center();
    rig.down_action(1, PointerKind::Touch, 200.0, 200.0, DragAction::Defer, PointerFlags::for_kind(PointerKind::Touch));
    rig.now += 16.0;
    rig.to(1, 230.0, 200.0);
    assert_eq!(rig.input.take_events().len(), 1);
    rig.now += 16.0;
    rig.up(1, 230.0, 200.0);
    assert_eq!(rig.input.take_events(), []);
    assert!(!rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::Pan }, rig.now));
    assert_eq!(rig.center(), initial);

    // Tap without crossing slop still emits Tap, not DragPending.
    rig.now += 100.0;
    rig.down_action(2, PointerKind::Touch, 200.0, 200.0, DragAction::Defer, PointerFlags::for_kind(PointerKind::Touch));
    rig.now += 16.0;
    rig.to(2, 202.0, 200.0);
    rig.now += 14.0;
    rig.up(2, 202.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 2, position: p(202.0, 200.0) }]);

    // Second touch finger during PendingDrag starts Pinch; lifting one finger does not pan an unresolved press.
    let mut rig = Rig::new();
    let flags = PointerFlags::for_kind(PointerKind::Touch);
    rig.down_action(1, PointerKind::Touch, 300.0, 300.0, DragAction::Defer, flags);
    rig.now += 16.0;
    rig.to(1, 320.0, 300.0);
    rig.input.take_events();
    let zoom_before = rig.zoom();
    rig.down_action(2, PointerKind::Touch, 520.0, 300.0, DragAction::Defer, flags);
    assert!(!rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::Pan }, rig.now));
    for i in 1..=6 {
        rig.now += 16.0;
        let spread = 100.0 + 15.0 * f64::from(i);
        rig.to(1, 420.0 - spread, 300.0);
        rig.to(2, 420.0 + spread, 300.0);
    }
    assert!(rig.zoom() > zoom_before + 0.3);
    rig.up(2, 610.0, 300.0);
    let after_pinch = rig.center();
    rig.now += 16.0;
    rig.to(1, 280.0, 300.0);
    assert_eq!(rig.center(), after_pinch);
    rig.up(1, 280.0, 300.0);

    // Invalid decision inputs (wrong id, Defer) are ignored.
    rig.now += 100.0;
    rig.down_action(3, PointerKind::Mouse, 200.0, 200.0, DragAction::Defer, PointerFlags::default());
    assert!(!rig.input.handle(Input::DragDecision { id: 99, drag_action: DragAction::Pan }, rig.now));
    assert!(!rig.input.handle(Input::DragDecision { id: 3, drag_action: DragAction::Defer }, rig.now));
    rig.send(Input::PointerCancel { id: 3 });
}

#[test]
fn two_finger_transforms_wait_for_touch_slop_before_claiming() {
    let mut options = GestureOptions::default();
    options.metrics.touch_slop = 18.0;

    // Pan, spread (zoom), twist (rotate), and vertical tilt all stay inert while
    // within touch_slop, even when component thresholds (pinch_pitch_slop = 2,
    // pinch_zoom_threshold = 0.1, pinch_rotate_threshold = 25) are smaller.
    for kind in ["pan", "zoom", "rotate", "pitch"] {
        let mut rig = Rig::with(&options);
        let initial_center = rig.center();
        let initial_zoom = rig.zoom();
        let initial_bearing = rig.bearing();
        let initial_pitch = rig.pitch();

        rig.down(1, PointerKind::Touch, 90.0, 150.0);
        rig.down(2, PointerKind::Touch, 210.0, 150.0);
        assert!(!rig.input.pointer_gesture_active(), "{kind}: active on down");

        for step in 1..=17 {
            let s = f64::from(step);
            let (p1, p2) = match kind {
                "pan" => (p(90.0 + s, 150.0), p(210.0 + s, 150.0)),
                "zoom" => (p(90.0 - s, 150.0), p(210.0 + s, 150.0)),
                "rotate" => {
                    let rad = s / 60.0;
                    let (dx, dy) = (60.0 * rad.cos(), 60.0 * rad.sin());
                    (p(150.0 - dx, 150.0 - dy), p(150.0 + dx, 150.0 + dy))
                }
                "pitch" => (p(90.0, 150.0 - s), p(210.0, 150.0 - s)),
                _ => unreachable!(),
            };
            rig.now += 16.0;
            rig.to(1, p1.x, p1.y);
            rig.to(2, p2.x, p2.y);
            assert!(!rig.input.pointer_gesture_active(), "{kind} step {step}: claimed below touch_slop");
            assert_eq!(rig.center(), initial_center, "{kind} step {step}: panned below touch_slop");
            assert_eq!(rig.zoom(), initial_zoom, "{kind} step {step}: zoomed below touch_slop");
            assert_eq!(rig.bearing(), initial_bearing, "{kind} step {step}: rotated below touch_slop");
            assert_eq!(rig.pitch(), initial_pitch, "{kind} step {step}: pitched below touch_slop");
        }

        // Continuing past touch_slop activates and moves the expected axis.
        for step in 18..=35 {
            let s = f64::from(step);
            let (p1, p2) = match kind {
                "pan" => (p(90.0 + s, 150.0), p(210.0 + s, 150.0)),
                "zoom" => (p(90.0 - s, 150.0), p(210.0 + s, 150.0)),
                "rotate" => {
                    let rad = s / 60.0;
                    let (dx, dy) = (60.0 * rad.cos(), 60.0 * rad.sin());
                    (p(150.0 - dx, 150.0 - dy), p(150.0 + dx, 150.0 + dy))
                }
                "pitch" => (p(90.0, 150.0 - s), p(210.0, 150.0 - s)),
                _ => unreachable!(),
            };
            rig.now += 16.0;
            rig.to(1, p1.x, p1.y);
            rig.to(2, p2.x, p2.y);
        }
        assert!(rig.input.pointer_gesture_active(), "{kind}: not active past touch_slop");
        match kind {
            "pan" => assert_ne!(rig.center(), initial_center),
            "zoom" => assert!(rig.zoom() > initial_zoom),
            "rotate" => assert!(rig.bearing().abs() > 0.1),
            "pitch" => assert!(rig.pitch() > initial_pitch),
            _ => unreachable!(),
        }
        rig.send(Input::PointerCancel { id: 1 });
        rig.send(Input::PointerCancel { id: 2 });
        assert!(!rig.input.pointer_gesture_active(), "{kind}: still active after cancel");
    }

    // Small vertical jitter above pinch_pitch_slop but within touch_slop remains
    // a two-finger tap without tilting the camera.
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Touch, 300.0, 400.0);
    rig.down(2, PointerKind::Touch, 500.0, 400.0);
    rig.now += 16.0;
    rig.to(1, 300.0, 396.0);
    rig.to(2, 500.0, 396.0);
    assert!(!rig.input.pointer_gesture_active());
    assert_eq!(rig.pitch(), 0.0);
    rig.now += 16.0;
    rig.up(1, 300.0, 396.0);
    rig.up(2, 500.0, 396.0);
    assert_eq!(rig.pitch(), 0.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::TwoFingerTap { position: p(400.0, 396.0) }]);

    // Holding two fingers past double_tap_interval without moving and lifting one
    // does not claim until the remaining finger crosses slop.
    let mut rig = Rig::new();
    let before = rig.center();
    rig.down(1, PointerKind::Touch, 300.0, 400.0);
    rig.down(2, PointerKind::Touch, 500.0, 400.0);
    rig.now += 400.0;
    rig.up(2, 500.0, 400.0);
    assert!(!rig.input.pointer_gesture_active());
    rig.now += 16.0;
    rig.to(1, 304.0, 400.0);
    assert!(!rig.input.pointer_gesture_active());
    assert_eq!(rig.center(), before);
    rig.now += 16.0;
    rig.to(1, 320.0, 400.0);
    assert!(rig.input.pointer_gesture_active());
    assert_ne!(rig.center(), before);
    rig.up(1, 320.0, 400.0);
    assert!(!rig.input.pointer_gesture_active());

    // Inward pinch scales radial travel by min(d, d0) / d0 so it stays within
    // slop at d = 102 (|d - d0| / 2 = 9 > 8, scaled = 7.65 <= 8) and zooms out past it.
    let mut rig = Rig::new();
    let initial_zoom = rig.zoom();
    rig.down(1, PointerKind::Touch, 90.0, 150.0);
    rig.down(2, PointerKind::Touch, 210.0, 150.0);
    for step in 1..=9 {
        let s = f64::from(step);
        rig.now += 16.0;
        rig.to(1, 90.0 + s, 150.0);
        rig.to(2, 210.0 - s, 150.0);
        assert!(!rig.input.pointer_gesture_active(), "inward step {step}: claimed early");
        assert_eq!(rig.zoom(), initial_zoom, "inward step {step}: zoomed early");
    }
    for step in 10..=25 {
        let s = f64::from(step);
        rig.now += 16.0;
        rig.to(1, 90.0 + s, 150.0);
        rig.to(2, 210.0 - s, 150.0);
    }
    assert!(rig.input.pointer_gesture_active());
    assert!(rig.zoom() < initial_zoom);
    rig.send(Input::PointerCancel { id: 1 });
    rig.send(Input::PointerCancel { id: 2 });

    // After one finger of a two-finger tap lifts, exceeding double_tap_slop
    // while still within a larger touch_slop cancels the two-finger tap.
    let mut narrow_tap = GestureOptions::default();
    narrow_tap.metrics.touch_slop = 18.0;
    narrow_tap.metrics.double_tap_slop = 5.0;
    let mut rig = Rig::with(&narrow_tap);
    let initial_zoom = rig.zoom();
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 400.0, 300.0);
    rig.now += 20.0;
    rig.up(2, 400.0, 300.0);
    rig.now += 16.0;
    rig.to(1, 310.0, 300.0);
    assert!(!rig.input.pointer_gesture_active());
    rig.now += 16.0;
    rig.up(1, 310.0, 300.0);
    assert_eq!(rig.input.take_events(), []);
    assert_eq!(rig.zoom(), initial_zoom);

    // Pen uses touch_slop while Mouse uses pointer_slop.
    let mut slop_opts = GestureOptions::default();
    slop_opts.metrics.touch_slop = 18.0;
    slop_opts.metrics.pointer_slop = 2.0;
    let mut rig = Rig::with(&slop_opts);
    rig.down(1, PointerKind::Pen, 200.0, 200.0);
    rig.now += 16.0;
    rig.to(1, 210.0, 200.0);
    assert!(!rig.input.pointer_gesture_active());
    rig.now += 16.0;
    rig.to(1, 225.0, 200.0);
    assert!(rig.input.pointer_gesture_active());
    rig.up(1, 225.0, 200.0);
    rig.down(2, PointerKind::Mouse, 200.0, 200.0);
    rig.now += 16.0;
    rig.to(2, 205.0, 200.0);
    assert!(rig.input.pointer_gesture_active());
    rig.up(2, 205.0, 200.0);
}

#[test]
fn pointer_gesture_active_tracks_claimed_gestures_and_ignores_disabled_moves() {
    // Single-finger pan, rotate, box zoom: false until slop, true while active, false on up.
    for action in [DragAction::Pan, DragAction::Rotate, DragAction::BoxZoom] {
        let mut rig = Rig::new();
        assert!(!rig.input.pointer_gesture_active());
        rig.down_action(1, PointerKind::Touch, 200.0, 200.0, action, PointerFlags::for_kind(PointerKind::Touch));
        assert!(!rig.input.pointer_gesture_active(), "{action:?}: active on down");
        rig.now += 16.0;
        rig.to(1, 204.0, 200.0);
        assert!(!rig.input.pointer_gesture_active(), "{action:?}: active below slop");
        rig.now += 16.0;
        rig.to(1, 220.0, 200.0);
        assert!(rig.input.pointer_gesture_active(), "{action:?}: inactive past slop");
        rig.now += 16.0;
        rig.up(1, 220.0, 200.0);
        assert!(!rig.input.pointer_gesture_active(), "{action:?}: active after up");
    }

    // TapDrag: false on second press and below slop, true once dragging.
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.now += 20.0;
    rig.up(1, 200.0, 200.0);
    rig.now += 80.0;
    rig.down(2, PointerKind::Touch, 200.0, 200.0);
    assert!(!rig.input.pointer_gesture_active());
    rig.now += 16.0;
    rig.to(2, 200.0, 204.0);
    assert!(!rig.input.pointer_gesture_active());
    rig.now += 16.0;
    rig.to(2, 200.0, 220.0);
    assert!(rig.input.pointer_gesture_active());
    rig.up(2, 200.0, 220.0);
    assert!(!rig.input.pointer_gesture_active());

    // Defer: false while pending, true after resolving to Pan, false after resolving to None.
    let mut rig = Rig::new();
    rig.down_action(1, PointerKind::Touch, 200.0, 200.0, DragAction::Defer, PointerFlags::for_kind(PointerKind::Touch));
    rig.now += 16.0;
    rig.to(1, 220.0, 200.0);
    assert!(!rig.input.pointer_gesture_active());
    assert!(rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::Pan }, rig.now));
    assert!(rig.input.pointer_gesture_active());
    // Adding a second touch pointer during an already-claimed Pan keeps it active
    // and pans immediately on the next move without waiting for pitch disambiguation.
    let before_join = rig.center();
    rig.down(2, PointerKind::Touch, 400.0, 200.0);
    assert!(rig.input.pointer_gesture_active());
    rig.now += 16.0;
    rig.to(1, 240.0, 200.0);
    assert_ne!(rig.center(), before_join);
    rig.send(Input::PointerCancel { id: 1 });
    rig.send(Input::PointerCancel { id: 2 });
    assert!(!rig.input.pointer_gesture_active());

    // Lifting the second finger from an unclaimed pinch does not reopen a canceled deferred drag.
    let mut rig = Rig::new();
    let flags = PointerFlags::for_kind(PointerKind::Touch);
    rig.down_action(1, PointerKind::Touch, 200.0, 200.0, DragAction::Defer, flags);
    rig.now += 16.0;
    rig.to(1, 220.0, 200.0);
    rig.down_action(2, PointerKind::Touch, 400.0, 200.0, DragAction::Defer, flags);
    rig.now += 400.0;
    rig.up(2, 400.0, 200.0);
    assert!(!rig.input.pointer_gesture_active());
    assert!(!rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::Pan }, rig.now));
    rig.up(1, 220.0, 200.0);

    // Disabled pinch transforms report handled=false on moves and do not inherit an active pan claim.
    let mut no_pinch = GestureOptions::default();
    no_pinch.gestures.pinch.pan = false;
    no_pinch.gestures.pinch.zoom = false;
    no_pinch.gestures.pinch.rotate = false;
    no_pinch.gestures.pinch.pitch = false;
    let mut rig = Rig::with(&no_pinch);
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.now += 16.0;
    rig.to(1, 230.0, 200.0);
    assert!(rig.input.pointer_gesture_active());
    rig.down(2, PointerKind::Touch, 400.0, 200.0);
    assert!(!rig.input.pointer_gesture_active());
    rig.now += 16.0;
    assert!(!rig.input.handle(Input::PointerMove { id: 1, position: p(260.0, 200.0) }, rig.now));
    assert!(!rig.input.pointer_gesture_active());
    rig.send(Input::PointerCancel { id: 1 });
    rig.send(Input::PointerCancel { id: 2 });

    // Disabled drag (DragAction::None or pan disabled): never claims and ignores moves past slop.
    let mut no_pan = GestureOptions::default();
    no_pan.axes.pan = false;
    let mut rig = Rig::with(&no_pan);
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.now += 16.0;
    assert!(!rig.input.handle(Input::PointerMove { id: 1, position: p(230.0, 200.0) }, rig.now));
    assert!(!rig.input.pointer_gesture_active());
    rig.now += 16.0;
    assert!(!rig.input.handle(Input::PointerMove { id: 1, position: p(260.0, 200.0) }, rig.now));
    assert!(!rig.input.pointer_gesture_active());
    rig.up(1, 260.0, 200.0);
}

#[test]
fn confirm_tap_emits_single_tap_early_and_prevents_double_tap_or_tap_drag() {
    let mut options = GestureOptions::default();
    options.metrics.double_tap_interval = Duration::from_millis(300);
    let mut rig = Rig::with(&options);
    let pos = p(200.0, 200.0);

    // Confirming a pending tap emits SingleTap immediately, clears the confirmation
    // tick, and stops a quick follow-up tap from pairing as DoubleTap or zooming.
    let before_zoom = rig.zoom();
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position: pos }]);
    assert_eq!(rig.input.next_tick(), Some(NextTick::At(rig.now + 300.0)));

    rig.now += 10.0;
    assert!(rig.input.handle(Input::ConfirmTap { id: 1 }, rig.now));
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 1, position: pos }]);
    assert_eq!(rig.input.next_tick(), None);

    // A duplicate ConfirmTap is ignored.
    assert!(!rig.input.handle(Input::ConfirmTap { id: 1 }, rig.now));
    assert_eq!(rig.input.take_events(), []);

    // A second tap at the same point within double_tap_interval starts a fresh tap,
    // not a DoubleTap, and does not zoom.
    rig.now += 100.0;
    rig.down(2, PointerKind::Touch, pos.x, pos.y);
    rig.up(2, pos.x, pos.y);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 2, position: pos }]);
    rig.now += 300.0;
    rig.input.tick(rig.now);
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 2, position: pos }]);
    assert_abs_diff_eq!(rig.zoom(), before_zoom, epsilon = 1e-9);

    // Confirming also prevents a quick follow-up press-and-drag from starting TapDrag:
    // the second press pans instead of zooming.
    rig.now += 500.0;
    let before_zoom = rig.zoom();
    let before_center = rig.center();
    rig.down(3, PointerKind::Touch, pos.x, pos.y);
    rig.up(3, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 10.0;
    assert!(rig.input.handle(Input::ConfirmTap { id: 3 }, rig.now));
    rig.input.take_events();
    rig.now += 80.0;
    rig.down(4, PointerKind::Touch, pos.x, pos.y);
    rig.now += 16.0;
    rig.to(4, pos.x, pos.y + 64.0);
    rig.up(4, pos.x, pos.y + 64.0);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), before_zoom, epsilon = 1e-9);
    assert_ne!(rig.center(), before_center);
}

#[test]
fn box_zoom_in_sky_at_extreme_tilt_does_not_move_camera() {
    let mut rig = Rig::new();
    let mut limits = *rig.input.camera().transform.state().limits();
    limits.max_pitch = crate::camera::PitchLimit::Fixed(85.0);
    rig.input.camera_mut().transform.set_limits(limits).unwrap();
    rig.input.camera_mut().transform.jump_to(&CameraOptions { pitch: Some(85.0), ..Default::default() });
    let before = rig.input.camera().camera();

    rig.input.handle(Input::Modes(BOX), rig.now);
    rig.down(1, PointerKind::Mouse, 200.0, 20.0);
    rig.now += 16.0;
    rig.to(1, 500.0, 140.0);
    rig.now += 16.0;
    rig.up(1, 500.0, 140.0);
    rig.settle();

    let after = rig.input.camera().camera();
    assert_eq!(before.center, after.center);
    assert_eq!(before.zoom, after.zoom);
}
