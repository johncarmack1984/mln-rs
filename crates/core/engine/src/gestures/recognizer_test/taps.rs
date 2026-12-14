use super::*;

#[test]
fn taps_report_and_a_double_tap_zooms_in_around_it() {
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Mouse, 200.0, 200.0);
    rig.to(1, 201.0, 200.0);
    rig.up(1, 201.0, 200.0);
    let position = p(201.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position }]);
    rig.now += 100.0;
    let ground = rig.unproject(position);
    rig.down(1, PointerKind::Mouse, 201.0, 200.0);
    rig.up(1, 201.0, 200.0);
    let double = [GestureEvent::Tap { id: 1, position }, GestureEvent::DoubleTap { id: 1, position }];
    assert_eq!(rig.input.take_events(), double);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 13.0, epsilon = 1e-9);
    let under = rig.project(ground);
    assert!(distance(under, position) < 1e-6, "{under:?}");

    // A third tap starts over.
    rig.now += 100.0;
    rig.down(1, PointerKind::Mouse, 201.0, 200.0);
    rig.up(1, 201.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position }]);
}

#[test]
fn the_zoom_out_mode_turns_a_double_tap_out() {
    let mut rig = Rig::new();
    rig.send(Input::Modes(Modes { zoom_out: true, ..Modes::default() }));
    for _ in 0..2 {
        rig.down(1, PointerKind::Mouse, 200.0, 200.0);
        rig.up(1, 200.0, 200.0);
        rig.now += 100.0;
    }
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 11.0, epsilon = 1e-9);
}

#[test]
fn a_press_held_still_is_a_long_press_and_no_tap() {
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    assert_eq!(rig.input.next_tick(), Some(NextTick::At(rig.now + 500.0)), "the press is timed");
    // Frames time the press: 32 × 16 ms passes 500 ms.
    for _ in 0..32 {
        rig.frame();
    }
    let position = p(200.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::LongPress { id: 1, position }]);
    assert_eq!(rig.input.next_tick(), None);
    rig.up(1, 200.0, 200.0);
    // Its lift is no tap, and starts no double tap.
    rig.now += 100.0;
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.up(1, 200.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position }]);

    // Without frames, a press held that long reports its long press as it
    // lifts, and still no tap.
    rig.now += 1000.0;
    rig.input.tick(rig.now);
    rig.input.take_events();
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.now += 600.0;
    rig.up(1, 200.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::LongPress { id: 1, position }]);

    // A press that moves past the click tolerance is a drag, not a long press.
    rig.now += 1000.0;
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.now += 16.0;
    rig.to(1, 220.0, 200.0);
    for _ in 0..40 {
        rig.frame();
    }
    rig.up(1, 220.0, 200.0);
    assert_eq!(rig.input.take_events(), []);
}

#[test]
fn a_double_tap_zooms_in_and_a_two_finger_tap_out_unless_their_zoom_is_0() {
    let tap_twice = |rig: &mut Rig| {
        rig.down(1, PointerKind::Touch, 300.0, 300.0);
        rig.up(1, 300.0, 300.0);
        rig.now += 150.0;
        rig.down(1, PointerKind::Touch, 305.0, 302.0);
        rig.up(1, 305.0, 302.0);
    };
    let tap_two = |rig: &mut Rig| {
        rig.now += 1000.0;
        rig.down(1, PointerKind::Touch, 300.0, 300.0);
        rig.down(2, PointerKind::Touch, 400.0, 300.0);
        rig.now += 60.0;
        rig.up(1, 300.0, 300.0);
        rig.up(2, 400.0, 300.0);
    };
    let mut rig = Rig::new();
    tap_twice(&mut rig);
    let events = rig.input.take_events();
    assert!(events.contains(&GestureEvent::DoubleTap { id: 1, position: p(305.0, 302.0) }), "{events:?}");
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 13.0, epsilon = 1e-9);
    tap_two(&mut rig);
    assert_eq!(rig.input.take_events(), [GestureEvent::TwoFingerTap { position: p(350.0, 300.0) }]);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), 12.0, epsilon = 1e-9);

    // Disabled taps still report and leave the zoom to the host.
    let mut options = GestureOptions::default();
    options.gestures.double_tap.enabled = false;
    options.gestures.two_finger_tap.enabled = false;
    let mut rig = Rig::with(&options);
    tap_twice(&mut rig);
    tap_two(&mut rig);
    let events = rig.input.take_events();
    assert!(events.contains(&GestureEvent::DoubleTap { id: 1, position: p(305.0, 302.0) }), "{events:?}");
    assert!(events.contains(&GestureEvent::TwoFingerTap { position: p(350.0, 300.0) }), "{events:?}");
    rig.settle();
    assert_eq!(rig.zoom(), 12.0);
}

#[test]
fn tap_and_drag_zooms_around_the_center() {
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    let center = p(400.0, 300.0);
    let ground = rig.unproject(center);
    tap_drag(&mut rig, 200.0, 200.0, 128.0, false);
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);
    let under = rig.project(ground);
    assert!(distance(under, center) < 1e-6, "{under:?}");

    // The glide of a release zooms on around the center too.
    tap_drag(&mut rig, 200.0, 200.0, 128.0, true);
    assert!(rig.zoom() > zoom + 2.0, "{}", rig.zoom());
    let under = rig.project(ground);
    assert!(distance(under, center) < 1e-6, "{under:?}");
}

#[test]
fn a_second_press_held_still_is_a_long_press_and_no_double_tap() {
    for timed in [true, false] {
        let mut rig = Rig::new();
        rig.down(1, PointerKind::Touch, 300.0, 300.0);
        rig.up(1, 300.0, 300.0);
        rig.now += 100.0;
        rig.input.take_events();
        rig.down(1, PointerKind::Touch, 300.0, 300.0);
        assert_eq!(rig.input.next_tick(), Some(NextTick::At(rig.now + 500.0)), "the second press is timed");
        if timed {
            for _ in 0..32 {
                rig.frame();
            }
        } else {
            rig.now += 600.0;
        }
        rig.up(1, 300.0, 300.0);
        let position = p(300.0, 300.0);
        assert_eq!(rig.input.take_events(), [GestureEvent::LongPress { id: 1, position }], "timed: {timed}");
        rig.settle();
        assert_eq!(rig.zoom(), 12.0, "timed: {timed}");
    }
}

#[test]
fn drag_action_none_never_drags_and_cancels_tap_past_slop() {
    let mut rig = Rig::new();
    let center = rig.input.camera.camera().center.unwrap();
    // Tap within slop still fires Tap.
    rig.down_action(1, PointerKind::Mouse, 200.0, 200.0, DragAction::None, PointerFlags::default());
    rig.to(1, 201.0, 200.0);
    rig.up(1, 201.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position: p(201.0, 200.0) }]);

    // Dragging past slop neither moves the map nor emits a tap.
    rig.now += 1000.0;
    rig.input.tick(rig.now);
    rig.input.take_events();
    rig.down_action(1, PointerKind::Mouse, 200.0, 200.0, DragAction::None, PointerFlags::default());
    rig.send(Input::Modes(BOX));
    rig.now += 16.0;
    rig.to(1, 300.0, 200.0);
    assert_eq!(rig.input.box_zoom(), None);
    rig.up(1, 300.0, 200.0);
    rig.settle();
    assert_eq!(rig.input.take_events(), []);
    assert_eq!(rig.input.camera.camera().center.unwrap(), center);
}

#[test]
fn double_tap_timing_is_consistent_when_quick_zoom_or_zoom_axis_is_disabled() {
    for (tap_drag_enabled, zoom_enabled) in [(true, true), (false, true), (true, false)] {
        let mut options = GestureOptions::default();
        options.gestures.tap_drag.enabled = tap_drag_enabled;
        options.axes.zoom = zoom_enabled;
        let mut rig = Rig::with(&options);

        rig.down(1, PointerKind::Touch, 200.0, 200.0);
        rig.up(1, 200.0, 200.0);
        rig.input.take_events();

        rig.now += 250.0;
        rig.down(1, PointerKind::Touch, 200.0, 200.0);
        rig.now += 100.0;
        rig.up(1, 200.0, 200.0);
        let events = rig.input.take_events();
        assert!(
            events.contains(&GestureEvent::DoubleTap { id: 1, position: p(200.0, 200.0) }),
            "tap_drag={tap_drag_enabled}, zoom={zoom_enabled}, events={events:?}"
        );
    }
}

#[test]
fn single_tap_confirms_after_interval_or_cancels_on_double_tap_and_tap_drag() {
    let mut options = GestureOptions::default();
    options.metrics.double_tap_interval = Duration::from_millis(300);
    let mut rig = Rig::with(&options);
    let pos = p(200.0, 200.0);

    // Lone tap emits Tap immediately, asks for a tick at +300 ms, and confirms SingleTap then.
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position: pos }]);
    assert_eq!(rig.input.next_tick(), Some(NextTick::At(rig.now + 300.0)));
    rig.now += 299.0;
    assert_eq!(rig.input.tick(rig.now), Some(NextTick::At(rig.now + 1.0)));
    assert_eq!(rig.input.take_events(), []);
    rig.now += 1.0;
    assert_eq!(rig.input.tick(rig.now), None);
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 1, position: pos }]);

    // Double tap suppresses SingleTap for the first tap.
    rig.now += 500.0;
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 150.0;
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    assert_eq!(
        rig.input.take_events(),
        [GestureEvent::Tap { id: 1, position: pos }, GestureEvent::DoubleTap { id: 1, position: pos }]
    );
    rig.now += 500.0;
    rig.input.tick(rig.now);
    assert_eq!(rig.input.take_events(), []);

    // Tap-drag suppresses SingleTap for the first tap.
    rig.now += 500.0;
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 150.0;
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.now += 16.0;
    rig.to(1, pos.x, pos.y + 64.0);
    rig.up(1, pos.x, pos.y + 64.0);
    rig.now += 500.0;
    rig.input.tick(rig.now);
    assert_eq!(rig.input.take_events(), []);

    // A far-away second press confirms the earlier tap immediately instead of dropping it.
    rig.now += 500.0;
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 100.0;
    rig.down(2, PointerKind::Touch, 500.0, 500.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 1, position: pos }]);
    rig.up(2, 500.0, 500.0);

    // Zero double_tap_interval confirms SingleTap immediately on lift with no pending tick.
    let mut zero_interval = GestureOptions::default();
    zero_interval.metrics.double_tap_interval = Duration::ZERO;
    let mut rig = Rig::with(&zero_interval);
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    assert_eq!(
        rig.input.take_events(),
        [GestureEvent::Tap { id: 1, position: pos }, GestureEvent::SingleTap { id: 1, position: pos }]
    );
    assert_eq!(rig.input.next_tick(), None);
}

#[test]
fn confirm_tap_ignores_stale_paired_or_already_confirmed_taps() {
    let mut options = GestureOptions::default();
    options.metrics.double_tap_interval = Duration::from_millis(300);
    let mut rig = Rig::with(&options);
    let pos = p(200.0, 200.0);

    // No pending tap.
    assert!(!rig.input.handle(Input::ConfirmTap { id: 1 }, rig.now));
    assert_eq!(rig.input.take_events(), []);

    // Wrong pointer id leaves the pending tap intact.
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 10.0;
    assert!(!rig.input.handle(Input::ConfirmTap { id: 99 }, rig.now));
    assert_eq!(rig.input.take_events(), []);
    assert!(rig.input.next_tick().is_some());

    // ConfirmTap arriving past confirm_at before tick(now) still confirms once, and
    // a subsequent tick emits nothing.
    rig.now += 350.0;
    assert!(rig.input.handle(Input::ConfirmTap { id: 1 }, rig.now));
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 1, position: pos }]);
    assert_eq!(rig.input.tick(rig.now), None);
    assert_eq!(rig.input.take_events(), []);

    // Already confirmed via tick.
    rig.now += 500.0;
    rig.down(2, PointerKind::Touch, pos.x, pos.y);
    rig.up(2, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 300.0;
    rig.input.tick(rig.now);
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 2, position: pos }]);
    assert!(!rig.input.handle(Input::ConfirmTap { id: 2 }, rig.now));
    assert_eq!(rig.input.take_events(), []);

    // Already confirmed via a far-away second press.
    rig.now += 500.0;
    rig.down(3, PointerKind::Touch, pos.x, pos.y);
    rig.up(3, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 50.0;
    rig.down(4, PointerKind::Touch, 500.0, 500.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::SingleTap { id: 3, position: pos }]);
    assert!(!rig.input.handle(Input::ConfirmTap { id: 3 }, rig.now));
    assert_eq!(rig.input.take_events(), []);
    rig.up(4, 500.0, 500.0);
    rig.input.take_events();
    rig.now += 500.0;
    rig.input.tick(rig.now);
    rig.input.take_events();

    // Ignored once a pairing second press is already down (confirm_at is None),
    // leaving both TapDrag and DoubleTap working.
    let before_zoom = rig.zoom();
    rig.down(5, PointerKind::Touch, pos.x, pos.y);
    rig.up(5, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 50.0;
    rig.down(6, PointerKind::Touch, pos.x, pos.y);
    rig.now += 10.0;
    assert!(!rig.input.handle(Input::ConfirmTap { id: 5 }, rig.now));
    assert_eq!(rig.input.take_events(), []);
    rig.up(6, pos.x, pos.y);
    assert_eq!(
        rig.input.take_events(),
        [GestureEvent::Tap { id: 6, position: pos }, GestureEvent::DoubleTap { id: 6, position: pos }]
    );
    rig.settle();
    assert!(rig.zoom() > before_zoom);

    // Same for a pairing mouse second press (Mode::Pressed with confirm_at = None).
    rig.now += 500.0;
    rig.down(7, PointerKind::Mouse, pos.x, pos.y);
    rig.up(7, pos.x, pos.y);
    rig.input.take_events();
    rig.now += 50.0;
    rig.down(8, PointerKind::Mouse, pos.x, pos.y);
    rig.now += 10.0;
    assert!(!rig.input.handle(Input::ConfirmTap { id: 7 }, rig.now));
    assert_eq!(rig.input.take_events(), []);
    rig.up(8, pos.x, pos.y);
    assert_eq!(
        rig.input.take_events(),
        [GestureEvent::Tap { id: 8, position: pos }, GestureEvent::DoubleTap { id: 8, position: pos }]
    );

    // Zero double_tap_interval confirms immediately on lift; a subsequent ConfirmTap is ignored.
    let mut zero_interval = GestureOptions::default();
    zero_interval.metrics.double_tap_interval = Duration::ZERO;
    let mut rig = Rig::with(&zero_interval);
    rig.down(1, PointerKind::Touch, pos.x, pos.y);
    rig.up(1, pos.x, pos.y);
    assert_eq!(
        rig.input.take_events(),
        [GestureEvent::Tap { id: 1, position: pos }, GestureEvent::SingleTap { id: 1, position: pos }]
    );
    assert!(!rig.input.handle(Input::ConfirmTap { id: 1 }, rig.now));
    assert_eq!(rig.input.take_events(), []);
}
