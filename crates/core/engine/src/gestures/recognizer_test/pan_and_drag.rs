use super::*;

#[test]
fn dragging_pans_and_glides_on() {
    let mut rig = Rig::new();
    let ground = rig.unproject(p(400.0, 300.0));
    rig.down(1, PointerKind::Mouse, 400.0, 300.0);
    assert!(rig.input.camera.is_gesture_in_progress());
    for i in 1..=10 {
        rig.now += 16.0;
        rig.to(1, 400.0 + 10.0 * f64::from(i), 300.0);
        rig.frame();
    }
    // The ground under the pointer follows it.
    let under = rig.project(ground);
    assert!(distance(under, p(500.0, 300.0)) < 1e-6, "{under:?}");
    rig.up(1, 500.0, 300.0);
    // The gesture lasts until its glide ends.
    assert!(rig.input.camera.is_gesture_in_progress());
    let frames = rig.settle();
    assert!(!rig.input.camera.is_gesture_in_progress());
    // 10 px every 32 ms, released a frame after the last move: the window
    // starts at the move 112 ms before the release, 30 px back, so
    // 267.9 px/s on average. The pan friction (half-life
    // 140 ms, stopping at 10 px/s) glides (267.9 − 10) / (ln 2 / 0.14 s) =
    // 52.1 px over ln(26.79) / (ln 2 / 0.14 s) = 664 ms.
    assert!((40..=43).contains(&frames), "momentum runs for a while: {frames}");
    let after = rig.project(ground);
    let glide = (30.0 / 0.112 - 10.0) / (std::f64::consts::LN_2 / 0.14);
    assert_abs_diff_eq!(after.x, 500.0 + glide, epsilon = 0.01);
    assert_abs_diff_eq!(after.y, 300.0, epsilon = 1e-6);
    assert!(rig.input.take_events().is_empty(), "a drag isn't a click");
}

#[test]
fn holding_still_before_release_stops_momentum() {
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Mouse, 400.0, 300.0);
    rig.now += 16.0;
    rig.to(1, 450.0, 300.0);
    rig.now += 300.0;
    rig.up(1, 450.0, 300.0);
    assert!(!rig.input.camera.in_transition());
    assert!(!rig.input.camera.is_gesture_in_progress());
}

#[test]
fn a_fling_during_a_pointer_gesture_does_nothing() {
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Mouse, 400.0, 300.0);
    rig.now += 16.0;
    rig.to(1, 450.0, 300.0);
    assert!(!rig.delta_end(Some(Fling { pan: p(1000.0, 0.0), ..Fling::default() })));
    assert!(rig.input.is_active());
}

/// Flings from `x` to the right at 10 px per 16 ms (625 px/s) and runs
/// `frames` frames of its glide.
fn fling_and_glide(rig: &mut Rig, x: f64, direction: f64, frames: u32) {
    rig.down(1, PointerKind::Mouse, x, 300.0);
    for i in 1..=8 {
        rig.now += 16.0;
        rig.to(1, x + direction * 10.0 * f64::from(i), 300.0);
    }
    rig.up(1, x + direction * 80.0, 300.0);
    for _ in 0..frames {
        rig.frame();
    }
}

#[test]
fn a_flick_that_catches_a_glide_carries_its_speed() {
    let mut rig = Rig::new();
    let alone = rig.fling(100.0, 10.0);
    // 10 px per 16 ms is 625 px/s.
    assert_abs_diff_eq!(alone, glide(625.0), epsilon = 0.01);

    // Caught 96 ms into its glide, which has slowed to 625 · 2^(−96/140)
    // px/s, a flick the same way adds that speed.
    let mut rig = Rig::new();
    fling_and_glide(&mut rig, 100.0, 1.0, 6);
    let again = rig.fling(300.0, 10.0);
    let caught = 625.0 * (-0.096 / 0.14f64).exp2();
    assert_abs_diff_eq!(again, glide(625.0 + caught), epsilon = 0.01);

    // A flick the other way adds nothing.
    let mut rig = Rig::new();
    fling_and_glide(&mut rig, 300.0, -1.0, 6);
    let back = rig.fling(100.0, 10.0);
    assert_abs_diff_eq!(back, alone, epsilon = 0.01);

    // Repeated flicks compound up to the pan's 10 000 px/s cap at most.
    let mut rig = Rig::new();
    for _ in 0..20 {
        fling_and_glide(&mut rig, 100.0, 1.0, 1);
    }
    let compounded = rig.fling(300.0, 10.0);
    assert!(compounded > again && compounded <= glide(10_000.0) + 0.01, "{compounded}");

    // A glide that a command stopped before the press carries nothing.
    let mut rig = Rig::new();
    fling_and_glide(&mut rig, 100.0, 1.0, 6);
    rig.input.camera.cancel_transitions_with_id(GestureOptions::default().transition_id);
    let after_cancel = rig.fling(300.0, 10.0);
    assert_abs_diff_eq!(after_cancel, alone, epsilon = 0.01);

    // Off, each release glides at its own speed.
    let mut rig = Rig::with(&GestureOptions { carry_caught_glide: false, ..GestureOptions::default() });
    fling_and_glide(&mut rig, 100.0, 1.0, 6);
    let own = rig.fling(300.0, 10.0);
    assert_abs_diff_eq!(own, alone, epsilon = 0.01);
}

#[test]
fn a_tap_that_catches_a_zoom_in_glide_stops_it() {
    let mut rig = Rig::new();
    for _ in 0..8 {
        rig.now += 16.0;
        rig.pinch(2f64.powf(0.05), 0.0);
    }
    assert!(rig.delta_end(None));
    rig.frame();
    rig.frame();
    assert!(rig.input.camera.in_transition());

    // A tap catches the zoom-in glide and must not restart it on lift.
    rig.down(1, PointerKind::Touch, 400.0, 300.0);
    rig.now += 16.0;
    rig.up(1, 400.0, 300.0);
    let caught_zoom = rig.zoom();
    assert!(!rig.input.camera.in_transition());
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), caught_zoom, epsilon = 1e-9);
}

#[test]
fn braking_before_the_release_still_glides_forward() {
    // 50 px in 16 ms, then 2 px more 8 ms later, released 1 ms after. A
    // least-squares quadratic read that as −2750 px/s, a glide backwards;
    // the average is 52 px in 25 ms.
    let mut rig = Rig::new();
    let ground = rig.unproject(p(100.0, 300.0));
    rig.down(1, PointerKind::Mouse, 100.0, 300.0);
    rig.now += 16.0;
    rig.to(1, 150.0, 300.0);
    rig.now += 8.0;
    rig.to(1, 152.0, 300.0);
    rig.now += 1.0;
    rig.up(1, 152.0, 300.0);
    rig.settle();
    let moved = rig.project(ground).x - 152.0;
    assert_abs_diff_eq!(moved, glide(52.0 / 0.025), epsilon = 0.01);
}

#[test]
fn a_short_flick_glides_at_its_average_speed() {
    // Speeding up, x = t² / 60 px over 60 ms: 60 px in 60 ms is 1000 px/s,
    // though the final slope is 2000 px/s, which a least-squares quadratic
    // reads.
    let mut rig = Rig::new();
    let ground = rig.unproject(p(100.0, 300.0));
    rig.down(1, PointerKind::Mouse, 100.0, 300.0);
    for i in 1..=6 {
        let t = 10.0 * f64::from(i);
        rig.now += 10.0;
        rig.to(1, 100.0 + t * t / 60.0, 300.0);
    }
    rig.up(1, 160.0, 300.0);
    rig.settle();
    let moved = rig.project(ground).x - 160.0;
    assert_abs_diff_eq!(moved, glide(1000.0), epsilon = 0.01);
}

#[test]
fn turning_near_north_settles_on_north() {
    let turn = |rig: &mut Rig, degrees: f64| {
        rig.down(1, PointerKind::Touch, 300.0, 300.0);
        rig.down(2, PointerKind::Touch, 500.0, 300.0);
        for i in 1..=10 {
            let angle = -(f64::from(i) / 10.0 * degrees).to_radians();
            let (dx, dy) = (angle.cos() * 100.0, angle.sin() * 100.0);
            rig.now += 16.0;
            rig.to(1, 400.0 - dx, 300.0 - dy);
            rig.to(2, 400.0 + dx, 300.0 + dy);
        }
    };
    let mut rig = Rig::new();
    // Turn 19.5° counterclockwise: 14° arm the rotation, 5.5° turn the map.
    turn(&mut rig, 19.5);
    let turned = rig.bearing();
    assert!((3.0..7.0).contains(&turned), "{turned}");
    // Held still, then released: no glide, but the bearing settles.
    rig.now += 300.0;
    rig.up(1, 0.0, 0.0);
    rig.up(2, 0.0, 0.0);
    let frames = rig.settle();
    assert_abs_diff_eq!(rig.bearing(), 0.0, epsilon = 1e-9);
    assert!((17..=20).contains(&frames), "300 ms: {frames}");

    // Beyond 7°, it stays.
    let mut rig = Rig::new();
    turn(&mut rig, 30.0);
    rig.now += 300.0;
    let turned = rig.bearing();
    rig.up(1, 0.0, 0.0);
    rig.up(2, 0.0, 0.0);
    rig.settle();
    assert!(turned > 7.0 && rig.bearing() == turned, "{turned}");
}

#[test]
fn a_box_zoom_drag_zooms_to_its_box() {
    let mut rig = Rig::new();
    let zoom = rig.zoom();
    let middle = rig.unproject(p(300.0, 250.0));
    rig.down_with(1, PointerKind::Mouse, 100.0, 100.0, BOX);
    rig.now += 16.0;
    rig.to(1, 500.0, 400.0);
    assert_eq!(rig.input.box_zoom(), Some([p(100.0, 100.0), p(500.0, 400.0)]));
    // The box draws; the map stays.
    assert_eq!(rig.zoom(), zoom);
    rig.up(1, 500.0, 400.0);
    assert_eq!(rig.input.box_zoom(), None);
    rig.settle();
    // 400 × 300 px in 800 × 600: one level in, on the box's middle.
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);
    let at = rig.project(middle);
    assert!(distance(at, p(400.0, 300.0)) < 1e-6, "{at:?}");
    assert!(rig.input.take_events().is_empty(), "a box isn't a tap");

    // Cancelling the pointer, as a host does on Escape, drops it.
    rig.down_with(1, PointerKind::Mouse, 100.0, 100.0, BOX);
    rig.to(1, 300.0, 300.0);
    rig.send(Input::PointerCancel { id: 1 });
    assert_eq!(rig.input.box_zoom(), None);
    rig.settle();
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);
}

#[test]
fn a_drag_reads_its_modes_as_it_starts() {
    // Held keys select modes for every pointer: pressing, then holding the
    // key, then moving draws a box.
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Mouse, 100.0, 100.0);
    rig.send(Input::Modes(BOX));
    rig.to(1, 300.0, 300.0);
    assert_eq!(rig.input.box_zoom(), Some([p(100.0, 100.0), p(300.0, 300.0)]));
    // A change mid-drag doesn't switch it.
    rig.send(Input::Modes(ROTATE));
    rig.to(1, 400.0, 300.0);
    assert_eq!(rig.input.box_zoom(), Some([p(100.0, 100.0), p(400.0, 300.0)]));
    assert_eq!(rig.bearing(), 0.0);
    rig.send(Input::PointerCancel { id: 1 });

    // Rotating wins over a box.
    rig.send(Input::Modes(BOX));
    rig.down_with(1, PointerKind::Mouse, 400.0, 300.0, ROTATE);
    rig.to(1, 450.0, 300.0);
    assert_eq!(rig.input.box_zoom(), None);
    assert!(rig.bearing() > 20.0, "{}", rig.bearing());
}

#[test]
fn gestures_and_their_steps_report_themselves_as_gestures() {
    use crate::map::CameraChangeSource::{Gesture, Momentum};
    let mut rig = Rig::new();
    let take = |rig: &mut Rig| {
        std::mem::take(&mut rig.input.camera.changes).into_iter().map(|change| change.source).collect::<Vec<_>>()
    };

    // A drag and its glide.
    rig.fling(100.0, 10.0);
    let seen = take(&mut rig);
    assert!(seen[..seen.len() - 1].iter().all(|&s| s == Gesture), "{seen:?}");
    assert_eq!(seen.last(), Some(&Momentum));

    // A key's delta: a gesture until it idles.
    rig.send(key(p(100.0, 0.0), 0.0, 0.0));
    assert!(rig.input.camera.is_gesture_in_progress());
    rig.settle();
    assert!(!rig.input.camera.is_gesture_in_progress());
    assert!(take(&mut rig).iter().all(|&s| s == Gesture));
}

#[test]
fn gestures_report_the_parts_of_the_camera_they_move() {
    let mut rig = Rig::new();
    let take = |rig: &mut Rig| {
        std::mem::take(&mut rig.input.camera.changes)
            .into_iter()
            .fold(CameraParts::default(), |parts, change| parts | change.parts)
    };

    // A drag and its glide pan.
    rig.fling(100.0, 10.0);
    assert_eq!(take(&mut rig), CameraParts { pan: true, ..CameraParts::default() });

    // A double tap zooms about where it is, which doesn't pan.
    rig.now += 1000.0;
    for _ in 0..2 {
        rig.now += 100.0;
        rig.down(1, PointerKind::Mouse, 201.0, 200.0);
        rig.up(1, 201.0, 200.0);
    }
    rig.settle();
    assert_eq!(take(&mut rig), CameraParts { zoom: true, ..CameraParts::default() });

    // A platform pinch zooms and turns about its center, and glides on.
    for _ in 0..10 {
        rig.now += 16.0;
        rig.pinch(2f64.powf(0.05), -2.0);
    }
    rig.delta_end(None);
    rig.settle();
    assert_eq!(take(&mut rig), CameraParts { zoom: true, bearing: true, ..CameraParts::default() });

    // Two fingers that move apart and turn pan too, as their midpoint moves.
    rig.now += 1000.0;
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 500.0, 300.0);
    for i in 1..=10 {
        let t = f64::from(i) / 10.0;
        rig.now += 16.0;
        rig.to(1, 300.0 - 50.0 * t, 300.0 - 50.0 * t);
        rig.to(2, 500.0 + 50.0 * t, 300.0 + 50.0 * t);
        rig.frame();
    }
    rig.now += 500.0;
    rig.up(1, 250.0, 250.0);
    rig.up(2, 550.0, 350.0);
    rig.settle();
    assert_eq!(take(&mut rig), CameraParts { pan: true, zoom: true, bearing: true, pitch: false });

    // A key tilts.
    rig.send(key(p(0.0, 0.0), 0.0, 5.0));
    rig.settle();
    assert_eq!(take(&mut rig), CameraParts { pitch: true, ..CameraParts::default() });
}

// A mouse drag on the globe turns it around the cursor, as
// Transform::move_by_with_anchor does with it, and not around the view
// center.
#[test]
fn a_drag_on_the_globe_turns_it_around_the_cursor() {
    let globe = |transform: &mut Transform| {
        transform.set_projection(ViewProjection::vertical_perspective());
        transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(30.0, 20.0).unwrap()),
            zoom: Some(1.0),
            ..Default::default()
        });
    };
    let mut rig = Rig::new();
    globe(&mut rig.input.camera);
    let mut direct = transform();
    globe(&mut direct);
    let mut centered = transform();
    globe(&mut centered);
    rig.down(1, PointerKind::Mouse, 480.0, 240.0);
    for i in 1..=10 {
        rig.now += 16.0;
        let cursor = p(480.0 + 6.0 * f64::from(i), 240.0 + 3.0 * f64::from(i));
        rig.to(1, cursor.x, cursor.y);
        direct.move_by_with_anchor(&p(6.0, 3.0), Some(cursor), &AnimationOptions::default()).unwrap();
        centered.move_by(&p(6.0, 3.0), &AnimationOptions::default()).unwrap();
    }
    let center = |transform: &Transform| transform.view().center(WrapMode::Unwrapped);
    assert_eq!(center(&rig.input.camera), center(&direct));
    let (dragged, around_the_center) = (center(&rig.input.camera), center(&centered));
    assert!(
        (dragged.latitude() - around_the_center.latitude()).abs() > 0.5
            || (dragged.longitude() - around_the_center.longitude()).abs() > 0.5,
        "{dragged:?} {around_the_center:?}"
    );
}

// A release glides on from where its pan was held: a mouse's last position,
// two fingers' midpoint, the platform's deltas' anchor, or its fling's.
#[test]
fn a_release_carries_where_its_pan_was_held() {
    type Gesture = fn(&mut Rig);
    let gestures: [(&str, Gesture, ScreenCoordinate); 4] = [
        (
            "mouse",
            |rig| {
                rig.down(1, PointerKind::Mouse, 400.0, 300.0);
                for i in 1..=8 {
                    rig.now += 16.0;
                    rig.to(1, 400.0 + 10.0 * f64::from(i), 300.0);
                }
                rig.up(1, 480.0, 300.0);
            },
            p(480.0, 300.0),
        ),
        (
            "two fingers",
            |rig| {
                rig.down(1, PointerKind::Touch, 300.0, 300.0);
                rig.down(2, PointerKind::Touch, 500.0, 300.0);
                for i in 1..=8 {
                    rig.now += 16.0;
                    rig.to(1, 300.0 + 10.0 * f64::from(i), 300.0 + 5.0 * f64::from(i));
                    rig.to(2, 500.0 + 10.0 * f64::from(i), 300.0 + 5.0 * f64::from(i));
                }
                rig.up(1, 380.0, 340.0);
                rig.up(2, 580.0, 340.0);
            },
            p(480.0, 340.0),
        ),
        (
            "deltas",
            |rig| {
                for _ in 0..8 {
                    rig.now += 16.0;
                    let pan = p(10.0, 0.0);
                    rig.send(Input::Delta {
                        anchor: Some(p(200.0, 150.0)),
                        discrete: false,
                        pan,
                        zoom: 0.0,
                        bearing: 0.0,
                        pitch: 0.0,
                    });
                }
                assert!(rig.delta_end(None));
            },
            p(200.0, 150.0),
        ),
        (
            "fling",
            |rig| {
                assert!(rig.delta_end(Some(Fling {
                    pan: p(1000.0, 0.0),
                    anchor: Some(p(250.0, 350.0)),
                    ..Fling::default()
                })));
            },
            p(250.0, 350.0),
        ),
    ];
    for (name, gesture, held) in gestures {
        let mut rig = Rig::new();
        gesture(&mut rig);
        let momentum = rig.input.camera.released.unwrap_or_else(|| panic!("{name}: no release"));
        assert!(momentum.pan.is_some(), "{name}: no glide");
        assert_eq!(momentum.pan_anchor, Some(held), "{name}");
    }
}

/// `turns` times around a circle of `radius` px that starts and ends at
/// `start`, its points at most `step` px apart.
fn circles(start: ScreenCoordinate, radius: f64, turns: f64, step: f64) -> Vec<ScreenCoordinate> {
    let steps = (turns * std::f64::consts::TAU * radius / step).ceil();
    (0..=steps as u32)
        .map(|i| {
            let angle = turns * std::f64::consts::TAU * f64::from(i) / steps;
            p(start.x - radius + radius * angle.cos(), start.y + radius * angle.sin())
        })
        .collect()
}

/// Drags the mouse along `path`, without releasing it; returns the farthest
/// the location under the press got from the pointer, in px.
fn drag_drift(rig: &mut Rig, path: &[ScreenCoordinate]) -> f64 {
    let ground = rig.unproject(path[0]);
    rig.down(1, PointerKind::Mouse, path[0].x, path[0].y);
    let mut drift = 0.0f64;
    for at in &path[1..] {
        rig.now += 16.0;
        rig.to(1, at.x, at.y);
        drift = drift.max(distance(rig.project(ground), *at));
    }
    drift
}

// With the bearing held, each step of a drag on the globe loses
// the turn its rotation would give the bearing. Left at that, the location
// grabbed ends these drags tens to hundreds of pixels from the pointer at
// zoom 2, and up to 50 px at zoom 6. The zoom follows the center's latitude
// through the drag, to keep the planet's size; the location is held at that
// zoom.
#[test]
fn a_drag_on_the_globe_holds_the_location_it_grabbed() {
    let paths = [
        ("across", line(p(250.0, 300.0), p(550.0, 300.0), 4.0)),
        ("across, above the center", line(p(250.0, 220.0), p(550.0, 220.0), 4.0)),
        ("diagonal", line(p(300.0, 200.0), p(520.0, 420.0), 4.0)),
        ("north", line(p(400.0, 250.0), p(430.0, 500.0), 4.0)),
        ("circles", circles(p(460.0, 300.0), 60.0, 3.0, 4.0)),
        ("wide circles", circles(p(520.0, 300.0), 120.0, 5.0, 4.0)),
        ("wide circles, coarse steps", circles(p(520.0, 300.0), 120.0, 5.0, 20.0)),
    ];
    // At zoom 2 with a pitch, the pointer of most of these is at the planet's
    // edge or off it, where the drag doesn't hold.
    for (zoom, pitch) in [(2.0, 0.0), (6.0, 0.0), (6.0, 45.0)] {
        for (name, path) in &paths {
            if zoom == 2.0 && *name == "north" {
                // Ends with the center near the pole.
                continue;
            }
            let mut rig = globe_rig(30.0, zoom, pitch);
            let drift = drag_drift(&mut rig, path);
            assert!(drift < 0.01, "{name} at zoom {zoom}, pitch {pitch}: {drift} px");
            assert_abs_diff_eq!(rig.bearing(), 0.0, epsilon = 1e-9);
        }
    }
    let mut rig = globe_rig(60.0, 2.0, 0.0);
    let drift = drag_drift(&mut rig, &paths[5].1);
    assert!(drift < 0.01, "at latitude 60: {drift} px");
    // A drag that returns to its press returns the camera.
    let center = rig.input.camera.view().center(WrapMode::Unwrapped);
    assert_abs_diff_eq!(center.latitude(), 60.0, epsilon = 1e-6);
    assert_abs_diff_eq!(center.longitude(), 20.0, epsilon = 1e-6);
    assert_abs_diff_eq!(rig.zoom(), 2.0, epsilon = 1e-6);
}

// Where a drag on the globe can't hold its location (the pointer
// at the planet's edge or off it, the center near a pole, a location that
// would turn the planet much faster than the pointer moves), it carries on
// as a drag that doesn't, and takes hold again when it can. Neither change
// jumps: the center moves no more than a few px along the surface per px of
// pointer travel.
#[test]
fn a_drag_on_the_globe_changes_how_it_holds_without_a_jump() {
    let cases = [
        ("off the planet", 30.0, 1.0, 0.0, p(400.0, 300.0), p(720.0, 300.0)),
        ("off the planet, diagonal", 30.0, 1.0, 0.0, p(380.0, 320.0), p(640.0, 80.0)),
        ("a high-latitude location sideways", 50.0, 2.0, 0.0, p(400.0, 130.0), p(700.0, 130.0)),
        ("a location near the pole sideways", 40.0, 2.0, 0.0, p(430.0, 60.0), p(100.0, 100.0)),
        ("to the pole", 60.0, 2.0, 0.0, p(380.0, 200.0), p(420.0, 520.0)),
        ("pitched, to the horizon", 30.0, 2.0, 45.0, p(400.0, 450.0), p(520.0, 230.0)),
        ("pitched, sideways", 30.0, 2.0, 45.0, p(200.0, 400.0), p(700.0, 330.0)),
        ("to the south pole", -60.0, 3.0, 30.0, p(380.0, 400.0), p(420.0, 20.0)),
    ];
    for (name, latitude, zoom, pitch, from, to) in cases {
        let mut rig = globe_rig(latitude, zoom, pitch);
        // There and back.
        let mut path = line(from, to, 1.0);
        path.extend(line(to, from, 1.0).into_iter().skip(1));
        rig.down(1, PointerKind::Mouse, from.x, from.y);
        // The first step that moves the map is the jump past the click
        // tolerance, from the press.
        let mut last = from;
        let mut fastest = 0.0f64;
        for at in &path[1..] {
            rig.now += 16.0;
            let before = rig.input.camera.view().center(WrapMode::Unwrapped);
            let radius = 512.0 * rig.zoom().exp2()
                / std::f64::consts::TAU
                / before.latitude().to_radians().cos().max(85.051_129f64.to_radians().cos());
            rig.to(1, at.x, at.y);
            let after = rig.input.camera.view().center(WrapMode::Unwrapped);
            if after == before {
                continue;
            }
            let (a, b) = (before.latitude().to_radians(), after.latitude().to_radians());
            let turn = (a.sin() * b.sin()
                + a.cos() * b.cos() * (after.longitude() - before.longitude()).to_radians().cos())
            .clamp(-1.0, 1.0)
            .acos();
            fastest = fastest.max(turn * radius / distance(*at, last));
            last = *at;
        }
        assert!(fastest > 0.5, "{name}: {fastest}");
        assert!(fastest < 5.0, "{name}: the center moved {fastest} px per px");
    }
}

// A second finger landing, and the pinch that follows, take the
// drag's hold over without moving the map back to where the first finger
// grabbed it.
#[test]
fn a_finger_landing_in_a_globe_drag_doesnt_jump() {
    let mut rig = globe_rig(30.0, 2.0, 0.0);
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    for i in 1..=20 {
        rig.now += 16.0;
        rig.to(1, 300.0 + 4.0 * f64::from(i), 300.0);
    }
    rig.down(2, PointerKind::Touch, 500.0, 200.0);
    let ground = rig.unproject(p(440.0, 250.0));
    for i in 1..=20 {
        rig.now += 16.0;
        let shift = 4.0 * f64::from(i);
        let before = rig.project(ground);
        rig.to(1, 380.0 + shift, 300.0);
        rig.to(2, 500.0 + shift, 200.0);
        let step = distance(rig.project(ground), before);
        assert!(step < 6.0, "step {i}: {step} px");
    }
    // The pan of two fingers holds the location under their middle.
    let drift = distance(rig.project(ground), p(520.0, 250.0));
    assert!(drift < 0.5, "{drift} px");
}

#[test]
fn a_pan_can_glide_as_androids_fling() {
    let mut options = GestureOptions::default();
    options.axes.pan.momentum = Some(MomentumDecay::ANDROID_FLING);
    let mut rig = Rig::with(&options);
    // 500 px/s: Android's fling glides 0.35 × the speed × its duration.
    let past = rig.fling(100.0, 8.0);
    let seconds = 0.555_182 * 0.5f64.powf(0.736_267_6);
    assert_abs_diff_eq!(past, 0.35 * 500.0 * seconds, epsilon = 1.0);
}

#[test]
fn a_cancelled_finger_cancels_the_whole_gesture() {
    // Two fingers that would tap: one is taken away, so the other's lift
    // reports no two-finger tap.
    let mut rig = Rig::new();
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 400.0, 300.0);
    rig.now += 60.0;
    rig.send(Input::PointerCancel { id: 1 });
    rig.up(2, 400.0, 300.0);
    assert_eq!(rig.input.take_events(), []);

    // A delta that joined the gesture stops with it, and the remaining
    // finger moves nothing.
    rig.down(1, PointerKind::Touch, 300.0, 300.0);
    rig.down(2, PointerKind::Touch, 400.0, 300.0);
    rig.send(detents(p(350.0, 300.0), -3.0));
    rig.frame();
    rig.send(Input::PointerCancel { id: 1 });
    let zoom = rig.zoom();
    let ground = rig.unproject(p(400.0, 300.0));
    rig.now += 16.0;
    rig.to(2, 450.0, 300.0);
    rig.up(2, 450.0, 300.0);
    rig.settle();
    assert_eq!(rig.zoom(), zoom);
    assert!(distance(rig.project(ground), p(400.0, 300.0)) < 1e-6);
    assert!(!rig.input.camera.is_gesture_in_progress());
}

/// A rig whose camera is a 256 pixel square view of the identity's world
/// square at zoom 0, centered on the square's north edge, so that the top of
/// the view is north of the square, where no location is.
fn north_of_the_identity_square() -> Rig {
    let mut rig = Rig::new();
    let camera = &mut rig.input.camera;
    camera.set_projection(ViewProjection::planar(crate::tests::crs::identity()));
    camera.resize(Size::new(256, 256)).unwrap();
    camera.jump_to(&CameraOptions {
        center: Some(LatLng::new(90.0, 0.0).unwrap()),
        zoom: Some(0.0),
        ..Default::default()
    });
    camera.take_events();
    rig
}

/// A drag that starts where no location is moves the map as far as the
/// pointer, rather than holding the square's edge under it.
#[test]
fn a_drag_from_north_of_the_identity_square_pans_by_the_distance_dragged() {
    let mut rig = north_of_the_identity_square();
    let pole = LatLng::new(90.0, 0.0).unwrap();
    assert_abs_diff_eq!(128.0, rig.project(pole).y, epsilon = 1e-6);

    rig.down(1, PointerKind::Mouse, 128.0, 40.0);
    rig.now += 16.0;
    rig.to(1, 128.0, 30.0);
    // Held still past the release window, so no glide follows.
    rig.now += 1000.0;
    rig.up(1, 128.0, 30.0);
    rig.settle();

    // At zoom 0 the identity's 180 degrees are 512 pixels.
    let center = rig.input.camera.camera().center.unwrap();
    assert_abs_diff_eq!(90.0 - 10.0 * 180.0 / 512.0, center.latitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(118.0, rig.project(pole).y, epsilon = 1e-6);
}

/// A zoom around a point where no location is zooms around the center,
/// rather than holding the square's edge, which would slide along under the
/// point as the map zooms.
#[test]
fn a_zoom_from_north_of_the_identity_square_zooms_around_the_center() {
    let mut rig = north_of_the_identity_square();
    rig.send(zoom_delta(p(200.0, 40.0), false, 1.0));

    let camera = rig.input.camera.camera();
    assert_abs_diff_eq!(1.0, camera.zoom.unwrap(), epsilon = 1e-6);
    let center = camera.center.unwrap();
    assert_abs_diff_eq!(90.0, center.latitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(0.0, center.longitude(), epsilon = 1e-6);
}

#[test]
fn zero_step_and_box_durations_apply_immediately_and_metrics_control_slop_and_timeouts() {
    let mut options = GestureOptions::default();
    options.gestures.deltas.step_duration = Duration::ZERO;
    options.gestures.box_zoom.duration = Duration::ZERO;
    options.metrics.touch_slop = 20.0;
    options.metrics.pointer_slop = 2.0;
    options.metrics.long_press = Duration::from_millis(250);
    let mut rig = Rig::with(&options);

    // Discrete delta applies immediately when step_duration is zero.
    let zoom = rig.zoom();
    rig.send(Input::Delta { anchor: None, discrete: true, pan: p(0.0, 0.0), zoom: 1.0, bearing: 0.0, pitch: 0.0 });
    assert_abs_diff_eq!(rig.zoom(), zoom + 1.0, epsilon = 1e-9);

    // Box zoom jumps immediately when box_zoom.duration is zero.
    rig.down_action(1, PointerKind::Mouse, 100.0, 100.0, DragAction::BoxZoom, PointerFlags::default());
    rig.to(1, 500.0, 400.0);
    rig.up(1, 500.0, 400.0);
    assert_abs_diff_eq!(rig.zoom(), zoom + 2.0, epsilon = 1e-9);

    // Touch slop 20 px lets a 15 px touch press stay a tap, while mouse slop 2 px drags at 5 px.
    rig.now += 1000.0;
    rig.input.take_events();
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    rig.to(1, 215.0, 200.0);
    rig.up(1, 215.0, 200.0);
    assert_eq!(rig.input.take_events(), [GestureEvent::Tap { id: 1, position: p(215.0, 200.0) }]);

    // Long press fires at the custom 250 ms timeout.
    rig.now += 1000.0;
    rig.input.tick(rig.now);
    rig.input.take_events();
    rig.down(1, PointerKind::Touch, 200.0, 200.0);
    assert_eq!(rig.input.next_tick(), Some(NextTick::At(rig.now + 250.0)));
    rig.now += 250.0;
    rig.input.tick(rig.now);
    assert_eq!(rig.input.take_events(), [GestureEvent::LongPress { id: 1, position: p(200.0, 200.0) }]);
}

#[test]
fn drag_rotate_anchor_and_rates_apply() {
    let mut options = GestureOptions::default();
    options.axes.bearing.detent = None;
    options.gestures.drag.rotate_anchor = GestureAnchor::FocalPoint;
    options.gestures.drag.rotate_bearing_per_px = 1.0;
    options.gestures.drag.rotate_pitch_per_px = 0.5;
    let mut rig = Rig::with(&options);
    let press = p(200.0, 200.0);
    let ground = rig.unproject(press);

    rig.down_action(1, PointerKind::Mouse, press.x, press.y, DragAction::Rotate, PointerFlags::default());
    rig.now += 16.0;
    rig.to(1, press.x + 30.0, press.y + 20.0);
    rig.now += 300.0;
    rig.up(1, press.x + 30.0, press.y + 20.0);
    rig.settle();
    assert_abs_diff_eq!(rig.bearing(), 30.0, epsilon = 1e-6);
    assert_abs_diff_eq!(rig.pitch(), 10.0, epsilon = 1e-6);
    assert!(distance(rig.project(ground), press) < 1e-5, "{:?}", rig.project(ground));
}

#[test]
fn focal_point_rotate_drag_keeps_its_anchor_through_pitch_momentum() {
    let mut options = GestureOptions::default();
    options.gestures.drag.rotate_anchor = GestureAnchor::FocalPoint;
    options.gestures.drag.rotate_pitch_per_px = -0.5;
    let mut rig = Rig::with(&options);
    let press = p(200.0, 200.0);
    let ground = rig.unproject(press);

    rig.down_action(1, PointerKind::Mouse, press.x, press.y, DragAction::Rotate, PointerFlags::default());
    for i in 1..=6 {
        rig.now += 16.0;
        rig.to(1, press.x, press.y - 10.0 * f64::from(i));
    }
    let pitch_at_release = rig.pitch();
    rig.up(1, press.x, press.y - 60.0);
    rig.settle();
    assert!(rig.pitch() > pitch_at_release + 5.0, "glided: {} -> {}", pitch_at_release, rig.pitch());
    assert!(distance(rig.project(ground), press) < 1e-4, "{:?}", rig.project(ground));
}

#[test]
fn deferred_drag_holds_pan_until_decided_then_catches_up_and_glides() {
    let mut options = GestureOptions::default();
    options.axes.bearing.notches.clear();

    // Reference: an immediate Pan drag with the exact same moves.
    let mut immediate = Rig::with(&options);
    immediate.down_action(
        1,
        PointerKind::Touch,
        200.0,
        200.0,
        DragAction::Pan,
        PointerFlags::for_kind(PointerKind::Touch),
    );
    let steps = [(1016.0, 215.0, 200.0), (1032.0, 240.0, 200.0), (1048.0, 275.0, 200.0), (1064.0, 315.0, 200.0)];
    for &(t, x, y) in &steps {
        immediate.now = t;
        immediate.to(1, x, y);
    }
    immediate.now = 1072.0;
    immediate.up(1, 315.0, 200.0);
    immediate.settle();

    // Deferred drag: holds pan across slop and two moves, decides Pan at t=1052, then continues.
    let mut deferred = Rig::with(&options);
    let initial = deferred.center();
    deferred.down_action(
        1,
        PointerKind::Touch,
        200.0,
        200.0,
        DragAction::Defer,
        PointerFlags::for_kind(PointerKind::Touch),
    );
    deferred.now = 1016.0;
    assert!(deferred.input.handle(Input::PointerMove { id: 1, position: p(215.0, 200.0) }, deferred.now));
    assert_eq!(
        deferred.input.take_events(),
        [GestureEvent::DragPending { id: 1, origin: p(200.0, 200.0), position: p(215.0, 200.0) }]
    );
    assert_eq!(deferred.center(), initial);
    assert_eq!(deferred.input.next_tick(), None);

    // Moves while pending still hold the camera and do not re-emit DragPending.
    deferred.now = 1032.0;
    assert!(deferred.input.handle(Input::PointerMove { id: 1, position: p(240.0, 200.0) }, deferred.now));
    deferred.now = 1048.0;
    assert!(deferred.input.handle(Input::PointerMove { id: 1, position: p(275.0, 200.0) }, deferred.now));
    assert_eq!(deferred.center(), initial);
    assert_eq!(deferred.input.take_events(), []);

    // Decision catches up from origin and keeps the buffered velocity samples.
    deferred.now = 1052.0;
    assert!(deferred.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::Pan }, deferred.now));
    assert!(deferred.center().longitude() < initial.longitude());

    deferred.now = 1064.0;
    deferred.to(1, 315.0, 200.0);
    deferred.now = 1072.0;
    deferred.up(1, 315.0, 200.0);
    deferred.settle();

    assert_abs_diff_eq!(deferred.center().longitude(), immediate.center().longitude(), epsilon = 1e-6);
    assert_abs_diff_eq!(deferred.center().latitude(), immediate.center().latitude(), epsilon = 1e-6);
}

#[test]
fn deferred_drag_resolved_to_none_holds_camera_and_fires_even_with_pan_disabled() {
    for (axes_pan, drag_pan) in [(true, true), (false, true), (true, false)] {
        let mut options = GestureOptions::default();
        options.axes.pan.enabled = axes_pan;
        options.gestures.drag.pan = drag_pan;
        let mut rig = Rig::with(&options);
        let initial = rig.center();

        let flags = PointerFlags::for_kind(PointerKind::Touch);
        rig.down_action(1, PointerKind::Touch, 300.0, 300.0, DragAction::Defer, flags);
        rig.now += 16.0;
        rig.to(1, 320.0, 300.0);
        assert_eq!(
            rig.input.take_events(),
            [GestureEvent::DragPending { id: 1, origin: p(300.0, 300.0), position: p(320.0, 300.0) }],
            "axes_pan={axes_pan}, drag_pan={drag_pan}"
        );
        assert!(rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::None }, rig.now));
        rig.now += 16.0;
        rig.to(1, 420.0, 300.0);
        assert_eq!(rig.center(), initial);

        // A second finger with allow_pinch still pinches after DragAction::None.
        let zoom_before = rig.zoom();
        rig.down_action(2, PointerKind::Touch, 520.0, 300.0, DragAction::Defer, flags);
        for i in 1..=6 {
            rig.now += 16.0;
            let spread = 50.0 + 15.0 * f64::from(i);
            rig.to(1, 470.0 - spread, 300.0);
            rig.to(2, 470.0 + spread, 300.0);
        }
        assert!(rig.zoom() > zoom_before + 0.3, "zoom={}", rig.zoom());
        rig.up(1, 330.0, 300.0);
        rig.up(2, 610.0, 300.0);
    }
}

#[test]
fn deferred_drag_supports_rotate_box_zoom_and_held_modes() {
    // Resolving to Rotate catches up bearing and pitch from origin.
    let mut rig = Rig::new();
    let bearing_before = rig.bearing();
    rig.down_action(1, PointerKind::Mouse, 200.0, 200.0, DragAction::Defer, PointerFlags::default());
    rig.now += 16.0;
    rig.to(1, 240.0, 200.0);
    assert_eq!(
        rig.input.take_events(),
        [GestureEvent::DragPending { id: 1, origin: p(200.0, 200.0), position: p(240.0, 200.0) }]
    );
    assert_abs_diff_eq!(rig.bearing(), bearing_before, epsilon = 1e-9);
    assert!(rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::Rotate }, rig.now));
    assert!(rig.bearing().abs() > 10.0, "bearing={}", rig.bearing());
    rig.now += 500.0;
    rig.up(1, 240.0, 200.0);

    // Resolving to BoxZoom activates the box from origin to current position and zooms on lift.
    let mut rig = Rig::new();
    let zoom_before = rig.zoom();
    rig.down_action(1, PointerKind::Mouse, 200.0, 200.0, DragAction::Defer, PointerFlags::default());
    rig.now += 16.0;
    rig.to(1, 300.0, 280.0);
    assert_eq!(rig.input.box_zoom(), None);
    assert!(rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::BoxZoom }, rig.now));
    assert_eq!(rig.input.box_zoom(), Some([p(200.0, 200.0), p(300.0, 280.0)]));
    rig.up(1, 300.0, 280.0);
    rig.settle();
    assert!(rig.zoom() > zoom_before + 1.0, "zoom={}", rig.zoom());

    // Held Modes do not bypass Defer before asking, and apply once resolved to Pan.
    let mut rig = Rig::new();
    rig.input.handle(Input::Modes(ROTATE), rig.now);
    rig.down_action(1, PointerKind::Mouse, 200.0, 200.0, DragAction::Defer, PointerFlags::default());
    rig.now += 16.0;
    rig.to(1, 260.0, 200.0);
    assert_eq!(
        rig.input.take_events(),
        [GestureEvent::DragPending { id: 1, origin: p(200.0, 200.0), position: p(260.0, 200.0) }]
    );
    assert_abs_diff_eq!(rig.bearing(), 0.0, epsilon = 1e-9);
    assert!(rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::Pan }, rig.now));
    assert!(rig.bearing().abs() > 10.0, "bearing={}", rig.bearing());
}

#[test]
fn deferred_drag_can_resolve_before_slop_without_emitting_pending() {
    for (decision, should_move) in [(DragAction::Pan, true), (DragAction::None, false)] {
        let mut rig = Rig::new();
        let initial = rig.center();
        rig.down_action(
            1,
            PointerKind::Touch,
            200.0,
            200.0,
            DragAction::Defer,
            PointerFlags::for_kind(PointerKind::Touch),
        );
        assert!(rig.input.handle(Input::DragDecision { id: 1, drag_action: decision }, rig.now));
        // Duplicate decision after already resolved is ignored.
        assert!(!rig.input.handle(Input::DragDecision { id: 1, drag_action: DragAction::None }, rig.now));
        rig.now += 16.0;
        rig.to(1, 240.0, 200.0);
        assert_eq!(rig.input.take_events(), []);
        assert_eq!(rig.center() != initial, should_move, "decision={decision:?}");
        rig.up(1, 240.0, 200.0);
    }
}
