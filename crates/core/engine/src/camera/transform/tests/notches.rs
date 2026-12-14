use super::*;

struct Probe {
    axis: Axis,
    notches: Vec<Notch>,
    last: f64,
    start: Instant,
    tracker: AxisTracker,
}

impl Probe {
    fn new(axis: Axis, notches: &[Notch], last: f64) -> Self {
        Self { axis, notches: notches.to_vec(), last, start: Instant::now(), tracker: AxisTracker::default() }
    }

    fn to(&mut self, to: f64, ms: f64) -> Option<(f64, u32)> {
        let from = std::mem::replace(&mut self.last, to);
        self.tracker.sample(self.axis, &self.notches, from, to, self.start + Duration::from_secs_f64(ms / 1000.0))
    }
}

const ZERO: [Notch; 1] = [Notch::NORTH];

#[test]
fn starting_at_a_notch_is_silent_and_jitter_requires_leaving_before_reentry() {
    let mut edge = Probe::new(Axis::Bearing, &ZERO, 1.0);
    assert_eq!(edge.to(-5.0, 0.0), None);
    let mut probe = Probe::new(Axis::Bearing, &ZERO, 0.0);
    assert_eq!(probe.to(0.5, 0.0), None);
    assert_eq!(probe.to(-0.5, 100.0), None);
    assert_eq!(probe.to(-3.0, 200.0), None);
    assert_eq!(probe.to(-0.5, 300.0), Some((0.0, 0)));
    assert_eq!(probe.to(0.5, 400.0), None);
    assert_eq!(probe.to(-0.5, 500.0), None);
}

#[test]
fn crossings_between_samples_report_in_both_directions_across_north() {
    let mut probe = Probe::new(Axis::Bearing, &ZERO, 355.0);
    assert_eq!(probe.to(5.0, 0.0), Some((0.0, 0)));
    assert_eq!(probe.to(355.0, 100.0), Some((0.0, 0)));
    // Bearings past a turn are the same notches.
    assert_eq!(probe.to(725.0, 200.0), Some((0.0, 0)));
}

#[test]
fn offsets_and_layered_notches_report_the_first_listed_kind() {
    let notches = [
        Notch { spacing: 360.0, offset: 32.0, kind: 1 },
        Notch { spacing: 90.0, offset: 32.0, kind: 2 },
        Notch { spacing: 15.0, offset: 32.0, kind: 3 },
    ];
    let mut probe = Probe::new(Axis::Bearing, &notches, 28.0);
    assert_eq!(probe.to(34.0, 0.0), Some((32.0, 1)));
    assert_eq!(probe.to(49.0, 100.0), Some((47.0, 3)));
    assert_eq!(probe.to(124.0, 200.0), Some((122.0, 2)));
}

#[test]
fn fast_moves_coalesce_crossings_without_replaying_suppressed_ones() {
    let mut probe = Probe::new(Axis::Bearing, &ZERO, -5.0);
    assert_eq!(probe.to(5.0, 0.0), Some((0.0, 0)));
    assert_eq!(probe.to(0.5, 10.0), None);
    assert_eq!(probe.to(-0.5, 100.0), None);
    assert_eq!(probe.to(-5.0, 200.0), None);
    assert_eq!(probe.to(5.0, 300.0), Some((0.0, 0)));
}

/// Bearings and turns stay in their ranges, [0°, 360°) and [-180°, 180°),
/// where rounding would put them at the excluded end.
#[test]
fn bearings_and_turns_stay_in_their_ranges() {
    for (bearing, normalized) in [(0.0, 0.0), (370.0, 10.0), (-10.0, 350.0), (-1e-16, 0.0), (360.0, 0.0)] {
        let grid = PeriodicGrid::new(360.0, bearing, true).unwrap();
        assert_eq!(grid.first_after(normalized - 1.0, normalized + 1.0), Some(normalized), "{bearing}");
    }
    for (from, to, turn) in [
        (10.0, 20.0, 10.0),
        (350.0, 10.0, 20.0),
        (10.0, 350.0, -20.0),
        (0.0, 180.0, -180.0),
        (180.000_000_000_000_03, 0.0, -180.0),
    ] {
        assert_eq!(PeriodicGrid::signed_delta(true, from, to), turn, "{from} to {to}");
    }
}

#[test]
fn bearing_notches_lie_every_spacing_from_the_offset_within_one_turn() {
    // From -358°: 2°, 92°, 182° and 272°.
    let mut probe = Probe::new(Axis::Bearing, &[Notch { spacing: 90.0, offset: -358.0, kind: 0 }], 80.0);
    assert_eq!(probe.to(100.0, 0.0), Some((92.0, 0)));
    // A spacing that doesn't divide the circle: 0° and 270° only, so 180°
    // and 540° aren't notches.
    let mut probe = Probe::new(Axis::Bearing, &[Notch { spacing: 270.0, offset: 0.0, kind: 0 }], 170.0);
    assert_eq!(probe.to(190.0, 0.0), None);
    assert_eq!(probe.to(275.0, 100.0), Some((270.0, 0)));
}

#[test]
fn zoom_and_pitch_report_their_notches_without_wrapping() {
    let levels = [Notch { spacing: 1.0, offset: 0.0, kind: 4 }];
    let mut probe = Probe::new(Axis::Zoom, &levels, 12.5);
    assert_eq!(probe.to(13.2, 0.0), Some((13.0, 4)));
    // Back across it, from more than 0.04 levels away, reports it again.
    assert_eq!(probe.to(13.0, 100.0), Some((13.0, 4)));
    assert_eq!(probe.to(13.03, 200.0), None);
    assert_eq!(probe.to(12.99, 300.0), None);
    assert_eq!(probe.to(12.0, 400.0), Some((12.0, 4)));
    // Within 0.02 levels reaches a notch.
    assert_eq!(probe.to(11.5, 500.0), None);
    assert_eq!(probe.to(11.015, 600.0), Some((11.0, 4)));

    let flat = [Notch { spacing: 90.0, offset: 0.0, kind: 5 }];
    let mut probe = Probe::new(Axis::Pitch, &flat, 20.0);
    assert_eq!(probe.to(0.5, 0.0), Some((0.0, 5)));
    let mut probe = Probe::new(Axis::Pitch, &flat, 300.0);
    assert_eq!(probe.to(370.0, 0.0), Some((360.0, 5)));
}

#[test]
fn dense_pitch_grids_report_the_first_notch_beyond_the_starting_band() {
    let grid = [Notch { spacing: 0.02, offset: 0.0, kind: 6 }];
    let mut up = Probe::new(Axis::Pitch, &grid, 10.0);
    assert_eq!(up.to(12.0, 0.0), Some((11.02, 6)));
    let mut down = Probe::new(Axis::Pitch, &grid, 12.0);
    assert_eq!(down.to(10.0, 0.0), Some((10.98, 6)));

    // Sub-ULP spacing finds the next representable notch in both directions,
    // even when `offset` is far from the silent edge.
    for offset in [11.0, 90.0] {
        let sub_ulp = [Notch { spacing: 1e-16, offset, kind: 7 }];
        let mut dense_up = Probe::new(Axis::Pitch, &sub_ulp, 10.0);
        let (value, kind) = dense_up.to(12.0, 0.0).expect("forward sub-ULP notch");
        assert_eq!(kind, 7);
        assert!(value > 11.0 && value <= 13.0, "offset {offset}: {value}");

        let mut dense_down = Probe::new(Axis::Pitch, &sub_ulp, 12.0);
        let (value, kind) = dense_down.to(10.0, 0.0).expect("reverse sub-ULP notch");
        assert_eq!(kind, 7);
        assert!((9.0..11.0).contains(&value), "offset {offset}: {value}");
    }

    // Reverse moves starting 1 ULP past a decimal-offset notch still hit it.
    let fractional = [Notch { spacing: 1.0, offset: 0.1, kind: 9 }];
    let mut rev = Probe::new(Axis::Pitch, &fractional, 5.100_000_000_000_000_5);
    assert_eq!(rev.to(5.05, 0.0), Some((4.1, 9)));
}

#[test]
fn an_unsampled_jump_rebases_the_silent_band_without_clearing_cooldown() {
    let grid = [Notch { spacing: 90.0, offset: 0.0, kind: 8 }];
    let mut probe = Probe::new(Axis::Bearing, &grid, 10.0);
    assert_eq!(probe.to(15.0, 0.0), None);
    // An unsampled camera command jumps to 91.5°; turning back into 90°'s
    // capture range must not be suppressed by the earlier band from 10°..15°.
    probe.last = 91.5;
    assert_eq!(probe.to(90.5, 10.0), Some((90.0, 8)));
    // Cooldown still holds after another unsampled jump within 50 ms.
    probe.last = 181.5;
    assert_eq!(probe.to(180.5, 30.0), None);
    probe.last = 271.5;
    assert_eq!(probe.to(270.5, 65.0), Some((270.0, 8)));
}

#[test]
fn tiny_spacings_stay_bounded() {
    // A tiny spacing checks a bounded number of notches per sample, so a
    // long move returns promptly.
    let mut probe = Probe::new(Axis::Zoom, &[Notch { spacing: 1e-12, offset: 0.0, kind: 1 }], 0.5);
    probe.to(20.5, 0.0);
    let mut probe = Probe::new(Axis::Bearing, &[Notch { spacing: 1e-12, offset: 0.0, kind: 1 }], 0.5);
    probe.to(170.0, 0.0);
}

#[test]
fn an_axis_without_notches_reports_nothing() {
    let mut probe = Probe::new(Axis::Zoom, &[], 10.5);
    assert_eq!(probe.to(11.5, 0.0), None);
}

#[test]
fn set_notches_rejects_invalid_grid_and_preserves_existing() {
    use crate::camera::transform::Transform;
    use crate::camera::{CameraNotches, ConstrainMode};

    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    let invalid = CameraNotches { bearing: vec![Notch { spacing: 0.0, ..Notch::NORTH }], ..CameraNotches::NONE };
    assert!(transform.set_notches(invalid).is_err());
    assert_eq!(**transform.notches(), CameraNotches::default());
}
