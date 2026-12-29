use glam::Vec2;
use mln_style::constants::EXTENT;
use mln_style::feature::GeometryCoordinate;

use crate::layers::symbol::anchor::{Anchor, line_length, segments};
use crate::layers::symbol::check_max_angle::check_max_angle;

/// The size of a label placed along a line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LineLabel {
    /// The width of the label's shaped text, in shaping units.
    pub(crate) text_width: f32,
    /// The width of the label's shaped icon, in shaping units.
    pub(crate) icon_width: f32,
    /// The text's glyph size, in shaping units.
    pub(crate) glyph_size: f32,
    /// Tile units per shaping unit.
    pub(crate) box_scale: f32,
}

impl LineLabel {
    /// The label's length along the line, in shaping units.
    fn shaped_length(&self) -> f32 {
        self.text_width.max(self.icon_width)
    }

    /// The label's length along the line, in tile units.
    pub(crate) fn length(&self) -> f32 {
        self.shaped_length() * self.box_scale
    }

    /// The stretch of line, in tile units, over which the line's turns may
    /// add up to the maximum angle; 0 for a label without text, whose turns
    /// aren't checked.
    fn angle_window(&self) -> f32 {
        if self.text_width == 0.0 { 0.0 } else { 3.0 / 5.0 * self.glyph_size * self.box_scale }
    }

    /// Whether the label fits on `line` at `anchor` without the line turning
    /// by more than `max_angle` within the angle window.
    fn fits(&self, line: &[GeometryCoordinate], anchor: &Anchor, max_angle: f32) -> bool {
        let window = self.angle_window();
        window == 0.0 || check_max_angle(line, anchor, self.length(), window, max_angle)
    }
}

/// An anchor that [`line_anchors_where`] found, and where it is along its
/// line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LineAnchor {
    /// The anchor, its point rounded to the line's units.
    pub(crate) anchor: Anchor,
    /// The anchor's distance from the line's start, along it.
    pub(crate) distance: f32,
}

/// Writes into `out` the anchors of labels repeated along `line` about every
/// `spacing` tile units whose exact points, before rounding, `keep` keeps, on
/// the parts of the line within the tile where the whole label fits and the
/// line turns by at most `max_angle` radians under it. The first is placed so
/// that labels in an overscaled tile line up with those of its parent. Anchors
/// are chosen as if every anchor were kept, so that keeping a part of the line
/// doesn't move them.
pub(crate) fn line_anchors_where(
    line: &[GeometryCoordinate],
    label: &LineLabel,
    spacing: f32,
    max_angle: f32,
    overscaling: f32,
    keep: impl Fn(Vec2) -> bool,
    out: &mut Vec<LineAnchor>,
) {
    out.clear();
    let Some(&first) = line.first() else {
        return;
    };
    let label_length = label.length();

    // A line that starts on the tile's edge continues from the neighboring
    // tile.
    let continued_line = first.x == 0 || i32::from(first.x) == EXTENT || first.y == 0 || i32::from(first.y) == EXTENT;

    // Keep at least a quarter of the spacing between long labels.
    let spacing = spacing.max(label_length + spacing / 4.0);

    // A line that doesn't continue gets a fixed extra offset, to avoid
    // collisions at T intersections.
    let offset = if continued_line {
        (spacing / 2.0 * overscaling) % spacing
    } else {
        let fixed_extra_offset = label.glyph_size * 2.0;
        ((label.shaped_length() / 2.0 + fixed_extra_offset) * label.box_scale * overscaling) % spacing
    };

    let length = line_length(line);
    let params = Resample { label, spacing, max_angle, length };
    let any_fits = resample(line, offset, &params, &keep, out);
    if !any_fits && !continued_line {
        // Try one anchor in the middle of the line. This matters most for
        // short lines in overscaled tiles, whose offset lines labels up with
        // the parent tile's rather than putting them near the line's start.
        out.clear();
        resample(line, length / 2.0, &params, &keep, out);
    }
}

struct Resample<'a> {
    label: &'a LineLabel,
    spacing: f32,
    max_angle: f32,
    length: f32,
}

/// Appends to `kept` the anchors at `offset` and every `params.spacing` after
/// it along `line` where the label fits and `keep` keeps the exact point.
/// Returns whether the label fit at any anchor, kept or not.
fn resample(
    line: &[GeometryCoordinate],
    offset: f32,
    params: &Resample<'_>,
    keep: &dyn Fn(Vec2) -> bool,
    kept: &mut Vec<LineAnchor>,
) -> bool {
    debug_assert!(params.spacing > 0.0);
    let half_label_length = params.label.length() / 2.0;
    let tile = 0.0..EXTENT as f32;

    let mut any_fits = false;
    let mut segment_start = 0.0;
    let mut next = offset;
    for (i, (a, b)) in segments(line).enumerate() {
        let segment_length = a.distance(b);
        let segment_end = segment_start + segment_length;
        let angle = (b - a).to_angle();
        while next < segment_end {
            let point = a + (b - a) * ((next - segment_start) / segment_length);
            if tile.contains(&point.x)
                && tile.contains(&point.y)
                && next >= half_label_length
                && next + half_label_length <= params.length
            {
                let is_kept = keep(point);
                if is_kept || !any_fits {
                    let rounded = point.round();
                    let anchor = Anchor::new(rounded.x, rounded.y, angle, Some(i));
                    if params.label.fits(line, &anchor, params.max_angle) {
                        any_fits = true;
                        if is_kept {
                            kept.push(LineAnchor { anchor, distance: next });
                        }
                    }
                }
            }
            // In a deeply overscaled tile even a pixel can be smaller
            // than the precision of the distance along the ancestor's line.
            let previous = next;
            next += params.spacing;
            if next == previous {
                return any_fits;
            }
        }
        segment_start = segment_end;
    }
    any_fits
}

/// The anchor of a label at the middle of `line`, if it fits there without
/// the line turning by more than `max_angle` radians under it.
#[must_use]
pub(crate) fn center_anchor(line: &[GeometryCoordinate], label: &LineLabel, max_angle: f32) -> Option<Anchor> {
    let center = line_length(line) / 2.0;
    let mut segment_start = 0.0;
    for (i, (a, b)) in segments(line).enumerate() {
        let segment_length = a.distance(b);
        if segment_start + segment_length > center {
            let point = (a + (b - a) * ((center - segment_start) / segment_length)).round();
            let anchor = Anchor::new(point.x, point.y, (b - a).to_angle(), Some(i));
            return label.fits(line, &anchor, max_angle).then_some(anchor);
        }
        segment_start += segment_length;
    }
    None
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use mln_style::geometry::Point;

    use super::*;

    fn line(points: &[(i16, i16)]) -> Vec<GeometryCoordinate> {
        points.iter().map(|&(x, y)| Point::new(x, y)).collect()
    }

    /// A vertical line of ten vertices from `(1, start)`, which continues
    /// from the next tile when it starts on the tile's edge.
    fn vertical(start: i16) -> Vec<GeometryCoordinate> {
        (start..10 + start).map(|y| Point::new(1, y)).collect()
    }

    const LABEL: LineLabel = LineLabel { text_width: 2.0, icon_width: 1.0, glyph_size: 0.1, box_scale: 1.0 };

    fn up(y: f32, segment: usize) -> Anchor {
        Anchor::new(1.0, y, FRAC_PI_2, Some(segment))
    }

    fn anchors(
        line: &[GeometryCoordinate],
        label: &LineLabel,
        spacing: f32,
        max_angle: f32,
        overscaling: f32,
    ) -> Vec<Anchor> {
        anchors_where(line, label, spacing, max_angle, overscaling, |_| true)
            .into_iter()
            .map(|found| found.anchor)
            .collect()
    }

    fn anchors_where(
        line: &[GeometryCoordinate],
        label: &LineLabel,
        spacing: f32,
        max_angle: f32,
        overscaling: f32,
        keep: impl Fn(Vec2) -> bool,
    ) -> Vec<LineAnchor> {
        let mut out = Vec::new();
        line_anchors_where(line, label, spacing, max_angle, overscaling, keep, &mut out);
        out
    }

    #[test]
    fn resampling_stops_when_spacing_cannot_advance_the_distance() {
        let line = vertical(1);
        let seen = std::cell::Cell::new(false);
        let keep = |_| {
            assert!(!seen.replace(true), "repeated the same anchor");
            true
        };
        let params = Resample { label: &LABEL, spacing: f32::EPSILON, max_angle: PI, length: line_length(&line) };
        let mut kept = Vec::new();
        resample(&line, 4.0, &params, &keep, &mut kept);
        assert_eq!(kept.len(), 1);
    }

    #[test]
    fn line_anchors_repeat_at_the_spacing_where_the_label_fits() {
        assert_eq!(anchors(&vertical(1), &LABEL, 3.0, PI, 1.0), vec![up(2.0, 1), up(5.0, 4), up(8.0, 7)]);
        // Labels longer than three quarters of the spacing keep a
        // quarter of it between them.
        assert_eq!(anchors(&vertical(1), &LABEL, 2.0, PI, 1.0), vec![up(2.0, 1), up(5.0, 3), up(7.0, 6)]);
        // A line that continues from the next tile has no extra offset.
        assert_eq!(anchors(&vertical(0), &LABEL, 3.0, PI, 1.0), vec![up(2.0, 1), up(5.0, 4), up(8.0, 7)]);
        assert_eq!(anchors(&vertical(0), &LABEL, 2.0, PI, 1.0), vec![up(1.0, 1), up(4.0, 3), up(6.0, 6)]);
        // A line too short for the offset gets one label at its middle.
        assert_eq!(anchors(&line(&[(1, 1), (1, 3)]), &LABEL, 2.0, PI, 1.0), vec![up(2.0, 0)]);
    }

    #[test]
    fn keeping_some_anchors_moves_none_and_adds_none() {
        let all = anchors_where(&vertical(1), &LABEL, 3.0, PI, 1.0, |_| true);
        let below = anchors_where(&vertical(1), &LABEL, 3.0, PI, 1.0, |p| p.y > 4.0);
        assert_eq!(below, all[1..]);
        // A line whose labels all lie elsewhere takes no label at its
        // middle.
        assert_eq!(anchors_where(&vertical(1), &LABEL, 3.0, PI, 1.0, |_| false), []);
    }

    #[test]
    fn an_overscaled_tiles_anchors_include_its_parents() {
        let parent = anchors(&vertical(1), &LABEL, 3.0, PI, 1.0);
        let child_label = LineLabel { box_scale: 0.5, ..LABEL };
        let child_anchors = anchors(&vertical(1), &child_label, 1.5, PI, 2.0);
        for anchor in &parent {
            assert!(child_anchors.contains(anchor), "{anchor:?}");
        }
    }

    #[test]
    fn the_center_anchor_is_at_the_middle_of_the_line_if_the_label_fits_there() {
        assert_eq!(
            center_anchor(&line(&[(1, 1), (1, 3), (3, 6), (4, 7)]), &LABEL, PI),
            Some(Anchor::new(2.0, 4.0, 0.982_793_75, Some(1)))
        );
        assert_eq!(
            center_anchor(&line(&[(-10, -10), (5, 5)]), &LABEL, PI),
            Some(Anchor::new(-3.0, -3.0, FRAC_PI_4, Some(0)))
        );
        assert_eq!(center_anchor(&line(&[(1, 1), (1, 3), (3, 3)]), &LABEL, PI / 4.0), None);
    }
}
