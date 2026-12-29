use mln_style::feature::{GeometryCollection, GeometryCoordinate};

/// The coordinate, rounded, at which the line from `a0` to `a1` on one axis
/// meets `edge` on the other, along which it goes from `b0` to `b1`.
fn intersect(a0: i16, a1: i16, edge: i16, b0: i16, b1: i16) -> i16 {
    let t = (f32::from(edge) - f32::from(b0)) / (f32::from(b1) - f32::from(b0));
    (f32::from(a0) + (f32::from(a1) - f32::from(a0)) * t).round() as i16
}

/// Cuts `segment` where it leaves the side of an edge where `inside` holds,
/// with `cut` giving the point where it crosses the edge. False if the
/// segment is entirely outside.
fn clip_segment(
    segment: &mut [GeometryCoordinate; 2],
    inside: impl Fn(GeometryCoordinate) -> bool,
    cut: impl Fn(GeometryCoordinate, GeometryCoordinate) -> GeometryCoordinate,
) -> bool {
    let [p0, p1] = *segment;
    match (inside(p0), inside(p1)) {
        (false, false) => return false,
        (false, true) => segment[0] = cut(p0, p1),
        (true, false) => segment[1] = cut(p0, p1),
        (true, true) => {}
    }
    true
}

/// Clips one segment to a half-open box. A crossing may end on either
/// side, but a segment along the upper bound belongs to the next box
/// unless `include_bottom` keeps segments lying on `y2` (for tiles along
/// the south edge of the world, which have no tile below).
pub(crate) fn clip_to_box(
    mut segment: [GeometryCoordinate; 2],
    x1: i16,
    y1: i16,
    x2: i16,
    y2: i16,
    include_bottom: bool,
) -> Option<[GeometryCoordinate; 2]> {
    let at_x = |x| {
        move |p0: GeometryCoordinate, p1: GeometryCoordinate| {
            GeometryCoordinate::new(x, intersect(p0.y, p1.y, x, p0.x, p1.x))
        }
    };
    let at_y = |y| {
        move |p0: GeometryCoordinate, p1: GeometryCoordinate| {
            GeometryCoordinate::new(intersect(p0.x, p1.x, y, p0.y, p1.y), y)
        }
    };

    (clip_segment(&mut segment, |p| p.x >= x1, at_x(x1))
        && clip_segment(&mut segment, |p| p.y >= y1, at_y(y1))
        && clip_segment(&mut segment, |p| p.x < x2, at_x(x2))
        && clip_segment(&mut segment, |p| if include_bottom { p.y <= y2 } else { p.y < y2 }, at_y(y2)))
    .then_some(segment)
}

/// Reusable flat buffer for [`clip_lines`].
#[derive(Default)]
pub(crate) struct ClippedLinesScratch {
    points: Vec<GeometryCoordinate>,
    ranges: Vec<std::ops::Range<usize>>,
}

impl ClippedLinesScratch {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[GeometryCoordinate]> + '_ {
        self.ranges.iter().map(|range| &self.points[range.clone()])
    }

    pub(crate) fn shrink_to(&mut self, max_points: usize, max_ranges: usize) {
        self.points.clear();
        self.points.shrink_to(max_points);
        self.ranges.clear();
        self.ranges.shrink_to(max_ranges);
    }
}

/// Clips `lines` to the box `[x1, x2) × [y1, y2)` into `out`. A segment that
/// crosses the box is cut where it meets an edge, so it can end on `x2` or
/// `y2`. Consecutive clipped segments that meet are joined into one line,
/// also across the input lines.
pub(crate) fn clip_lines(
    lines: &GeometryCollection,
    x1: i16,
    y1: i16,
    x2: i16,
    y2: i16,
    out: &mut ClippedLinesScratch,
) {
    out.points.clear();
    out.ranges.clear();
    for line in lines.iter() {
        for segment in line.windows(2) {
            let Some([p0, p1]) = clip_to_box([segment[0], segment[1]], x1, y1, x2, y2, false) else {
                continue;
            };
            if let Some(last_range) = out.ranges.last_mut()
                && out.points.get(last_range.end.saturating_sub(1)) == Some(&p0)
            {
                out.points.push(p1);
                last_range.end += 1;
            } else {
                let start = out.points.len();
                out.points.push(p0);
                out.points.push(p1);
                out.ranges.push(start..out.points.len());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::layers::test_support::collection;

    #[rstest]
    #[case::crossing_outside_and_entering_from_the_left(
        collection(&[&[(-10, 5), (20, 5)], &[(-10, -10), (-5, -5)], &[(-5, 0), (5, 10)]]),
        collection(&[&[(0, 5), (10, 5)], &[(0, 5), (5, 10)]]),
    )]
    #[case::leaving_and_coming_back(
        collection(&[&[(1, 1), (2, 2), (3, 3), (20, 3), (20, 4), (4, 4)]]),
        collection(&[&[(1, 1), (2, 2), (3, 3), (10, 3)], &[(10, 4), (4, 4)]]),
    )]
    fn lines_are_clipped_to_the_box_and_joined_where_they_stay_in_it(
        #[case] lines: GeometryCollection,
        #[case] expected: GeometryCollection,
    ) {
        let mut scratch = ClippedLinesScratch::default();
        clip_lines(&lines, 0, 0, 10, 10, &mut scratch);
        let actual: GeometryCollection = scratch.iter().map(<[GeometryCoordinate]>::to_vec).collect::<Vec<_>>().into();
        assert_eq!(actual, expected);
    }

    #[test]
    fn clip_to_box_keeps_bottom_edge_segments_only_when_requested() {
        let on_bottom = [GeometryCoordinate::new(2, 10), GeometryCoordinate::new(8, 10)];
        let below_bottom = [GeometryCoordinate::new(2, 11), GeometryCoordinate::new(8, 11)];
        let crossing_bottom = [GeometryCoordinate::new(0, 6), GeometryCoordinate::new(4, 14)];

        assert_eq!(clip_to_box(on_bottom, 0, 0, 10, 10, false), None);
        assert_eq!(clip_to_box(on_bottom, 0, 0, 10, 10, true), Some(on_bottom));
        assert_eq!(clip_to_box(below_bottom, 0, 0, 10, 10, true), None);
        assert_eq!(
            clip_to_box(crossing_bottom, 0, 0, 10, 10, true),
            Some([GeometryCoordinate::new(0, 6), GeometryCoordinate::new(2, 10)])
        );
    }
}
