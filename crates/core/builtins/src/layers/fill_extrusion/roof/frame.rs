//! A roof's frame: the rectangle around its polygon that its ridge and
//! slopes are laid out in.

use glam::DVec2;

use super::Direction;

/// The smallest extent of a frame that a roof is laid out in, in tile units.
const MIN_HALF_EXTENT: f64 = 1e-6;

/// The rectangle around a polygon that its roof is laid out in. `u` runs
/// along the ridge and `v` across it, the way the main slope faces: a quarter
/// turn from `u`, clockwise on the map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Frame {
    pub(crate) center: DVec2,
    pub(crate) u: DVec2,
    pub(crate) v: DVec2,
    /// Half the rectangle's sides along `u` and along `v`.
    pub(crate) half_u: f64,
    pub(crate) half_v: f64,
}

impl Frame {
    /// The frame of the polygon whose outer ring is `points`: the rectangle
    /// around it with the given bearing, or the smallest rectangle around
    /// it, its ridge along the longer side unless directed across it.
    /// `None` for points without an area. `hull` and `sorted` are scratch vectors.
    pub(crate) fn of(
        points: &[DVec2],
        direction: Direction,
        hull: &mut Vec<DVec2>,
        sorted: &mut Vec<DVec2>,
    ) -> Option<Frame> {
        let u = match direction {
            Direction::Facing(v) => DVec2::new(v.y, -v.x),
            Direction::Automatic | Direction::Along | Direction::Across => {
                convex_hull(points, hull, sorted);
                let axis = longest_axis(hull)?;
                if matches!(direction, Direction::Across) { axis.perp() } else { axis }
            }
        };
        let v = u.perp();
        let (mut min, mut max) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for p in points {
            let local = DVec2::new(p.dot(u), p.dot(v));
            min = min.min(local);
            max = max.max(local);
        }
        let half = (max - min) / 2.0;
        // Not of an empty ring, whose extent isn't a number.
        let has_area = half.x > MIN_HALF_EXTENT && half.y > MIN_HALF_EXTENT && half.is_finite();
        let middle = (min + max) / 2.0;
        has_area.then(|| Frame { center: u * middle.x + v * middle.y, u, v, half_u: half.x, half_v: half.y })
    }

    /// The shorter of the frame's half sides.
    pub(crate) fn half_span(&self) -> f64 {
        self.half_u.min(self.half_v)
    }

    /// The corners of the frame grown by `margin` on every side, in order
    /// around it.
    pub(crate) fn corners(&self, margin: f64) -> [DVec2; 4] {
        let (u, v) = (self.u * (self.half_u + margin), self.v * (self.half_v + margin));
        [self.center - u - v, self.center + u - v, self.center + u + v, self.center - u + v]
    }
}

/// Makes `hull` the convex hull of `points`, without the points on its
/// sides, in the order that keeps its inside on the side of [`DVec2::perp`]
/// of each edge. `sorted` is a vector to sort the points in.
fn convex_hull(points: &[DVec2], hull: &mut Vec<DVec2>, sorted: &mut Vec<DVec2>) {
    sorted.clear();
    sorted.extend_from_slice(points);
    sorted.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    sorted.dedup();
    hull.clear();
    if sorted.len() < 3 {
        hull.extend_from_slice(sorted);
        return;
    }
    // One half of the hull, then the other back, each without its last
    // point, which starts the other.
    let mut half = |points: &mut dyn Iterator<Item = DVec2>| {
        let first = hull.len();
        for p in points {
            while let [.., a, b] = hull[first..]
                && (b - a).perp_dot(p - a) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    };
    half(&mut sorted.iter().copied());
    half(&mut sorted.iter().rev().copied());
}

/// The direction of the longer side of the smallest rectangle around the
/// convex polygon `hull` ([`convex_hull`]), which has a side along one of
/// the polygon's edges: of the two ways along it, the one that points east,
/// or south for a side that runs north to south, so that a polygon has the
/// same axis whichever vertex its ring starts at. `None` for a hull without
/// an area.
fn longest_axis(hull: &[DVec2]) -> Option<DVec2> {
    let count = hull.len();
    if count < 3 {
        return None;
    }
    let farthest = |key: &dyn Fn(DVec2) -> f64| {
        (0..count).max_by(|&i, &j| key(hull[i]).total_cmp(&key(hull[j]))).unwrap_or_default()
    };
    // The hull's vertex after `from` that is farthest along `key`: as the
    // edge turns around the hull, so do the vertices farthest from it.
    let advance = |from: usize, key: &dyn Fn(DVec2) -> f64| {
        let mut at = from;
        for _ in 0..count {
            let next = (at + 1) % count;
            if key(hull[next]) <= key(hull[at]) {
                break;
            }
            at = next;
        }
        at
    };
    let mut best: Option<(f64, DVec2)> = None;
    let (mut ahead, mut across, mut behind) = (0, 0, 0);
    for i in 0..count {
        let (a, b) = (hull[i], hull[(i + 1) % count]);
        let Some(along) = (b - a).try_normalize() else { continue };
        let side = along.perp();
        if best.is_none() {
            ahead = farthest(&|p| p.dot(along));
            across = farthest(&|p| p.dot(side));
            behind = farthest(&|p| -p.dot(along));
        } else {
            ahead = advance(ahead, &|p| p.dot(along));
            across = advance(across, &|p| p.dot(side));
            behind = advance(behind, &|p| -p.dot(along));
        }
        let length = (hull[ahead] - hull[behind]).dot(along);
        let width = (hull[across] - a).dot(side);
        let area = length * width;
        // A rectangle has to be smaller by more than rounding to replace
        // the first one found, so that a square keeps its first edge's.
        if best.is_none_or(|(least, _)| area < least - 1e-9 * least.max(1.0)) {
            best = Some((area, if length >= width { along } else { side }));
        }
    }
    let (area, axis) = best?;
    let axis = if axis.x < -1e-9 || (axis.x.abs() <= 1e-9 && axis.y < 0.0) { -axis } else { axis };
    (area > 0.0).then_some(axis)
}

#[cfg(test)]
mod tests {
    use glam::DVec2;

    use super::{Direction, Frame};

    fn frame(points: &[DVec2], facing: Option<DVec2>) -> Option<Frame> {
        Frame::of(points, facing.map_or(Direction::Automatic, Direction::Facing), &mut Vec::new(), &mut Vec::new())
    }

    fn points(points: &[(f64, f64)]) -> Vec<DVec2> {
        points.iter().map(|&(x, y)| DVec2::new(x, y)).collect()
    }

    #[test]
    fn a_frame_has_the_same_axes_whichever_vertex_its_ring_starts_at() {
        let ring = points(&[(0.0, 0.0), (30.0, 0.0), (30.0, 10.0), (0.0, 10.0)]);
        let frames: Vec<Frame> = (0..ring.len())
            .map(|start| {
                let mut turned = ring.clone();
                turned.rotate_left(start);
                frame(&turned, None).expect("a frame")
            })
            .collect();
        assert_eq!(frames[0].u, DVec2::X);
        assert_eq!(frames[0].v, DVec2::Y);
        assert!(frames.iter().all(|frame| *frame == frames[0]));
    }
}
