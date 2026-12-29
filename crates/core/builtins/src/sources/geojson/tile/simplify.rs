//! Ranks a line's points for simplification, by Douglas-Peucker.

use glam::{DVec2, DVec3};

/// Stores the first zoom at which each point's squared distance from the
/// replacement segment exceeds the squared tolerance. Comparing in f64 here
/// keeps the zoom decision exact without storing the distance on every point.
/// `ranges` is a caller-owned scratch stack reused across lines and rings.
pub(super) fn simplify(
    coords: &[[f64; 2]],
    min_zoom: &mut [u8],
    meters: &[f32],
    tolerances: &[f64],
    height_scale: f64,
    ranges: &mut Vec<(usize, usize)>,
) {
    if height_scale == 0.0 || meters.is_empty() {
        let len = coords.len().min(min_zoom.len());
        rank(len, min_zoom, tolerances, ranges, |first, last| {
            let a = DVec2::from_array(coords[first]);
            let b = DVec2::from_array(coords[last]);
            let ab = b - a;
            let ab_len_sq = ab.length_squared();
            move |i| sq_seg_dist_2d(DVec2::from_array(coords[i]), a, b, ab, ab_len_sq)
        });
    } else {
        let len = coords.len().min(min_zoom.len()).min(meters.len());
        let pos = |i: usize| DVec3::new(coords[i][0], coords[i][1], f64::from(meters[i]) * height_scale);
        rank(len, min_zoom, tolerances, ranges, |first, last| {
            let (a, b) = (pos(first), pos(last));
            let ab = b - a;
            let ab_len_sq = ab.length_squared();
            move |i| sq_seg_dist_3d(pos(i), a, b, ab, ab_len_sq)
        });
    }
}

fn rank<F: Fn(usize) -> f64>(
    len: usize,
    min_zoom: &mut [u8],
    tolerances: &[f64],
    ranges: &mut Vec<(usize, usize)>,
    segment: impl Fn(usize, usize) -> F,
) {
    let Some(last) = len.checked_sub(1) else { return };
    min_zoom[0] = 0;
    min_zoom[last] = 0;
    if last <= 1 {
        return;
    }
    let Some(&sq_tolerance) = tolerances.last() else { return };
    ranges.clear();
    ranges.push((0, last));
    while let Some((first, last)) = ranges.pop() {
        let sq_dist = segment(first, last);
        let mid = first + (last - first) / 2;
        let mut farthest = None;
        let mut max_sq_dist = sq_tolerance;
        let mut min_pos_to_mid = 0;
        for i in (first + 1)..last {
            let d = sq_dist(i);
            if d > max_sq_dist {
                farthest = Some(i);
                max_sq_dist = d;
                min_pos_to_mid = i.abs_diff(mid);
            } else if d == max_sq_dist && farthest.is_some() {
                // Of points equally far, take the one nearest the middle, so
                // that degenerate lines don't recurse a level per point
                // (https://github.com/mapbox/geojson-vt/issues/104).
                let pos_to_mid = i.abs_diff(mid);
                if pos_to_mid < min_pos_to_mid {
                    farthest = Some(i);
                    min_pos_to_mid = pos_to_mid;
                }
            }
        }
        if let Some(index) = farthest {
            min_zoom[index] = tolerances.partition_point(|&t| t >= max_sq_dist) as u8;
            if index - first > 1 {
                ranges.push((first, index));
            }
            if last - index > 1 {
                ranges.push((index, last));
            }
        }
    }
}

#[inline]
fn sq_seg_dist_2d(p: DVec2, a: DVec2, b: DVec2, ab: DVec2, ab_len_sq: f64) -> f64 {
    if ab_len_sq == 0.0 {
        return p.distance_squared(a);
    }
    let t = (p - a).dot(ab) / ab_len_sq;
    let nearest = if t > 1.0 {
        b
    } else if t > 0.0 {
        a + ab * t
    } else {
        a
    };
    p.distance_squared(nearest)
}

#[inline]
fn sq_seg_dist_3d(p: DVec3, a: DVec3, b: DVec3, ab: DVec3, ab_len_sq: f64) -> f64 {
    if ab_len_sq == 0.0 {
        return p.distance_squared(a);
    }
    let t = (p - a).dot(ab) / ab_len_sq;
    let nearest = if t > 1.0 {
        b
    } else if t > 0.0 {
        a + ab * t
    } else {
        a
    };
    p.distance_squared(nearest)
}

#[cfg(test)]
#[path = "simplify_test.rs"]
mod tests;
