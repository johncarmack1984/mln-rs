//! Tile-space geometry clipping for polygons, line strings, and points.

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay::{Overlay, ShapeType};
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::i_float::int::point::IntPoint;
use i_overlay::i_shape::int::path::IntPath;
use i_overlay::i_shape::int::shape::IntShape;
use i_overlay::string::clip::{ClipRule, IntClip};
use mln_plugin::PointI16;

use crate::members::ClipMode;

/// Axis-aligned tile-space bounding box `[min_x, min_y, max_x, max_y]`.
pub(crate) type BBox = [i32; 4];

#[inline]
pub(crate) fn bbox_from_i16(b: [i16; 4]) -> BBox {
    [i32::from(b[0]), i32::from(b[1]), i32::from(b[2]), i32::from(b[3])]
}

#[inline]
pub(crate) fn bboxes_overlap(a: BBox, b: BBox) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

fn bbox_union(a: Option<BBox>, b: BBox) -> BBox {
    match a {
        None => b,
        Some(a) => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
    }
}

fn contour_bbox(contour: &[IntPoint]) -> Option<BBox> {
    let first = *contour.first()?;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (first.x, first.y, first.x, first.y);
    for &p in &contour[1..] {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    Some([min_x, min_y, max_x, max_y])
}

fn ring_bbox(ring: &[PointI16]) -> Option<BBox> {
    let first = *ring.first()?;
    let (mut min_x, mut min_y, mut max_x, mut max_y) =
        (i32::from(first.x), i32::from(first.y), i32::from(first.x), i32::from(first.y));
    for &p in &ring[1..] {
        let (x, y) = (i32::from(p.x), i32::from(p.y));
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    Some([min_x, min_y, max_x, max_y])
}

/// Twice the signed area of a closed or open ring in tile space (y-down).
/// Positive for clockwise outer rings in MVT v2 / GeoJSON tile coordinates,
/// negative for counter-clockwise holes.
fn signed_area_2x(ring: &[PointI16]) -> i64 {
    if ring.len() < 3 {
        return 0;
    }
    let mut sum = 0_i64;
    let mut prev = ring[ring.len() - 1];
    for &curr in ring {
        sum += i64::from(prev.x) * i64::from(curr.y) - i64::from(curr.x) * i64::from(prev.y);
        prev = curr;
    }
    sum
}

#[inline]
fn clamp_point(p: IntPoint) -> PointI16 {
    PointI16::new(
        p.x.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
        p.y.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
    )
}

/// Result of clipping one target feature against a [`ClipMask`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ClipOutcome {
    /// Feature was not modified and can pass through untouched.
    Unchanged,
    /// Feature was completely clipped away and should be dropped.
    Dropped,
    /// Feature geometry was replaced with `rings`.
    Replaced(Vec<Vec<PointI16>>),
}

/// Normalized union of all polygon shapes from a tile's auxiliary clip layer.
pub(crate) struct ClipMask {
    shapes: Vec<IntShape<i32>>,
    bboxes: Vec<BBox>,
    union_bbox: Option<BBox>,
}

impl ClipMask {
    /// Builds a normalized clip mask from raw polygon rings collected from the
    /// auxiliary tile. Overlapping clip polygons are unioned into disjoint
    /// canonical shapes (outer CW y-down, holes CCW y-down).
    pub(crate) fn from_rings(rings: &[Vec<PointI16>]) -> Self {
        let total_pts: usize = rings.iter().map(Vec::len).sum();
        if total_pts < 3 {
            return Self { shapes: Vec::new(), bboxes: Vec::new(), union_bbox: None };
        }
        let mut overlay = Overlay::new(total_pts);
        for ring in rings {
            if ring.len() < 3 {
                continue;
            }
            overlay
                .add_path_iter(ring.iter().map(|p| IntPoint::new(i32::from(p.x), i32::from(p.y))), ShapeType::Subject);
        }
        let raw_shapes = overlay.overlay(OverlayRule::Subject, FillRule::NonZero);
        let mut shapes = Vec::with_capacity(raw_shapes.len());
        let mut bboxes = Vec::with_capacity(raw_shapes.len());
        let mut union_bbox = None;
        for shape in raw_shapes {
            let Some(outer) = shape.first() else { continue };
            let Some(bbox) = contour_bbox(outer) else { continue };
            union_bbox = Some(bbox_union(union_bbox, bbox));
            shapes.push(shape);
            bboxes.push(bbox);
        }
        Self { shapes, bboxes, union_bbox }
    }

    #[must_use]
    pub(crate) fn union_bbox(&self) -> Option<BBox> {
        self.union_bbox
    }

    /// Returns whether `point` lies inside (or on the boundary of, when
    /// `include_boundary` is true) this clip mask.
    fn contains_point(&self, point: PointI16, include_boundary: bool) -> bool {
        let px = i32::from(point.x);
        let py = i32::from(point.y);
        for (shape, &bbox) in self.shapes.iter().zip(&self.bboxes) {
            if px < bbox[0] || px > bbox[2] || py < bbox[1] || py > bbox[3] {
                continue;
            }
            if point_in_shape(px, py, shape, include_boundary) {
                return true;
            }
        }
        false
    }

    /// Clips a point or multipoint feature.
    pub(crate) fn clip_points(&self, rings: &[Vec<PointI16>], mode: ClipMode) -> ClipOutcome {
        let mut out_rings: Vec<Vec<PointI16>> = Vec::with_capacity(rings.len());
        let mut changed = false;
        let include_boundary = mode == ClipMode::Include;
        for ring in rings {
            let mut kept = Vec::with_capacity(ring.len());
            for &pt in ring {
                let inside = self.contains_point(pt, include_boundary);
                let keep = match mode {
                    ClipMode::Exclude => !inside,
                    ClipMode::Include => inside,
                };
                if keep {
                    kept.push(pt);
                } else {
                    changed = true;
                }
            }
            if !kept.is_empty() {
                out_rings.push(kept);
            }
        }
        if !changed {
            ClipOutcome::Unchanged
        } else if out_rings.is_empty() {
            ClipOutcome::Dropped
        } else {
            ClipOutcome::Replaced(out_rings)
        }
    }

    /// Clips a line string or multi-line-string feature.
    pub(crate) fn clip_lines(&self, rings: &[Vec<PointI16>], mode: ClipMode) -> ClipOutcome {
        let rule = match mode {
            ClipMode::Exclude => ClipRule { invert: true, boundary_included: false },
            ClipMode::Include => ClipRule { invert: false, boundary_included: true },
        };
        let mut out_rings: Vec<Vec<PointI16>> = Vec::with_capacity(rings.len());
        let mut changed = false;
        for ring in rings {
            if ring.len() < 2 {
                changed = true;
                continue;
            }
            let Some(bbox) = ring_bbox(ring) else {
                changed = true;
                continue;
            };
            let overlapping: Vec<&IntShape<i32>> = self
                .shapes
                .iter()
                .zip(&self.bboxes)
                .filter_map(|(shape, &clip_bbox)| bboxes_overlap(bbox, clip_bbox).then_some(shape))
                .collect();
            if overlapping.is_empty() {
                match mode {
                    ClipMode::Exclude => out_rings.push(ring.clone()),
                    ClipMode::Include => changed = true,
                }
                continue;
            }
            let path: IntPath<i32> = ring.iter().map(|p| IntPoint::new(i32::from(p.x), i32::from(p.y))).collect();
            let clip_subset: Vec<IntShape<i32>> = overlapping.into_iter().cloned().collect();
            let clipped = clip_subset.clip_path(&path, FillRule::NonZero, rule);
            if clipped.len() == 1 && clipped[0] == path {
                out_rings.push(ring.clone());
            } else {
                changed = true;
                for piece in clipped {
                    if piece.len() >= 2 {
                        out_rings.push(piece.into_iter().map(clamp_point).collect());
                    }
                }
            }
        }
        if !changed {
            ClipOutcome::Unchanged
        } else if out_rings.is_empty() {
            ClipOutcome::Dropped
        } else {
            ClipOutcome::Replaced(out_rings)
        }
    }

    /// Clips a polygon or multipolygon feature.
    ///
    /// For multi-polygons (such as merged building layers), each individual
    /// polygon (outer ring + holes) is tested against the clip shapes' bounding
    /// boxes first so non-overlapping polygons pass through untouched without
    /// invoking `i_overlay`.
    pub(crate) fn clip_polygons(&self, rings: &[Vec<PointI16>], mode: ClipMode) -> ClipOutcome {
        if rings.is_empty() {
            return ClipOutcome::Dropped;
        }
        let rule = match mode {
            ClipMode::Exclude => OverlayRule::Difference,
            ClipMode::Include => OverlayRule::Intersect,
        };

        // Group rings into `(outer, holes..)` ranges when rings follow MVT v2
        // winding (outer positive area, followed by negative-area holes).
        let polygons = group_polygon_rings(rings);
        let Some(polygons) = polygons else {
            // Non-standard winding: run `i_overlay` on the entire feature.
            return self.clip_polygon_slice(rings, rule);
        };

        let mut out_rings: Vec<Vec<PointI16>> = Vec::with_capacity(rings.len());
        let mut any_modified = false;

        for range in polygons {
            let poly = &rings[range];
            let Some(bbox) = ring_bbox(&poly[0]) else {
                any_modified = true;
                continue;
            };
            let overlapping: Vec<usize> = self
                .bboxes
                .iter()
                .enumerate()
                .filter_map(|(idx, &clip_bbox)| bboxes_overlap(bbox, clip_bbox).then_some(idx))
                .collect();
            if overlapping.is_empty() {
                match mode {
                    ClipMode::Exclude => out_rings.extend(poly.iter().cloned()),
                    ClipMode::Include => any_modified = true,
                }
                continue;
            }

            let clipped = self.run_polygon_overlay(poly, &overlapping, rule);
            if clipped == poly {
                out_rings.extend(poly.iter().cloned());
            } else {
                any_modified = true;
                out_rings.extend(clipped);
            }
        }

        if !any_modified {
            ClipOutcome::Unchanged
        } else if out_rings.is_empty() {
            ClipOutcome::Dropped
        } else {
            ClipOutcome::Replaced(out_rings)
        }
    }

    fn clip_polygon_slice(&self, rings: &[Vec<PointI16>], rule: OverlayRule) -> ClipOutcome {
        let all_clip: Vec<usize> = (0..self.shapes.len()).collect();
        let clipped = self.run_polygon_overlay(rings, &all_clip, rule);
        if clipped.is_empty() { ClipOutcome::Dropped } else { ClipOutcome::Replaced(clipped) }
    }

    fn run_polygon_overlay(
        &self,
        subject_rings: &[Vec<PointI16>],
        clip_indices: &[usize],
        rule: OverlayRule,
    ) -> Vec<Vec<PointI16>> {
        let subj_pts: usize = subject_rings.iter().map(Vec::len).sum();
        let clip_pts: usize = clip_indices.iter().map(|&i| self.shapes[i].iter().map(Vec::len).sum::<usize>()).sum();
        let mut overlay = Overlay::new(subj_pts + clip_pts);
        for ring in subject_rings {
            if ring.len() < 3 {
                continue;
            }
            overlay
                .add_path_iter(ring.iter().map(|p| IntPoint::new(i32::from(p.x), i32::from(p.y))), ShapeType::Subject);
        }
        for &clip_idx in clip_indices {
            for contour in &self.shapes[clip_idx] {
                overlay.add_path_iter(contour.iter().copied(), ShapeType::Clip);
            }
        }
        let shapes = overlay.overlay(rule, FillRule::NonZero);
        let mut result = Vec::with_capacity(shapes.len());
        for shape in shapes {
            for contour in shape {
                if contour.len() < 3 {
                    continue;
                }
                let mut ring: Vec<PointI16> = Vec::with_capacity(contour.len() + 1);
                ring.extend(contour.into_iter().map(clamp_point));
                if let Some(&first) = ring.first() {
                    ring.push(first);
                }
                result.push(ring);
            }
        }
        result
    }
}

/// Groups rings into contiguous `(outer, holes...)` ranges when every outer
/// ring has strictly positive signed area and holes follow their outer ring.
/// Returns `None` if the first ring has non-positive area (non-standard winding).
fn group_polygon_rings(rings: &[Vec<PointI16>]) -> Option<Vec<std::ops::Range<usize>>> {
    let mut ranges = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ring) in rings.iter().enumerate() {
        let area = signed_area_2x(ring);
        if area > 0 {
            if let Some(prev_start) = start {
                ranges.push(prev_start..idx);
            }
            start = Some(idx);
        } else if start.is_none() {
            return None;
        }
    }
    if let Some(prev_start) = start {
        ranges.push(prev_start..rings.len());
    }
    Some(ranges)
}

/// Exact integer point-in-polygon test against a normalized `IntShape`
/// (`shape[0]` is outer contour, `shape[1..]` are holes).
fn point_in_shape(px: i32, py: i32, shape: &IntShape<i32>, include_boundary: bool) -> bool {
    let Some((outer, holes)) = shape.split_first() else {
        return false;
    };
    match point_in_contour(px, py, outer) {
        ContourTest::Outside => return false,
        ContourTest::OnBoundary => return include_boundary,
        ContourTest::Inside => {}
    }
    for hole in holes {
        match point_in_contour(px, py, hole) {
            ContourTest::Inside => return false,
            ContourTest::OnBoundary => return include_boundary,
            ContourTest::Outside => {}
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContourTest {
    Outside,
    OnBoundary,
    Inside,
}

fn point_in_contour(px: i32, py: i32, contour: &[IntPoint]) -> ContourTest {
    if contour.len() < 3 {
        return ContourTest::Outside;
    }
    let px64 = i64::from(px);
    let py64 = i64::from(py);
    let mut inside = false;
    let mut prev = contour[contour.len() - 1];
    for &curr in contour {
        let (x1, y1) = (i64::from(prev.x), i64::from(prev.y));
        let (x2, y2) = (i64::from(curr.x), i64::from(curr.y));
        if point_on_segment(px64, py64, x1, y1, x2, y2) {
            return ContourTest::OnBoundary;
        }
        if (y1 > py64) != (y2 > py64) {
            let lhs = (px64 - x1) * (y2 - y1);
            let rhs = (x2 - x1) * (py64 - y1);
            let crosses_right = if y2 > y1 { lhs < rhs } else { lhs > rhs };
            if crosses_right {
                inside = !inside;
            }
        }
        prev = curr;
    }
    if inside { ContourTest::Inside } else { ContourTest::Outside }
}

fn point_on_segment(px: i64, py: i64, x1: i64, y1: i64, x2: i64, y2: i64) -> bool {
    if px < x1.min(x2) || px > x1.max(x2) || py < y1.min(y2) || py > y1.max(y2) {
        return false;
    }
    (x2 - x1) * (py - y1) == (y2 - y1) * (px - x1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<PointI16> {
        // CW in y-down (positive signed area).
        vec![
            PointI16::new(x0, y0),
            PointI16::new(x1, y0),
            PointI16::new(x1, y1),
            PointI16::new(x0, y1),
            PointI16::new(x0, y0),
        ]
    }

    fn hole_rect(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<PointI16> {
        // CCW in y-down (negative signed area).
        vec![
            PointI16::new(x0, y0),
            PointI16::new(x0, y1),
            PointI16::new(x1, y1),
            PointI16::new(x1, y0),
            PointI16::new(x0, y0),
        ]
    }

    fn polygon_area_2x(rings: &[Vec<PointI16>]) -> i64 {
        rings.iter().map(|r| signed_area_2x(r)).sum()
    }

    #[test]
    fn exclude_removes_covered_building_and_preserves_neighbors_in_multipolygon() {
        let building_a = rect(100, 100, 300, 300);
        let building_b = rect(500, 100, 700, 300);
        let clip = rect(50, 50, 350, 350);
        let mask = ClipMask::from_rings(&[clip]);

        let outcome = mask.clip_polygons(&[building_a, building_b.clone()], ClipMode::Exclude);
        let ClipOutcome::Replaced(rings) = outcome else {
            panic!("expected Replaced, got {outcome:?}");
        };
        assert_eq!(rings, vec![building_b]);
    }

    #[test]
    fn exclude_partially_cuts_polygon_with_exact_remaining_area() {
        let building = rect(0, 0, 200, 100); // area = 20_000 (2x = 40_000)
        let clip = rect(100, 0, 250, 100); // cuts right half: remaining area = 10_000 (2x = 20_000)
        let mask = ClipMask::from_rings(&[clip]);

        let outcome = mask.clip_polygons(&[building], ClipMode::Exclude);
        let ClipOutcome::Replaced(rings) = outcome else {
            panic!("expected Replaced, got {outcome:?}");
        };
        assert_eq!(rings.len(), 1);
        assert_eq!(polygon_area_2x(&rings), 20_000);
        assert_eq!(rings[0].first(), rings[0].last(), "output ring must be closed");
    }

    #[test]
    fn exclude_punches_hole_when_clip_is_strictly_inside_polygon() {
        let outer = rect(0, 0, 400, 400); // area = 160_000
        let clip = rect(100, 100, 200, 200); // area = 10_000
        let mask = ClipMask::from_rings(&[clip]);

        let outcome = mask.clip_polygons(&[outer], ClipMode::Exclude);
        let ClipOutcome::Replaced(rings) = outcome else {
            panic!("expected Replaced, got {outcome:?}");
        };
        assert_eq!(rings.len(), 2, "expected outer ring + 1 hole");
        assert!(signed_area_2x(&rings[0]) > 0, "outer ring must be CW (positive area)");
        assert!(signed_area_2x(&rings[1]) < 0, "hole ring must be CCW (negative area)");
        assert_eq!(polygon_area_2x(&rings), 300_000); // 2 * (160_000 - 10_000)
    }

    #[test]
    fn exclude_with_overlapping_clip_polygons_unions_them() {
        let building = rect(0, 0, 300, 100); // area = 30_000
        let clip_a = rect(0, 0, 150, 100);
        let clip_b = rect(100, 0, 200, 100); // overlaps clip_a on [100, 150]
        let mask = ClipMask::from_rings(&[clip_a, clip_b]);

        let outcome = mask.clip_polygons(&[building], ClipMode::Exclude);
        let ClipOutcome::Replaced(rings) = outcome else {
            panic!("expected Replaced, got {outcome:?}");
        };
        // Union of clip_a and clip_b is [0, 200] x [0, 100], leaving [200, 300] x [0, 100] (area = 10_000).
        assert_eq!(polygon_area_2x(&rings), 20_000);
    }

    #[test]
    fn exclude_leaves_disjoint_polygon_unchanged() {
        let building = rect(500, 500, 700, 700);
        let clip = rect(0, 0, 200, 200);
        let mask = ClipMask::from_rings(&[clip]);
        assert_eq!(mask.clip_polygons(&[building], ClipMode::Exclude), ClipOutcome::Unchanged);
    }

    #[test]
    fn exclude_drops_completely_covered_polygon() {
        let building = rect(100, 100, 200, 200);
        let clip = rect(50, 50, 250, 250);
        let mask = ClipMask::from_rings(&[clip]);
        assert_eq!(mask.clip_polygons(&[building], ClipMode::Exclude), ClipOutcome::Dropped);
    }

    #[test]
    fn include_keeps_only_intersection_and_drops_outside() {
        let building_inside = rect(50, 50, 250, 150);
        let building_outside = rect(500, 500, 600, 600);
        let clip = rect(100, 0, 200, 200);
        let mask = ClipMask::from_rings(&[clip]);

        let outcome = mask.clip_polygons(&[building_inside, building_outside], ClipMode::Include);
        let ClipOutcome::Replaced(rings) = outcome else {
            panic!("expected Replaced, got {outcome:?}");
        };
        // Intersection is [100, 200] x [50, 150] -> area 10_000 (2x = 20_000).
        assert_eq!(polygon_area_2x(&rings), 20_000);
    }

    #[test]
    fn clip_points_respects_holes_and_modes() {
        let mask = ClipMask::from_rings(&[rect(0, 0, 400, 400), hole_rect(100, 100, 300, 300)]);
        let pts = vec![vec![
            PointI16::new(50, 50),   // inside ring (clipped)
            PointI16::new(200, 200), // inside hole (not in clip mask)
            PointI16::new(500, 500), // outside
        ]];
        assert_eq!(
            mask.clip_points(&pts, ClipMode::Exclude),
            ClipOutcome::Replaced(vec![vec![PointI16::new(200, 200), PointI16::new(500, 500)]])
        );
        assert_eq!(mask.clip_points(&pts, ClipMode::Include), ClipOutcome::Replaced(vec![vec![PointI16::new(50, 50)]]));
    }

    #[test]
    fn clip_lines_splits_segment_crossing_clip_box() {
        let mask = ClipMask::from_rings(&[rect(100, 0, 200, 200)]);
        let line = vec![vec![PointI16::new(0, 100), PointI16::new(300, 100)]];

        let ClipOutcome::Replaced(excluded) = mask.clip_lines(&line, ClipMode::Exclude) else {
            panic!("expected Replaced for excluded line");
        };
        assert_eq!(excluded.len(), 2, "line should split into two pieces outside the clip box");
        let total_len: i32 = excluded.iter().map(|seg| i32::from((seg[1].x - seg[0].x).abs())).sum();
        assert_eq!(total_len, 200);

        let ClipOutcome::Replaced(included) = mask.clip_lines(&line, ClipMode::Include) else {
            panic!("expected Replaced for included line");
        };
        assert_eq!(included.len(), 1);
        let inc_len: i32 = (included[0][1].x - included[0][0].x).abs().into();
        assert_eq!(inc_len, 100);
    }
}
