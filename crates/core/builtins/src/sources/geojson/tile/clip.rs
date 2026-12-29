//! Cuts features to the band between two lines parallel to an axis, and
//! wraps them around the antimeridian or cuts them at the world's edges.

use std::sync::Arc;

use glam::DVec2;

use super::geometry::{Bbox, Feature, FeaturePool, Geometry, Line, Polygon, Range, Ring, Vertex, Vertices, Whole, X};
use crate::line_turn::Turn;

/// Outcome of clipping a [`FeaturePool`] into a reusable destination pool.
pub(super) enum ClipResult {
    /// Every input feature lay inside the band; `out` was untouched.
    Borrowed,
    /// Nothing survived inside the band.
    Empty,
    /// Clipped features were written into `out`, with union bounds `bbox`.
    Clipped(Bbox),
}

/// The parts of `src` between `k1` and `k2` on `AXIS`, written into `out` when
/// clipping is needed. `min` and `max` bound all of them on that axis: if they
/// lie inside, they come back borrowed without touching `out`. A part of a
/// polygon keeps the polygon whole beside it ([`Polygon::whole`]) if that is
/// less than `whole_under` across, both ways, and has at most
/// [`WHOLE_POLYGON_POINTS`] points. With `line_metrics`, each piece of a cut
/// line becomes a feature of its own, so that each has its own metrics.
#[expect(clippy::too_many_arguments, reason = "internal axis clipping helper")]
pub(super) fn clip<const AXIS: usize>(
    src: &FeaturePool,
    k1: f64,
    k2: f64,
    min: f64,
    max: f64,
    whole_under: f64,
    line_metrics: bool,
    out: &mut FeaturePool,
) -> ClipResult {
    if src.is_empty() || max < k1 || min >= k2 {
        return ClipResult::Empty;
    }
    if min >= k1 && max < k2 {
        return ClipResult::Borrowed;
    }

    let mut est_verts = 0usize;
    let mut est_features = 0usize;
    for feature in &src.features {
        let (f_min, f_max) = feature.bbox.range::<AXIS>();
        if f_max >= k1 && f_min < k2 {
            est_features += 1;
            est_verts += feature.num_points as usize;
        }
    }
    if est_features == 0 {
        return ClipResult::Empty;
    }

    out.clear();
    if out.features.capacity() < est_features {
        out.features.reserve_exact(est_features);
    }
    out.vertices.reserve_exact_total(est_verts, src.vertices.has_heights());
    let bbox = clip_append::<AXIS>(src, k1, k2, whole_under, line_metrics, out);
    if out.is_empty() { ClipResult::Empty } else { ClipResult::Clipped(bbox) }
}

/// Appends the parts of `src` between `k1` and `k2` on `AXIS` into `out`,
/// returning the union bounds of appended features.
fn clip_append<const AXIS: usize>(
    src: &FeaturePool,
    k1: f64,
    k2: f64,
    whole_under: f64,
    line_metrics: bool,
    out: &mut FeaturePool,
) -> Bbox {
    let has_heights = src.vertices.has_heights();
    let mut out_bbox = Bbox::EMPTY;
    for feature in &src.features {
        let (min, max) = feature.bbox.range::<AXIS>();
        if max < k1 || min >= k2 {
            continue;
        }
        if min >= k1 && max < k2 {
            out.copy_feature(src, feature, whole_under);
            out_bbox.extend(feature.bbox);
            continue;
        }

        match feature.geometry {
            Geometry::Points(range) => {
                let v_start = out.vertices.len();
                let mut bbox = Bbox::EMPTY;
                for i in range.as_usize() {
                    if let Some(&xy) = src.vertices.coords.get(i)
                        && (k1..=k2).contains(&xy[AXIS])
                        && let Some(p) = src.vertices.get(i)
                    {
                        out.vertices.push(p, has_heights);
                        bbox.extend_xy(xy);
                    }
                }
                let v_end = out.vertices.len();
                if v_end > v_start {
                    out_bbox.extend(bbox);
                    out.features.push(Feature {
                        geometry: Geometry::Points(Range::new(v_start, v_end)),
                        properties: Arc::clone(&feature.properties),
                        id: feature.id.clone(),
                        bbox,
                        num_points: (v_end - v_start) as u32,
                        height_mode: feature.height_mode,
                    });
                }
            }
            Geometry::Lines(range) => {
                let l_start = out.lines.len();
                for line in src.lines(range) {
                    let (l_min, l_max) = line.bbox.range::<AXIS>();
                    if l_max < k1 || l_min > k2 {
                        continue;
                    }
                    if !line_metrics && l_min >= k1 && l_max <= k2 && line.points.len() > 1 {
                        out.copy_line(src, line);
                    } else {
                        clip_line::<AXIS>(&src.vertices, line, k1, k2, line_metrics, out);
                    }
                }
                let l_end = out.lines.len();
                if l_end == l_start {
                    continue;
                }
                if line_metrics {
                    for idx in l_start..l_end {
                        if let Some(&piece) = out.lines.get(idx) {
                            out_bbox.extend(piece.bbox);
                            out.features.push(Feature {
                                geometry: Geometry::Lines(Range::new(idx, idx + 1)),
                                properties: Arc::clone(&feature.properties),
                                id: feature.id.clone(),
                                bbox: piece.bbox,
                                num_points: piece.points.len() as u32,
                                height_mode: feature.height_mode,
                            });
                        }
                    }
                } else {
                    let mut bbox = Bbox::EMPTY;
                    let mut num_points = 0u32;
                    for piece in out.lines.get(l_start..l_end).unwrap_or_default() {
                        bbox.extend(piece.bbox);
                        num_points += piece.points.len() as u32;
                    }
                    if num_points > 0 {
                        out_bbox.extend(bbox);
                        out.features.push(Feature {
                            geometry: Geometry::Lines(Range::new(l_start, l_end)),
                            properties: Arc::clone(&feature.properties),
                            id: feature.id.clone(),
                            bbox,
                            num_points,
                            height_mode: feature.height_mode,
                        });
                    }
                }
            }
            Geometry::Polygons(range) => {
                let p_start = out.polygons.len();
                let mut f_bbox = Bbox::EMPTY;
                let mut num_points = 0u32;
                for polygon in src.polygons(range) {
                    let (p_min, p_max) = polygon.bbox.range::<AXIS>();
                    if p_max < k1 || p_min > k2 {
                        continue;
                    }
                    if p_min >= k1 && p_max <= k2 {
                        let pts = out.copy_polygon(src, polygon, whole_under);
                        if pts > 0 {
                            f_bbox.extend(polygon.bbox);
                            num_points += pts;
                        }
                        continue;
                    }
                    if let Some((p_bbox, pts)) = clip_polygon::<AXIS>(src, polygon, k1, k2, whole_under, out) {
                        f_bbox.extend(p_bbox);
                        num_points += pts;
                    }
                }
                let p_end = out.polygons.len();
                if p_end > p_start && num_points > 0 {
                    out_bbox.extend(f_bbox);
                    out.features.push(Feature {
                        geometry: Geometry::Polygons(Range::new(p_start, p_end)),
                        properties: Arc::clone(&feature.properties),
                        id: feature.id.clone(),
                        bbox: f_bbox,
                        num_points,
                        height_mode: feature.height_mode,
                    });
                }
            }
        }
    }
    out_bbox
}

/// Appends the pieces of `line` between `k1` and `k2` directly into `out`.
pub(super) fn clip_line<const AXIS: usize>(
    src: &Vertices,
    line: &Line,
    k1: f64,
    k2: f64,
    line_metrics: bool,
    out: &mut FeaturePool,
) {
    let range = line.points.as_usize();
    if range.len() < 2 {
        return;
    }
    let has_heights = src.has_heights();
    let mut piece_start = out.vertices.len();
    let mut piece_bbox = Bbox::EMPTY;
    let mut start = line.start;
    let mut start_offset = line.offset;
    // How far along the whole line `a` is.
    let mut distance = line.start;
    let mut offset = line.offset;
    let mut previous = None;

    for i in range.start..range.end - 1 {
        let (Some(a), Some(b)) = (src.get(i), src.get(i + 1)) else { continue };
        let (ak, bk) = (a.get::<AXIS>(), b.get::<AXIS>());
        let segment = if line_metrics {
            // A piece starting within this segment must include all
            // earlier turns, even those outside the tile's buffer.
            if let Some(normal) = DVec2::new(a.y - b.y, b.x - a.x).try_normalize()
                && let Some(before) = previous.replace(normal)
            {
                offset += Turn::new(before, normal).offset_distance();
            }
            a.distance(b, line.height_scale)
        } else {
            0.0
        };

        if ak < k1 || ak > k2 {
            // Outside: the segment may enter at the edge it comes from. When
            // it ends on that edge, `b` starts the piece.
            let k = if ak < k1 { k1 } else { k2 };
            if (ak < k1 && bk >= k1) || (ak > k2 && bk <= k2) {
                let t = (k - ak) / (bk - ak);
                if bk != k {
                    let v = intersect::<AXIS>(a, b, k, t);
                    out.vertices.push(v, has_heights);
                    piece_bbox.extend_vertex(v);
                }
                start = distance + segment * t;
                start_offset = offset;
            }
        } else if out.vertices.len() == piece_start {
            let v = Vertex { min_zoom: 0, ..a };
            out.vertices.push(v, has_heights);
            piece_bbox.extend_vertex(v);
            start_offset = offset;
        } else {
            out.vertices.push(a, has_heights);
            piece_bbox.extend_vertex(a);
        }

        // The segment may leave at either edge, entered or not.
        let exit = if bk < k1 && ak >= k1 {
            Some(k1)
        } else if bk > k2 && ak <= k2 {
            Some(k2)
        } else {
            None
        };
        if let Some(k) = exit {
            let t = (k - ak) / (bk - ak);
            let v = intersect::<AXIS>(a, b, k, t);
            out.vertices.push(v, has_heights);
            piece_bbox.extend_vertex(v);
            out.lines.push(Line {
                points: Range::new(piece_start, out.vertices.len()),
                bbox: piece_bbox,
                start,
                end: distance + segment * t,
                offset: start_offset,
                ..*line
            });
            piece_start = out.vertices.len();
            piece_bbox = Bbox::EMPTY;
        }
        distance += segment;
    }

    if let Some(last) = src.get(range.end - 1)
        && (k1..=k2).contains(&last.get::<AXIS>())
    {
        out.vertices.push(last, has_heights);
        piece_bbox.extend_vertex(last);
    }
    // A lone point, where the line only touches the band, isn't a line.
    if out.vertices.len() - piece_start > 1 {
        let end = if line_metrics { distance } else { line.end };
        out.lines.push(Line {
            points: Range::new(piece_start, out.vertices.len()),
            bbox: piece_bbox,
            start,
            end,
            offset: start_offset,
            ..*line
        });
    } else {
        out.vertices.truncate(piece_start);
    }
}

/// The most points of a polygon that its parts keep whole beside them: more
/// than the footprint of a building has. Every tile that a polygon reaches
/// into holds a copy of what its parts keep, whether or not a layer reads
/// it, which a coastline's points would make costly.
const WHOLE_POLYGON_POINTS: usize = 256;

/// Appends what lies of `polygon` between `k1` and `k2` directly into `out`,
/// returning its new bounds and vertex count if any rings survived.
fn clip_polygon<const AXIS: usize>(
    src: &FeaturePool,
    polygon: &Polygon,
    k1: f64,
    k2: f64,
    whole_under: f64,
    out: &mut FeaturePool,
) -> Option<(Bbox, u32)> {
    let r_start = out.rings.len();
    let mut p_bbox = Bbox::EMPTY;
    let mut poly_pts = 0u32;
    let src_rings = src.rings(polygon.rings);
    for &ring in src_rings {
        let v_start = out.vertices.len();
        clip_ring_into::<AXIS>(&src.vertices, ring.points, k1, k2, &mut out.vertices, &mut p_bbox);
        let v_end = out.vertices.len();
        if v_end > v_start {
            out.rings.push(Ring { points: Range::new(v_start, v_end), area: ring.area });
            poly_pts += (v_end - v_start) as u32;
        }
    }
    let r_end = out.rings.len();
    if r_end == r_start {
        return None;
    }

    let (cut, whole) = if polygon.cut {
        let whole = polygon.whole.as_ref().filter(|whole| Whole::is_under(whole.bbox, whole_under)).map(Arc::clone);
        (true, whole)
    } else {
        let outer_bbox = if src_rings.len() == 1 {
            polygon.bbox
        } else {
            let mut b = Bbox::EMPTY;
            if let Some(outer) = src_rings.first() {
                for &xy in src.vertices.coords.get(outer.points.as_usize()).unwrap_or_default() {
                    b.extend_xy(xy);
                }
            }
            b
        };
        let (min, max) = outer_bbox.range::<AXIS>();
        if min >= k1 && max <= k2 {
            (false, None)
        } else {
            let points: usize = src_rings.iter().map(|ring| ring.points.len()).sum();
            let keeps = points <= WHOLE_POLYGON_POINTS && Whole::is_under(outer_bbox, whole_under);
            let whole = keeps.then(|| Whole::from_pool(src, polygon.rings, outer_bbox));
            (true, whole)
        }
    };

    out.polygons.push(Polygon { rings: Range::new(r_start, r_end), bbox: p_bbox, cut, whole });
    Some((p_bbox, poly_pts))
}

/// Appends what lies of `src[range]` between `k1` and `k2` into `out`,
/// closed, updating `bbox` with every appended vertex.
pub(super) fn clip_ring_into<const AXIS: usize>(
    src: &Vertices,
    range: Range,
    k1: f64,
    k2: f64,
    out: &mut Vertices,
    bbox: &mut Bbox,
) {
    let r = range.as_usize();
    if r.len() < 2 {
        return;
    }
    let has_heights = src.has_heights();
    let v_start = out.len();
    let mut emit = |v: Vertex| {
        out.push(v, has_heights);
        bbox.extend_vertex(v);
    };
    let cross = |i: usize, k: f64| {
        if let (Some(a), Some(b)) = (src.get(i), src.get(i + 1)) {
            let t = (k - a.get::<AXIS>()) / (b.get::<AXIS>() - a.get::<AXIS>());
            Some(intersect::<AXIS>(a, b, k, t))
        } else {
            None
        }
    };

    // Whether the ring comes from outside and `a` is where it meets the edge.
    let mut enters = false;
    for i in r.start..r.end - 1 {
        let (Some(&a_xy), Some(&b_xy)) = (src.coords.get(i), src.coords.get(i + 1)) else { continue };
        let (ak, bk) = (a_xy[AXIS], b_xy[AXIS]);
        if ak < k1 {
            if bk > k1 {
                if let Some(v) = cross(i, k1) {
                    emit(v);
                }
                if bk > k2
                    && let Some(v) = cross(i, k2)
                {
                    emit(v);
                }
            }
            enters = bk == k1;
        } else if ak > k2 {
            if bk < k2 {
                if let Some(v) = cross(i, k2) {
                    emit(v);
                }
                if bk < k1
                    && let Some(v) = cross(i, k1)
                {
                    emit(v);
                }
            }
            enters = bk == k2;
        } else if let Some(a) = src.get(i) {
            emit(if enters { Vertex { min_zoom: 0, ..a } } else { a });
            enters = false;
            if bk < k1
                && let Some(v) = cross(i, k1)
            {
                emit(v);
            } else if bk > k2
                && let Some(v) = cross(i, k2)
            {
                emit(v);
            }
        }
    }
    if let Some(last) = src.get(r.end - 1)
        && (k1..=k2).contains(&last.get::<AXIS>())
    {
        emit(last);
    }
    if out.len() > v_start
        && let (Some(first), Some(last)) = (out.get(v_start), out.get(out.len() - 1))
        && !first.same_position(last)
    {
        out.push(first, has_heights);
    }
}

/// The `whole_under` of [`clip`] that keeps no polygon whole beside its
/// parts: for a cut at the world's edges, which every tile there shares.
pub(super) const NONE_WHOLE: f64 = 0.0;

/// The point `t` along the segment from `a` to `b`, which is `k` on `AXIS`.
#[inline]
fn intersect<const AXIS: usize>(a: Vertex, b: Vertex, k: f64, t: f64) -> Vertex {
    let meters = (f64::from(a.meters) * (1.0 - t) + f64::from(b.meters) * t) as f32;
    let (x, y) = if AXIS == X { (k, (b.y - a.y) * t + a.y) } else { ((b.x - a.x) * t + a.x, k) };
    Vertex { x, y, meters, min_zoom: 0 }
}

/// `features` with a copy of what lies within `buffer` (in the unit square)
/// past either side of the world on the other side, so that tiles at the
/// antimeridian get what crosses it.
pub(super) fn wrap(mut features: FeaturePool, buffer: f64, line_metrics: bool) -> FeaturePool {
    let (min_x, max_x) = features.bbox().range::<X>();
    let mut left = FeaturePool::default();
    let left_res = clip::<X>(&features, -1.0 - buffer, buffer, min_x, max_x, NONE_WHOLE, line_metrics, &mut left);
    let mut right = FeaturePool::default();
    let right_res =
        clip::<X>(&features, 1.0 - buffer, 2.0 + buffer, min_x, max_x, NONE_WHOLE, line_metrics, &mut right);
    if matches!(left_res, ClipResult::Empty) && matches!(right_res, ClipResult::Empty) {
        return features;
    }

    if matches!(left_res, ClipResult::Borrowed) {
        left = features.clone();
    }
    if matches!(right_res, ClipResult::Borrowed) {
        right = features.clone();
    }
    left.shift_x(1.0);
    right.shift_x(-1.0);

    // When all features already lie inside the center band, keep their
    // geometry buffers in place and reserve exact space for the wrapped strips
    // so appending does not double the root buffer.
    if min_x >= -buffer && max_x < 1.0 + buffer {
        features.reserve_exact_for(&left, &right);
        let left_count = left.features.len();
        features.append_pool(left);
        features.features.rotate_right(left_count);
        features.append_pool(right);
        return features;
    }

    let mut merged = left;
    if max_x >= -buffer && min_x < 1.0 + buffer {
        clip_append::<X>(&features, -buffer, 1.0 + buffer, NONE_WHOLE, line_metrics, &mut merged);
    }
    merged.append_pool(right);
    merged
}

/// `features` without what lies past `buffer` (in the unit square) beyond
/// the world's edges on `AXIS`.
pub(super) fn clip_to_world<const AXIS: usize>(features: FeaturePool, buffer: f64, line_metrics: bool) -> FeaturePool {
    let (min, max) = features.bbox().range::<AXIS>();
    let mut clipped = FeaturePool::default();
    match clip::<AXIS>(&features, -buffer, 1.0 + buffer, min, max, NONE_WHOLE, line_metrics, &mut clipped) {
        ClipResult::Borrowed => features,
        ClipResult::Empty | ClipResult::Clipped(_) => clipped,
    }
}

#[cfg(test)]
#[path = "clip_test.rs"]
mod tests;
