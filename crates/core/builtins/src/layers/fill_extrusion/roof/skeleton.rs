//! The roofs over a polygon's straight skeleton, where each edge's slope
//! rises until it meets the others': hipped and mansard, which slope down to
//! the eaves on every side, and gabled and gambrel, whose ridges run out to
//! gables.
//!
//! The skeleton is of the polygon's corners. A vertex along a wall has no
//! slopes of its own: it is a point of the eaves, or of the gable it is
//! under.

use geo_straight_skeleton::{Face, Skeleton};
use glam::DVec2;
use mln_style::geometry::Point;
use mln_style::types::FillExtrusionRoofShapeType;
use smallvec::SmallVec;

use super::planes::{GAMBREL_BREAK, GAMBREL_INSET, MANSARD_BREAK, MANSARD_INSET};
use super::{Footprint, Surface, Work, snap};
use crate::layers::tessellator::Tessellator;

/// The most vertices of a polygon whose skeleton is worked out, which takes
/// time by the square of them at worst.
pub(super) const MAX_VERTICES: usize = 1024;

/// The least distance in tile units from the eaves to the top of a roof
/// that is worth its slopes.
const MIN_RUN: f64 = 1.0;

/// How far from the line between its neighbors a vertex may be, in tile
/// units, to be along a wall rather than at a corner: as far as whole tile
/// units put one.
const ALONG_WALL: f64 = 0.75;

/// A slope of a roof's profile: from `from` of the way in from the eaves to
/// the top, where it is `fraction` of the way up, rising by `slope` to the
/// next.
struct Slope {
    from: f64,
    fraction: f64,
    slope: f64,
}

/// The profile of a roof of `shape` from the eaves in to the top.
fn profile(shape: FillExtrusionRoofShapeType) -> &'static [Slope] {
    const STRAIGHT: &[Slope] = &[Slope { from: 0.0, fraction: 0.0, slope: 1.0 }];
    const MANSARD: &[Slope] = &[
        Slope { from: 0.0, fraction: 0.0, slope: MANSARD_BREAK / MANSARD_INSET },
        Slope { from: MANSARD_INSET, fraction: MANSARD_BREAK, slope: (1.0 - MANSARD_BREAK) / (1.0 - MANSARD_INSET) },
    ];
    const GAMBREL: &[Slope] = &[
        Slope { from: 0.0, fraction: 0.0, slope: GAMBREL_BREAK / GAMBREL_INSET },
        Slope { from: GAMBREL_INSET, fraction: GAMBREL_BREAK, slope: (1.0 - GAMBREL_BREAK) / (1.0 - GAMBREL_INSET) },
    ];
    match shape {
        FillExtrusionRoofShapeType::Mansard => MANSARD,
        FillExtrusionRoofShapeType::Gambrel => GAMBREL,
        _ => STRAIGHT,
    }
}

/// How far up a roof of the profile `slopes` it is `depth` of the way in
/// from the eaves.
fn fraction(slopes: &[Slope], depth: f64) -> f64 {
    let slope = slopes.iter().rev().find(|slope| slope.from <= depth).or(slopes.first());
    slope.map_or(depth, |slope| slope.fraction + (depth - slope.from) * slope.slope)
}

/// Where the edge from `a` to `b`, each a point and how far in from the
/// eaves it is, is `level` in. The same point for the edge given from
/// either end, so that the faces on either side of it share it.
fn level_crossing(a: (DVec2, f64), b: (DVec2, f64), level: f64) -> DVec2 {
    let (low, high) = if (a.0.x, a.0.y) <= (b.0.x, b.0.y) { (a, b) } else { (b, a) };
    let span = high.1 - low.1;
    if span == 0.0 {
        return low.0.midpoint(high.0);
    }
    low.0 + (high.0 - low.0) * ((level - low.1) / span).clamp(0.0, 1.0)
}

/// The corners of a piece of a skeleton's face, each with how far in from
/// the eaves it is.
type Corners = SmallVec<[(DVec2, f64); 8]>;

/// The part of the convex polygon `points`, each with how far in from the
/// eaves it is, that is between `from` and `to` in.
fn band(points: &[(DVec2, f64)], from: f64, to: f64) -> Corners {
    let cut = |points: &[(DVec2, f64)], level: f64, above: bool| {
        let inside = |depth: f64| if above { depth >= level } else { depth <= level };
        let mut kept = Corners::new();
        let Some(&last) = points.last() else { return kept };
        let mut previous = last;
        for &point in points {
            if (previous.1 < level && point.1 > level) || (previous.1 > level && point.1 < level) {
                kept.push((level_crossing(previous, point, level), level));
            }
            if inside(point.1) {
                kept.push(point);
            }
            previous = point;
        }
        kept
    };
    cut(&cut(points, from, true), to, false)
}

/// Whether `p` is along a wall from `a` to `b`: between them, and no more
/// than [`ALONG_WALL`] from the line through them.
fn on_wall(p: DVec2, a: DVec2, b: DVec2) -> bool {
    let wall = b - a;
    let (along, length_squared) = ((p - a).dot(wall), wall.length_squared());
    along > 0.0 && along < length_squared && (p - a).perp_dot(wall).abs() <= ALONG_WALL * length_squared.sqrt()
}

/// Makes `along` whether each point of `ring` is along a wall rather than
/// at a corner: a copy of the point before it, or on the wall between the
/// points on either side of it and its copies, and on the wall between the
/// corners on either side. The same points whichever the ring starts at.
fn mark_walls(ring: &[DVec2], along: &mut Vec<bool>) {
    let count = ring.len();
    along.clear();
    along.resize(count, false);
    for i in 0..count {
        // The nearest point around the ring, `step` at a time, that isn't
        // a copy of this one.
        let beside = |step: usize| (1..count).map(|n| ring[(i + n * step) % count]).find(|&p| p != ring[i]);
        let on_wall =
            matches!((beside(count - 1), beside(1)), (Some(before), Some(after)) if on_wall(ring[i], before, after));
        along[i] = ring[i] == ring[(i + count - 1) % count] || on_wall;
    }
    // The points between two corners that aren't all on the wall from one to
    // the other, as those around a bend, are corners too.
    let Some(first) = along.iter().position(|&along| !along) else {
        along.fill(false);
        return;
    };
    let mut from = first;
    loop {
        let mut to = (from + 1) % count;
        while along[to] {
            to = (to + 1) % count;
        }
        let between = || (1..count).map(|step| (from + step) % count).take_while(|&i| i != to);
        if !between().all(|i| ring[i] == ring[from] || on_wall(ring[i], ring[from], ring[to])) {
            between().for_each(|i| along[i] = false);
        }
        from = to;
        if from == first {
            break;
        }
    }
    if along.iter().filter(|&&along| !along).count() < 3 {
        along.fill(false);
    }
}

/// A corner of the polygon: a point of the rings that the skeleton is of.
#[derive(Clone, Copy)]
struct Corner {
    /// Which of the polygon's points it is.
    point: usize,
    /// The corners before and after it around its ring.
    previous: usize,
    next: usize,
    /// The first of its ring's points, and how many the ring has.
    ring: (usize, usize),
}

/// The polygon's points along the wall of the face of corner `k` of
/// `corners`, from the start of the face's edge to its end: from the corner
/// to the next if the edge runs `forward` around the ring.
fn wall(corners: &[Corner], k: usize, forward: bool) -> impl Iterator<Item = usize> + use<> {
    let corner = corners[k];
    let (start, len) = corner.ring;
    let from = corner.point - start;
    let count = (corners[corner.next].point + len - corner.point - 1) % len;
    (1..=count).map(move |step| start + (from + if forward { step } else { count + 1 - step }) % len)
}

/// A gable: the wall at the end of a ridge, which rises to the ridge where
/// a hipped roof slopes down to the wall.
#[derive(Clone, Copy)]
struct Gable {
    /// The face of the wall's edge, which the roof doesn't have.
    face: usize,
    /// Where the ridge meets the wall, and how far in from the eaves the
    /// roof is there.
    top: DVec2,
    depth: f64,
    /// How many of the points along the wall are before the top, from the
    /// start of the face's edge.
    before: usize,
}

/// What a face of a skeleton has to do with a roof's gables.
#[derive(Clone, Copy, Default)]
struct Ends {
    /// Whether the face is a gable's, which the roof doesn't have.
    gable: bool,
    /// The gables that the face runs out to: past the end of its edge and
    /// before the start.
    past_end: Option<usize>,
    before_start: Option<usize>,
}

/// What building a roof over a skeleton keeps for the next.
#[derive(Default)]
pub(super) struct Scratch {
    /// The rings that the skeleton is of, and each of their points, one ring
    /// after another.
    rings: Vec<Vec<[f64; 2]>>,
    corners: Vec<Corner>,
    /// Whether each point of a ring is along a wall.
    along: Vec<bool>,
    gables: Vec<Gable>,
    /// What each face has to do with the gables.
    ends: Vec<Ends>,
    /// How far in from the eaves the roof is over each of the polygon's
    /// points, and the gable whose top is between it and the next point of
    /// its ring.
    depths: Vec<f64>,
    tops: Vec<Option<usize>>,
    /// The faces' corners, one face after another, and where each face ends.
    face_corners: Vec<(DVec2, f64)>,
    face_ends: Vec<usize>,
}

impl Scratch {
    /// The corners of `ring`: its points that aren't along a wall.
    pub(super) fn corners<'a>(&'a mut self, ring: &'a [DVec2]) -> impl Iterator<Item = DVec2> + 'a {
        mark_walls(ring, &mut self.along);
        ring.iter().zip(&self.along).filter(|&(_, &along)| !along).map(|(&point, _)| point)
    }

    /// Makes `self.rings` the corners of `footprint`'s rings, and
    /// `self.corners` each of them.
    fn find_corners(&mut self, footprint: &Footprint<'_>) {
        self.corners.clear();
        self.rings.resize_with(footprint.ring_ends.len(), Vec::new);
        let mut start = 0;
        for (ring, points) in self.rings.iter_mut().zip(footprint.rings()) {
            mark_walls(points, &mut self.along);
            ring.clear();
            let first = self.corners.len();
            for (i, point) in points.iter().enumerate().filter(|&(i, _)| !self.along[i]) {
                let at = self.corners.len();
                self.corners.push(Corner {
                    point: start + i,
                    previous: at.saturating_sub(1),
                    next: at + 1,
                    ring: (start, points.len()),
                });
                ring.push([point.x, point.y]);
            }
            let last = self.corners.len().saturating_sub(1);
            if let Some(corner) = self.corners.get_mut(first) {
                corner.previous = last;
            }
            if let Some(corner) = self.corners.get_mut(last).filter(|_| last >= first) {
                corner.next = first;
            }
            start += points.len();
        }
    }

    /// Finds the gables of the roof over `skeleton`, and how far in from the
    /// eaves the roof is over the points along them.
    ///
    /// A gable is at the end of a ridge: where a hipped roof has a
    /// triangular face from the wall's edge up to the ridge's end, between
    /// the two faces that meet along the ridge. Those faces run on to the
    /// wall, along the ridge's line.
    fn find_gables(&mut self, skeleton: &Skeleton, footprint: &Footprint<'_>) {
        let position = |i: usize| skeleton.vertices.get(i).map(|&[x, y, _]| DVec2::new(x, y));
        for (k, face) in skeleton.faces.iter().enumerate() {
            let [end, apex, start] = face.vertices[..] else { continue };
            let forward = face.edge.0 == k;
            let corner = self.corners[k];
            let (before, after) = if forward { (corner.previous, corner.next) } else { (corner.next, corner.previous) };
            let (Some(face_before), Some(face_after)) = (skeleton.faces.get(before), skeleton.faces.get(after)) else {
                continue;
            };
            // The ridge is the one arc from the apex beside the triangle's
            // own, between the faces on either side.
            let ([from, up, ridge, _, ..], [.., _, ridge_back, down, to]) =
                (&face_before.vertices[..], &face_after.vertices[..])
            else {
                continue;
            };
            if (*from, *up, *down, *to) != (start, apex, apex, end) || ridge != ridge_back {
                continue;
            }
            let (Some(a), Some(b), Some(apex), Some(ridge), Some(wall_before)) =
                (position(start), position(end), position(apex), position(*ridge), position(face_before.edge.0))
            else {
                continue;
            };
            // Where the ridge's line meets the wall, past the apex.
            let (along_ridge, across_wall) = (apex - ridge, b - a);
            let turn = along_ridge.perp_dot(across_wall);
            let (past, across) = ((a - apex).perp_dot(across_wall) / turn, (a - apex).perp_dot(along_ridge) / turn);
            if !(past >= 0.0 && across > 0.0 && across < 1.0) {
                continue;
            }
            let top = a + across_wall * across;
            if top == a || top == b {
                continue;
            }
            // The faces on either side are as far in there as each other:
            // the ridge's line is as far from one's edge as from the
            // other's.
            let Some(depth) = (a - wall_before).try_normalize().map(|side| (top - a).perp_dot(side).abs()) else {
                continue;
            };
            if !(depth.is_finite() && depth > 0.0) {
                continue;
            }

            // The points along the wall are in under the gable, by how far
            // along they are from its foot to its top.
            let under = |point: DVec2, foot: DVec2| {
                depth * ((point - foot).dot(top - foot) / (top - foot).length_squared()).clamp(0.0, 1.0)
            };
            let mut before_top = 0;
            for (i, at) in wall(&self.corners, k, forward).enumerate() {
                let point = footprint.points[at];
                let first_half = (point - a).dot(across_wall) < (top - a).dot(across_wall) && before_top == i;
                before_top += usize::from(first_half);
                self.depths[at] = if first_half { under(point, a) } else { under(point, b) };
            }
            // The top comes after as many of the wall's points around the
            // ring as are before it that way.
            let wall_points = wall(&self.corners, k, forward).count();
            let steps = if forward { before_top } else { wall_points - before_top };
            let (ring_start, ring_len) = corner.ring;
            self.tops[ring_start + (corner.point - ring_start + steps) % ring_len] = Some(self.gables.len());

            self.ends[k].gable = true;
            self.ends[before].past_end = Some(self.gables.len());
            self.ends[after].before_start = Some(self.gables.len());
            self.gables.push(Gable { face: k, top, depth, before: before_top });
        }
    }

    /// Makes `self.face_corners` the corners of each face of `skeleton`
    /// that the roof has, with how far in from the eaves each is, and
    /// returns how far in the farthest is.
    fn find_faces(&mut self, skeleton: &Skeleton, footprint: &Footprint<'_>) -> Option<f64> {
        let Scratch { corners, gables, ends, depths, face_corners, face_ends, .. } = self;
        let forward = |k: usize, face: &Face| face.edge.0 == k;
        let under = |at: usize| (footprint.points[at], depths[at]);
        face_corners.clear();
        face_ends.clear();
        for (k, (face, ends)) in skeleton.faces.iter().zip(ends.iter()).enumerate() {
            if ends.gable {
                face_ends.push(face_corners.len());
                continue;
            }
            let last = face.vertices.len().saturating_sub(1);
            for (i, &vertex) in face.vertices.iter().enumerate() {
                // A gable's top in place of the apex of its face, with the
                // points along its wall on this face's side of the top.
                let gable = match (i, ends.past_end, ends.before_start) {
                    (1, Some(gable), _) => Some((gables[gable], true)),
                    (_, _, Some(gable)) if i + 1 == last => Some((gables[gable], false)),
                    _ => None,
                };
                let Some((gable, first_half)) = gable else {
                    let &[x, y, depth] = skeleton.vertices.get(vertex)?;
                    face_corners.push((DVec2::new(x, y), depth));
                    continue;
                };
                let along = wall(corners, gable.face, forward(gable.face, skeleton.faces.get(gable.face)?));
                if first_half {
                    face_corners.extend(along.take(gable.before).map(under));
                    face_corners.push((gable.top, gable.depth));
                } else {
                    face_corners.push((gable.top, gable.depth));
                    face_corners.extend(along.skip(gable.before).map(under));
                }
            }
            // The points along the face's own wall, which are at the eaves.
            face_corners.extend(wall(corners, k, forward(k, face)).map(|at| (footprint.points[at], 0.0)));
            face_ends.push(face_corners.len());
        }
        Some(face_corners.iter().map(|&(_, depth)| depth).fold(0.0, f64::max))
    }

    /// Builds the roof of [`build`] into `surface`, and returns whether
    /// there is one.
    fn build(
        &mut self,
        footprint: &Footprint<'_>,
        shape: FillExtrusionRoofShapeType,
        surface: &mut Surface<'_>,
        work: &mut Work,
        tessellator: &mut Tessellator,
    ) -> bool {
        if footprint.points.len() > MAX_VERTICES {
            return false;
        }
        self.find_corners(footprint);
        let Ok(skeleton) = Skeleton::build(&self.rings) else { return false };
        if skeleton.faces.len() != self.corners.len() || skeleton.vertices.len() < self.corners.len() {
            return false;
        }

        self.gables.clear();
        self.ends.clear();
        self.ends.resize(skeleton.faces.len(), Ends::default());
        self.depths.clear();
        self.depths.resize(footprint.points.len(), 0.0);
        self.tops.clear();
        self.tops.resize(footprint.points.len(), None);
        // A gable is a wall over an edge of a ring, which a ring that isn't
        // closed doesn't have all of.
        let closed = footprint.polygon.iter().zip(footprint.rings()).all(|(ring, points)| ring.len() > points.len());
        if closed && matches!(shape, FillExtrusionRoofShapeType::Gabled | FillExtrusionRoofShapeType::Gambrel) {
            self.find_gables(&skeleton, footprint);
        }
        // How far in from the eaves the roof's top is.
        let Some(run) = self.find_faces(&skeleton, footprint) else { return false };
        if !run.is_finite() || run < MIN_RUN {
            return false;
        }
        let slopes = profile(shape);

        // A face is what one edge's slope covers: how far in a point of it
        // is, is how far it is from the edge.
        let mut start = 0;
        for (face, &end) in skeleton.faces.iter().zip(&self.face_ends) {
            let corners: Corners = self.face_corners[start..end].iter().map(|&(p, depth)| (p, depth / run)).collect();
            start = end;
            let (Some(&[x0, y0, _]), Some(&[x1, y1, _])) =
                (skeleton.vertices.get(face.edge.0), skeleton.vertices.get(face.edge.1))
            else {
                return false;
            };
            let Some(along) = (DVec2::new(x1, y1) - DVec2::new(x0, y0)).try_normalize() else { continue };
            if corners.len() < 3 {
                continue;
            }
            // Into the face from its edge, which the face's farthest vertex
            // is on the side of.
            let inward = along.perp();
            let farthest = corners.iter().map(|&(p, _)| (p - DVec2::new(x0, y0)).dot(inward));
            let inward = if farthest.fold(0.0, |far: f64, d| if d.abs() > far.abs() { d } else { far }) < 0.0 {
                -inward
            } else {
                inward
            };

            work.tessellated.clear();
            work.tessellated.extend(corners.iter().map(|&(p, _)| Point::new(p.x, p.y)));
            work.triangulate(&[corners.len()], tessellator);
            for (i, slope) in slopes.iter().enumerate() {
                let to = slopes.get(i + 1).map_or(f64::INFINITY, |next| next.from);
                let gradient = inward * (slope.slope / run);
                surface.start_face();
                for triangle in &work.triangles {
                    let triangle = triangle.map(|i| corners[i as usize]);
                    let mut piece = if slopes.len() == 1 {
                        Corners::from_slice(&triangle)
                    } else {
                        band(&triangle, slope.from, to)
                    };
                    for (_, depth) in &mut piece {
                        *depth = slope.fraction + (*depth - slope.from) * slope.slope;
                    }
                    surface.polygon(&piece, gradient);
                }
            }
        }
        self.raise_walls(footprint, slopes, run, surface);
        surface.roof.run = run;
        true
    }

    /// Makes the outline of `surface`'s roof the rings of `footprint`, whose
    /// walls rise to the eaves but for those under a gable, which rise to
    /// the roof: with a vertex at the gable's top, and wherever a slope of
    /// `slopes` ends on the way to it.
    fn raise_walls(&self, footprint: &Footprint<'_>, slopes: &[Slope], run: f64, surface: &mut Surface<'_>) {
        let origin = footprint.origin;
        let (outline, rises) = (&mut surface.roof.outline, &mut surface.roof.rises);
        let rise = |depth: f64| fraction(slopes, depth).clamp(0.0, 1.0) as f32;
        outline.resize_with(footprint.polygon.len(), Vec::new);
        let mut start = 0;
        for ((vertices, ring), &end) in outline.iter_mut().zip(footprint.polygon).zip(footprint.ring_ends) {
            vertices.clear();
            let count = end - start;
            for (i, &vertex) in ring.iter().enumerate() {
                let Some(at) = (count > 0).then(|| start + i % count) else {
                    vertices.push(vertex);
                    rises.push(0.0);
                    continue;
                };
                let here = (footprint.points[at], self.depths[at] / run);
                vertices.push(vertex);
                rises.push(rise(here.1));
                let Some(&next_vertex) = ring.get(i + 1) else { continue };
                let next_at = start + (i + 1) % count;
                let next = (footprint.points[next_at], self.depths[next_at] / run);
                let top = self.tops[at].map(|gable| self.gables[gable]).map(|gable| (gable.top, gable.depth / run));

                // The wall's top from this vertex to the next, by way of
                // the gable's.
                let mut stop = |point: DVec2, depth: f64| {
                    let stop = (snap(point, origin), rise(depth));
                    let last = vertices.last().copied().zip(rises.last().copied());
                    if last != Some(stop) && stop != (next_vertex, rise(next.1)) {
                        vertices.push(stop.0);
                        rises.push(stop.1);
                    }
                };
                let mut from = here;
                for (to, is_top) in top.map(|top| (top, true)).into_iter().chain([(next, false)]) {
                    let rising = to.1 > from.1;
                    let breaks = slopes.iter().skip(1).map(|slope| slope.from);
                    let between = |level: &f64| from.1.min(to.1) < *level && *level < from.1.max(to.1);
                    let mut levels: SmallVec<[f64; 2]> = breaks.filter(between).collect();
                    if !rising {
                        levels.reverse();
                    }
                    for level in levels {
                        stop(level_crossing(from, to, level), level);
                    }
                    if is_top {
                        stop(to.0, to.1);
                    }
                    from = to;
                }
            }
            start = end;
        }
    }
}

/// Builds the roof of `shape` over `footprint`'s straight skeleton into
/// `surface`. `false` for a polygon without one, such as one that crosses
/// itself, and for one too narrow or with too many vertices.
pub(super) fn build(
    footprint: &Footprint<'_>,
    shape: FillExtrusionRoofShapeType,
    surface: &mut Surface<'_>,
    work: &mut Work,
    tessellator: &mut Tessellator,
) -> bool {
    // The scratch is the work's, which the faces are triangulated in too.
    let mut scratch = std::mem::take(&mut work.skeleton);
    let built = scratch.build(footprint, shape, surface, work, tessellator);
    work.skeleton = scratch;
    built
}
