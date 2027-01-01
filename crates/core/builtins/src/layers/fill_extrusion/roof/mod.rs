//! The roofs of `fill-extrusion-roof-shape`: the mesh of a polygon's roof
//! and how high its walls rise under it.
//!
//! A roof's heights are fractions of its own height, 0 at the eaves and 1 at
//! its top, which `fill-extrusion-roof-height` scales as it draws. A roof
//! that slopes down to the eaves on every side stands on walls of one
//! height. A gabled or gambrel roof that isn't given a direction follows
//! the polygon's outline as those do, each wing of the polygon under a ridge
//! of its own, and the wall at the end of a ridge rises to it as a gable:
//! unless the polygon fills the rectangle around it but for a notch or a
//! bump, which one ridge is enough for. Any other roof is laid out over its
//! frame, that rectangle, and the polygon's outline cuts it: the walls rise
//! to meet it, with a vertex wherever their top bends.
//!
//! The roof is worked out from the polygon's own corner, so that the tiles
//! that hold copies of a polygon build the same roof for it. Where a tile
//! holds only a part of a polygon, the roof is that of the whole polygon if
//! the tile holds that beside the part
//! ([`whole_polygons`](mln_style::feature::GeometryTileFeature::whole_polygons)),
//! and else that of the part.

mod frame;
mod planes;
mod radial;
mod skeleton;
mod straight_skeleton;

use glam::{DVec2, Vec2};
use mln_style::geometry::Point;
use mln_style::hash::HashMap;
use mln_style::types::FillExtrusionRoofShapeType;
use smallvec::SmallVec;

use self::frame::Frame;
use crate::layers::tessellator::Tessellator;

/// A vertex of a roof's surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SurfaceVertex {
    pub(crate) at: Point<i16>,
    /// How far up the roof it is: 0 at the eaves, 1 at the top.
    pub(crate) fraction: f32,
    /// How fast the surface rises across the tile there, in fractions of the
    /// roof's height per tile unit.
    pub(crate) gradient: Vec2,
}

/// A polygon's roof.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Roof {
    /// The polygon's rings, with a vertex added wherever a wall's top
    /// bends.
    pub(crate) outline: Vec<Vec<Point<i16>>>,
    /// How far up the roof the wall rises at each vertex of `outline`, ring
    /// after ring.
    pub(crate) rises: Vec<f32>,
    pub(crate) vertices: Vec<SurfaceVertex>,
    /// Which surface normals point down. Empty for roofs without overhangs.
    pub(crate) downward: Vec<bool>,
    /// The flat cap of an overhanging roof, indexed into the outline.
    pub(crate) flat_cap: Vec<[u32; 3]>,
    /// The surface's triangles face outwards, including under overhangs.
    pub(crate) triangles: Vec<[u32; 3]>,
    /// The distance in tile units that the roof rises over: its height is
    /// this times the tangent of its pitch.
    pub(crate) run: f64,
}

impl Roof {
    /// The rings of the outline, each with how far up the roof the wall
    /// rises at each of its vertices.
    pub(crate) fn rings(&self) -> impl Iterator<Item = (&[Point<i16>], &[f32])> {
        let mut rises = self.rises.as_slice();
        self.outline.iter().map(move |ring| {
            let (of_ring, rest) = rises.split_at(ring.len().min(rises.len()));
            rises = rest;
            (ring.as_slice(), of_ring)
        })
    }

    /// The vertices of the outline and of the surface together.
    pub(crate) fn vertex_count(&self) -> usize {
        self.rises.len() + self.vertices.len()
    }

    /// Empties the roof, keeping its vectors for the next.
    fn clear(&mut self) {
        self.outline.iter_mut().for_each(Vec::clear);
        self.rises.clear();
        self.vertices.clear();
        self.downward.clear();
        self.flat_cap.clear();
        self.triangles.clear();
        self.run = 0.0;
    }

    /// Makes the outline the rings of `polygon` as they are, their walls
    /// all rising to the eaves.
    fn level_outline(&mut self, polygon: &[Vec<Point<i16>>]) {
        self.outline.resize_with(polygon.len(), Vec::new);
        for (outline, ring) in self.outline.iter_mut().zip(polygon) {
            outline.clear();
            outline.extend_from_slice(ring);
            self.rises.extend(std::iter::repeat_n(0.0, ring.len()));
        }
    }
}

/// The pitch in degrees of a roof of `shape` whose height isn't set.
pub(crate) fn default_pitch(shape: FillExtrusionRoofShapeType) -> f64 {
    use FillExtrusionRoofShapeType::{
        Cone, Dome, DoubleSaltbox, Flat, Gabled, Gambrel, HalfHipped, Hipped, Mansard, Onion, Pyramidal,
        QuadrupleSaltbox, Round, Saltbox, SideHalfHipped, SideHipped, Skillion,
    };
    match shape {
        Flat => 0.0,
        Skillion => 15.0,
        Gabled | Hipped | HalfHipped | SideHipped | SideHalfHipped | Pyramidal | Cone | Saltbox | Round => 30.0,
        // A dome as high as it is wide from its middle, and the steep
        // shapes.
        Mansard | Gambrel | Dome | DoubleSaltbox | QuadrupleSaltbox => 45.0,
        Onion => 60.0,
    }
}

/// The roof's direction in tile space. A bearing becomes the unit
/// vector the main slope faces at this polygon.
#[derive(Clone, Copy)]
pub(super) enum Direction {
    Along,
    Across,
    Facing(DVec2),
}

/// The roof of `shape` over `polygon`, an outer ring and its holes,
/// built in `tessellator`'s scratch,
/// which keeps it until the next. `None` for a flat roof, and for a polygon
/// that a roof can't be laid out over, which is flat too.
pub(super) fn build<'t>(
    polygon: &[Vec<Point<i16>>],
    shape: FillExtrusionRoofShapeType,
    direction: Direction,
    tessellator: &'t mut Tessellator,
) -> Option<&'t Roof> {
    use FillExtrusionRoofShapeType::{HalfHipped, Hipped, SideHalfHipped, SideHipped};
    if shape == FillExtrusionRoofShapeType::Flat {
        return None;
    }
    // The bearing of a one-ended hip points along the ridge toward
    // the hip. Without it there is no way to choose an end.
    let (shape, direction) = match (shape, direction) {
        (SideHipped | SideHalfHipped, Direction::Facing(end)) => (shape, Direction::Facing(end.perp())),
        (SideHipped, _) => (Hipped, Direction::Along),
        (SideHalfHipped, _) => (HalfHipped, direction),
        _ => (shape, direction),
    };
    // The scratch is the tessellator's, which triangulates the roof too.
    let mut scratch = std::mem::take(&mut tessellator.roof);
    let built = scratch.build(polygon, shape, direction, tessellator);
    if built && !scratch.roof.downward.is_empty() {
        scratch.roof.flat_cap.extend(tessellator.triangulate(polygon).iter().map(|&[a, b, c]| [a, c, b]));
    }
    tessellator.roof = scratch;
    built.then_some(&tessellator.roof.roof)
}

/// What building a roof keeps for the next: the roof, which [`build`]
/// returns, and the vectors it is worked out in.
#[derive(Default)]
pub(crate) struct RoofScratch {
    roof: Roof,
    /// The polygon's rings from its corner, one after another without the
    /// vertex that closes each, and where each ends.
    points: Vec<DVec2>,
    ring_ends: Vec<usize>,
    face: FaceVertices,
    work: Work,
}

/// The vectors that the roofs' builders fill and read on the way.
#[derive(Default)]
pub(super) struct Work {
    /// The points that the tessellator triangulates, and their triangles.
    pub(super) tessellated: Vec<Point<f64>>,
    pub(super) triangles: Vec<[u32; 3]>,
    /// The frame's hull, and the points it is found among.
    pub(super) hull: Vec<DVec2>,
    pub(super) sorted: Vec<DVec2>,
    /// Where a wall's top bends.
    pub(super) stops: Vec<DVec2>,
    /// What a roof over a skeleton is worked out in.
    skeleton: skeleton::Scratch,
}

impl Work {
    /// Triangulates `rings`, the rings of a polygon one after another in
    /// `self.tessellated`, each ending at one of `ring_ends`, into
    /// `self.triangles`.
    pub(super) fn triangulate(&mut self, ring_ends: &[usize], tessellator: &mut Tessellator) {
        self.triangles.clear();
        // Fast path for a single ring of 3 or 4 vertices: a triangle needs no
        // earcut, and a simple quad has at most one reflex corner whose
        // diagonal splits it into two triangles.
        if let &[len] = ring_ends
            && let Some(ring) = self.tessellated.get(..len)
            && triangulate_small(ring, &mut self.triangles)
        {
            return;
        }
        let mut start = 0;
        let rings: SmallVec<[&[Point<f64>]; 4]> = ring_ends
            .iter()
            .map(|&end| {
                let ring = self.tessellated.get(start..end).unwrap_or_default();
                start = end;
                ring
            })
            .collect();
        self.triangles.extend_from_slice(tessellator.triangulate(&rings));
    }
}

impl RoofScratch {
    /// Builds the roof of [`build`] into `self.roof`, and returns whether
    /// there is one.
    fn build(
        &mut self,
        polygon: &[Vec<Point<i16>>],
        shape: FillExtrusionRoofShapeType,
        direction: Direction,
        tessellator: &mut Tessellator,
    ) -> bool {
        let RoofScratch { roof, points, ring_ends, face, work } = self;
        let Some(outer) = polygon.first() else { return false };
        let (Some(x), Some(y)) = (outer.iter().map(|p| p.x).min(), outer.iter().map(|p| p.y).min()) else {
            return false;
        };
        let origin = Point::new(x, y);
        points.clear();
        ring_ends.clear();
        for ring in polygon {
            let closed = ring.len() > 1 && ring.first() == ring.last();
            points.extend(ring[..ring.len() - usize::from(closed)].iter().map(|&p| local(p, origin)));
            ring_ends.push(points.len());
        }
        let footprint = Footprint { polygon, origin, points, ring_ends };
        if footprint.outer().len() < 3 {
            return false;
        }

        // The roof that follows the polygon's outline, or else the one laid
        // out over the frame. A roof over the skeleton has no direction: a
        // gabled or gambrel one that is given a direction is the frame's,
        // and so is one over a polygon that fills its frame. Over a
        // rectangle they all are.
        let gabled = matches!(shape, FillExtrusionRoofShapeType::Gabled | FillExtrusionRoofShapeType::Gambrel);
        let skeletal = match shape {
            FillExtrusionRoofShapeType::Hipped
            | FillExtrusionRoofShapeType::Mansard
            | FillExtrusionRoofShapeType::QuadrupleSaltbox => true,
            _ => gabled && matches!(direction, Direction::Along),
        };
        let framed =
            skeletal.then(|| if gabled { footprint.fills_frame(work) } else { footprint.is_rectangle(work) }).flatten();
        let mut attempt = |build: &mut dyn FnMut(&mut Surface<'_>, &mut Work) -> bool| {
            roof.clear();
            let mut surface = Surface { origin, roof: &mut *roof, face: &mut *face };
            build(&mut surface, work) && !roof.triangles.is_empty() && roof.run > 0.0
        };
        let (along_outline, direction) = match shape {
            _ if skeletal => {
                let skeleton = framed.is_none()
                    && attempt(&mut |surface, work| skeleton::build(&footprint, shape, surface, work, tessellator));
                (skeleton, Direction::Along)
            }
            FillExtrusionRoofShapeType::Pyramidal
            | FillExtrusionRoofShapeType::Dome
            | FillExtrusionRoofShapeType::Cone
            | FillExtrusionRoofShapeType::Onion => {
                (attempt(&mut |surface, work| radial::build(&footprint, shape, surface, work)), Direction::Along)
            }
            _ => (false, direction),
        };
        along_outline
            || attempt(&mut |surface, work| {
                planes::build(&footprint, shape, direction, framed, surface, work, tessellator)
            })
    }
}

/// How far from the corners of its frame a ring's four vertices may be, in
/// tile units, for the ring to be a rectangle: as far as whole tile units
/// put the corners of one.
const RECTANGLE_TOLERANCE: f64 = 0.75;

/// How much of its frame a polygon covers for a gabled or gambrel roof over
/// it to be the frame's: a rectangle but for a notch or a bump, which one
/// ridge is enough for. The roof over a smaller part of its frame, as an L
/// is, follows its outline.
const FILLS_FRAME: f64 = 0.9;

/// A polygon as its roof is worked out: from its own corner.
pub(super) struct Footprint<'a> {
    pub(super) polygon: &'a [Vec<Point<i16>>],
    /// The corner the roof is worked out from: the least x and y of the
    /// outer ring.
    pub(super) origin: Point<i16>,
    /// The rings from `origin`, one after another without the vertex that
    /// closes each, and where each ends.
    pub(super) points: &'a [DVec2],
    pub(super) ring_ends: &'a [usize],
}

impl Footprint<'_> {
    /// The outer ring.
    fn outer(&self) -> &[DVec2] {
        self.points.get(..self.ring_ends.first().copied().unwrap_or(0)).unwrap_or_default()
    }

    /// The polygon's frame if it has no holes and covers [`FILLS_FRAME`] of
    /// that frame, as a rectangle does.
    fn fills_frame(&self, work: &mut Work) -> Option<Frame> {
        let outer = self.outer();
        if self.ring_ends.len() != 1 {
            return None;
        }
        let frame = Frame::of(outer, Direction::Along, &mut work.hull, &mut work.sorted)?;
        let area = (0..outer.len()).map(|i| outer[i].perp_dot(outer[(i + 1) % outer.len()])).sum::<f64>().abs() / 2.0;
        (area >= FILLS_FRAME * 4.0 * frame.half_u * frame.half_v).then_some(frame)
    }

    /// The polygon's frame if it is a rectangle without holes, whatever
    /// vertices it has along its walls: its roof over its skeleton is the
    /// roof of its frame's planes. Not asked of a ring with more vertices
    /// than a skeleton is worked out of, whose roof is the frame's either
    /// way.
    fn is_rectangle(&self, work: &mut Work) -> Option<Frame> {
        if self.ring_ends.len() != 1 || self.outer().len() > skeleton::MAX_VERTICES {
            return None;
        }
        let mut corner_iter = work.skeleton.corners(self.outer());
        let (Some(c0), Some(c1), Some(c2), Some(c3), None) =
            (corner_iter.next(), corner_iter.next(), corner_iter.next(), corner_iter.next(), corner_iter.next())
        else {
            return None;
        };
        let outer = [c0, c1, c2, c3];
        let frame = Frame::of(&outer, Direction::Along, &mut work.hull, &mut work.sorted)?;
        // Each corner at a corner of the frame of its own.
        let mut corners = 0u8;
        for &point in &outer {
            let (u, v) = ((point - frame.center).dot(frame.u), (point - frame.center).dot(frame.v));
            if (u.abs() - frame.half_u).abs() > RECTANGLE_TOLERANCE
                || (v.abs() - frame.half_v).abs() > RECTANGLE_TOLERANCE
            {
                return None;
            }
            corners |= 1 << (u8::from(u > 0.0) | u8::from(v > 0.0) << 1);
        }
        (corners == 0b1111).then_some(frame)
    }

    /// The rings.
    fn rings(&self) -> impl Iterator<Item = &[DVec2]> {
        let mut start = 0;
        self.ring_ends.iter().map(move |&end| {
            let ring = self.points.get(start..end).unwrap_or_default();
            start = end;
            ring
        })
    }
}

/// `p` from `origin`.
fn local(p: Point<i16>, origin: Point<i16>) -> DVec2 {
    DVec2::new(f64::from(p.x) - f64::from(origin.x), f64::from(p.y) - f64::from(origin.y))
}

/// The point of the tile at `point` from `origin`, on whole tile units, by
/// way of the nearest 256th: points that differ only by the rounding of how
/// they were worked out, as those that two faces of a roof share, come out
/// the same even halfway between units. A half rounds the same way wherever
/// the origin is.
fn snap(point: DVec2, origin: Point<i16>) -> Point<i16> {
    let unit = |value: f64, origin: i16| {
        let nearest = ((value * 256.0).round() / 256.0 + 0.5).floor();
        (nearest + f64::from(origin)).clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
    };
    Point::new(unit(point.x, origin.x), unit(point.y, origin.y))
}

/// Where the edge from `a` to `b` crosses the line `normal · p = offset`.
/// The same point, bit for bit, for the edge given from either end and for
/// the line given with both signs flipped, so that the triangles on either
/// side of an edge, and the faces on either side of a line, share it.
fn crossing(a: DVec2, b: DVec2, normal: DVec2, offset: f64) -> DVec2 {
    let (low, high) = if (a.x, a.y) <= (b.x, b.y) { (a, b) } else { (b, a) };
    let (at_low, at_high) = (normal.dot(low) - offset, normal.dot(high) - offset);
    let span = at_low - at_high;
    if span == 0.0 {
        return low.midpoint(high);
    }
    low + (high - low) * (at_low / span).clamp(0.0, 1.0)
}

/// The corners of a piece of a roof's face: a triangle of the polygon, cut
/// by the few lines the face ends at.
pub(super) type Piece = SmallVec<[DVec2; 8]>;

/// The part of the convex polygon `points` where `normal · p <= offset`.
/// Empty if less than a triangle is left.
fn clip(points: &[DVec2], normal: DVec2, offset: f64) -> Piece {
    let mut kept = Piece::new();
    let Some(&last) = points.last() else { return kept };
    let mut previous = (last, normal.dot(last) - offset);
    for &point in points {
        let current = (point, normal.dot(point) - offset);
        if (previous.1 < 0.0 && current.1 > 0.0) || (previous.1 > 0.0 && current.1 < 0.0) {
            kept.push(crossing(previous.0, current.0, normal, offset));
        }
        if current.1 <= 0.0 {
            kept.push(point);
        }
        previous = current;
    }
    if kept.len() < 3 {
        kept.clear();
    }
    kept
}

/// Triangulates a single 3- or 4-vertex ring without invoking `earcut`.
/// Returns `false` if the ring has more vertices or a degenerate quad whose
/// winding isn't clear, letting the caller fall back to `earcut`.
fn triangulate_small(ring: &[Point<f64>], out: &mut Vec<[u32; 3]>) -> bool {
    match ring {
        [_, _, _] => {
            out.push([0, 1, 2]);
            true
        }
        [p0, p1, p2, p3] => {
            let pts = [DVec2::new(p0.x, p0.y), DVec2::new(p1.x, p1.y), DVec2::new(p2.x, p2.y), DVec2::new(p3.x, p3.y)];
            let turns = [
                (pts[1] - pts[0]).perp_dot(pts[2] - pts[1]),
                (pts[2] - pts[1]).perp_dot(pts[3] - pts[2]),
                (pts[3] - pts[2]).perp_dot(pts[0] - pts[3]),
                (pts[0] - pts[3]).perp_dot(pts[1] - pts[0]),
            ];
            let pos = turns.iter().filter(|&&t| t > 0.0).count();
            let neg = turns.iter().filter(|&&t| t < 0.0).count();
            let split = match (pos, neg) {
                (4, 0) | (0, 4) => 0usize,
                // One reflex corner: its diagonal lies strictly inside a simple quad.
                (3, 1) => turns.iter().position(|&t| t < 0.0).map_or(0, |i| (i + 1) % 4),
                (1, 3) => turns.iter().position(|&t| t > 0.0).map_or(0, |i| (i + 1) % 4),
                _ => return false,
            };
            let a = split as u32;
            let b = ((split + 1) % 4) as u32;
            let c = ((split + 2) % 4) as u32;
            let d = ((split + 3) % 4) as u32;
            out.push([a, b, c]);
            out.push([a, c, d]);
            true
        }
        _ => false,
    }
}

/// The vertices of the face of a roof's surface that is being built, which
/// its triangles share: the surface's vertex at each place and height.
type FaceVertices = HashMap<(i16, i16, u16), u32>;

/// The surface of a roof as it is built, face by face.
pub(super) struct Surface<'a> {
    origin: Point<i16>,
    pub(super) roof: &'a mut Roof,
    face: &'a mut FaceVertices,
}

impl Surface<'_> {
    /// Starts a face, whose vertices are its own.
    fn start_face(&mut self) {
        self.face.clear();
    }

    /// The vertex of the face at `point` from the origin, `fraction` of the
    /// way up the roof, where the surface rises by `gradient`.
    fn vertex(&mut self, point: DVec2, fraction: f64, gradient: DVec2) -> u32 {
        let at = snap(point, self.origin);
        let fraction = fraction.clamp(0.0, 1.0) as f32;
        let key = (at.x, at.y, (fraction * f32::from(u16::MAX)).round() as u16);
        let vertices = &mut self.roof.vertices;
        *self.face.entry(key).or_insert_with(|| {
            vertices.push(SurfaceVertex { at, fraction, gradient: gradient.as_vec2() });
            vertices.len() as u32 - 1
        })
    }

    /// Pushes a vertex directly without face-local deduplication, returning
    /// its index in `roof.vertices`.
    fn push_vertex(&mut self, point: DVec2, fraction: f64, gradient: DVec2) -> u32 {
        let at = snap(point, self.origin);
        let fraction = fraction.clamp(0.0, 1.0) as f32;
        let index = self.roof.vertices.len() as u32;
        self.roof.vertices.push(SurfaceVertex { at, fraction, gradient: gradient.as_vec2() });
        index
    }

    /// Adds a triangle from already-pushed vertex indices `[a, b, c]`,
    /// skipping degenerate ones whose corners snapped to the same point and
    /// height.
    fn triangle_indices(&mut self, [a, b, c]: [u32; 3]) {
        let key = |i: u32| {
            let v = self.roof.vertices[i as usize];
            (v.at.x, v.at.y, (v.fraction * f32::from(u16::MAX)).round() as u16)
        };
        let (ka, kb, kc) = (key(a), key(b), key(c));
        if ka == kb || kb == kc || kc == ka {
            return;
        }
        self.triangle([a, b, c]);
    }

    /// Adds a triangle of vertices deduplicated within the face.
    /// A triangle too steep to have an area on whole tile units stands
    /// upright, and faces both ways: it still closes the surface between
    /// the heights of its corners. One with two corners at one place and
    /// height adds nothing.
    fn triangle(&mut self, [a, b, c]: [u32; 3]) {
        if a == b || b == c || c == a {
            return;
        }
        let at = |i: u32| {
            let p = self.roof.vertices[i as usize].at;
            DVec2::new(f64::from(p.x), f64::from(p.y))
        };
        let turn = (at(b) - at(a)).perp_dot(at(c) - at(a));
        if turn <= 0.0 {
            self.roof.triangles.push([a, b, c]);
        }
        if turn >= 0.0 {
            self.roof.triangles.push([a, c, b]);
        }
    }

    /// Adds a convex polygon with a height and gradient at each corner.
    fn polygon(&mut self, mut corners: impl ExactSizeIterator<Item = (DVec2, f64, DVec2)>) {
        if corners.len() < 3 {
            return;
        }
        let (Some(first), Some(second)) = (corners.next(), corners.next()) else { return };
        let [first, mut previous] = [first, second].map(|(p, height, gradient)| self.vertex(p, height, gradient));
        for (p, height, gradient) in corners {
            let next = self.vertex(p, height, gradient);
            self.triangle([first, previous, next]);
            previous = next;
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
