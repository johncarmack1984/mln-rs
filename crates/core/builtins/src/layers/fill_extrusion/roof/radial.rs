//! The roofs that rise to a point over the polygon: a pyramid's flat sides
//! and a dome's curved ones, each from an edge of the polygon to the top.

use std::f64::consts::FRAC_PI_2;

use glam::DVec2;
use mln_style::types::FillExtrusionRoofShapeType;
use smallvec::SmallVec;

use super::{Footprint, Frame, Surface, Work};

/// How far inside every edge's line the top has to be, in tile units, for
/// each edge to have a side of the roof.
const MIN_MARGIN: f64 = 1e-3;

/// The steps a dome's side rises in, from the eaves to the top.
const DOME_STEPS: usize = 8;

/// The edges of a ring, each as its start, its end and the unit vector into
/// the ring from it.
type Edges = SmallVec<[(DVec2, DVec2, DVec2); 16]>;

/// The edges of `ring` with a length, for a ring wound either way.
fn edges(ring: &[DVec2]) -> Edges {
    let next = |i: usize| ring[(i + 1) % ring.len()];
    let area: f64 = (0..ring.len()).map(|i| ring[i].perp_dot(next(i))).sum();
    let side = if area >= 0.0 { 1.0 } else { -1.0 };
    (0..ring.len())
        .filter_map(|i| {
            let (a, b) = (ring[i], next(i));
            let along = (b - a).try_normalize()?;
            Some((a, b, along.perp() * side))
        })
        .collect()
}

/// How far inside the nearest edge's line `point` is: positive where every
/// edge faces it.
fn margin(edges: &[(DVec2, DVec2, DVec2)], point: DVec2) -> f64 {
    edges.iter().map(|&(a, _, inward)| (point - a).dot(inward)).fold(f64::INFINITY, f64::min)
}

/// Builds the roof of `shape`, a pyramid or a dome, over `footprint` into
/// `surface`: a side from each edge to the top, over the middle of its
/// frame. `false` for a polygon with holes, and for one whose edges don't
/// all face that point.
pub(super) fn build(
    footprint: &Footprint<'_>,
    shape: FillExtrusionRoofShapeType,
    surface: &mut Surface<'_>,
    work: &mut Work,
) -> bool {
    if footprint.ring_ends.len() != 1 {
        return false;
    }
    let ring = footprint.outer();
    let edges = edges(ring);
    let Some(frame) = Frame::of(ring, super::Direction::Automatic, &mut work.hull, &mut work.sorted) else {
        return false;
    };
    let top = frame.center;
    let run = margin(&edges, top);
    if run <= MIN_MARGIN {
        return false;
    }

    // How far in toward the top, how far up, and how steep the side is at
    // each step, in fractions of the roof's height per distance in from
    // the eaves, with the edge 1 away from the top. A dome's side is a
    // quarter circle, upright at the eaves, where the slope is that of
    // half a step up.
    let steps: SmallVec<[(f64, f64, f64); DOME_STEPS + 1]> = if shape == FillExtrusionRoofShapeType::Dome {
        (0..=DOME_STEPS)
            .map(|step| {
                let angle = FRAC_PI_2 * step as f64 / DOME_STEPS as f64;
                let slope_at = FRAC_PI_2 * (step as f64).max(0.5) / DOME_STEPS as f64;
                let slope = if step == DOME_STEPS { 0.0 } else { slope_at.cos() / slope_at.sin() };
                (1.0 - angle.cos(), angle.sin(), slope)
            })
            .collect()
    } else {
        SmallVec::from_slice(&[(0.0, 0.0, 1.0), (1.0, 1.0, 1.0)])
    };

    for &(a, b, inward) in &edges {
        // How far the top is from the edge's line, which the side rises
        // over.
        let distance = (top - a).dot(inward);
        surface.start_face();
        for pair in steps.windows(2) {
            let corner = |from: DVec2, (inset, fraction, slope): (f64, f64, f64)| {
                (from.lerp(top, inset), fraction, inward * (slope / distance))
            };
            let (low_a, low_b) = (corner(a, pair[0]), corner(b, pair[0]));
            let (high_a, high_b) = (corner(a, pair[1]), corner(b, pair[1]));
            surface.triangle([low_a, low_b, high_b]);
            surface.triangle([low_a, high_b, high_a]);
        }
    }
    surface.roof.level_outline(footprint.polygon);
    surface.roof.run = run;
    true
}
