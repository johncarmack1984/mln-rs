//! Roofs that rise radially from each edge of the polygon to a common apex.

use glam::DVec2;
use mln_style::types::FillExtrusionRoofShapeType;
use smallvec::SmallVec;

use super::{Footprint, Frame, Surface, Work};

/// How far inside every edge's line the top has to be, in tile units, for
/// each edge to have a side of the roof.
const MIN_MARGIN: f64 = 1e-3;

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

/// Inset from the eaves, height and slope, with the apex one unit in and up.
pub(super) type Profile = &'static [(f64, f64, f64)];

/// Quarter-circle meridian in 8 steps, upright at the eaves where the slope
/// matches half a step up.
const DOME_PROFILE: &[(f64, f64, f64)] = &[
    (0.0, 0.0, 10.153_170_387_608_86),
    (0.019_214_719_596_769_57, 0.195_090_322_016_128_25, 5.027_339_492_125_848),
    (0.076_120_467_488_713_26, 0.382_683_432_365_089_8, 2.414_213_562_373_095),
    (0.168_530_387_697_454_76, 0.555_570_233_019_602_2, 1.496_605_762_665_489_2),
    (0.292_893_218_813_452_4, 0.707_106_781_186_547_5, 1.0),
    (0.444_429_766_980_397_7, 0.831_469_612_302_545_2, 0.668_178_637_919_299),
    (0.617_316_567_634_910_2, 0.923_879_532_511_286_7, 0.414_213_562_373_095_15),
    (0.804_909_677_983_871_7, 0.980_785_280_403_230_4, 0.198_912_367_379_658_06),
    (1.0, 1.0, 0.0),
];

/// A clipped onion needs one height at each inset to meet the walls.
const ONION_CLIPPED_PROFILE: &[(f64, f64, f64)] = &[
    (0.0, 0.0, 6.0),
    (0.02, 0.16, 3.4),
    (0.08, 0.29, 1.5),
    (0.20, 0.40, 0.66),
    (0.40, 0.49, 0.34),
    (0.64, 0.57, 0.40),
    (0.82, 0.66, 0.75),
    (0.94, 0.80, 1.9),
    (1.0, 1.0, 5.0),
];

/// Halve the radius at each step so interpolating light across a triangle
/// follows the spokes even near the tip.
const CONE_PROFILE: &[(f64, f64, f64)] =
    &[(0.0, 0.0, 1.0), (0.5, 0.5, 1.0), (0.75, 0.75, 1.0), (0.875, 0.875, 1.0), (0.9375, 0.9375, 1.0), (1.0, 1.0, 1.0)];

const LINEAR_PROFILE: &[(f64, f64, f64)] = &[(0.0, 0.0, 1.0), (1.0, 1.0, 1.0)];

pub(super) fn profile(shape: FillExtrusionRoofShapeType) -> Profile {
    use FillExtrusionRoofShapeType::{Cone, Dome, Onion};
    match shape {
        Dome => DOME_PROFILE,
        Onion => ONION_CLIPPED_PROFILE,
        Cone => CONE_PROFILE,
        _ => LINEAR_PROFILE,
    }
}

/// The height and slope where a footprint clips the profile between rings.
pub(super) fn sample(steps: Profile, inset: f64) -> (f64, f64) {
    for pair in steps.windows(2) {
        let (start, low, a) = pair[0];
        let (end, high, b) = pair[1];
        if inset <= end {
            let t = ((inset - start) / (end - start)).clamp(0.0, 1.0);
            return (low + t * (high - low), a + t * (b - a));
        }
    }
    (1.0, 0.0)
}

/// Builds the roof of `shape` over `footprint` into
/// `surface`: a side from each edge to the top, over the middle of its
/// frame. `false` for a polygon with holes, and for one whose edges don't
/// all face that point unless the roof can overhang a recess.
pub(super) fn build(
    footprint: &Footprint<'_>,
    shape: FillExtrusionRoofShapeType,
    surface: &mut Surface<'_>,
    work: &mut Work,
) -> bool {
    use FillExtrusionRoofShapeType::{Cone, Onion};
    // Scaling a courtyard to the apex would seal it.
    if footprint.ring_ends.len() != 1 {
        return false;
    }
    let ring = footprint.outer();
    let edges = edges(ring);
    let Some(frame) = Frame::of(ring, super::Direction::Along, &mut work.hull, &mut work.sorted) else {
        return false;
    };
    let top = frame.center;
    let run = margin(&edges, top);
    if run <= MIN_MARGIN && shape != Onion {
        return false;
    }

    surface.roof.level_outline(footprint.polygon);
    // An onion sweeps scaled copies of the outline toward the apex.
    // Where the center is outside an edge, use the frame for the pitch.
    surface.roof.run = if run > MIN_MARGIN { run } else { frame.half_span() };
    if shape == Onion {
        onion(&edges, top, surface);
        return true;
    }

    let steps = profile(shape);
    let gradient = |i: usize| {
        let (a, _, inward) = edges[i];
        inward / (top - a).dot(inward)
    };
    for (i, &(a, b, _)) in edges.iter().enumerate() {
        // Smooth the cone across each shared spoke, except at the tip
        // where each sector keeps its own slope.
        let face = gradient(i);
        let (ga, gb) = if shape == Cone {
            let n = edges.len();
            ((gradient((i + n - 1) % n) + face) * 0.5, (face + gradient((i + 1) % n)) * 0.5)
        } else {
            (face, face)
        };
        surface.start_face();
        let mut previous = None;
        for &(inset, fraction, slope) in steps {
            let mut corner = |from: DVec2, g: DVec2| {
                let g = if fraction == 1.0 { face } else { g };
                surface.vertex(from.lerp(top, inset), fraction, g * slope)
            };
            let (high_a, high_b) = (corner(a, ga), corner(b, gb));
            if let Some((low_a, low_b)) = previous {
                surface.triangle([low_a, low_b, high_b]);
                surface.triangle([low_a, high_b, high_a]);
            }
            previous = Some((high_a, high_b));
        }
    }
    true
}

/// Inset, height and signed slope of the onion's meridian. The lower
/// rings flare out beyond the eaves, then the shoulder turns back in.
/// The two rings either side of the vertical tangent have finite slopes.
const ONION: &[(f64, f64, f64)] = &[
    (0.0, 0.0, -0.82),
    (-0.064, 0.065, -1.2),
    (-0.110, 0.130, -1.85),
    (-0.135, 0.195, -4.0),
    (-0.140, 0.235, -16.0),
    (-0.139, 0.270, 9.0),
    (-0.120, 0.335, 2.2),
    (-0.074, 0.402, 1.15),
    (0.0, 0.470, 0.78),
    (0.110, 0.545, 0.57),
    (0.245, 0.615, 0.46),
    (0.460, 0.705, 0.44),
    (0.680, 0.806, 0.52),
    (0.855, 0.904, 0.61),
    (1.0, 1.0, 0.72),
];

/// The signed distance to the edge decides which side of the bulb faces
/// down. On a recessed edge it can be the side above the shoulder.
fn onion(edges: &Edges, top: DVec2, surface: &mut Surface<'_>) {
    let count = edges.len();
    let face = |a: DVec2, inward: DVec2| {
        let run = (top - a).dot(inward);
        (inward / run.abs().max(MIN_MARGIN).copysign(run), run.is_sign_negative())
    };
    for (i, &(from, to, inward)) in edges.iter().enumerate() {
        let (a, _, prev) = edges[(i + count - 1) % count];
        let previous = face(a, prev);
        let current = face(from, inward);
        let tip = if (to - from).perp_dot(inward) > 0.0 { current } else { previous };
        // Average normals with the same vertical direction. At a turn
        // from facing up to facing down, use the corner's bisector.
        let spoke = if previous.1 == current.1 {
            ((previous.0 + current.0) * 0.5, current.1)
        } else {
            face(from, (prev + inward).try_normalize().unwrap_or(inward))
        };
        for &(inset, fraction, slope) in ONION {
            let (gradient, reversed) = if fraction == 1.0 { tip } else { spoke };
            surface.push_vertex(from.lerp(top, inset), fraction, gradient * slope);
            surface.roof.downward.push((slope < 0.0) != reversed);
        }
    }
    // Follow the eave's winding through the turn of the profile. Sorting
    // each triangle in plan would turn the underside inside out.
    for (i, &(a, b, inward)) in edges.iter().enumerate() {
        let mut left = (i * ONION.len()) as u32;
        let mut right = (((i + 1) % count) * ONION.len()) as u32;
        if (b - a).perp_dot(inward) > 0.0 {
            std::mem::swap(&mut left, &mut right);
        }
        for step in 0..ONION.len() as u32 - 1 {
            let (a, b) = (left + step, right + step);
            surface.roof.triangles.push([a, b, b + 1]);
            if step + 2 < ONION.len() as u32 {
                surface.roof.triangles.push([a, b + 1, a + 1]);
            }
        }
    }
}
