use approx::assert_ulps_eq;

use super::*;

fn vertices(points: &[(f64, f64)]) -> Vertices {
    let mut out = Vertices::new();
    for &(x, y) in points {
        out.push(Vertex::new(x, y, 0.0), false);
    }
    out
}

#[track_caller]
fn assert_points_eq(expected: &[(f64, f64)], actual: &Vertices, range: Range) {
    let coords = &actual.coords[range.as_usize()];
    assert_eq!(expected.len(), coords.len(), "{expected:?} != {coords:?}");
    for (&(x, y), &[ax, ay]) in expected.iter().zip(coords) {
        assert_ulps_eq!(x, ax);
        assert_ulps_eq!(y, ay);
    }
}

/// A line or ring that crosses the band from 10 to 40 on x several times.
const ZIGZAG: [(f64, f64); 14] = [
    (0.0, 0.0),
    (50.0, 0.0),
    (50.0, 10.0),
    (20.0, 10.0),
    (20.0, 20.0),
    (30.0, 20.0),
    (30.0, 30.0),
    (50.0, 30.0),
    (50.0, 40.0),
    (25.0, 40.0),
    (25.0, 50.0),
    (0.0, 50.0),
    (0.0, 60.0),
    (25.0, 60.0),
];

/// A line's pieces within the band, each with where along the line it
/// starts and ends when cutting tracks line metrics.
#[test]
fn a_line_is_cut_into_the_pieces_within_the_band() {
    let mut zigzag = ZIGZAG.to_vec();
    zigzag.push((30.0, 60.0));
    let expected = [
        (&[(10.0, 0.0), (40.0, 0.0)][..], 10.0, 40.0),
        (&[(40.0, 10.0), (20.0, 10.0), (20.0, 20.0), (30.0, 20.0), (30.0, 30.0), (40.0, 30.0)], 70.0, 130.0),
        (&[(40.0, 40.0), (25.0, 40.0), (25.0, 50.0), (10.0, 50.0)], 160.0, 200.0),
        (&[(10.0, 60.0), (25.0, 60.0), (30.0, 60.0)], 230.0, 250.0),
    ];
    let mut out = FeaturePool::default();
    let zigzag_verts = vertices(&zigzag);
    let zigzag_line = Line { points: Range::new(0, zigzag_verts.len()), ..Line::default() };
    clip_line::<X>(&zigzag_verts, &zigzag_line, 10.0, 40.0, true, &mut out);
    assert_eq!(expected.len(), out.lines.len(), "{:?}", out.lines);
    for ((points, start, end), piece) in expected.iter().zip(&out.lines) {
        assert_points_eq(points, &out.vertices, piece.points);
        assert_eq!((*start, *end), (piece.start, piece.end));
    }

    out.clear();
    let square = vertices(&[(0.0, 0.0), (50.0, 0.0), (50.0, 10.0), (0.0, 10.0)]);
    let square_line = Line { points: Range::new(0, square.len()), ..Line::default() };
    clip_line::<X>(&square, &square_line, 10.0, 40.0, false, &mut out);
    assert_eq!(2, out.lines.len(), "{:?}", out.lines);
    assert_points_eq(&[(10.0, 0.0), (40.0, 0.0)], &out.vertices, out.lines[0].points);
    assert_points_eq(&[(40.0, 10.0), (10.0, 10.0)], &out.vertices, out.lines[1].points);
}

#[test]
fn a_ring_is_cut_along_the_band_and_closed() {
    let mut zigzag = ZIGZAG.to_vec();
    zigzag.push((0.0, 0.0));
    let mut clipped = Vertices::new();
    let mut bbox = Bbox::EMPTY;
    let zigzag_verts = vertices(&zigzag);
    clip_ring_into::<X>(&zigzag_verts, Range::new(0, zigzag_verts.len()), 10.0, 40.0, &mut clipped, &mut bbox);
    #[rustfmt::skip]
    let expected = [
        (10.0, 0.0), (40.0, 0.0), (40.0, 10.0), (20.0, 10.0), (20.0, 20.0), (30.0, 20.0), (30.0, 30.0), (40.0, 30.0),
        (40.0, 40.0), (25.0, 40.0), (25.0, 50.0), (10.0, 50.0), (10.0, 60.0), (25.0, 60.0), (10.0, 24.0), (10.0, 0.0),
    ];
    assert_points_eq(&expected, &clipped, Range::new(0, clipped.len()));

    clipped.clear();
    let square = vertices(&[(0.0, 0.0), (50.0, 0.0), (50.0, 10.0), (0.0, 10.0), (0.0, 0.0)]);
    clip_ring_into::<X>(&square, Range::new(0, square.len()), 10.0, 40.0, &mut clipped, &mut bbox);
    assert_points_eq(
        &[(10.0, 0.0), (40.0, 0.0), (40.0, 10.0), (10.0, 10.0), (10.0, 0.0)],
        &clipped,
        Range::new(0, clipped.len()),
    );
}
