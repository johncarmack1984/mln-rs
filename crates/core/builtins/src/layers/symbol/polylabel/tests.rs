use mln_style::geometry::Point;

use super::{Polygon, PolylabelScratch, polylabel};

/// A polygon of polylabel's fixtures (testdata/polylabel).
fn fixture(name: &str) -> Polygon<f64> {
    let path =
        std::path::Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("testdata/polylabel").join(name);
    let value = mln_wire::json::parse_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|ring| {
            ring.as_array()
                .unwrap()
                .iter()
                .map(|pt| {
                    let coords = pt.as_array().unwrap();
                    Point::new(coords[0].as_f64().unwrap(), coords[1].as_f64().unwrap())
                })
                .collect()
        })
        .collect()
}

fn ring(points: &[(f64, f64)]) -> Polygon<f64> {
    vec![points.iter().map(|&(x, y)| Point::new(x, y)).collect()]
}

#[test]
fn polylabel_finds_the_pole_of_inaccessibility_to_its_precision() {
    let mut scratch = PolylabelScratch::default();
    assert_eq!(
        polylabel(&fixture("water1.json"), 1.0, &mut scratch),
        Some(Point::new(3_865.850_097_656_25, 2_124.878_417_968_75))
    );
    assert_eq!(polylabel(&fixture("water1.json"), 50.0, &mut scratch), Some(Point::new(3_854.296_875, 2_123.828_125)));
    assert_eq!(polylabel(&fixture("water2.json"), 1.0, &mut scratch), Some(Point::new(3263.5, 3263.5)));
    // Degenerate polygons, without an inside, still have a pole.
    assert_eq!(
        polylabel(&ring(&[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 0.0)]), 1.0, &mut scratch),
        Some(Point::new(0.0, 0.0))
    );
    assert_eq!(
        polylabel(&ring(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]), 1.0, &mut scratch),
        Some(Point::new(0.0, 0.0))
    );
}
