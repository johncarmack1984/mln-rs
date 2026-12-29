//! The tile index and `cut_tile` on small inputs: tiles' errors, where a
//! world that wraps or doesn't puts features, and what cutting keeps.

use approx::assert_abs_diff_eq;
use geo_types::{Coord, Geometry, LineString, MultiPoint, Point};
use mln_engine::tile::{FeatureParts, WholePolygon};
use mln_style::feature::{Feature, Value};

use super::mercator::project_features;
use crate::sources::geojson::tile::{Error, Options, TileIndex, TileOptions, cut_tile};

/// The features of GeoJSON text, in the world square.
fn read(geojson: &str) -> Vec<Feature<f64>> {
    project_features(mln_style::feature::geojson::features(geojson.parse().unwrap()).unwrap())
}

#[test]
fn a_line_through_a_vertex_on_a_tile_border_is_cut_there_with_its_metrics() {
    // The second vertex is on the border of tile 13/2344/3134.
    let line = read(
        r#"{"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates":
            [[-77.031373697916663, 38.895516493055553], [-77.01416015625, 38.887532552083336], [-76.99, 38.87]]}}"#,
    );
    let tile = TileOptions { line_metrics: true, buffer: 2048, extent: 8192, ..TileOptions::default() };
    let index = TileIndex::new(&line, Options { tile, ..Options::default() });

    let tile = index.tile(13, 2344, 3134).unwrap();
    let [feature] = &tile[..] else { panic!("{tile:?}") };
    let expected = LineString::from(vec![(-2048i16, 2747), (408, 5037)]);
    assert_eq!(feature.geometry, Some(Geometry::LineString(expected)));
    let Value::Double(start) = feature.properties["mapbox_clip_start"] else { panic!("{feature:?}") };
    let Value::Double(end) = feature.properties["mapbox_clip_end"] else { panic!("{feature:?}") };
    assert_abs_diff_eq!(0.660_622, start, epsilon = 1e-5);
    assert_abs_diff_eq!(1.0, end, epsilon = 1e-5);
}

/// A vertex in the middle of a straight side, which a tile's border passes
/// through, ends the tile's part of it.
#[test]
fn a_straight_side_through_a_vertex_on_a_tile_border_is_cut_there() {
    let features = read(
        r#"{"type": "GeometryCollection", "geometries": [
            {"type": "LineString", "coordinates": [[-90, 66.51326], [0, 66.51326], [90, 66.51326]]},
            {"type": "Polygon", "coordinates": [[[-90, 0], [0, 0], [90, 0], [90, 66.51326], [-90, 66.51326], [-90, 0]]]}
        ]}"#,
    );
    let tile = TileOptions { buffer: 0, ..TileOptions::default() };
    let index = TileIndex::new(&features, Options { tile, ..Options::default() });
    let tile = index.tile(1, 1, 0).unwrap();
    let [line, polygon] = &tile[..] else { panic!("{tile:?}") };
    assert_eq!(line.geometry, Some(Geometry::LineString(LineString::from(vec![(0i16, 2048), (2048, 2048)]))));
    let Some(Geometry::Polygon(polygon)) = &polygon.geometry else { panic!("{polygon:?}") };
    for corner in [(0, 4096), (2048, 4096), (2048, 2048), (0, 2048)] {
        assert!(polygon.exterior().0.contains(&corner.into()), "{corner:?} {polygon:?}");
    }
}

/// Twice the signed area of a ring, positive for clockwise with y down.
fn shoelace(ring: &[Coord<i16>]) -> i64 {
    let mut sum = 0;
    for (p, q) in ring.iter().zip(ring.iter().cycle().skip(1)) {
        sum += i64::from(p.x) * i64::from(q.y) - i64::from(q.x) * i64::from(p.y);
    }
    sum
}

#[test]
fn polygon_rings_are_closed_and_rewound() {
    // The first polygon is wound as RFC 7946 wants, the second the other
    // way round, both with a hole. The second one's outer ring is open.
    let polygons = read(
        r#"{"type": "MultiPolygon", "coordinates": [
            [[[0, 0], [40, 0], [40, 40], [0, 40], [0, 0]], [[10, 10], [10, 30], [30, 30], [30, 10], [10, 10]]],
            [[[-40, 0], [-40, 40], [-80, 40], [-80, 0]], [[-50, 10], [-70, 10], [-70, 30], [-50, 30], [-50, 10]]]
        ]}"#,
    );
    let index = TileIndex::new(&polygons, Options::default());
    let tile = index.tile(0, 0, 0).unwrap();
    let Some(Geometry::MultiPolygon(polygons)) = &tile[0].geometry else { panic!("{tile:?}") };
    assert_eq!(polygons.0.len(), 2);
    for polygon in polygons {
        let [hole] = polygon.interiors() else { panic!("{polygon:?}") };
        assert!([polygon.exterior(), hole].iter().all(|ring| ring.0.first() == ring.0.last()), "{polygon:?}");
        assert!(shoelace(&polygon.exterior().0) > 0, "outer ring {:?}", polygon.exterior());
        assert!(shoelace(&hole.0) < 0, "hole {hole:?}");
    }
}

#[test]
fn a_tile_past_the_max_zoom_or_the_last_row_is_an_error() {
    let index = TileIndex::new(
        &read(r#"{"type": "Point", "coordinates": [0, 0]}"#),
        Options { max_zoom: 4, ..Options::default() },
    );
    assert_eq!(index.tile(5, 0, 0), Err(Error::ZoomPastMax(5)));
    assert_eq!(index.tile(2, 0, 4), Err(Error::RowPastEnd { z: 2, y: 4 }));
    // Columns wrap around the world, and share the tile.
    let tile = index.tile(1, 1, 1).unwrap();
    assert!(std::sync::Arc::ptr_eq(&index.tile(1, 3, 1).unwrap(), &tile));
}

#[test]
fn an_index_of_no_features_has_empty_tiles() {
    let index = TileIndex::new(&[], Options::default());
    assert!(index.tile(0, 0, 0).unwrap().is_empty());
    assert!(index.tile(7, 37, 48).unwrap().is_empty());
}

/// Geometries in the world square itself, the unit square, in a world that
/// wraps or doesn't, and the one feature that a tile of theirs has, in the
/// tile's units.
type WrapCase = (&'static str, Vec<Geometry>, bool, (u8, u32, u32), Geometry<i16>);

#[test]
fn a_tile_has_what_lies_within_its_buffer_in_a_world_that_wraps_or_not() {
    let cases: [WrapCase; 4] = [
        (
            "without wrap, is cut at the buffer around the world",
            vec![LineString::from(vec![(0.25, -3.0), (0.75, 0.5), (1.25, 0.5)]).into()],
            false,
            (0, 0, 0),
            LineString::from(vec![(2770i16, -64), (3072, 2048), (4160, 2048)]).into(),
        ),
        (
            "wraps around the antimeridian",
            vec![Point::new(0.999, 0.25).into()],
            true,
            (1, 0, 0),
            Point::new(-8i16, 2048).into(),
        ),
        (
            "is cut above and below the world",
            vec![LineString::from(vec![(0.25, -3.0), (0.75, 3.0)]).into()],
            true,
            (0, 0, 0),
            LineString::from(vec![(2043i16, -64), (2395, 4160)]).into(),
        ),
        (
            "leaves out points outside the world",
            vec![Point::new(0.5, 5.0).into(), Point::new(0.5, f64::INFINITY).into(), Point::new(0.5, 0.5).into()],
            false,
            (0, 0, 0),
            Point::new(2048i16, 2048).into(),
        ),
    ];
    for (name, geometries, wrap, (z, x, y), expected) in cases {
        let features: Vec<_> = geometries.into_iter().map(Feature::new).collect();
        let index = TileIndex::new(&features, Options { wrap, ..Options::default() });
        let tile = index.tile(z, x, y).unwrap();
        let [feature] = &tile[..] else { panic!("{name}: {tile:?}") };
        assert_eq!(feature.geometry, Some(expected), "{name}");
    }
}

#[test]
fn a_world_without_wrap_has_no_tile_beside_it_and_copies_nothing_across_the_antimeridian() {
    let in_the_two_top_tiles = MultiPoint::from(vec![(0.25, 0.25), (0.75, 0.25)]);
    let index = TileIndex::new(&[Feature::new(in_the_two_top_tiles)], Options { wrap: false, ..Options::default() });
    assert_eq!(index.tile(1, 0, 0).unwrap().len(), 1);
    assert!(index.tile(1, 2, 0).unwrap().is_empty());
    assert!(index.tile(1, u32::MAX, 0).unwrap().is_empty());

    let point = project_features(vec![Feature::new(Point::new(179.9, -10.0))]);
    let index = TileIndex::new(&point, Options { wrap: false, ..Options::default() });
    assert!(index.tile(1, 0, 1).unwrap().is_empty());
    assert_eq!(index.tile(1, 1, 1).unwrap().len(), 1);
}

/// The least and greatest x and y of `polygon`.
fn bounds(polygon: &geo_types::Polygon<i16>) -> [i16; 4] {
    let ring = &polygon.exterior().0;
    let (xs, ys) = (ring.iter().map(|p| p.x), ring.iter().map(|p| p.y));
    [xs.clone().min().unwrap(), ys.clone().min().unwrap(), xs.max().unwrap(), ys.max().unwrap()]
}

/// The bounds of the one polygon that `tile` has.
#[track_caller]
fn part_bounds(tile: &FeatureParts) -> [i16; 4] {
    let [Feature { geometry: Some(Geometry::Polygon(polygon)), .. }] = &tile.features[..] else { panic!("{tile:?}") };
    bounds(polygon)
}

/// A rectangle in the world square, from `x1` to `x2`, a fifth of a tile
/// of zoom 2 high, in the tiles at y = 1 there.
fn rectangle(x1: f64, x2: f64) -> Vec<Feature<f64>> {
    vec![Feature::new(geo_types::Rect::new((x1, 0.30), (x2, 0.35)).to_polygon())]
}

#[test]
fn a_tile_holds_a_polygon_under_two_tiles_across_whole_beside_its_part_of_it() {
    // 1.4 tiles of zoom 2 across, from the tile at x = 0 to the one at
    // x = 2.
    let index = TileIndex::new(&rectangle(0.20, 0.55), Options::default());
    for (x, part, whole) in [
        (0, [3277, 819, 4160, 1638], [3277, 819, 9011, 1638]),
        (1, [-64, 819, 4160, 1638], [-819, 819, 4915, 1638]),
        (2, [-64, 819, 819, 1638], [-4915, 819, 819, 1638]),
    ] {
        let tile = index.parts(2, x, 1).unwrap();
        let [WholePolygon { feature: 0, part: 0, polygon }] = &tile.whole_polygons[..] else { panic!("{tile:?}") };
        assert_eq!(part_bounds(&tile), part, "the part in the tile at x = {x}");
        assert_eq!(bounds(polygon), whole, "the whole in the tile at x = {x}");
    }
}

#[test]
fn a_tile_holds_no_polygon_whole_that_it_holds_all_of_or_that_is_two_tiles_across() {
    // 2.2 tiles of zoom 2 across, which a tile there holds its part of,
    // and 1.1 tiles of zoom 1.
    let index = TileIndex::new(&rectangle(0.20, 0.75), Options::default());
    let tile = index.parts(2, 1, 1).unwrap();
    assert_eq!(part_bounds(&tile), [-64, 819, 4160, 1638]);
    assert!(tile.whole_polygons.is_empty(), "{tile:?}");
    let tile = index.parts(1, 0, 0).unwrap();
    assert_eq!(bounds(&tile.whole_polygons[0].polygon), [1638, 2458, 6144, 2867]);

    // Within the one tile of zoom 0.
    let tile = index.parts(0, 0, 0).unwrap();
    assert!(tile.whole_polygons.is_empty(), "{tile:?}");
}

#[test]
fn a_tile_holds_no_polygon_whole_that_has_more_points_than_a_buildings_footprint() {
    // As wide as the rectangle that tiles hold whole, with 2000 points
    // along its top.
    let top = (0..2000).map(|i| (0.20 + 0.35 * f64::from(i) / 1999.0, 0.30));
    let ring: Vec<(f64, f64)> = top.chain([(0.55, 0.35), (0.20, 0.35), (0.20, 0.30)]).collect();
    let polygon = geo_types::Polygon::new(ring.into(), Vec::new());
    let index = TileIndex::new(&[Feature::new(polygon)], Options::default());
    let tile = index.parts(2, 1, 1).unwrap();
    assert_eq!(part_bounds(&tile), [-64, 819, 4160, 1638]);
    assert!(tile.whole_polygons.is_empty(), "{:?}", tile.whole_polygons);
}

#[test]
fn cut_tile_puts_a_feature_in_its_tiles_units() {
    let tile = cut_tile(&[Feature::new(Point::new(0.75, 0.25))], 1, 1, 0, &TileOptions::default(), false, false);
    let [feature] = &tile[..] else { panic!("{tile:?}") };
    assert_eq!(feature.geometry, Some(Geometry::Point(Point::new(2048, 2048))));
}

/// A line that ends past the coordinates that a tile's vertices hold is cut
/// where they end, so that it keeps its direction: without clipping, and
/// with a buffer that reaches farther than they do.
#[rstest::rstest]
#[case::unclipped(64, false)]
#[case::unclipped_with_a_wide_buffer(16384, false)]
#[case::clipped_at_a_wide_buffer(16384, true)]
fn cut_tile_keeps_the_direction_of_a_line_that_ends_far_from_the_tile(#[case] buffer: u16, #[case] clip: bool) {
    // From the middle of tile 5/10/10 to 10 tiles east and 2 south of it.
    let line = LineString::from(vec![(10.5 / 32.0, 10.5 / 32.0), (20.5 / 32.0, 12.5 / 32.0)]);
    let options = TileOptions { extent: 8192, buffer, ..TileOptions::default() };
    let tile = cut_tile(&[Feature::new(line)], 5, 10, 10, &options, false, clip);
    let [feature] = &tile[..] else { panic!("{tile:?}") };
    let Some(Geometry::LineString(line)) = &feature.geometry else { panic!("{feature:?}") };
    let [start, end] = line.0[..] else { panic!("{line:?}") };
    assert_eq!(start, Coord { x: 4096, y: 4096 });
    // The farthest coordinate of a vertex that keeps a flag beside it.
    assert_eq!(end.x, i16::MAX / 2);
    let slope = f64::from(end.y - start.y) / f64::from(end.x - start.x);
    assert_abs_diff_eq!(slope, 0.2, epsilon = 1e-3);
}

/// A tile keeps what its vertices' coordinates reach whole, which is
/// farther before its edges than after them: two tiles before.
#[rstest::rstest]
#[case::within_reach(8.5, -12288)]
#[case::past_reach(0.5, i16::MIN / 2)]
fn cut_tile_keeps_an_unclipped_line_as_far_before_the_tile_as_its_vertices_reach(#[case] from: f64, #[case] x: i16) {
    // Along the middle of tile 5/10/10, from column `from` to the tile's own.
    let line = LineString::from(vec![(from / 32.0, 10.5 / 32.0), (10.5 / 32.0, 10.5 / 32.0)]);
    let options = TileOptions { extent: 8192, ..TileOptions::default() };
    let tile = cut_tile(&[Feature::new(line)], 5, 10, 10, &options, false, false);
    let [feature] = &tile[..] else { panic!("{tile:?}") };
    let Some(Geometry::LineString(line)) = &feature.geometry else { panic!("{feature:?}") };
    assert_eq!(line.0[..], [Coord { x, y: 4096 }, Coord { x: 4096, y: 4096 }]);
}

fn raised_index(data: &str, tile: TileOptions) -> TileIndex {
    use mln_style::crs::MERCATOR;
    use mln_style::sources::geojson::{GeoJSONOptions, SourceFeatures};
    use mln_style::types::HeightMode;

    let features = SourceFeatures::new(
        data.parse().unwrap(),
        &GeoJSONOptions { height_mode: Some(HeightMode::Absolute), ..Default::default() },
    )
    .unwrap()
    .into_world(&MERCATOR);
    TileIndex::from_source(features, &MERCATOR, Options { tile, ..Options::default() })
}

#[test]
fn a_summit_on_a_straight_line_appears_when_its_height_exceeds_the_tolerance() {
    // At the equator the tolerance is about 98 meters at zoom 0 and 49 at zoom 1.
    let index = raised_index(
        r#"{"type":"LineString","coordinates":[[-120,0],[-90,0,70],[-60,0]]}"#,
        TileOptions { tolerance: 0.01, buffer: 0, ..Default::default() },
    );
    assert_eq!(index.parts(0, 0, 0).unwrap().heights[0].meters, [0., 0.]);
    assert_eq!(index.parts(1, 0, 1).unwrap().heights[0].meters, [0., 70., 0.]);
}

#[test]
fn adjacent_tiles_agree_on_height_and_progress_after_a_vertical_climb() {
    let index = raised_index(
        r#"{"type":"LineString","coordinates":[[-90,0,-20],[-90,0,80],[90,0,120]]}"#,
        TileOptions { line_metrics: true, tolerance: 0., buffer: 0, ..Default::default() },
    );
    let left = index.parts(1, 0, 1).unwrap();
    let right = index.parts(1, 1, 1).unwrap();
    assert_eq!(left.heights[0].meters, [-20., 80., 100.]);
    assert_eq!(right.heights[0].meters, [100., 120.]);
    let end = &left.features[0].properties["mapbox_clip_end"];
    assert_eq!(end, &right.features[0].properties["mapbox_clip_start"]);
    assert!(matches!(end, Value::Double(fraction) if *fraction > 0.5 && *fraction < 1.));
}

#[test]
fn reversing_a_polygon_ring_reverses_its_heights_alone() {
    let index = raised_index(
        r#"{"type":"Polygon","coordinates":[
            [[0,0,1],[30,0,2],[30,30,3],[0,30,4],[0,0,1]],
            [[10,10,5],[20,10,6],[20,20,7],[10,20,8],[10,10,5]]
        ]}"#,
        TileOptions::default(),
    );
    let tile = index.parts(0, 0, 0).unwrap();
    assert_eq!(tile.heights[0].meters, [1., 4., 3., 2., 1., 5., 6., 7., 8., 5.]);
}

#[test]
fn a_vertical_line_in_a_collection_keeps_its_length_and_its_own_heights() {
    let index = raised_index(
        r#"{"type":"GeometryCollection","geometries":[
            {"type":"Point","coordinates":[0,0,17]},
            {"type":"MultiLineString","coordinates":[[[0,0,1],[0,0,1]],[[0,0,-3],[0,0,42]]]}
        ]}"#,
        TileOptions { line_metrics: true, tolerance: 0., ..Default::default() },
    );
    let tile = index.parts(0, 0, 0).unwrap();
    assert_eq!(tile.features.len(), 2);
    assert_eq!(tile.heights[0].meters, [17.]);
    assert_eq!(tile.heights[1].meters, [-3., 42.]);
    assert_eq!(tile.features[1].properties["mapbox_clip_start"], Value::Double(0.));
    assert_eq!(tile.features[1].properties["mapbox_clip_end"], Value::Double(1.));
}
