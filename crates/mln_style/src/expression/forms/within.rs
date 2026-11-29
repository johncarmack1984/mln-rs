// Integer arithmetic on tile coordinates wraps where the C++ int64_t
// arithmetic could overflow (UB in C++; it wraps on the targets we build
// for). Rings and lines with fewer than two points walk no edges (C++ reads
// out of bounds for an empty one).

use std::f64::consts::PI;

use geo_types::{Coord, Geometry, Polygon};
use geojson::GeoJson;
use geometry::Point;

use crate::constants::{DEGREES_MAX, EXTENT, LONGITUDE_MAX};
use crate::conversion::{Convertible, Error};
use crate::crs::WorldMapping;
use crate::expression::parse::{ParseResult, ParsingContext};
use crate::expression::{EvaluationContext, Expr, Node};
use crate::feature::{Feature, GeometryCoordinates, GeometryTileFeature, Value as MbglValue};
use crate::geometry::{FeatureType, to_feature_type};
use crate::log_target;
use crate::sources::geojson::features_to_world;
use crate::tile_id::CanonicalTileID;

// --- util/geometry_util ---

/// A bounding box: min x, min y, max x, max y.
type WithinBBox = [i64; 4];
const DEFAULT_WITHIN_BBOX: WithinBBox = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];

type TilePolygon = Vec<Vec<Point<i64>>>;

/// Whether a point on a polygon's boundary is within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BoundaryMode {
    Inside,
    Outside,
}

fn update_bbox(bbox: &mut WithinBBox, p: &Point<i64>) {
    bbox[0] = bbox[0].min(p.x);
    bbox[1] = bbox[1].min(p.y);
    bbox[2] = bbox[2].max(p.x);
    bbox[3] = bbox[3].max(p.y);
}

/// Check if bbox1 is within bbox2.
fn box_within_box(bbox1: &WithinBBox, bbox2: &WithinBBox) -> bool {
    if bbox1[0] <= bbox2[0] {
        return false;
    }
    if bbox1[2] >= bbox2[2] {
        return false;
    }
    if bbox1[1] <= bbox2[1] {
        return false;
    }
    if bbox1[3] >= bbox2[3] {
        return false;
    }
    true
}

fn ray_intersect(p: &Point<i64>, p1: &Point<i64>, p2: &Point<i64>) -> bool {
    ((p1.y > p.y) != (p2.y > p.y))
        && (p.x
            < (p2.x.wrapping_sub(p1.x))
                .wrapping_mul(p.y.wrapping_sub(p1.y))
                .wrapping_div(p2.y.wrapping_sub(p1.y))
                .wrapping_add(p1.x))
}

/// Check if point p is on line segment with end points p1 and p2.
fn point_on_boundary(p: &Point<i64>, p1: &Point<i64>, p2: &Point<i64>) -> bool {
    // requirements of point p on line segment:
    // 1. colinear: cross product of vector p->p1(x1, y1) and vector
    //    p->p2(x2, y2) equals to 0
    // 2. p is between p1 and p2
    let x1 = p.x.wrapping_sub(p1.x);
    let y1 = p.y.wrapping_sub(p1.y);
    let x2 = p.x.wrapping_sub(p2.x);
    let y2 = p.y.wrapping_sub(p2.y);
    (x1.wrapping_mul(y2).wrapping_sub(x2.wrapping_mul(y1)) == 0)
        && (x1.wrapping_mul(x2) <= 0)
        && (y1.wrapping_mul(y2) <= 0)
}

fn segment_intersect_segment(a: &Point<i64>, b: &Point<i64>, c: &Point<i64>, d: &Point<i64>) -> bool {
    // a, b are end points for line segment1, c and d are end points for
    // line segment2
    let perp = |v1: &Point<i64>, v2: &Point<i64>| v1.x.wrapping_mul(v2.y).wrapping_sub(v1.y.wrapping_mul(v2.x));

    // check if two segments are parallel or not
    // precondition is end point a, b is inside polygon, if line a->b is
    // parallel to polygon edge c->d, then a->b won't intersect with c->d
    let vector_p = Point::new(b.x.wrapping_sub(a.x), b.y.wrapping_sub(a.y));
    let vector_q = Point::new(d.x.wrapping_sub(c.x), d.y.wrapping_sub(c.y));
    if perp(&vector_q, &vector_p) == 0 {
        return false;
    }

    // check if p1 and p2 are in different sides of line segment q1->q2
    let two_sided = |p1: &Point<i64>, p2: &Point<i64>, q1: &Point<i64>, q2: &Point<i64>| {
        // q1->p1 (x1, y1), q1->p2 (x2, y2), q1->q2 (x3, y3)
        let x1 = p1.x.wrapping_sub(q1.x);
        let y1 = p1.y.wrapping_sub(q1.y);
        let x2 = p2.x.wrapping_sub(q1.x);
        let y2 = p2.y.wrapping_sub(q1.y);
        let x3 = q2.x.wrapping_sub(q1.x);
        let y3 = q2.y.wrapping_sub(q1.y);
        let ret1 = x1.wrapping_mul(y3).wrapping_sub(x3.wrapping_mul(y1));
        let ret2 = x2.wrapping_mul(y3).wrapping_sub(x3.wrapping_mul(y2));
        (ret1 > 0 && ret2 < 0) || (ret1 < 0 && ret2 > 0)
    };

    // If lines are intersecting with each other, the relative location
    // should be: a and b lie in different sides of segment c->d, c and d lie
    // in different sides of segment a->b
    two_sided(a, b, c, d) && two_sided(c, d, a, b)
}

fn line_intersect_polygon(p1: &Point<i64>, p2: &Point<i64>, polygon: &TilePolygon) -> bool {
    // loop through every edge of every ring
    polygon.iter().any(|ring| ring.windows(2).any(|edge| segment_intersect_segment(p1, p2, &edge[0], &edge[1])))
}

/// Ray casting algorithm for detecting if point is in polygon.
fn point_within_polygon(point: &Point<i64>, polygon: &TilePolygon, boundary_mode: BoundaryMode) -> bool {
    let mut within = false;
    for ring in polygon {
        // loop through every edge of the ring
        for edge in ring.windows(2) {
            if point_on_boundary(point, &edge[0], &edge[1]) {
                return boundary_mode == BoundaryMode::Inside;
            }
            if ray_intersect(point, &edge[0], &edge[1]) {
                within = !within;
            }
        }
    }
    within
}

fn point_within_polygons(point: &Point<i64>, polygons: &[TilePolygon], boundary_mode: BoundaryMode) -> bool {
    polygons.iter().any(|polygon| point_within_polygon(point, polygon, boundary_mode))
}

fn line_string_within_polygon(line: &[Point<i64>], polygon: &TilePolygon) -> bool {
    // First, check if geometry points of line segments are all inside polygon
    if !line.iter().all(|point| point_within_polygon(point, polygon, BoundaryMode::Outside)) {
        return false;
    }

    // Second, check if there is line segment intersecting polygon edge
    !line.windows(2).any(|segment| line_intersect_polygon(&segment[0], &segment[1], polygon))
}

fn line_string_within_polygons(line: &[Point<i64>], polygons: &[TilePolygon]) -> bool {
    polygons.iter().any(|polygon| line_string_within_polygon(line, polygon))
}

fn lat_lon_to_tile_coordinates(point: &Coord<f64>, canonical: &CanonicalTileID) -> Point<i64> {
    let size = f64::from(EXTENT) * 2f64.powi(i32::from(canonical.z));

    let x = (point.x + LONGITUDE_MAX) * size / DEGREES_MAX;
    let y =
        (LONGITUDE_MAX - crate::math::rad2deg((point.y * PI / DEGREES_MAX + PI / 4.0).tan().ln())) * size / DEGREES_MAX;

    // `util::clamp<int64_t>(static_cast<int64_t>(x), min, max)`; `as`
    // saturates where the C++ cast is UB.
    Point::new(x as i64, y as i64)
}

/// `point`, a place in the world square of a registered projection, in the
/// coordinates of the tiles at `canonical`'s zoom.
fn world_to_tile_coordinates(point: &Coord<f64>, canonical: &CanonicalTileID) -> Point<i64> {
    let size = f64::from(EXTENT) * 2f64.powi(i32::from(canonical.z));
    Point::new((point.x * size) as i64, (point.y * size) as i64)
}

fn get_tile_polygon(
    polygon: &Polygon<f64>,
    bbox: &mut WithinBBox,
    to_tile: &impl Fn(&Coord<f64>) -> Point<i64>,
) -> TilePolygon {
    let mut result = Vec::with_capacity(1 + polygon.interiors().len());
    for ring in std::iter::once(polygon.exterior()).chain(polygon.interiors()) {
        let mut temp = Vec::with_capacity(ring.0.len());
        for p in &ring.0 {
            let coord = to_tile(p);
            temp.push(coord);
            update_bbox(bbox, &coord);
        }
        result.push(temp);
    }
    result
}

/// The polygons of `polygon_geo_set` in tile coordinates, each of its
/// positions converted by `to_tile`.
fn get_tile_polygons(
    polygon_geo_set: &Geometry<f64>,
    bbox: &mut WithinBBox,
    to_tile: &impl Fn(&Coord<f64>) -> Point<i64>,
) -> Vec<TilePolygon> {
    match polygon_geo_set {
        Geometry::MultiPolygon(polygons) => polygons.iter().map(|pg| get_tile_polygon(pg, bbox, to_tile)).collect(),
        Geometry::Polygon(polygon) => vec![get_tile_polygon(polygon, bbox, to_tile)],
        Geometry::Rect(rect) => vec![get_tile_polygon(&rect.to_polygon(), bbox, to_tile)],
        Geometry::Triangle(triangle) => vec![get_tile_polygon(&triangle.to_polygon(), bbox, to_tile)],
        _ => Vec::new(),
    }
}

/// The polygons of `polygon_geo_set`, in lng/lat, in the coordinates of the
/// tiles at `canonical`'s zoom: Web Mercator's where `world` is `None`, and
/// else those of the world square of `world`, a registered projection's,
/// where a GeoJSON source of a map drawn in it places them
/// ([`features_to_world`]).
fn get_polygons(
    polygon_geo_set: &Geometry<f64>,
    canonical: &CanonicalTileID,
    world: Option<&WorldMapping>,
    bbox: &mut WithinBBox,
) -> Vec<TilePolygon> {
    let Some(world) = world else {
        return get_tile_polygons(polygon_geo_set, bbox, &|p| lat_lon_to_tile_coordinates(p, canonical));
    };
    let places = features_to_world(vec![Feature::new(polygon_geo_set.clone())], world);
    match places.first().and_then(|feature| feature.geometry.as_ref()) {
        Some(places) => get_tile_polygons(places, bbox, &|p| world_to_tile_coordinates(p, canonical)),
        None => Vec::new(),
    }
}

fn update_point(p: &mut Point<i64>, bbox: &mut WithinBBox, poly_bbox: &WithinBBox, world_size: i64) {
    if p.x < poly_bbox[0] || p.x > poly_bbox[2] {
        let get_shift = |point: &Point<i64>, polygon_side: i64, size: i64| -> i64 {
            if point.x.wrapping_sub(polygon_side) > size / 2 {
                return -size;
            }
            if polygon_side.wrapping_sub(point.x) > size / 2 {
                return size;
            }
            0
        };

        let mut shift = get_shift(p, poly_bbox[0], world_size);
        if shift == 0 {
            shift = get_shift(p, poly_bbox[2], world_size);
        }
        p.x = p.x.wrapping_add(shift);
    }
    update_bbox(bbox, p);
}

/// `EXTENT * coordinate`, wrapping as in C++: an int32 times a uint32 is a
/// uint32 product there, widened to `int64_t` afterwards.
fn tile_shift(coordinate: u32) -> i64 {
    i64::from((EXTENT as u32).wrapping_mul(coordinate))
}

fn world_size(canonical: &CanonicalTileID) -> i64 {
    (f64::from(EXTENT) * 2f64.powi(i32::from(canonical.z))) as i64
}

/// The points of `points`, in `canonical`, in the coordinates of the tiles
/// at its zoom. Where the world `wraps`, a point more than half the world
/// east or west of the polygons moves a world toward them.
fn get_tile_points(
    points: &GeometryCoordinates,
    canonical: &CanonicalTileID,
    wraps: bool,
    bbox: &mut WithinBBox,
    poly_bbox: &WithinBBox,
) -> Vec<Point<i64>> {
    let x_shift = tile_shift(canonical.x);
    let y_shift = tile_shift(canonical.y);
    let world_size = world_size(canonical);
    let mut results = Vec::with_capacity(points.len());
    for p in points {
        let mut point = Point::new(i64::from(p.x) + x_shift, i64::from(p.y) + y_shift);
        if wraps {
            update_point(&mut point, bbox, poly_bbox, world_size);
        } else {
            update_bbox(bbox, &point);
        }
        results.push(point);
    }
    results
}

/// The lines of `lines`, in `canonical`, in the coordinates of the tiles at
/// its zoom. Where the world `wraps`, lines that span less than half the
/// world move as points do.
fn get_tile_lines(
    lines: &[GeometryCoordinates],
    canonical: &CanonicalTileID,
    wraps: bool,
    bbox: &mut WithinBBox,
    poly_bbox: &WithinBBox,
) -> Vec<Vec<Point<i64>>> {
    let x_shift = tile_shift(canonical.x);
    let y_shift = tile_shift(canonical.y);
    let mut results = Vec::with_capacity(lines.len());
    for line in lines {
        let mut line_string = Vec::with_capacity(line.len());
        for p in line {
            let point = Point::new(i64::from(p.x) + x_shift, i64::from(p.y) + y_shift);
            update_bbox(bbox, &point);
            line_string.push(point);
        }
        results.push(line_string);
    }

    let world_size = world_size(canonical);
    if wraps && bbox[2].wrapping_sub(bbox[0]) <= world_size / 2 {
        *bbox = DEFAULT_WITHIN_BBOX;
        for line in &mut results {
            for p in line.iter_mut() {
                update_point(p, bbox, poly_bbox, world_size);
            }
        }
    }
    results
}

/// Whether `feature`, in `canonical` of the world square of `world` (Web
/// Mercator's where `None`), lies inside `polygon_geo_set`.
fn feature_within_polygons(
    feature: &dyn GeometryTileFeature,
    canonical: &CanonicalTileID,
    world: Option<&WorldMapping>,
    polygon_geo_set: &Geometry<f64>,
) -> bool {
    let mut poly_bbox = DEFAULT_WITHIN_BBOX;
    let polygons = get_polygons(polygon_geo_set, canonical, world, &mut poly_bbox);
    let wraps = world.is_none_or(WorldMapping::wraps);
    // An empty multi-polygon contains nothing.
    if polygons.is_empty() {
        return false;
    }
    // A geometry that can't be decoded is within nothing.
    let Ok(geometries) = feature.get_geometries() else {
        return false;
    };
    match feature.get_type() {
        FeatureType::Point => {
            // C++ asserts a geometry and reads `geometries.at(0)` (which
            // throws when there is none).
            let Some(first) = geometries.first() else {
                return false;
            };
            let mut point_bbox = DEFAULT_WITHIN_BBOX;
            let points = get_tile_points(first, canonical, wraps, &mut point_bbox, &poly_bbox);
            if !box_within_box(&point_bbox, &poly_bbox) {
                return false;
            }

            points.iter().all(|p| point_within_polygons(p, &polygons, BoundaryMode::Outside))
        }
        FeatureType::LineString => {
            let mut line_bbox = DEFAULT_WITHIN_BBOX;
            let multi_line_string = get_tile_lines(&geometries, canonical, wraps, &mut line_bbox, &poly_bbox);
            if !box_within_box(&line_bbox, &poly_bbox) {
                return false;
            }

            multi_line_string.iter().all(|line| line_string_within_polygons(line, &polygons))
        }
        _ => false,
    }
}

const POLYGON_REQUIRED: &str = "'within' expression requires valid geojson source that contains polygon geometry type.";

fn parse_value(value: &Convertible<'_>, ctx: &mut ParsingContext) -> Option<GeoJson> {
    if value.is_object() {
        let mut error = Error::default();
        let geojson = value.to_geojson(&mut error);
        if let Some(geojson) = geojson
            && error.message.is_empty()
        {
            return Some(geojson);
        }
        ctx.error(error.message);
    }

    ctx.error(POLYGON_REQUIRED.to_owned());
    None
}

fn get_polygon_info(geometry: Option<&geojson::Geometry>, ctx: &mut ParsingContext) -> Option<Geometry<f64>> {
    match geometry.map(|g| crate::feature::geojson::geometry(g.clone())) {
        Some(Ok(geometry)) if to_feature_type(Some(&geometry)) == FeatureType::Polygon => return Some(geometry),
        Some(Err(e)) => {
            ctx.error(e.to_string());
            return None;
        }
        _ => {}
    }
    ctx.error(POLYGON_REQUIRED.to_owned());
    None
}

/// The geometry of each feature of `geojson`; a bare geometry is one.
pub(crate) fn geojson_geometries(geojson: &GeoJson) -> Vec<Option<&geojson::Geometry>> {
    match geojson {
        GeoJson::Geometry(geometry) => vec![Some(geometry)],
        GeoJson::Feature(feature) => vec![feature.geometry.as_ref()],
        GeoJson::FeatureCollection(collection) => collection.features.iter().map(|f| f.geometry.as_ref()).collect(),
    }
}

/// `["within", geojson]`: whether the feature lies inside the polygons.
#[derive(Clone, PartialEq)]
pub(crate) struct Within {
    geojson_source: GeoJson,
    geometries: Geometry<f64>,
}

/// A `within` crosses as its GeoJSON, as the style writes it, and finds its
/// polygons again.
impl mln_wire::Wire for Within {
    fn write(&self, w: &mut mln_wire::Writer) {
        self.source_value().write(w);
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        Within::try_from(MbglValue::read(r)?).ok().or_else(|| r.fail("invalid within GeoJSON"))
    }
}

impl TryFrom<MbglValue> for Within {
    type Error = String;

    fn try_from(value: MbglValue) -> Result<Self, String> {
        let mut ctx = ParsingContext::without_functions();
        parse_value(&Convertible::from(&value), &mut ctx)
            .and_then(|geojson_source| Within::from_source(geojson_source, &mut ctx))
            .ok_or_else(|| ctx.get_combined_errors())
    }
}

impl From<Within> for MbglValue {
    fn from(within: Within) -> Self {
        within.source_value()
    }
}

impl Within {
    pub(crate) fn parse(value: &Convertible<'_>, ctx: &mut ParsingContext) -> ParseResult {
        // object value, quoted with ["within", value]
        if value.array_length() != 2 {
            ctx.error(format!(
                "'within' expression requires exactly one argument, but found {} instead.",
                value.array_length() - 1
            ));
            return None;
        }

        let parsed_value = parse_value(&value.array_member(1), ctx)?;
        Within::from_source(parsed_value, ctx).map(|within| Expr::new(Node::Within(Box::new(within))))
    }

    /// The `within` of a GeoJSON value: of its first polygon. Every
    /// non-polygon before that reports an error.
    fn from_source(geojson_source: GeoJson, ctx: &mut ParsingContext) -> Option<Within> {
        let candidates = geojson_geometries(&geojson_source);
        let found = candidates.iter().find_map(|geometry| get_polygon_info(*geometry, ctx));
        // An empty collection has no geometry to report an error about.
        if candidates.is_empty() {
            ctx.error(POLYGON_REQUIRED.to_owned());
        }
        Some(Within { geometries: found?, geojson_source })
    }
}

impl Within {
    pub(crate) fn eval_bool(&self, params: &EvaluationContext<'_>) -> bool {
        let (Some(feature), Some(canonical)) = (params.feature, params.canonical) else {
            return false;
        };
        let geometry_type = feature.get_type();
        // Currently only support Point and LineString types in Polygon/Polygons
        if geometry_type == FeatureType::Point || geometry_type == FeatureType::LineString {
            return feature_within_polygons(feature, canonical, params.registered_world(), &self.geometries);
        }
        log::warn!(
            target: log_target::GENERAL,
            "within expression currently only support Point/LineString geometry type."
        );

        false
    }

    pub(crate) fn serialize(&self) -> MbglValue {
        MbglValue::Array(vec![MbglValue::String("within".to_owned()), self.source_value()])
    }

    /// The GeoJSON, as a style value.
    fn source_value(&self) -> MbglValue {
        crate::conversion::json_to_value(&serde_json::to_value(&self.geojson_source).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;
    use crate::expression::Functions;
    use crate::expression::value::Value;

    #[test]
    fn empty_feature_collection_is_a_parse_error() {
        let document = serde_json::json!(["within", {"type": "FeatureCollection", "features": []}]);
        let mut ctx = ParsingContext::new(&Functions::with_builtins());
        assert!(ctx.parse_expression(&Convertible::from(&document), None).is_none());
        assert_eq!(ctx.get_errors().len(), 1);
        assert_eq!(ctx.get_errors()[0].message, POLYGON_REQUIRED);
    }

    struct PointFeature(crate::feature::GeometryCollection);

    impl GeometryTileFeature for PointFeature {
        fn get_type(&self) -> FeatureType {
            FeatureType::Point
        }

        fn get_value(&self, _key: &str) -> Option<MbglValue> {
            None
        }

        fn get_geometries(&self) -> Result<Cow<'_, crate::feature::GeometryCollection>, crate::error::Error> {
            Ok(Cow::Borrowed(&self.0))
        }
    }

    /// An empty multi-polygon parses, and contains nothing.
    #[test]
    fn nothing_is_within_an_empty_multi_polygon() {
        let document = serde_json::json!(["within", {"type": "MultiPolygon", "coordinates": []}]);
        let mut ctx = ParsingContext::new(&Functions::with_builtins());
        let within = ctx.parse_expression(&Convertible::from(&document), None).expect("parses");
        let feature = PointFeature(vec![vec![Point::new(10, 10)]].into());
        let canonical = CanonicalTileID::new(3, 3, 3);
        let params = EvaluationContext::from_feature(Some(&feature)).with_canonical_tile_id(Some(&canonical));
        assert_eq!(within.evaluate(&params), Ok(Value::Bool(false)));
    }

    /// A feature's tile coordinates are a place in the world square of its
    /// map's projection: in the identity's, where tile 0/0/0 spans -90 to 90
    /// on both axes, the point at 45 E, 45 N is three quarters across and a
    /// quarter down, which Web Mercator's formulas would put at 90 E, 66.5 N.
    #[test]
    fn features_are_within_in_the_world_of_their_tile() {
        let document = serde_json::json!(["within", {"type": "Polygon",
            "coordinates": [[[44, 44], [46, 44], [46, 46], [44, 46], [44, 44]]]}]);
        let mut ctx = ParsingContext::new(&Functions::with_builtins());
        let within = ctx.parse_expression(&Convertible::from(&document), None).expect("parses");
        let identity = WorldMapping::new(std::sync::Arc::new(crate::crs::Crs::identity()));
        let canonical = CanonicalTileID::new(0, 0, 0);
        let point = PointFeature(vec![vec![Point::new(6144, 2048)]].into());
        let params = EvaluationContext::from_feature(Some(&point)).with_canonical_tile_id(Some(&canonical));
        assert_eq!(within.evaluate(&params.with_world(Some(&identity))), Ok(Value::Bool(true)));
        assert_eq!(within.evaluate(&params), Ok(Value::Bool(false)));
        assert_eq!(within.evaluate(&params.with_world(Some(&WorldMapping::default()))), Ok(Value::Bool(false)));

        // A world that doesn't wrap has no copy to move a point to: one at
        // the identity's left edge, 90 W, stays there, where a world east
        // would put it at 90 E, inside the polygon.
        let document = serde_json::json!(["within", {"type": "Polygon",
            "coordinates": [[[80, -10], [100, -10], [100, 10], [80, 10], [80, -10]]]}]);
        let within = ctx.parse_expression(&Convertible::from(&document), None).expect("parses");
        let at_the_left_edge = PointFeature(vec![vec![Point::new(1, 4096)]].into());
        let params = EvaluationContext::from_feature(Some(&at_the_left_edge))
            .with_canonical_tile_id(Some(&canonical))
            .with_world(Some(&identity));
        assert_eq!(within.evaluate(&params), Ok(Value::Bool(false)));
    }
}
