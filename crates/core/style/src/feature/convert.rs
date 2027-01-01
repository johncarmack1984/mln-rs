// Ring classification and the conversions between tile coordinates and
// longitude/latitude, which expressions and the tile decoders share.

use std::f64::consts::PI;

use geo_types::{Coord, CoordNum, Geometry, LineString, MultiLineString, MultiPolygon, Polygon};

use super::{GeometryCollection, GeometryRef};
use crate::constants::EXTENT;
use crate::crs::WorldMapping;
use crate::geometry::{FeatureType, Point};
use crate::tile_id::CanonicalTileID;

/// An index past the end of a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("index {index} is out of range for {len} elements")]
pub struct OutOfRange {
    pub index: usize,
    pub len: usize,
}

/// Twice the signed area of `ring`, positive for a ring that is clockwise
/// with y down.
#[must_use]
pub fn signed_area(ring: &[Point<i16>]) -> f64 {
    let Some(&last) = ring.last() else {
        return 0.0;
    };
    let mut prev = last;
    let mut sum = 0i64;
    for &p in ring {
        sum += (i64::from(prev.x) - i64::from(p.x)) * (i64::from(p.y) + i64::from(prev.y));
        prev = p;
    }
    sum as f64
}

/// Classifies an array of rings into polygons with outer rings and holes.
#[must_use]
pub fn classify_rings<'a>(rings: impl Into<GeometryRef<'a>>) -> Vec<GeometryCollection> {
    classify_rings_if(rings, |_| true)
}

/// Classifies only the polygons whose outer ring passes `include`, keeping
/// each selected polygon's holes.
#[cfg_attr(mln_wasm_opt_speed, optimize(speed))]
pub fn classify_rings_if<'a>(
    rings: impl Into<GeometryRef<'a>>,
    mut include: impl FnMut(&[Point<i16>]) -> bool,
) -> Vec<GeometryCollection> {
    let rings = rings.into();
    let mut polygons: Vec<GeometryCollection> = Vec::new();

    if rings.len() <= 1 {
        if rings.first().is_none_or(&mut include) {
            polygons.push(rings.to_owned_collection());
        }
        return polygons;
    }

    let mut polygon = GeometryCollection::new();
    let mut exterior = None;
    let mut keep = false;
    for ring in rings {
        let area = signed_area(ring);
        if area == 0.0 {
            continue;
        }
        let clockwise = area > 0.0;
        if *exterior.get_or_insert(clockwise) == clockwise {
            if !polygon.is_empty() {
                polygons.push(std::mem::take(&mut polygon));
            }
            keep = include(ring);
        }
        if keep {
            polygon.push(ring.to_vec());
        }
    }

    if !polygon.is_empty() {
        polygons.push(polygon);
    }

    polygons
}

/// Converts `geometries`, the geometry of a feature of type `feature_type`
/// in `tile_id`, from tile coordinates to the world square, which tile
/// 0/0/0 covers from 0 to 1 on both axes, y down: the place of a map in a
/// map, whose world mapping takes it to longitude/latitude. Fails with
/// [`OutOfRange`] for a point feature without rings. A feature of
/// `FeatureType::Unknown` fails a debug assertion and otherwise converts to
/// `Point(NaN, NaN)`.
pub fn convert_geometry_to_world<'a>(
    feature_type: FeatureType,
    geometries: impl Into<GeometryRef<'a>>,
    tile_id: &CanonicalTileID,
) -> Result<Geometry<f64>, OutOfRange> {
    let size = f64::from(EXTENT) * 2f64.powi(i32::from(tile_id.z));
    let x0 = f64::from(EXTENT) * f64::from(tile_id.x);
    let y0 = f64::from(EXTENT) * f64::from(tile_id.y);
    tile_geometry(feature_type, geometries.into(), |p: &Point<i16>| Coord {
        x: (f64::from(p.x) + x0) / size,
        y: (f64::from(p.y) + y0) / size,
    })
}

/// Converts `geometries`, the geometry of a feature of type `feature_type`
/// in `tile_id`, a tile of the world square of `world`, from tile
/// coordinates to longitude/latitude, every point in one batch: NaN where
/// `world` has none. Fails as [`convert_geometry_to_world`] does.
pub fn convert_geometry<'a>(
    feature_type: FeatureType,
    geometries: impl Into<GeometryRef<'a>>,
    tile_id: &CanonicalTileID,
    world: &WorldMapping,
) -> Result<Geometry<f64>, OutOfRange> {
    let mut geometry = convert_geometry_to_world(feature_type, geometries, tile_id)?;
    let mut places = Vec::new();
    for_each_coord_mut(&mut geometry, &mut |coord| places.push([coord.x, coord.y]));
    let mut coords = vec![crate::crs::CrsLatLng::INVALID; places.len()];
    world.lat_lngs_from_world(&places, &mut coords);
    let mut coords = coords.into_iter();
    for_each_coord_mut(&mut geometry, &mut |coord| {
        if let Some(ll) = coords.next() {
            *coord = Coord { x: ll.longitude, y: ll.latitude };
        }
    });
    Ok(geometry)
}

/// Calls `f` with every point of `geometry`, of the kinds that
/// [`tile_geometry`] makes, in order.
fn for_each_coord_mut(geometry: &mut Geometry<f64>, f: &mut impl FnMut(&mut Coord<f64>)) {
    match geometry {
        Geometry::Point(point) => f(&mut point.0),
        Geometry::MultiPoint(points) => points.iter_mut().for_each(|point| f(&mut point.0)),
        Geometry::LineString(line) => line.0.iter_mut().for_each(f),
        Geometry::MultiLineString(lines) => lines.iter_mut().for_each(|line| line.0.iter_mut().for_each(&mut *f)),
        Geometry::Polygon(polygon) => polygon_coords_mut(polygon, f),
        Geometry::MultiPolygon(polygons) => polygons.iter_mut().for_each(|polygon| polygon_coords_mut(polygon, f)),
        // The conversion makes none of these.
        Geometry::Line(_) | Geometry::GeometryCollection(_) | Geometry::Rect(_) | Geometry::Triangle(_) => {}
    }
}

/// Calls `f` with every point of `polygon`'s exterior, then of its
/// interiors.
fn polygon_coords_mut(polygon: &mut Polygon<f64>, f: &mut impl FnMut(&mut Coord<f64>)) {
    polygon.exterior_mut(|exterior| exterior.0.iter_mut().for_each(&mut *f));
    polygon.interiors_mut(|interiors| interiors.iter_mut().for_each(|ring| ring.0.iter_mut().for_each(&mut *f)));
}

/// `geometries`, the geometry of a feature of type `feature_type`, as a
/// geometry of `point`'s coordinates of its tile coordinates. Fails as
/// [`convert_geometry_to_world`] does.
fn tile_geometry(
    feature_type: FeatureType,
    geometries: GeometryRef<'_>,
    point: impl Fn(&Point<i16>) -> Coord<f64>,
) -> Result<Geometry<f64>, OutOfRange> {
    let line_string = |points: &[Point<i16>]| LineString(points.iter().map(&point).collect());

    match feature_type {
        FeatureType::Unknown => {
            debug_assert!(false, "convert_geometry_to_world of a feature of unknown type");
            Ok(Geometry::Point(geo_types::Point::new(f64::NAN, f64::NAN)))
        }

        FeatureType::Point => {
            if geometries.is_empty() {
                return Err(OutOfRange { index: 0, len: 0 });
            }
            let mut points = geometries.iter().flat_map(|ring| ring.iter().map(|p| geo_types::Point(point(p))));
            let Some(first) = points.next() else {
                return Ok(Geometry::MultiPoint(geo_types::MultiPoint::new(Vec::new())));
            };
            if let Some(second) = points.next() {
                let mut all = Vec::with_capacity(geometries.iter().map(<[Point<i16>]>::len).sum());
                all.push(first);
                all.push(second);
                all.extend(points);
                Ok(Geometry::MultiPoint(geo_types::MultiPoint(all)))
            } else {
                Ok(Geometry::Point(first))
            }
        }

        FeatureType::LineString => {
            if geometries.len() == 1
                && let Some(g) = geometries.first()
            {
                Ok(Geometry::LineString(line_string(g)))
            } else {
                Ok(Geometry::MultiLineString(MultiLineString(geometries.iter().map(line_string).collect())))
            }
        }

        FeatureType::Polygon => {
            if geometries.len() <= 1 {
                let exterior = geometries.first().map_or_else(|| LineString(Vec::new()), line_string);
                return Ok(Geometry::Polygon(Polygon::new(exterior, Vec::new())));
            }
            let mut multi_polygon: Vec<Polygon<f64>> = Vec::new();
            let mut current_exterior: Option<LineString<f64>> = None;
            let mut current_interiors: Vec<LineString<f64>> = Vec::new();
            let mut exterior_winding = None;
            for ring in geometries {
                let area = signed_area(ring);
                if area == 0.0 {
                    continue;
                }
                let clockwise = area > 0.0;
                if *exterior_winding.get_or_insert(clockwise) == clockwise {
                    if let Some(exterior) = current_exterior.replace(line_string(ring)) {
                        multi_polygon.push(Polygon::new(exterior, std::mem::take(&mut current_interiors)));
                    }
                } else if current_exterior.is_some() {
                    current_interiors.push(line_string(ring));
                }
            }
            if let Some(exterior) = current_exterior {
                multi_polygon.push(Polygon::new(exterior, current_interiors));
            }
            if multi_polygon.len() == 1 {
                Ok(Geometry::Polygon(multi_polygon.swap_remove(0)))
            } else {
                Ok(Geometry::MultiPolygon(MultiPolygon(multi_polygon)))
            }
        }
    }
}

/// Converts `geometry` from longitude/latitude to the coordinates of
/// `tile_id`, truncated toward zero and clamped to the `i16` range.
#[must_use]
pub fn convert_geometry_to_tile(geometry: &Geometry<f64>, tile_id: &CanonicalTileID) -> GeometryCollection {
    let size = f64::from(EXTENT) * 2f64.powi(i32::from(tile_id.z));
    let x0 = f64::from(EXTENT) * f64::from(tile_id.x);
    let y0 = f64::from(EXTENT) * f64::from(tile_id.y);

    let lat_lon_to_tile_coodinates = |c: Coord<f64>| {
        let x = (c.x + 180.0) * size / 360.0 - x0;
        let px = x as i16;

        let y = (180.0 - (((c.y + 90.0) * PI / 360.0).tan().ln() * 180.0 / PI)) * size / 360.0 - y0;
        let py = y as i16;

        Point::new(px, py)
    };

    GeometryCollection::from(geometry_rings(geometry, lat_lon_to_tile_coodinates))
}

/// The points of `geometry` as lines or rings: one for a point, its line
/// for a line string, one per line, and a polygon's exterior then its
/// interiors. A geometry collection has none.
fn geometry_rings<T: CoordNum, U>(geometry: &Geometry<T>, point: impl Fn(Coord<T>) -> U) -> Vec<Vec<U>> {
    let line = |coords: &[Coord<T>]| coords.iter().map(|&c| point(c)).collect::<Vec<_>>();
    let polygon_rings = |polygon: &Polygon<T>| {
        // A polygon of no rings has an empty exterior.
        let exterior =
            (!polygon.exterior().0.is_empty() || !polygon.interiors().is_empty()).then(|| polygon.exterior());
        exterior.into_iter().chain(polygon.interiors()).map(|ring| line(&ring.0)).collect::<Vec<_>>()
    };
    match geometry {
        Geometry::Point(p) => vec![vec![point(p.0)]],
        Geometry::MultiPoint(points) => vec![points.iter().map(|p| point(p.0)).collect()],
        Geometry::Line(l) => vec![vec![point(l.start), point(l.end)]],
        Geometry::LineString(l) => vec![line(&l.0)],
        Geometry::MultiLineString(lines) => lines.iter().map(|l| line(&l.0)).collect(),
        Geometry::Polygon(p) => polygon_rings(p),
        Geometry::MultiPolygon(polygons) => polygons.iter().flat_map(polygon_rings).collect(),
        Geometry::Rect(r) => polygon_rings(&r.to_polygon()),
        Geometry::Triangle(t) => polygon_rings(&t.to_polygon()),
        Geometry::GeometryCollection(_) => Vec::new(),
    }
}

/// The lines or rings of a tile feature's geometry; a null geometry has
/// none.
#[must_use]
pub fn to_geometry_collection(geom: Option<&Geometry<i16>>) -> GeometryCollection {
    geom.map_or_else(GeometryCollection::new, |geom| GeometryCollection::from(geometry_rings(geom, Point::from)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collection(rings: &[&[(i16, i16)]]) -> GeometryCollection {
        GeometryCollection::from(
            rings.iter().map(|r| r.iter().map(|&(x, y)| Point::new(x, y)).collect()).collect::<Vec<_>>(),
        )
    }

    #[test]
    fn selecting_an_exterior_keeps_only_its_own_holes() {
        let first = &[(0, 0), (0, 40), (40, 40), (40, 0), (0, 0)][..];
        let hole = &[(10, 10), (20, 10), (20, 20), (10, 10)][..];
        let second = &[(50, 0), (50, 40), (90, 40), (90, 0), (50, 0)][..];
        let rings = collection(&[first, hole, second, first, hole]);
        assert_eq!(classify_rings_if(&rings, |ring| ring[0].x == 50), [collection(&[second])]);
        assert_eq!(
            classify_rings_if(&rings, |ring| ring[0].x == 0),
            [collection(&[first, hole]), collection(&[first, hole])]
        );
        assert_eq!(classify_rings_if(&collection(&[first]), |_| false), Vec::<GeometryCollection>::new());
    }

    /// A ring of the first ring's winding starts a polygon; rings of the
    /// other winding are its holes; rings without area are dropped.
    #[test]
    fn classify_rings_groups_holes_under_their_exterior() {
        type Ring = &'static [(i16, i16)];
        let exterior: Ring = &[(0, 0), (0, 40), (40, 40), (40, 0), (0, 0)];
        let hole: Ring = &[(10, 10), (20, 10), (20, 20), (10, 10)];
        let flat: Ring = &[(0, 0), (10, 0), (0, 0)];
        // (rings, the rings of each polygon)
        let cases: [(&[Ring], &[usize]); 5] = [
            (&[exterior], &[1]),
            (&[exterior, hole], &[2]),
            (&[exterior, hole, exterior, hole, hole], &[2, 3]),
            (&[exterior, flat, hole], &[2]),
            (&[hole, exterior], &[2]),
        ];
        for (rings, expected) in cases {
            let polygons = classify_rings(&collection(rings));
            assert_eq!(polygons.iter().map(|p| p.len()).collect::<Vec<_>>(), expected, "{rings:?}");
        }
    }

    #[test]
    fn tile_geometry_flattens_multi_ring_points() {
        let single = tile_geometry(FeatureType::Point, (&collection(&[&[(10, 20)]])).into(), |p| Coord {
            x: f64::from(p.x),
            y: f64::from(p.y),
        })
        .unwrap();
        assert_eq!(single, Geometry::Point(geo_types::Point::new(10.0, 20.0)));

        let multi = tile_geometry(FeatureType::Point, (&collection(&[&[(10, 20)], &[(30, 40)]])).into(), |p| Coord {
            x: f64::from(p.x),
            y: f64::from(p.y),
        })
        .unwrap();
        assert_eq!(
            multi,
            Geometry::MultiPoint(geo_types::MultiPoint(vec![
                geo_types::Point::new(10.0, 20.0),
                geo_types::Point::new(30.0, 40.0),
            ]))
        );
    }

    #[test]
    fn tile_geometry_classifies_flat_polygons_matching_classify_rings() {
        let exterior = [(0, 0), (0, 40), (40, 40), (40, 0), (0, 0)];
        let hole = [(10, 10), (20, 10), (20, 20), (10, 10)];
        let second = [(50, 0), (50, 40), (90, 40), (90, 0), (50, 0)];
        let points: Vec<Point<i16>> =
            exterior.into_iter().chain(hole).chain(second).map(|(x, y)| Point::new(x, y)).collect();
        let ring_ends = [exterior.len() as u32, (exterior.len() + hole.len()) as u32, points.len() as u32];
        let flat = GeometryRef::from_flat(&points, &ring_ends, 0, None);
        let tile = CanonicalTileID::new(14, 100, 200);
        let world_flat = convert_geometry_to_world(FeatureType::Polygon, flat, &tile).unwrap();
        let owned = flat.to_owned_collection();
        let world_owned = convert_geometry_to_world(FeatureType::Polygon, &owned, &tile).unwrap();
        assert_eq!(world_flat, world_owned);
        assert!(
            matches!(world_flat, Geometry::MultiPolygon(ref mp) if mp.0.len() == 2 && mp.0[0].interiors().len() == 1)
        );
    }
}
