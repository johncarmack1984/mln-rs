//! Takes GeoJSON features in the world square apart into the tiler's flat
//! geometry pool, and ranks their lines' points for simplification.

use std::sync::Arc;

use geo_types::{Coord, Geometry as GeoGeometry};
use mln_style::crs::{MERCATOR, WorldMapping};
use mln_style::feature::{Heights, Identifier, PropertyMap};
use mln_style::geometry::Point;
use mln_style::sources::geojson::SourceFeatures;
use mln_style::types::HeightMode;

use super::geometry::{Bbox, Feature, FeaturePool, Geometry, Line, Polygon, Range, Ring, Vertex};
use super::simplify::simplify;

/// Converts borrowed features in the world square into a flat [`FeaturePool`],
/// simplified with squared `tolerances` in world units. A feature without
/// geometry or points has none. A geometry collection becomes a feature for
/// each of its geometries, and, with `line_metrics`, a multi line string one
/// for each line, so that each line has its own metrics.
pub(super) fn convert(
    features: &[mln_style::feature::Feature<f64>],
    tolerances: &[f64],
    line_metrics: bool,
) -> FeaturePool {
    let mut converter = Converter::new(None, tolerances, line_metrics, false, features.len());
    for f in features {
        if let Some(geometry) = &f.geometry {
            converter.push_feature(geometry, &Arc::new(f.properties.clone()), &f.id, None);
        }
    }
    converter.pool
}

/// Converts owned [`SourceFeatures`] into a flat [`FeaturePool`], moving
/// property maps without cloning and dropping input geometries as they convert.
pub(super) fn convert_source(
    source: SourceFeatures,
    world: &WorldMapping,
    tolerances: &[f64],
    line_metrics: bool,
) -> FeaturePool {
    let (features, heights) = source.into_parts();
    let has_heights = heights.is_some();
    let mut converter = Converter::new(Some(world), tolerances, line_metrics, has_heights, features.len());
    let mut heights = heights.into_iter().flatten();
    for f in features {
        let height = heights.next();
        if let Some(geometry) = f.geometry {
            converter.push_feature(&geometry, &Arc::new(f.properties), &f.id, height.as_ref());
        }
    }
    converter.pool
}

struct Converter<'a> {
    world: Option<&'a WorldMapping>,
    tolerances: &'a [f64],
    line_metrics: bool,
    has_heights: bool,
    pool: FeaturePool,
    simplify_ranges: Vec<(usize, usize)>,
}

impl<'a> Converter<'a> {
    fn new(
        world: Option<&'a WorldMapping>,
        tolerances: &'a [f64],
        line_metrics: bool,
        has_heights: bool,
        feature_cap: usize,
    ) -> Self {
        let mut pool = FeaturePool::default();
        pool.features.reserve(feature_cap);
        Converter { world, tolerances, line_metrics, has_heights, pool, simplify_ranges: Vec::new() }
    }

    fn push_feature(
        &mut self,
        geometry: &GeoGeometry,
        properties: &Arc<PropertyMap>,
        id: &Identifier,
        heights: Option<&Heights>,
    ) {
        let elevation = heights.zip(self.world).map(|(h, world)| (h.mode, world));
        FeatureConverter {
            converter: self,
            heights: heights.map_or([].iter(), |h| h.meters.iter()),
            elevation,
            properties,
            id,
        }
        .geometry(geometry);
    }
}

struct FeatureConverter<'a, 'b> {
    converter: &'a mut Converter<'b>,
    heights: std::slice::Iter<'a, f32>,
    elevation: Option<(HeightMode, &'b WorldMapping)>,
    properties: &'a Arc<PropertyMap>,
    id: &'a Identifier,
}

impl FeatureConverter<'_, '_> {
    fn geometry(&mut self, geometry: &GeoGeometry) {
        match geometry {
            GeoGeometry::Point(p) => {
                let v_start = self.converter.pool.vertices.len();
                let v = self.vertex(p.0);
                self.converter.pool.vertices.push(v, self.converter.has_heights);
                let mut bbox = Bbox::EMPTY;
                bbox.extend_vertex(v);
                self.push(Geometry::Points(Range::new(v_start, v_start + 1)), bbox, 1);
            }
            GeoGeometry::MultiPoint(points) => {
                if points.0.is_empty() {
                    return;
                }
                let v_start = self.converter.pool.vertices.len();
                let mut bbox = Bbox::EMPTY;
                for p in points {
                    let v = self.vertex(p.0);
                    bbox.extend_vertex(v);
                    self.converter.pool.vertices.push(v, self.converter.has_heights);
                }
                let v_end = self.converter.pool.vertices.len();
                self.push(Geometry::Points(Range::new(v_start, v_end)), bbox, (v_end - v_start) as u32);
            }
            GeoGeometry::Line(line) => self.push_single_line(&[line.start, line.end]),
            GeoGeometry::LineString(line) => self.push_single_line(&line.0),
            GeoGeometry::MultiLineString(lines) if self.converter.line_metrics => {
                for line in lines {
                    self.push_single_line(&line.0);
                }
            }
            GeoGeometry::MultiLineString(lines) => {
                let l_start = self.converter.pool.lines.len();
                let mut bbox = Bbox::EMPTY;
                let mut num_points = 0u32;
                for line in lines {
                    if let Some(l) = self.line(&line.0) {
                        bbox.extend(l.bbox);
                        num_points += l.points.len() as u32;
                        self.converter.pool.lines.push(l);
                    }
                }
                if num_points > 0 {
                    let l_end = self.converter.pool.lines.len();
                    self.push(Geometry::Lines(Range::new(l_start, l_end)), bbox, num_points);
                }
            }
            GeoGeometry::Polygon(polygon) => self.push_single_polygon(polygon),
            GeoGeometry::MultiPolygon(polygons) => {
                let p_start = self.converter.pool.polygons.len();
                let mut bbox = Bbox::EMPTY;
                let mut num_points = 0u32;
                for p in polygons {
                    if let Some((poly, pts)) = self.polygon(p) {
                        bbox.extend(poly.bbox);
                        num_points += pts;
                        self.converter.pool.polygons.push(poly);
                    }
                }
                if num_points > 0 {
                    let p_end = self.converter.pool.polygons.len();
                    self.push(Geometry::Polygons(Range::new(p_start, p_end)), bbox, num_points);
                }
            }
            GeoGeometry::Rect(rect) => self.push_single_polygon(&rect.to_polygon()),
            GeoGeometry::Triangle(triangle) => self.push_single_polygon(&triangle.to_polygon()),
            GeoGeometry::GeometryCollection(geometries) => {
                for geometry in geometries {
                    self.geometry(geometry);
                }
            }
        }
    }

    fn push_single_line(&mut self, coords: &[Coord]) {
        if let Some(l) = self.line(coords) {
            let l_start = self.converter.pool.lines.len();
            self.converter.pool.lines.push(l);
            self.push(Geometry::Lines(Range::new(l_start, l_start + 1)), l.bbox, l.points.len() as u32);
        }
    }

    fn push_single_polygon(&mut self, polygon: &geo_types::Polygon) {
        if let Some((poly, num_points)) = self.polygon(polygon) {
            let p_start = self.converter.pool.polygons.len();
            let bbox = poly.bbox;
            self.converter.pool.polygons.push(poly);
            self.push(Geometry::Polygons(Range::new(p_start, p_start + 1)), bbox, num_points);
        }
    }

    fn vertex(&mut self, c: Coord) -> Vertex {
        Vertex::new(c.x, c.y, self.heights.next().copied().unwrap_or_default())
    }

    /// Use one scale along a path so that cutting it preserves distances.
    /// On Mercator take the scale at its first point.
    fn height_scale(&self, coords: &[Coord]) -> f64 {
        let Some((_, world)) = self.elevation else { return 0.0 };
        if *world == MERCATOR
            && let Some(first) = coords.first()
            && let Ok(position) = world.lat_lng_from_world(&Point::new(first.x, first.y))
        {
            return world.height_meters_per_world_unit(&position).recip();
        }
        world.world_extent_meters().recip()
    }

    fn push(&mut self, geometry: Geometry, bbox: Bbox, num_points: u32) {
        self.converter.pool.features.push(Feature {
            geometry,
            properties: Arc::clone(self.properties),
            id: self.id.clone(),
            bbox,
            num_points,
            height_mode: self.elevation.map(|(mode, _)| mode),
        });
    }

    fn line(&mut self, coords: &[Coord]) -> Option<Line> {
        if coords.is_empty() {
            return None;
        }
        let height_scale = self.height_scale(coords);
        let v_start = self.converter.pool.vertices.len();
        let mut bbox = Bbox::EMPTY;
        for &c in coords {
            let v = self.vertex(c);
            bbox.extend_vertex(v);
            self.converter.pool.vertices.push(v, self.converter.has_heights);
        }
        let v_end = self.converter.pool.vertices.len();
        let verts = &mut self.converter.pool.vertices;
        let xy = verts.coords.get(v_start..v_end).unwrap_or_default();
        let meters =
            if self.converter.has_heights { verts.meters.get(v_start..v_end).unwrap_or_default() } else { &[] };
        let length = if height_scale == 0.0 || meters.is_empty() {
            xy.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum()
        } else {
            xy.windows(2)
                .zip(meters.windows(2))
                .map(|(w, m)| {
                    (w[1][0] - w[0][0])
                        .hypot(w[1][1] - w[0][1])
                        .hypot((f64::from(m[1]) - f64::from(m[0])) * height_scale)
                })
                .sum()
        };
        let min_zoom = verts.min_zoom.get_mut(v_start..v_end).unwrap_or_default();
        simplify(xy, min_zoom, meters, self.converter.tolerances, height_scale, &mut self.converter.simplify_ranges);
        Some(Line {
            points: Range::new(v_start, v_end),
            bbox,
            height_scale,
            length,
            start: 0.0,
            end: length,
            offset: 0.0,
        })
    }

    /// A ring of `coords`, closed if it isn't.
    fn ring(&mut self, coords: &[Coord]) -> Option<(Ring, Bbox)> {
        if coords.is_empty() {
            return None;
        }
        let height_scale = self.height_scale(coords);
        let v_start = self.converter.pool.vertices.len();
        let mut bbox = Bbox::EMPTY;
        for &c in coords {
            let v = self.vertex(c);
            bbox.extend_vertex(v);
            self.converter.pool.vertices.push(v, self.converter.has_heights);
        }
        let verts = &mut self.converter.pool.vertices;
        let v_len = verts.len();
        if let (Some(first), Some(last)) = (verts.get(v_start), verts.get(v_len - 1))
            && !first.same_position(last)
        {
            verts.push(first, self.converter.has_heights);
        }
        let v_end = verts.len();
        let xy = verts.coords.get(v_start..v_end).unwrap_or_default();
        let area = xy.windows(2).map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1]).sum::<f64>().abs() / 2.0;
        let meters =
            if self.converter.has_heights { verts.meters.get(v_start..v_end).unwrap_or_default() } else { &[] };
        let min_zoom = verts.min_zoom.get_mut(v_start..v_end).unwrap_or_default();
        simplify(xy, min_zoom, meters, self.converter.tolerances, height_scale, &mut self.converter.simplify_ranges);
        Some((Ring { points: Range::new(v_start, v_end), area }, bbox))
    }

    fn polygon(&mut self, polygon: &geo_types::Polygon) -> Option<(Polygon, u32)> {
        let r_start = self.converter.pool.rings.len();
        let mut bbox = Bbox::EMPTY;
        let mut num_points = 0u32;
        for ring in std::iter::once(polygon.exterior()).chain(polygon.interiors()) {
            if let Some((r, r_bbox)) = self.ring(&ring.0) {
                bbox.extend(r_bbox);
                num_points += r.points.len() as u32;
                self.converter.pool.rings.push(r);
            }
        }
        (num_points > 0).then(|| {
            let poly =
                Polygon { rings: Range::new(r_start, self.converter.pool.rings.len()), bbox, cut: false, whole: None };
            (poly, num_points)
        })
    }
}
