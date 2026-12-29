//! Writes features in a tile's coordinates.

use std::sync::Arc;

use geo_types::{Coord, Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon};
use mln_engine::tile::WholePolygon;
use mln_style::feature::{Feature as TileFeature, Heights, LineDistances, PropertyMap, Value};

use super::TileId;
use super::geometry::{
    Feature, FeaturePool, Geometry as VtGeometry, Line, Polygon as VtPolygon, Range, Ring, Vertices, Whole,
};
use crate::sources::geojson::TileFeatures;

/// Reusable scratch buffers for [`Tile::new`].
#[derive(Default)]
pub(super) struct OutputScratch {
    coords: Vec<Coord<i16>>,
    interiors: Vec<LineString<i16>>,
    polygons: Vec<Polygon<i16>>,
    lines: Vec<(Line, LineString<i16>)>,
}

/// A tile's features.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Tile {
    pub(super) features: TileFeatures,
    pub(super) heights: Vec<Arc<Heights>>,
    pub(super) line_distances: Vec<Option<LineDistances>>,
    /// The polygons that the tile holds a part of, whole
    /// ([`FeatureParts::whole_polygons`](mln_engine::tile::FeatureParts::whole_polygons)).
    pub(super) whole_polygons: Vec<WholePolygon>,
    /// The points of the features it was written from.
    pub(super) num_points: u32,
}

impl Tile {
    /// Writes `src` in the coordinates of tile `id`, `extent` units
    /// wide, leaving out what simplifying with `tolerance` (in the unit
    /// square) drops. A polygon that the tile holds a part of, and that is
    /// less than `whole_under` across (in the unit square), is written whole
    /// as well.
    pub(super) fn new(
        src: &FeaturePool,
        id: TileId,
        extent: u16,
        tolerance: f64,
        whole_under: f64,
        line_metrics: bool,
        scratch: &mut OutputScratch,
    ) -> Self {
        if src.is_empty() {
            return Tile::default();
        }
        let writer = Writer {
            zoom: id.z,
            z2: 2f64.powi(i32::from(id.z)),
            x: f64::from(id.x),
            y: f64::from(id.y),
            extent: f64::from(extent),
            tolerance,
            sq_tolerance: tolerance * tolerance,
            whole_under,
            line_metrics,
        };
        let mut tile = Tile { features: Vec::with_capacity(src.features.len()), ..Tile::default() };
        for feature in &src.features {
            tile.num_points += feature.num_points;
            writer.write(src, feature, &mut tile, scratch);
        }
        tile
    }
}

struct Writer {
    zoom: u8,
    z2: f64,
    x: f64,
    y: f64,
    extent: f64,
    tolerance: f64,
    sq_tolerance: f64,
    whole_under: f64,
    line_metrics: bool,
}

impl Writer {
    fn write(&self, src: &FeaturePool, feature: &Feature, out: &mut Tile, scratch: &mut OutputScratch) {
        let mut properties = Arc::clone(&feature.properties);
        let mut heights = feature.height_mode.map(|mode| Heights { mode, meters: Vec::new() });
        let geometry = match feature.geometry {
            VtGeometry::Points(range) => {
                let r = range.as_usize();
                let coords = src.vertices.coords.get(r.clone()).unwrap_or_default();
                let meters = if heights.is_some() { src.vertices.meters.get(r).unwrap_or_default() } else { &[] };
                match coords {
                    [] => return,
                    &[xy] => {
                        if let Some(h) = &mut heights {
                            h.meters.push(meters.first().copied().unwrap_or_default());
                        }
                        Geometry::Point(Point(self.project(xy)))
                    }
                    coords => {
                        let mut out_points = Vec::with_capacity(coords.len());
                        for (i, &xy) in coords.iter().enumerate() {
                            if let Some(h) = &mut heights {
                                h.meters.push(meters.get(i).copied().unwrap_or_default());
                            }
                            out_points.push(Point(self.project(xy)));
                        }
                        Geometry::MultiPoint(MultiPoint(out_points))
                    }
                }
            }
            VtGeometry::Lines(range) => {
                scratch.lines.clear();
                for &line in src.lines(range) {
                    if line.length > self.tolerance {
                        self.kept_into(&src.vertices, line.points, &mut heights, &mut scratch.coords);
                        scratch.lines.push((line, LineString(scratch.coords.clone())));
                    }
                }
                match scratch.lines.len() {
                    0 => return,
                    1 => {
                        let Some((line, coords)) = scratch.lines.pop() else { return };
                        if self.line_metrics {
                            properties = Arc::new(with_clip_range(&feature.properties, &line));
                            // Preserve the source distances before rounding and
                            // simplification change the length of this piece.
                            if line.start > 0.0 || line.end < line.length {
                                let scale = self.z2 * self.extent;
                                out.line_distances.resize(out.features.len(), None);
                                out.line_distances.push(Some(LineDistances {
                                    start: line.start * scale,
                                    end: line.end * scale,
                                    offset: line.offset,
                                }));
                            }
                        }
                        Geometry::LineString(coords)
                    }
                    len => {
                        let mut lines = Vec::with_capacity(len);
                        lines.extend(scratch.lines.drain(..).map(|(_, l)| l));
                        Geometry::MultiLineString(MultiLineString(lines))
                    }
                }
            }
            VtGeometry::Polygons(range) => {
                scratch.polygons.clear();
                for polygon in src.polygons(range) {
                    let Some(part) = self.polygon(&src.vertices, src.rings(polygon.rings), &mut heights, scratch)
                    else {
                        continue;
                    };
                    // The polygon again, as it was before it was cut.
                    if let Some(whole) = self.whole(polygon)
                        && let Some(whole_poly) = self.polygon(&whole.vertices, &whole.rings, &mut None, scratch)
                    {
                        let (feature_idx, part_idx) = (out.features.len() as u32, scratch.polygons.len() as u32);
                        out.whole_polygons.push(WholePolygon {
                            feature: feature_idx,
                            part: part_idx,
                            polygon: whole_poly,
                        });
                    }
                    scratch.polygons.push(part);
                }
                match scratch.polygons.len() {
                    0 => return,
                    1 => {
                        let Some(poly) = scratch.polygons.pop() else { return };
                        Geometry::Polygon(poly)
                    }
                    len => {
                        let mut parts = Vec::with_capacity(len);
                        parts.append(&mut scratch.polygons);
                        Geometry::MultiPolygon(MultiPolygon(parts))
                    }
                }
            }
        };
        if let Some(heights) = heights {
            out.heights.push(Arc::new(heights));
        }
        out.features.push(TileFeature { geometry: Some(geometry), properties, id: feature.id.clone() });
    }

    /// The polygon before it was cut, if it was and the tile has it whole.
    fn whole<'a>(&self, polygon: &'a VtPolygon) -> Option<&'a Whole> {
        polygon.whole.as_deref().filter(|whole| Whole::is_under(whole.bbox, self.whole_under))
    }

    #[inline]
    fn project(&self, xy: [f64; 2]) -> Coord<i16> {
        Coord {
            x: ((xy[0] * self.z2 - self.x) * self.extent).round() as i16,
            y: ((xy[1] * self.z2 - self.y) * self.extent).round() as i16,
        }
    }

    /// Positions retained by simplification at this zoom, written into `out`.
    fn kept_into(&self, points: &Vertices, range: Range, heights: &mut Option<Heights>, out: &mut Vec<Coord<i16>>) {
        out.clear();
        let r = range.as_usize();
        let coords = points.coords.get(r.clone()).unwrap_or_default();
        let min_zoom = points.min_zoom.get(r.clone()).unwrap_or_default();
        let meters = if heights.is_some() { points.meters.get(r).unwrap_or_default() } else { &[] };
        for (i, &mz) in min_zoom.iter().enumerate() {
            if mz <= self.zoom
                && let Some(&xy) = coords.get(i)
            {
                if let Some(h) = heights {
                    h.meters.push(meters.get(i).copied().unwrap_or_default());
                }
                out.push(self.project(xy));
            }
        }
    }

    /// The polygon of the rings larger than the tolerance, if any is.
    fn polygon(
        &self,
        vertices: &Vertices,
        rings: &[Ring],
        heights: &mut Option<Heights>,
        scratch: &mut OutputScratch,
    ) -> Option<Polygon<i16>> {
        let mut exterior = None;
        scratch.interiors.clear();
        for (i, ring) in rings.iter().enumerate() {
            if ring.area <= self.sq_tolerance {
                continue;
            }
            self.kept_into(vertices, ring.points, heights, &mut scratch.coords);
            if rewind(&mut scratch.coords, i == 0)
                && let Some(heights) = heights
            {
                let start = heights.meters.len().saturating_sub(scratch.coords.len());
                if let Some(slice) = heights.meters.get_mut(start..) {
                    slice.reverse();
                }
            }
            let ring_coords = LineString(scratch.coords.clone());
            if exterior.is_none() {
                exterior = Some(ring_coords);
            } else {
                scratch.interiors.push(ring_coords);
            }
        }
        let exterior = exterior?;
        let interiors = if scratch.interiors.is_empty() {
            Vec::new()
        } else {
            let mut v = Vec::with_capacity(scratch.interiors.len());
            v.append(&mut scratch.interiors);
            v
        };
        Some(Polygon::new(exterior, interiors))
    }
}

/// `properties` with where along its whole line `line` starts and ends, as a
/// fraction of the line's length, in `mapbox_clip_start` and
/// `mapbox_clip_end`, unless they're there already. A line gradient reads
/// them.
fn with_clip_range(properties: &PropertyMap, line: &Line) -> PropertyMap {
    let mut properties = properties.clone();
    properties.entry("mapbox_clip_start".to_owned()).or_insert(Value::Double(line.start / line.length));
    properties.entry("mapbox_clip_end".to_owned()).or_insert(Value::Double(line.end / line.length));
    properties
}

/// Winds an outer ring clockwise and a hole counterclockwise, with y down,
/// as the vector tile spec wants, so that a fill layer can tell a polygon's
/// rings apart by their winding. This works on the rounded coordinates, so
/// that the winding holds for the coordinates the tile carries.
fn rewind(ring: &mut [Coord<i16>], outer: bool) -> bool {
    let mut area = 0i64;
    let mut j = ring.len().wrapping_sub(1);
    for (i, p) in ring.iter().enumerate() {
        let q = ring[j];
        area += (i64::from(p.x) - i64::from(q.x)) * (i64::from(p.y) + i64::from(q.y));
        j = i;
    }
    if (area > 0) == outer {
        ring.reverse();
        return true;
    }
    false
}
