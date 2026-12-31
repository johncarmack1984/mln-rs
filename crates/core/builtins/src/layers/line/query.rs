//! A raised line can be far from its footprint. Rebuild the candidate's
//! strip with the layout tessellator and test its projected triangles.

use glam::{DVec2, DVec3, Vec2};
use mln_engine::draw::RenderTile;
use mln_engine::geo::intersection_tests::ring_contains;
use mln_engine::layer::{Hit, LayerValues, QueryRegion};
use mln_style::constants::EXTENT;
use mln_style::expression::EvaluationContext;
use mln_style::feature::{GeometryRef, GeometryTileFeature};
use mln_style::geometry::{FeatureType, Point};
use mln_style::layers::Line;
use mln_style::types::HeightMode;
use smallvec::SmallVec;

use super::mesh::{
    Elevation, LineAttributes, LineLayoutVertex, LineOptions, LineScratch, Output, Position, ViewportVertex, add_line,
};
use crate::layers::tile_coverage::{Bounds, clip};

#[derive(Clone, Copy)]
struct Vertex {
    // Tile position before translation, and height in meters.
    position: DVec3,
    center: DVec2,
    // The shader's distance coordinates, including the ends of round caps.
    normal: DVec2,
    screen: DVec2,
    distance: f64,
}

impl Vertex {
    /// Intersect a sight line in homogeneous coordinates. This also handles
    /// a triangle that straddles the eye plane, where dividing by W first
    /// would put the triangle on the other side of the screen.
    fn at(triangle: [Vertex; 3], p: DVec2) -> Option<Self> {
        let [a, b, c] = triangle.map(|v| (v.screen - p) * v.distance);
        let weights = DVec3::new(b.perp_dot(c), c.perp_dot(a), a.perp_dot(b));
        let weights = weights / weights.element_sum();
        if !weights.is_finite() || weights.min_element() < -1e-8 {
            return None;
        }
        let [a, b, c] = triangle;
        let [u, v, w] = weights.to_array();
        let normal = a.normal * u + b.normal * v + c.normal * w;
        let at = a.position * u + b.position * v + c.position * w;
        let distance = a.distance * u + b.distance * v + c.distance * w;
        let center = a.center * u + b.center * v + c.center * w;
        Some(Self { position: at, center, normal, screen: p, distance })
    }

    fn lerp(self, b: Self, t: f64) -> Self {
        let distance = self.distance + (b.distance - self.distance) * t;
        Self {
            position: self.position.lerp(b.position, t),
            center: self.center.lerp(b.center, t),
            normal: self.normal.lerp(b.normal, t),
            screen: (self.screen * self.distance).lerp(b.screen * b.distance, t) / distance,
            distance,
        }
    }

    /// In the shader's interpolated normal coordinates a round cap is a
    /// unit disk. Clip the segment there, before the perspective divide.
    fn inside_cap(self, end: Self) -> Option<[Self; 2]> {
        if self.normal.length_squared() <= 1.0 && end.normal.length_squared() <= 1.0 {
            return Some([self, end]);
        }
        let delta = end.normal - self.normal;
        let length2 = delta.length_squared();
        if length2 == 0.0 {
            return None;
        }
        let t = -self.normal.dot(delta) / length2;
        let closest = self.normal + delta * t;
        let chord2 = 1.0 - closest.length_squared();
        if chord2 < 0.0 {
            return None;
        }
        let half = (chord2 / length2).sqrt();
        let (a, b) = ((t - half).max(0.0), (t + half).min(1.0));
        (a <= b).then_some([self.lerp(end, a), self.lerp(end, b)])
    }
}

struct Stroke<'a> {
    region: &'a QueryRegion<'a>,
    translate: DVec2,
    half_width: f64,
    offset: f64,
    relative: bool,
    size: DVec2,
}

impl Stroke<'_> {
    fn height(&self, at: Position) -> f64 {
        let [x, y] = at.xy;
        let ground = if self.relative { self.region.ground_height(Point::new(x, y)) } else { 0.0 };
        ground + f64::from(at.z)
    }

    fn projected(&self, point: DVec2, height: f64) -> (DVec2, f64) {
        let drawn = point + self.translate;
        let shown = self.region.projector.project_as_drawn(&Point::new(drawn.x, drawn.y), height);
        let screen = (DVec2::new(shown.point.x, shown.point.y) + 1.0) * 0.5 * self.size;
        (screen, shown.signed_distance_from_camera)
    }

    fn map_vertex(&self, at: Position, vertex: LineLayoutVertex, height: f64) -> Vertex {
        let center = DVec2::from_array(at.xy.map(f64::from));
        let scale = self.region.projector.line_scale_at(&Point::new(center.x, center.y))
            * f64::from(self.region.pixels_to_tile_units);
        let normal = normal(vertex.a1);
        let extrude = DVec2::from_array([vertex.a2[0], vertex.a2[1]].map(f64::from));
        let offset = DVec2::from_array([vertex.a2[2], vertex.a2[3]].map(f64::from));
        let point = center + (extrude * self.half_width - offset * self.offset * normal.y) * (scale / 63.0);
        let (screen, distance) = self.projected(point, height);
        Vertex { position: point.extend(height), center, normal, screen, distance }
    }

    fn facing_corner(&self, at: Position, pair: [Position; 2], vertices: &[ViewportVertex], shown: &mut Vec<Vertex>) {
        let center = DVec2::from_array(at.xy.map(f64::from));
        let height = self.height(at);
        let (screen, w) = self.projected(center, height);
        // Form the tangents in pixels with Y down, before the perspective divide.
        let flip = DVec2::new(1.0, -1.0);
        let [back, forward] = pair.map(|p| {
            if p == at {
                return DVec2::ZERO;
            }
            let (pixels, distance) = self.projected(DVec2::from_array(p.xy.map(f64::from)), self.height(p));
            (pixels - screen) * flip * (distance / w)
        });
        for &vertex in vertices {
            let normal = normal(vertex.pos_normal);
            let side = -normal.y;
            let [_, threshold, cap, turn] = vertex.join;
            let right = facing_right(-back, forward, side, f64::from(turn) / 63.0, f64::from(threshold) / 65534.0);
            let cap = -right.perp() * (f64::from(cap) - 1.0);
            let delta = right * (side * self.half_width + self.offset) + cap * self.half_width;
            let screen = screen + delta * flip * (self.region.view.camera_to_center_distance() / w);
            shown.push(Vertex { position: center.extend(height), center, normal, screen, distance: w });
        }
    }

    fn point(&self, v: Vertex) -> Option<f64> {
        let Vertex { position: at, normal, distance, center, .. } = v;
        if normal.length_squared() > 1.0 + 1e-8 {
            return None;
        }
        let inside = Bounds::TILE.contains(center) && self.parts().any(|part| part.contains(at.truncate()));
        (inside && self.visible(at, distance)).then_some(distance)
    }

    // The tile that owns the centerline answers for both halves of the
    // stroke at a shared edge. Only a world boundary or a finer tile can
    // cut off the extruded part of that stroke.
    fn parts(&self) -> impl Iterator<Item = Bounds> {
        let tile = self.region.tile_id.canonical;
        let wraps = self.region.view.world().wraps();
        self.region.mask.parts().iter().map(move |part| {
            let Bounds { mut min, mut max } = Bounds::part(part);
            for (axis, index) in [tile.x, tile.y].into_iter().enumerate() {
                let wrap = axis == 0 && wraps;
                if min[axis] == 0.0 && (wrap || index > 0) {
                    min[axis] = f64::NEG_INFINITY;
                }
                if max[axis] == f64::from(EXTENT) && (wrap || index + 1 < 1 << tile.z) {
                    max[axis] = f64::INFINITY;
                }
            }
            Bounds { min, max }
        })
    }

    fn visible(&self, at: DVec3, distance: f64) -> bool {
        let point = at.truncate() + self.translate;
        distance >= self.region.near_distance
            && !self.region.projector.is_past_mercator_horizon(distance)
            && self.region.shows(Point::new(point.x, point.y), at.z)
    }

    fn distance(&self, triangle: [Vertex; 3], query: &[Vec2]) -> Option<f64> {
        if let [p] = query {
            return self.point(Vertex::at(triangle, p.as_dvec2())?);
        }
        let mut polygon = SmallVec::<[Vertex; 8]>::from_slice(&triangle);
        Bounds::TILE.clip(&mut polygon, |v| v.center, Vertex::lerp);
        clip(&mut polygon, |v| v.distance - self.region.near_distance, Vertex::lerp);
        if polygon.len() < 3 {
            return None;
        }

        let hit = self.parts().any(|part| {
            let mut drawn = polygon.clone();
            part.clip(&mut drawn, |v| v.position.truncate(), Vertex::lerp);
            drawn.len() >= 3 && self.overlap(triangle, &drawn, query)
        });
        if !hit {
            return None;
        }
        // Order the intersecting triangles by their centerline. Clipping
        // the centerline to the stroke's overlap would favor wider casings.
        polygon
            .iter()
            .map(|v| {
                let p = v.center + self.translate;
                self.region.projector.project_as_drawn(&Point::new(p.x, p.y), v.position.z).signed_distance_from_camera
            })
            .min_by(f64::total_cmp)
    }

    // The overlap's corners are the stroke vertices inside the query
    // and the ends of each query edge clipped to the stroke. This also
    // works for a segment query or a concave ring.
    fn overlap(&self, triangle: [Vertex; 3], drawn: &[Vertex], query: &[Vec2]) -> bool {
        let mut sum = DVec2::ZERO;
        let mut count = 0;
        let mut hit = |v: Vertex| {
            sum += v.screen;
            count += 1;
            self.point(v).is_some()
        };
        for v in drawn {
            if ring_contains(query, v.screen.as_vec2()) && hit(*v) {
                return true;
            }
        }
        for (a, b) in query.iter().zip(query.iter().cycle().skip(1)) {
            if let Some([start, end]) = clip_segment(triangle, drawn, a.as_dvec2(), b.as_dvec2())
                && (hit(start) || hit(end) || hit(start.lerp(end, 0.5)))
            {
                return true;
            }
        }
        // Terrain can hide the perimeter and leave the middle visible.
        // For a concave query the mean may lie outside the query.
        if count == 0 {
            return false;
        }
        let middle = sum / f64::from(count);
        ring_contains(query, middle.as_vec2()) && Vertex::at(triangle, middle).and_then(|v| self.point(v)).is_some()
    }
}

/// The interval of a segment inside a convex projected stroke polygon.
fn clip_segment(triangle: [Vertex; 3], polygon: &[Vertex], a: DVec2, b: DVec2) -> Option<[Vertex; 2]> {
    let edges = polygon.iter().zip(polygon.iter().cycle().skip(1));
    let area: f64 = edges.clone().map(|(p, q)| p.screen.perp_dot(q.screen)).sum();
    let (mut start, mut end) = (0.0_f64, 1.0_f64);
    for (p, q) in edges {
        let edge = (q.screen - p.screen) * area.signum();
        let from = edge.perp_dot(a - p.screen);
        let to = edge.perp_dot(b - p.screen);
        if from < 0.0 && to < 0.0 {
            return None;
        }
        if from < 0.0 {
            start = start.max(from / (from - to));
        } else if to < 0.0 {
            end = end.min(from / (from - to));
        }
    }
    if start > end {
        return None;
    }
    let from = Vertex::at(triangle, a.lerp(b, start))?;
    let to = Vertex::at(triangle, a.lerp(b, end))?;
    from.inside_cap(to)
}

fn normal(pos: [i16; 2]) -> DVec2 {
    DVec2::new(f64::from(pos[0] & 1), f64::from((pos[1] & 1) * 2 - 1))
}

fn facing_right(mut incoming: DVec2, mut outgoing: DVec2, side: f64, turn: f64, threshold: f64) -> DVec2 {
    if outgoing.length() <= 1e-4 {
        outgoing = if incoming.length() > 1e-4 { incoming } else { DVec2::X };
    }
    if incoming.length() <= 1e-4 {
        incoming = outgoing;
    }
    let a = incoming.normalize();
    let b = outgoing.normalize();
    let cos = a.dot(b);
    let sin = a.perp_dot(b);
    let half = (0.5 + 0.5 * cos).max(0.0).sqrt();
    let min_cos = if sin * side > 0.0 { 0.5 } else { threshold };
    let way = if half < min_cos {
        DVec2::from_angle(sin.atan2(cos) * turn).rotate(a)
    } else {
        (a + b) / (2.0 * half * half).max(1e-6)
    };
    way.perp()
}

#[expect(clippy::too_many_arguments, reason = "borrowed height mode and meters avoid allocating a Heights wrapper")]
pub(crate) fn hit(
    values: &LayerValues<Line>,
    region: &QueryRegion<'_>,
    feature: &dyn GeometryTileFeature,
    geometry: GeometryRef<'_>,
    height_mode: HeightMode,
    mut meters: &[f32],
    width: f32,
    offset: f32,
) -> Hit {
    let tile = region.tile_id.to_unwrapped();
    let view = region.view;
    let zoom = f64::from(region.tile_id.overscaled_z);
    let paint = &values.evaluated.paint;
    let translation = RenderTile::tile_unit_translation(
        &tile,
        *paint.line_translate.uniform(),
        *paint.line_translate_anchor.uniform(),
        view,
    );
    let size = view.size();
    let stroke = Stroke {
        region,
        translate: Vec2::from_array(translation).as_dvec2(),
        half_width: f64::from(width) / 2.0,
        offset: f64::from(offset),
        relative: height_mode == HeightMode::Ground,
        size: DVec2::new(f64::from(size.width), f64::from(size.height)),
    };
    let query: SmallVec<[Vec2; 5]> =
        region.screen.iter().map(|p| Vec2::new(p.x as f32, (stroke.size.y - p.y) as f32)).collect();
    let Some(data) = region.data::<super::layer::RenderLineLayer>(&values.style.id) else { return Hit::Miss };
    let bucket = data.bucket;
    let Some(raised) = &bucket.heights else { return Hit::Miss };
    let layout = &bucket.layout;
    let context = EvaluationContext::with_zoom_feature(zoom, Some(feature))
        .with_canonical_tile_id(Some(&tile.canonical))
        .with_world(Some(view.world()))
        .with_global_state(region.global_state);
    let options = LineOptions::for_feature(
        layout,
        &context,
        feature.feature_type() == FeatureType::Polygon,
        region.tile_id.overscale_factor(),
    );
    let units_per_meter = raised.units_per_meter;
    let subdivision = &bucket.subdivision_granularity;
    let granularity = super::mesh::pieces(
        height_mode,
        subdivision.line.granularity_for_zoom_level(tile.canonical.z),
        subdivision.terrain > 1,
    );
    let (mut positions, mut vertices, mut shown) = (Vec::new(), Vec::new(), Vec::new());
    let (mut facing, mut corners) = (Vec::new(), Vec::new());
    let mut scratch = LineScratch::default();
    let mut nearest = f64::INFINITY;
    for line in geometry {
        let Some(meters) = meters.split_off(..line.len()) else { return Hit::Miss };
        positions.clear();
        vertices.clear();
        shown.clear();
        let output = if bucket.mesh.viewport() {
            corners.clear();
            facing.clear();
            Output::Viewport { vertices: &mut facing, corners: &mut corners }
        } else {
            Output::Map { vertices: &mut vertices, positions: Some(&mut positions) }
        };
        let elevation = Elevation { meters, units_per_meter, granularity };
        add_line(
            output,
            LineAttributes { progress: &mut Vec::new(), path: None },
            None,
            &mut scratch,
            line,
            &options,
            Some(elevation),
        );
        shown.reserve(vertices.len() + facing.len());
        if bucket.mesh.viewport() {
            for corner in &corners {
                let [a, at, b] = corner.points;
                stroke.facing_corner(at, [a, b], &facing[shown.len()..corner.end as usize], &mut shown);
            }
        } else {
            for run in positions.chunk_by(|a, b| a == b) {
                let height = stroke.height(run[0]);
                let start = shown.len();
                shown.extend(vertices[start..start + run.len()].iter().map(|&v| stroke.map_vertex(run[0], v, height)));
            }
        }
        for indices in &scratch.triangles {
            let triangle = indices.map(|i| shown[i as usize]);
            if let Some(distance) = stroke.distance(triangle, &query) {
                nearest = nearest.min(distance);
            }
        }
    }
    if nearest.is_finite() { Hit::At(nearest) } else { Hit::Miss }
}
