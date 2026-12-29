// The vertices and indices are `GeometryVec`s, which a worker fills and the
// bucket's upload moves into the context's stores, which its draws read.

use std::borrow::Cow;

use glam::DVec2;
use mln_engine::geo::constants::M2PI;
use mln_engine::layer::binders::{
    CrossFadedPaintPropertyBinder, LayerBinders, PaintPropertyBinder, PaintPropertyBinderBase, PatternLayerMap,
};
use mln_engine::layer::{Bucket, BuildCx, EvaluatedLayer, GeometryVec, Upload};
use mln_engine::tile::geometry_tile_data::limit_holes;
use mln_style::PropertyEvaluationParameters;
use mln_style::color::Color;
use mln_style::crs::WorldMapping;
use mln_style::expression::{EvaluationContext, Image};
use mln_style::feature::{GeometryCollection, GeometryCoordinates, GeometryTileFeature, classify_rings};
use mln_style::geometry::{FeatureType, Point};
use mln_style::interpolate::NO_NUMBER;
use mln_style::layers::FillExtrusion;
use mln_style::layers::fill_extrusion_layer::occludes_walls;
use mln_style::layers::fill_extrusion_layer_properties::{FillExtrusionLayoutProperties, FillExtrusionPaintProperties};
use mln_style::property::evaluated::Evaluated;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::{FillExtrusionRoofOrientationType, FillExtrusionRoofShapeType};

use super::elevation::{FillExtrusionColorBinder, add_elevation_colors};
use super::rings::{is_boundary_edge, is_entirely_outside, round_polygon_corners};
use super::roof;
use crate::layers::fill_extrusion::layer::instanced_walls;
use crate::layers::pattern_layout::PatternLayoutSpec;
use crate::layers::segments::{Indexed, MAX_SEGMENT_VERTICES, SegmentBase};
use crate::layers::subdivision::{SubdividedPolygon, subdivide_polygon, subdivide_vertex_line};
use crate::layers::tessellator::Tessellator;

mln_engine::paint_property_binders!(
    [rows]
    pub struct FillExtrusionBinders for FillExtrusionPaintProperties<PossiblyEvaluated> {
        fill_extrusion_color: FillExtrusionColorBinder => ["color"],
        fill_extrusion_roof_color: PaintPropertyBinder<Color> => ["roof_color"],
        fill_extrusion_pattern: CrossFadedPaintPropertyBinder<Image> => ["pattern_from", "pattern_to", "pattern_pixel_ratio"],
        fill_extrusion_base: PaintPropertyBinder<f32> => ["base"],
        fill_extrusion_height: PaintPropertyBinder<f32> => ["height"],
        fill_extrusion_opacity: PaintPropertyBinder<f32> => ["opacity"],
        fill_extrusion_roof_height: PaintPropertyBinder<f32> => ["roof_height"],
    }
);

impl FillExtrusionBinders {
    /// Patterned extrusions read an atlas rectangle and pixel ratio in
    /// place of the wall and roof colors. Both passes share the other fields.
    pub(crate) fn row_layout(&self, pattern: bool) -> u32 {
        let (color, roof): (&dyn PaintPropertyBinderBase, &dyn PaintPropertyBinderBase) = if pattern {
            (&self.fill_extrusion_pattern, &self.fill_extrusion_pattern)
        } else {
            (&self.fill_extrusion_color, &self.fill_extrusion_roof_color)
        };
        crate::layers::rows::layout(
            &self.interleaved_vertex_buffer,
            self.source_rows(),
            &[
                (&self.fill_extrusion_base, 0),
                (&self.fill_extrusion_height, 0),
                (&self.fill_extrusion_opacity, 0),
                (&self.fill_extrusion_roof_height, 0),
                (color, 0),
                (roof, if pattern { 2 } else { 0 }),
            ],
        )
    }
}

/// A vertex of the roof, and the wall instance from it to the next vertex of
/// its ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct FillExtrusionLayoutVertex {
    pub(crate) a1: [i16; 2],
    pub(crate) a2: [u16; 2],
}

mln_engine::vertex_attributes!(FillExtrusionLayoutVertex { a1 => "pos": Short2, a2 => "decimals_ed": UShort2 });

/// Pulled walls have three storage bindings for vertices, paint rows
/// and terrain heights. Keep the row index in the vertex buffer.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ExtrusionRowVertex {
    pub(crate) pos: [i16; 2],
    pub(crate) decimals_ed: [u16; 2],
    pub(crate) feature: u32,
}

mln_engine::vertex_attributes!(ExtrusionRowVertex { pos => "pos": Short2, decimals_ed => "decimals_ed": UShort2, feature => "feature": UInt });

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct WallRowVertex {
    pub(crate) corner: FillExtrusionStaticVertex,
    pub(crate) vertex: ExtrusionRowVertex,
}

/// What a vertex of a bucket with roofs that aren't flat has besides its
/// [`FillExtrusionLayoutVertex`]: where it is on its polygon's roof.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct FillExtrusionRoofVertex {
    /// How far up the roof the vertex is, in 65535ths, then how high the
    /// roof is at its shape's pitch, in [`ROOF_HEIGHT_STEPS`] of a meter:
    /// its height where the style sets none, and 0 for a flat roof, which
    /// has no height. Then, of a vertex of the roof's surface, the slope
    /// there at that height, east and south, in [`ROOF_SLOPE_STEPS`] from
    /// [`ROOF_SLOPE_ZERO`]; of a vertex of the outline, how far up the roof
    /// the next one is, where its wall ends.
    pub(crate) a1: [u16; 4],
}

mln_engine::vertex_attributes!(FillExtrusionRoofVertex { a1 => "roof": UShort4 });

/// The steps of a meter that a roof vertex holds its roof's height in, and
/// those of a slope of 1 that it holds its slope in, from the value of no
/// slope. The shaders read them so.
const ROOF_HEIGHT_STEPS: f64 = 16.0;
const ROOF_SLOPE_STEPS: f64 = 1024.0;
const ROOF_SLOPE_ZERO: f64 = 32768.0;

impl FillExtrusionRoofVertex {
    /// `fraction` of the way up a roof, in 65535ths.
    fn steps(fraction: f32) -> u16 {
        (fraction.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
    }

    /// A vertex of the surface of a roof that is `height` steps high at its
    /// pitch, `fraction` of the way up it, where it slopes by `slope` at
    /// that height.
    fn surface(fraction: f32, height: u16, slope: DVec2) -> FillExtrusionRoofVertex {
        let steps = |slope: f64| (slope * ROOF_SLOPE_STEPS + ROOF_SLOPE_ZERO).round().clamp(0.0, f64::from(u16::MAX));
        FillExtrusionRoofVertex { a1: [Self::steps(fraction), height, steps(slope.x) as u16, steps(slope.y) as u16] }
    }

    /// A vertex of the outline of such a roof, whose wall rises `fraction`
    /// of the way up it there and `next` at its other end.
    fn outline(fraction: f32, height: u16, next: f32) -> FillExtrusionRoofVertex {
        FillExtrusionRoofVertex { a1: [Self::steps(fraction), height, Self::steps(next), 0] }
    }
}

/// How a feature's roofs are laid out.
#[derive(Clone, Copy)]
pub(crate) struct RoofStyle<'a> {
    pub(crate) shape: FillExtrusionRoofShapeType,
    /// The bearing that the main slope faces, in degrees clockwise from
    /// north, or [`NO_NUMBER`] to orient the roof by [`Self::orientation`].
    pub(crate) direction: f32,
    /// How the roof ridge is oriented relative to the footprint when
    /// [`Self::direction`] is [`NO_NUMBER`].
    pub(crate) orientation: FillExtrusionRoofOrientationType,
    /// The world the tile is of, which says where north is and how long a
    /// meter is.
    pub(crate) world: &'a WorldMapping,
}

impl RoofStyle<'_> {
    /// A flat roof.
    pub(crate) const FLAT: RoofStyle<'static> = RoofStyle {
        shape: FillExtrusionRoofShapeType::Flat,
        direction: NO_NUMBER,
        orientation: FillExtrusionRoofOrientationType::Along,
        world: &mln_style::crs::MERCATOR,
    };

    /// The polygons that the roofs of `feature` are laid out over, in place
    /// of the tile's parts of them: whole, if the roofs aren't flat and the
    /// tile holds them so. Each tile that holds a part of a polygon then
    /// lays out the same roof over it, and draws all of its extrusion. A
    /// flat roof is the same over each part.
    pub(crate) fn footprints<'f>(&self, feature: &'f dyn GeometryTileFeature) -> Option<Cow<'f, GeometryCollection>> {
        if self.shape == FillExtrusionRoofShapeType::Flat {
            return None;
        }
        feature.whole_polygons()
    }

    /// The roof over `polygon`, an outer ring and its holes whose centroid
    /// is `centroid`, in the tile `canonical`, built in `tessellator`'s
    /// scratch. `None` for a flat roof, and for a polygon that no other can
    /// be laid out over, which is flat too.
    pub(crate) fn lay_out<'t>(
        &self,
        polygon: &[GeometryCoordinates],
        canonical: &CanonicalTileID,
        centroid: [i16; 2],
        tessellator: &'t mut Tessellator,
    ) -> Option<LaidOutRoof<'t>> {
        if self.shape == FillExtrusionRoofShapeType::Flat {
            return None;
        }
        // A meter east and a meter north at the polygon, in tile units.
        let per_meter = mercator_tile_units_per_meter(canonical);
        let (east, north) = self
            .world
            .tile_ground_frame(canonical, centroid.map(f64::from))
            .map_or((DVec2::X * per_meter, DVec2::NEG_Y * per_meter), |frame| {
                (DVec2::from_array(frame.east), DVec2::from_array(frame.north))
            });
        let orientation = match self.orientation {
            FillExtrusionRoofOrientationType::Along => roof::Direction::Along,
            FillExtrusionRoofOrientationType::Across => roof::Direction::Across,
        };
        let direction = if self.direction > NO_NUMBER {
            let (sin, cos) = f64::from(self.direction).to_radians().sin_cos();
            (east * sin + north * cos).try_normalize().map_or(orientation, roof::Direction::Facing)
        } else {
            orientation
        };
        let roof = roof::build(polygon, self.shape, direction, tessellator)?;
        // The roof's triangles index its outline's vertices and its own in
        // one segment: a roof spread over several would draw from copies of
        // them, and a copy of an outline vertex draws a wall.
        if roof.vertex_count() > MAX_SEGMENT_VERTICES {
            return None;
        }
        let units_per_meter = (east.length() * north.length()).sqrt();
        let height = roof.run / units_per_meter * roof::default_pitch(self.shape).to_radians().tan();
        let pitch_height_steps = (height * ROOF_HEIGHT_STEPS).round().clamp(1.0, f64::from(u16::MAX)) as u16;
        Some(LaidOutRoof { roof, pitch_height_steps, units_per_meter })
    }
}

/// A polygon's roof, laid out in its tile.
pub(crate) struct LaidOutRoof<'t> {
    pub(crate) roof: &'t roof::Roof,
    /// How high the roof is at its shape's pitch, in [`ROOF_HEIGHT_STEPS`]
    /// of a meter, as its vertices hold it: its height where the style sets
    /// none.
    pitch_height_steps: u16,
    /// The tile units in a meter at the polygon.
    units_per_meter: f64,
}

impl LaidOutRoof<'_> {
    /// How high the roof is at its shape's pitch, in meters.
    pub(crate) fn pitch_height(&self) -> f64 {
        f64::from(self.pitch_height_steps) / ROOF_HEIGHT_STEPS
    }
}

/// The point an extrusion of `polygon` stands on over terrain: the floored
/// mean of the vertices of its rings, holes too, each ring's closing vertex
/// left out.
pub(crate) fn polygon_centroid<R: AsRef<[Point<i16>]>>(polygon: &[R]) -> [i16; 2] {
    let (mut x, mut y, mut count) = (0i64, 0i64, 0i64);
    for ring in polygon {
        let ring = ring.as_ref();
        let closed = ring.len() > 1 && ring.first() == ring.last();
        for p in &ring[..ring.len() - usize::from(closed)] {
            x += i64::from(p.x);
            y += i64::from(p.y);
            count += 1;
        }
    }
    let count = count.max(1);
    [x.div_euclid(count) as i16, y.div_euclid(count) as i16]
}

/// A corner of the wall quad every instance draws: x picks the instance's
/// vertex (0) or the next one (1), y the base (0) or the top (1).
pub(crate) type FillExtrusionStaticVertex = [i16; 2];

/// A corner of a wall drawn without instancing, and the outline vertex the
/// wall starts at. A wall reads the next outline vertex four corners
/// further on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct FillExtrusionWallVertex {
    pub(crate) corner: FillExtrusionStaticVertex,
    pub(crate) vertex: FillExtrusionLayoutVertex,
}

pub(crate) use mln_engine::draw::EvaluatedLight;

/// The roof vertices of the quads of [`wall_quad_vertices`]: each of `roofs`
/// for each corner of its wall.
pub(crate) fn wall_quad_roofs(roofs: &[FillExtrusionRoofVertex]) -> Vec<FillExtrusionRoofVertex> {
    let mut out = Vec::with_capacity(roofs.len() * 4);
    for &roof in roofs {
        out.extend_from_slice(&[roof; 4]);
    }
    out
}

/// The quads of the walls of `vertices`: each vertex with each corner of the
/// static quad, in its order. The quad of the wall from a vertex is its four
/// corners, and the next four are the next vertex's.
pub(crate) fn wall_quad_vertices(vertices: &[FillExtrusionLayoutVertex]) -> Vec<FillExtrusionWallVertex> {
    let corners = crate::layers::fill_extrusion::fill_extrusion_vertices();
    let mut quads = Vec::with_capacity(vertices.len() * 4);
    for &vertex in vertices {
        for &corner in &corners {
            quads.push(FillExtrusionWallVertex { corner, vertex });
        }
    }
    quads
}

fn wall_row_vertices(vertices: &[ExtrusionRowVertex]) -> Vec<WallRowVertex> {
    let corners = crate::layers::fill_extrusion::fill_extrusion_vertices();
    let mut quads = Vec::with_capacity(vertices.len() * 4);
    for &vertex in vertices {
        for &corner in &corners {
            quads.push(WallRowVertex { corner, vertex });
        }
    }
    quads
}

/// Builds quad triangle indices and per-chunk segments for non-discarded wall
/// edges only (lowest bit of `decimals_ed[0]` clear), avoiding wasted GPU
/// triangles and vertex shader invocations on ring-closing vertices and
/// tile-boundary clip edges.
pub(crate) fn build_wall_indices(decimals_ed: impl ExactSizeIterator<Item = u16>) -> (Vec<u16>, Vec<SegmentBase>) {
    const SEGMENT_QUADS: usize = MAX_SEGMENT_VERTICES / 4;
    let walls = decimals_ed.len().saturating_sub(1);
    let mut indices = Vec::with_capacity(walls * 6);
    let mut segments = Vec::new();
    let mut iter = decimals_ed.take(walls);
    for chunk_start in (0..walls).step_by(SEGMENT_QUADS) {
        let count = SEGMENT_QUADS.min(walls - chunk_start);
        let index_offset = indices.len();
        for local in 0..count {
            if let Some(word) = iter.next()
                && (word & 1) == 0
            {
                let base = 4 * local as u16;
                // Counter-clockwise quad winding matching `RenderStaticData::quad_indices`.
                indices.extend_from_slice(&[base, base + 2, base + 1, base + 1, base + 2, base + 3]);
            }
        }
        let index_length = indices.len() - index_offset;
        if index_length > 0 {
            segments.push(SegmentBase::with_lengths(4 * chunk_start, index_offset, 4 * count, index_length));
        }
    }
    (indices, segments)
}

#[derive(Clone, mln_wire::Wire)]
pub(crate) struct FillExtrusionBucket {
    pub(crate) layout: FillExtrusionLayoutProperties<PossiblyEvaluated>,
    /// The tile units in a meter on the ground at the tile's center
    /// ([`tile_units_per_ground_meter`]), the scale that the layer's
    /// distances in meters take across the tile.
    pub(crate) units_per_meter: f64,

    pub(crate) vertices: GeometryVec<FillExtrusionLayoutVertex>,
    pub(crate) row_vertices: GeometryVec<ExtrusionRowVertex>,
    #[wire(skip)]
    row_ends: Option<Vec<usize>>,
    /// Where each of `vertices` is on its roof, in a bucket with a roof that
    /// isn't flat: empty in any other, whose draws are those of flat roofs.
    pub(crate) roofs: GeometryVec<FillExtrusionRoofVertex>,
    /// Each polygon's centroid ([`polygon_centroid`]), which its extrusion
    /// stands on over terrain, with the number of `vertices` it laid out,
    /// in their order.
    pub(crate) centroids: Vec<([i16; 2], u32)>,
    /// Whether any layer sharing this bucket may darken its walls near the
    /// ground, so upload retains vertex positions for terrain sampling.
    pub(crate) keep_positions: bool,
    /// Positions kept at upload when `keep_positions` is set so wall occlusion
    /// can follow changes to the terrain.
    #[wire(skip)]
    pub(crate) positions: Vec<[i16; 2]>,
    /// Inclusive vertex bounds for shadow culling and ground sampling, computed once at upload.
    #[wire(skip)]
    pub(crate) position_bounds: ([i16; 2], [i16; 2]),
    pub(crate) triangles: GeometryVec<u16>,
    pub(crate) triangle_segments: Vec<SegmentBase>,
    /// Compact quad triangle indices covering only non-discarded wall edges,
    /// computed on GPU upload for quad and storage-pulled wall draws.
    #[wire(skip)]
    pub(crate) wall_indices: GeometryVec<u16>,
    #[wire(skip)]
    pub(crate) wall_segments: Vec<SegmentBase>,
    pub(crate) subdivision_granularity: SubdivisionGranularitySetting,

    pub(crate) paint_property_binders: LayerBinders<FillExtrusionBinders>,
}

/// The tile units in a meter at the center of `tile` on a Mercator map.
pub(crate) use crate::layers::{mercator_tile_units_per_meter, tile_units_per_ground_meter};

/// The direction of the normal each vertex of `ring` gives the walls on
/// either side of it, for lighting that blends across a rounded corner. Where
/// the ring turns by under 35°, the walls share a wall's own normal if it is
/// at least twice as long as the other, and otherwise the sum of both walls'
/// normals weighted by their lengths. At a sharper turn, or next to an edge
/// that `has_wall` rejects, each wall keeps its own (`None`). A closed ring's
/// first and last vertex join its last and first wall.
fn shared_wall_normals(
    ring: &[Point<i16>],
    has_wall: impl Fn(Point<i16>, Point<i16>) -> bool,
) -> Vec<Option<Point<f64>>> {
    let n = ring.len();
    // The normal of the wall from vertex i to vertex i + 1, as long as it.
    let perps: Vec<Option<Point<f64>>> = ring
        .windows(2)
        .map(|edge| {
            has_wall(edge[0], edge[1]).then(|| {
                Point::new(-(f64::from(edge[1].y) - f64::from(edge[0].y)), f64::from(edge[1].x) - f64::from(edge[0].x))
            })
        })
        .collect();
    let closed = n > 2 && ring[0] == ring[n - 1];
    (0..n)
        .map(|i| {
            let incoming = if i > 0 {
                perps[i - 1]
            } else if closed {
                perps[n - 2]
            } else {
                None
            };
            let outgoing = if i + 1 < n {
                perps[i]
            } else if closed {
                perps[0]
            } else {
                None
            };
            let (a, b) = (incoming?, outgoing?);
            let (len_a, len_b) = (a.x.hypot(a.y), b.x.hypot(b.y));
            if a.x * b.x + a.y * b.y < mln_style::math::deg2rad(35.0).cos() * len_a * len_b {
                None
            } else if len_a >= 2.0 * len_b {
                Some(a)
            } else if len_b >= 2.0 * len_a {
                Some(b)
            } else {
                Some(Point::new(a.x + b.x, a.y + b.y))
            }
        })
        .collect()
}

/// The distance from `a` to `b`, cast to `u16` through a wider integer,
/// keeping the low bits.
fn dist_u16(a: Point<f64>, b: Point<f64>) -> u16 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    ((dx * dx + dy * dy).sqrt() as i64) as u16
}

impl FillExtrusionBucket {
    #[must_use]
    /// A bucket with no features of the layers of `paint_property_binders`,
    /// laid out as `layout` says and split as `subdivision_granularity`
    /// says, in a tile with `units_per_meter` tile units in a meter on the
    /// ground ([`tile_units_per_ground_meter`]).
    pub(crate) fn new(
        layout: FillExtrusionLayoutProperties<PossiblyEvaluated>,
        paint_property_binders: LayerBinders<FillExtrusionBinders>,
        subdivision_granularity: SubdivisionGranularitySetting,
        units_per_meter: f64,
    ) -> Self {
        let has_rows = paint_property_binders.values().any(|b| b.interleaved_vertex_buffer.stride != 0);
        FillExtrusionBucket {
            layout,
            units_per_meter,
            vertices: GeometryVec::default(),
            row_vertices: GeometryVec::default(),
            row_ends: has_rows.then(Vec::new),
            roofs: GeometryVec::default(),
            centroids: Vec::new(),
            keep_positions: false,
            positions: Vec::new(),
            position_bounds: ([0, 0], [0, 0]),
            triangles: GeometryVec::default(),
            triangle_segments: Vec::new(),
            wall_indices: GeometryVec::default(),
            wall_segments: Vec::new(),
            subdivision_granularity,
            paint_property_binders,
        }
    }

    /// A vertex at `p`, whose wall to the next vertex is drawn unless
    /// `is_discarded`. Its walls share `shared_normal`, if any, where they
    /// meet.
    #[must_use]
    pub(crate) fn layout_vertex(
        p: Point<i16>,
        edge_distance: u16,
        is_discarded: bool,
        shared_normal: Option<Point<f64>>,
    ) -> FillExtrusionLayoutVertex {
        // The shared normal's angle from -π, in 2^14ths of a turn, above a
        // bit that says there is one.
        let normal = shared_normal.map_or(0, |n| {
            let turn = n.y.atan2(n.x) / M2PI + 0.5;
            (((turn * 16384.0).round() as u16 % 16384) << 2) | 2
        });
        FillExtrusionLayoutVertex {
            a1: [p.x, p.y],
            // The edge distance, which fill-extrusion patterns wrap along.
            a2: [normal | u16::from(is_discarded), edge_distance],
        }
    }

    /// Appends the outline of `polygon`: each vertex of a ring is a wall
    /// instance up to the next one, the last vertex ends the ring. Edges on
    /// the lines the tile was clipped at have no walls, and neither do rings
    /// in the tile's buffer, which the neighbouring tile draws. With rounded
    /// corners, the walls of an arc share their normals.
    fn add_outline<R: AsRef<[Point<i16>]>>(&mut self, polygon: &[R], rounded: bool) {
        let vertices = self.vertices.get_mut();
        for ring in polygon {
            let ring = ring.as_ref();
            let outside = is_entirely_outside(ring);
            let normals = rounded.then(|| shared_wall_normals(ring, |a, b| a != b && !is_boundary_edge(a, b)));
            let mut edge_distance: usize = 0;
            for (i, &p) in ring.iter().enumerate() {
                let next = ring.get(i + 1).copied();
                let is_discarded = outside || next.is_none_or(|next| is_boundary_edge(p, next));
                let p1 = Point::new(f64::from(p.x), f64::from(p.y));
                let p2 = next.map(|p| Point::new(f64::from(p.x), f64::from(p.y)));

                let shared_normal = normals.as_ref().and_then(|normals| normals[i]);
                vertices.push(Self::layout_vertex(p, edge_distance as u16, is_discarded, shared_normal));

                // Walls that aren't drawn don't move the pattern along.
                if let Some(p2) = p2.filter(|_| !is_discarded) {
                    let dist = usize::from(dist_u16(p1, p2));
                    if edge_distance + dist > usize::from(u16::MAX) {
                        edge_distance = 0;
                    }

                    edge_distance += dist;
                }
            }
        }
    }

    /// Adds the walls and the roof of one polygon, an outer ring and its
    /// holes. The roof's vertices are the outline's, unless it is the
    /// globe's subdivided `roof`, which has vertices of its own.
    fn add_polygon<R: AsRef<[Point<i16>]>>(
        &mut self,
        polygon: &[R],
        rounded: bool,
        roof: Option<&SubdividedPolygon>,
        tessellator: &mut Tessellator,
    ) {
        let first = self.vertices.len();
        self.add_outline(polygon, rounded);
        let vertices = self.vertices.get_mut();
        let mut triangles = Indexed { indexes: self.triangles.get_mut(), segments: &mut self.triangle_segments };
        // A roof vertex of its own draws no wall.
        let roof_vertex = |p: Point<i16>| Self::layout_vertex(p, 0, true, None);
        if let Some(roof) = roof {
            let roof_first = vertices.len();
            vertices.extend(roof.vertices.iter().map(|&p| roof_vertex(p)));
            // The roof's mesh starts at the outline when both fit in a
            // segment, so that the next polygon's roof, after its own
            // outline, continues the segment rather than starting one: a
            // segment is a draw.
            let mesh_first = if vertices.len() - first <= MAX_SEGMENT_VERTICES { first } else { roof_first };
            let skip = (roof_first - mesh_first) as u32;
            triangles.add(vertices, mesh_first, roof.triangles.iter().map(|triangle| triangle.map(|i| i + skip)));
        } else {
            // A roof too large for a segment copies the vertices it
            // spreads over several, and copies of the outline's would
            // draw walls: it gets vertices of its own.
            let roof_first = if vertices.len() - first <= MAX_SEGMENT_VERTICES {
                first
            } else {
                let roof_first = vertices.len();
                vertices.extend(polygon.iter().flat_map(|ring| ring.as_ref().iter().map(|&p| roof_vertex(p))));
                roof_first
            };
            // Counter-clockwise.
            let roof = tessellator.triangulate(polygon).iter().map(|&[a, b, c]| [a, c, b]);
            triangles.add(vertices, roof_first, roof);
        }
    }

    #[must_use]
    pub(crate) fn light_color(light: &EvaluatedLight) -> [f32; 3] {
        let [r, g, b, _] = light.color.uniform().to_premultiplied();
        [r, g, b]
    }

    #[must_use]
    pub(crate) fn light_intensity(light: &EvaluatedLight) -> f32 {
        *light.intensity.uniform()
    }
}

impl FillExtrusionBucket {
    /// Whether the bucket has anything to draw.
    #[must_use]
    pub(crate) fn has_data(&self) -> bool {
        !self.triangle_segments.is_empty()
    }

    /// Whether a roof of the bucket isn't flat, which its draws then read
    /// [`Self::roofs`] for.
    #[must_use]
    pub(crate) fn has_pitched_roofs(&self) -> bool {
        !self.roofs.is_empty()
    }

    /// Adds the extrusions of the polygons of `geometry`, a feature's in
    /// the tile `canonical`, under the roofs of `style`.
    pub(crate) fn add_geometry(
        &mut self,
        geometry: &GeometryCollection,
        canonical: &CanonicalTileID,
        style: &RoofStyle<'_>,
        tessellator: &mut Tessellator,
    ) {
        let flat = style.shape == FillExtrusionRoofShapeType::Flat;
        let distance = f64::from(*self.layout.fill_extrusion_rounded_corner_distance.uniform());
        let rounded = flat && distance > 0.0;
        for mut polygon in classify_rings(geometry) {
            // Optimize polygons with many interior rings for earcut
            // tessellation.
            limit_holes(&mut polygon, 500);
            let centroid = polygon_centroid(&polygon);

            if rounded {
                polygon = round_polygon_corners(&polygon, distance * self.units_per_meter);
            }

            // The neighbouring tile draws a polygon that lies in this tile's
            // buffer.
            if polygon.first().is_none_or(|outer| is_entirely_outside(outer)) {
                continue;
            }

            let granularity = self.subdivision_granularity.fill.granularity_for_zoom_level(canonical.z);
            let first = self.vertices.len();
            let pitched = !flat && self.add_pitched(&polygon, canonical, style, centroid, tessellator);
            if pitched {
                // Its vertices are in.
            } else if granularity >= 2 {
                // On the globe the walls follow subdivided rings and the roof
                // is a subdivided mesh of its own.
                let subdivided_rings: Vec<GeometryCoordinates> =
                    polygon.iter().map(|ring| subdivide_vertex_line(ring, granularity, true)).collect();
                let roof = subdivide_polygon(&polygon, canonical, granularity, false, tessellator);
                self.add_polygon(&subdivided_rings, rounded, Some(&roof), tessellator);
            } else {
                self.add_polygon(&polygon[..], rounded, None, tessellator);
            }
            // A flat roof's vertices in a bucket with roofs that aren't.
            if self.has_pitched_roofs() {
                self.roofs.get_mut().resize(self.vertices.len(), FillExtrusionRoofVertex::default());
            }
            self.centroids.push((centroid, (self.vertices.len() - first) as u32));
        }
    }

    /// Adds the walls and the roof of `polygon`, an outer ring and its holes
    /// whose centroid is `centroid`, under the roof of `style`, which isn't
    /// flat. Adds nothing and returns `false` for a polygon that such a roof
    /// can't be laid out over, which is flat. On the globe, the roof and the
    /// walls under it aren't split on the tile's grid as a flat one's are:
    /// a building is too small to bend with the globe.
    fn add_pitched(
        &mut self,
        polygon: &GeometryCollection,
        canonical: &CanonicalTileID,
        style: &RoofStyle<'_>,
        centroid: [i16; 2],
        tessellator: &mut Tessellator,
    ) -> bool {
        let Some(laid_out) = style.lay_out(polygon, canonical, centroid, tessellator) else {
            return false;
        };
        // A vertex holds its slope as the roof's rise over a tile unit at
        // the height its pitch gives it.
        let height = laid_out.pitch_height_steps;
        let height_units = laid_out.pitch_height() * laid_out.units_per_meter;
        let built = laid_out.roof;

        let first = self.vertices.len();
        // The vertices before this roof are those of flat roofs.
        self.roofs.get_mut().resize(first, FillExtrusionRoofVertex::default());
        self.add_outline(&built.outline, false);
        let roofs = self.roofs.get_mut();
        for (_, rises) in built.rings() {
            roofs.extend(rises.iter().enumerate().map(|(i, &rise)| {
                let next = rises.get(i + 1).copied().unwrap_or(rise);
                FillExtrusionRoofVertex::outline(rise, height, next)
            }));
        }

        let vertices = self.vertices.get_mut();
        let surface_first = vertices.len();
        // A flattened fan would cover recesses. At zero
        // height draw the triangulated footprint from the outline instead.
        // Pitched walls have no shared normal, leaving bits 2–4 of a2.x
        // for the flat cap, the bulb and the underside respectively.
        let onion = !built.downward.is_empty();
        if onion {
            for v in &mut vertices[first..surface_first] {
                v.a2[0] |= 4;
            }
            vertices.extend(built.vertices.iter().zip(&built.downward).map(|(v, &down)| FillExtrusionLayoutVertex {
                a1: [v.at.x, v.at.y],
                a2: [1 | 8 | (u16::from(down) << 4), 0],
            }));
        } else {
            vertices.extend(built.vertices.iter().map(|vertex| Self::layout_vertex(vertex.at, 0, true, None)));
        }
        roofs.extend(built.vertices.iter().map(|vertex| {
            FillExtrusionRoofVertex::surface(vertex.fraction, height, vertex.gradient.as_dvec2() * height_units)
        }));
        let skip = (surface_first - first) as u32;
        let mut triangles = Indexed { indexes: self.triangles.get_mut(), segments: &mut self.triangle_segments };
        let mesh = built.triangles.iter().map(|triangle| triangle.map(|i| i + skip));
        if onion {
            triangles.add(vertices, first, mesh.chain(built.flat_cap.iter().copied()));
        } else {
            triangles.add(vertices, first, mesh);
        }
        true
    }

    /// How the roofs of `feature` are laid out, as the bucket's layout says
    /// for it in the tile of `cx`.
    fn roof_style<'a>(&self, cx: &BuildCx<'a, FillExtrusion>, feature: &dyn GeometryTileFeature) -> RoofStyle<'a> {
        // Every roof of most layers is flat.
        if matches!(self.layout.fill_extrusion_roof_shape, Evaluated::Constant(FillExtrusionRoofShapeType::Flat)) {
            return RoofStyle::FLAT;
        }
        let context = EvaluationContext::with_zoom_feature(f64::from(cx.tile().overscaled_z), Some(feature))
            .with_canonical_tile_id(Some(cx.canonical()))
            .with_world(Some(cx.world()));
        let shape = self.layout.fill_extrusion_roof_shape.evaluate(&context);
        if shape == FillExtrusionRoofShapeType::Flat {
            return RoofStyle::FLAT;
        }
        let direction = self.layout.fill_extrusion_roof_direction.evaluate(&context);
        let orientation = self.layout.fill_extrusion_roof_orientation.evaluate(&context);
        RoofStyle { shape, direction, orientation, world: cx.world() }
    }
}

impl Bucket for FillExtrusionBucket {
    fn upload<'a>(&'a mut self, up: &mut Upload<'a>) {
        // Walls that aren't instances of the static quad are quads of their
        // own, made of the vertices before those move.
        let indexed = !self.row_vertices.is_empty();
        let wall_quads = up.caps().is_some_and(|caps| !instanced_walls(caps));
        let needs_wall_indices = up.caps().is_some() && (wall_quads || !self.has_pitched_roofs());
        if needs_wall_indices && !self.vertices.is_moved() && !self.row_vertices.is_moved() {
            let (indices, segments) = if indexed {
                build_wall_indices(self.row_vertices.data().iter().map(|v| v.decimals_ed[0]))
            } else {
                build_wall_indices(self.vertices.data().iter().map(|v| v.a2[0]))
            };
            *self.wall_indices.get_mut() = indices;
            self.wall_segments = segments;
        }
        if wall_quads {
            if indexed {
                up.derive(&self.row_vertices, wall_row_vertices);
            } else {
                up.derive(&self.vertices, wall_quad_vertices);
            }
            if self.has_pitched_roofs() {
                up.derive(&self.roofs, wall_quad_roofs);
            }
        }
        if up.caps().is_some() && !self.vertices.is_moved() && !self.row_vertices.is_moved() {
            let mut min = [i16::MAX; 2];
            let mut max = [i16::MIN; 2];
            let vertices = self.vertices.data();
            let rows = self.row_vertices.data();
            let positions = vertices.iter().map(|v| v.a1).chain(rows.iter().map(|v| v.pos));
            if self.keep_positions {
                self.positions.clear();
                self.positions.reserve(positions.size_hint().0);
            }
            for p in positions {
                min[0] = min[0].min(p[0]);
                min[1] = min[1].min(p[1]);
                max[0] = max[0].max(p[0]);
                max[1] = max[1].max(p[1]);
                if self.keep_positions {
                    self.positions.push(p);
                }
            }
            self.position_bounds = if min[0] > max[0] { ([0, 0], [0, 0]) } else { (min, max) };
        }
        if indexed {
            up.vec(&mut self.row_vertices);
        } else {
            up.vec(&mut self.vertices);
        }
        if self.has_pitched_roofs() {
            up.vec(&mut self.roofs);
        }
        up.indexes(&mut self.triangles);
        if !self.wall_segments.is_empty() {
            up.indexes(&mut self.wall_indices);
        }
        up.rows(&mut self.paint_property_binders);
    }

    /// The tallest extrusion's roof elevation: `max(height, base)` across
    /// layers, matching the shader clamp `height >= base`.
    fn max_elevation(&self) -> f32 {
        self.paint_property_binders
            .values()
            .flat_map(|binders| [binders.fill_extrusion_height.max(), binders.fill_extrusion_base.max()])
            .flatten()
            .fold(0.0, f32::max)
    }

    /// The lowest data-driven base of `layer_id` in this bucket (0 or
    /// negative), used to extend the far plane below ground. Because shaders
    /// clamp `height >= base`, `base` is always the lowest drawn vertex.
    fn min_elevation(&self, layer_id: &str) -> f32 {
        self.paint_property_binders
            .get(layer_id)
            .and_then(|binders| binders.fill_extrusion_base.data_min())
            .filter(|&value| value < 0.0)
            .unwrap_or(0.0)
    }
}

/// The pattern layout of fill-extrusion layers, which have no sort key.
pub(crate) struct FillExtrusionLayoutSpec;

impl PatternLayoutSpec for FillExtrusionLayoutSpec {
    type Type = FillExtrusion;
    type Bucket = FillExtrusionBucket;
    type Layout = FillExtrusionLayoutProperties<PossiblyEvaluated>;

    fn evaluate_layout(
        layer: &EvaluatedLayer<FillExtrusion>,
        parameters: &PropertyEvaluationParameters,
    ) -> Self::Layout {
        layer.style.layout.evaluate(parameters)
    }

    fn pattern_property(layer: &EvaluatedLayer<FillExtrusion>) -> &Evaluated<Image> {
        &layer.paint.fill_extrusion_pattern
    }

    fn draws(feature: &dyn GeometryTileFeature) -> bool {
        // Only polygons have an area to extrude.
        feature.feature_type() == FeatureType::Polygon
    }

    fn sorted(_leader: &EvaluatedLayer<FillExtrusion>) -> bool {
        // Fill extrusions have no sort key.
        false
    }

    fn sort_key(
        _layout: &Self::Layout,
        _feature: &dyn GeometryTileFeature,
        _zoom: f64,
        _canonical: &CanonicalTileID,
        _world: &WorldMapping,
    ) -> f32 {
        // SortKeyPropertyType = void
        0.0
    }

    fn create_bucket(layout: &Self::Layout, cx: &BuildCx<'_, FillExtrusion>) -> FillExtrusionBucket {
        let units_per_meter = tile_units_per_ground_meter(cx.world(), cx.canonical());
        let mut bucket =
            FillExtrusionBucket::new(layout.clone(), cx.binders(), cx.subdivision_granularity(), units_per_meter);
        bucket.keep_positions = cx.layers().iter().any(|layer| occludes_walls(&layer.style));
        bucket
    }

    fn add_feature(
        bucket: &mut FillExtrusionBucket,
        cx: &mut BuildCx<'_, FillExtrusion>,
        index: usize,
        feature: &dyn GeometryTileFeature,
        geometry: &GeometryCollection,
        patterns: &PatternLayerMap,
        tessellator: &mut Tessellator,
    ) {
        let first = bucket.vertices.len();
        let roof = bucket.roof_style(cx, feature);
        let whole = roof.footprints(feature);
        bucket.add_geometry(whole.as_deref().unwrap_or(geometry), cx.canonical(), &roof, tessellator);
        let length = bucket.vertices.len();
        if roof.shape == FillExtrusionRoofShapeType::Onion {
            // A line of sight can hit the bulge without reaching a wall.
            let positions =
                bucket.vertices.data()[first..length].iter().map(|v| Point::new(v.a1[0], v.a1[1])).collect::<Vec<_>>();
            cx.index(index, &GeometryCollection::from(vec![positions]));
        } else {
            cx.index(index, geometry);
        }
        let Some(ends) = &mut bucket.row_ends else { return };
        if first == bucket.vertices.len() {
            return;
        }
        let row = ends.len();
        ends.push(bucket.vertices.len());
        cx.populate(&mut bucket.paint_property_binders, index, feature, row + 1, None, Some(patterns));
        if bucket.paint_property_binders.values().any(|b| b.fill_extrusion_color.elevation().is_some()) {
            add_elevation_colors(bucket.paint_property_binders.iter_mut(), cx, feature, row);
        }
    }

    fn finish(mut bucket: FillExtrusionBucket) -> Option<FillExtrusionBucket> {
        if let Some(ends) = bucket.row_ends.take() {
            crate::layers::rows::interleave(&mut bucket.vertices, &mut bucket.row_vertices, ends, |v, feature| {
                ExtrusionRowVertex { pos: v.a1, decimals_ed: v.a2, feature }
            });
        }
        bucket.has_data().then_some(bucket)
    }
}

#[cfg(test)]
#[path = "bucket_test.rs"]
mod tests;
