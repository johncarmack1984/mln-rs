// The vertices and indices are `GeometryVec`s, which a worker fills and the
// bucket's upload moves into the context's stores, which its draws read.

use std::borrow::Cow;

use glam::DVec2;
use mln_engine::draw::DrawRange;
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
use mln_style::layers::fill_extrusion_layer::{has_pattern, occludes_ground, occludes_walls};
use mln_style::layers::fill_extrusion_layer_properties::{FillExtrusionLayoutProperties, FillExtrusionPaintProperties};
use mln_style::property::evaluated::Evaluated;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::{FillExtrusionRoofOrientationType, FillExtrusionRoofShapeType};

use super::elevation::{FillExtrusionColorBinder, add_elevation_colors};
use super::rings::{is_boundary_edge, is_entirely_outside, round_polygon_corners};
#[cfg(feature = "fill-extrusion-roof")]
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

/// A vertex of a unified flat roof+wall mesh (`FILL_EXTRUSION_UNIFIED`).
/// `normal_t[0] == 0` marks a roof vertex (normal `(0, 0, 1)`, `t = 1`).
/// Otherwise bit 0 is `t`, bit 1 is `1` (wall), bit 2 is `nx < 0`, and
/// bits 3..16 hold the diamond projection `ny / (|nx| + |ny|)` mapped to
/// `0..=8190`. `normal_t[1]` holds the per-vertex feature row index (`0` for
/// layers without per-vertex paint rows).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ExtrusionUnifiedVertex {
    pub(crate) pos: [i16; 2],
    pub(crate) normal_t: [u16; 2],
}

mln_engine::vertex_attributes!(ExtrusionUnifiedVertex {
    pos => "pos": Short2,
    normal_t => "normal_t": UShort2
});

/// Index stride per bucket vertex inside a unified pulled chunk (`5 * local + slot`):
/// slots `0..4` are the 4 wall quad corners and slot `4` is the roof vertex.
/// Interleaving walls and roofs keeps `[min_index, max_index]` dense for
/// mobile TBDR GPUs (Arm Mali IDVS) instead of spanning a sparse gap.
pub(crate) const PULLED_INDEX_STRIDE: usize = 5;

/// Maximum bucket vertices addressed per unified pulled draw range
/// (`65,536 / 5 = 13,107` vertices, max index `65,534 < 0xFFFF`).
pub(crate) const MAX_UNIFIED_PULLED_VERTICES: usize = (u16::MAX as usize + 1) / PULLED_INDEX_STRIDE;

/// Bit 30 of `first_instance` selects wide roof-only indexing (`1 * local`) in
/// the unified pulled shader for polygons whose roof spans more than
/// [`MAX_UNIFIED_PULLED_VERTICES`] vertices.
pub(crate) const PULLED_ROOF_WIDE_BIT: u32 = 1 << 30;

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
    #[cfg(feature = "fill-extrusion-roof")]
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
#[cfg(feature = "fill-extrusion-roof")]
pub(crate) struct LaidOutRoof<'t> {
    pub(crate) roof: &'t roof::Roof,
    /// How high the roof is at its shape's pitch, in [`ROOF_HEIGHT_STEPS`]
    /// of a meter, as its vertices hold it: its height where the style sets
    /// none.
    pitch_height_steps: u16,
    /// The tile units in a meter at the polygon.
    units_per_meter: f64,
}

#[cfg(feature = "fill-extrusion-roof")]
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

#[inline]
fn keeps_bit(bits: &[u64], index: usize) -> bool {
    bits.get(index >> 6).is_some_and(|&word| (word & (1u64 << (index & 63))) != 0)
}

/// The roof vertices of the compacted wall quads: each kept entry of `roofs`
/// repeated for the four corners of its wall.
pub(crate) fn wall_quad_roofs(
    roofs: &[FillExtrusionRoofVertex],
    keep: &[u64],
    kept_count: usize,
) -> Vec<FillExtrusionRoofVertex> {
    let mut out = Vec::with_capacity(kept_count * 4);
    for (i, &roof) in roofs.iter().enumerate() {
        if keeps_bit(keep, i) {
            out.extend_from_slice(&[roof; 4]);
        }
    }
    out
}

/// The quads of the kept walls of `vertices`: each kept vertex with each corner
/// of the static quad, in its order. Every non-discarded wall keeps both its
/// start vertex and its immediate successor so `starting_at(4)` still reads the
/// wall's end vertex while roof-surface and unused discarded vertices are omitted.
pub(crate) fn wall_quad_vertices(
    vertices: &[FillExtrusionLayoutVertex],
    keep: &[u64],
    kept_count: usize,
) -> Vec<FillExtrusionWallVertex> {
    let corners = crate::layers::fill_extrusion::fill_extrusion_vertices();
    let mut quads = Vec::with_capacity(kept_count * 4);
    for (i, &vertex) in vertices.iter().enumerate() {
        if keeps_bit(keep, i) {
            for &corner in &corners {
                quads.push(FillExtrusionWallVertex { corner, vertex });
            }
        }
    }
    quads
}

fn wall_row_vertices(vertices: &[ExtrusionRowVertex], keep: &[u64], kept_count: usize) -> Vec<WallRowVertex> {
    let corners = crate::layers::fill_extrusion::fill_extrusion_vertices();
    let mut quads = Vec::with_capacity(kept_count * 4);
    for (i, &vertex) in vertices.iter().enumerate() {
        if keeps_bit(keep, i) {
            for &corner in &corners {
                quads.push(WallRowVertex { corner, vertex });
            }
        }
    }
    quads
}

/// Identifies vertices participating in at least one non-discarded,
/// non-zero-length wall edge (either as start or end vertex) and builds
/// compacted quad triangle indices and per-chunk segments over only those kept
/// vertices. Returns `(indices, segments, keep_bitset, kept_vertex_count)`.
pub(crate) fn build_wall_indices<Src>(
    src: &[Src],
    read: impl Fn(&Src) -> ([i16; 2], u16),
) -> (Vec<u16>, Vec<SegmentBase>, Vec<u64>, usize) {
    const SEGMENT_QUADS: usize = MAX_SEGMENT_VERTICES / 4;
    let n = src.len();
    if n < 2 {
        return (Vec::new(), Vec::new(), Vec::new(), 0);
    }
    let mut keep = vec![0u64; n.div_ceil(64)];
    let mut indices = Vec::new();
    let mut segments = Vec::new();
    let mut kept_count = 0usize;
    let mut chunk_start = 0usize;
    let mut chunk_end_slot = 0usize;
    let mut chunk_index_offset = 0usize;
    let mut prev_started = false;

    for i in 0..n {
        let starts = if i + 1 < n {
            let (p1, word) = read(&src[i]);
            (word & 1) == 0 && p1 != read(&src[i + 1]).0
        } else {
            false
        };
        if starts || prev_started {
            keep[i >> 6] |= 1u64 << (i & 63);
            let slot = kept_count;
            kept_count += 1;
            if starts {
                if slot - chunk_start >= SEGMENT_QUADS {
                    let index_length = indices.len() - chunk_index_offset;
                    if index_length > 0 {
                        segments.push(SegmentBase::with_lengths(
                            4 * chunk_start,
                            chunk_index_offset,
                            4 * (chunk_end_slot - chunk_start),
                            index_length,
                        ));
                    }
                    chunk_start = slot;
                    chunk_index_offset = indices.len();
                }
                let base = (4 * (slot - chunk_start)) as u16;
                // Counter-clockwise quad winding matching `RenderStaticData::quad_indices`.
                indices.extend_from_slice(&[base, base + 2, base + 1, base + 1, base + 2, base + 3]);
                chunk_end_slot = slot + 1;
            }
        }
        prev_started = starts;
    }

    let index_length = indices.len() - chunk_index_offset;
    if index_length > 0 {
        segments.push(SegmentBase::with_lengths(
            4 * chunk_start,
            chunk_index_offset,
            4 * (chunk_end_slot - chunk_start),
            index_length,
        ));
    }
    if kept_count == 0 {
        keep.clear();
    }
    (indices, segments, keep, kept_count)
}

#[inline]
fn unpack_wall_normal(bits: u16, own: [f32; 2]) -> [f32; 2] {
    if (bits & 2) == 0 {
        return own;
    }
    let angle = f32::from(bits >> 2) * (std::f32::consts::TAU / 16384.0) - std::f32::consts::PI;
    let (sin, cos) = angle.sin_cos();
    [cos, sin]
}

/// Packs a 2D unit wall normal into bits 2..16 (bit 2: `nx < 0`, bits 3..16:
/// diamond projection `ny / (|nx| + |ny|)` in `0..=8190`) with wall marker
/// bit 1 set and `t = 0` in bit 0 (`| 1` selects the wall's top).
#[inline]
fn pack_wall_normal_bottom(normal: [f32; 2]) -> u16 {
    let denom = (normal[0].abs() + normal[1].abs()).max(1e-6);
    let p = (normal[1] / denom).clamp(-1.0, 1.0);
    let q = ((p * 4095.0).round_ties_even() as i32 + 4095).clamp(0, 8190) as u16;
    let nx_neg = u16::from(normal[0] < 0.0) << 2;
    (q << 3) | nx_neg | 2
}

struct TriCursor<'a> {
    triangles: &'a [u16],
    segments: &'a [SegmentBase],
    seg_idx: usize,
    v_off: usize,
    slice: &'a [u16],
    peeked: Option<[usize; 3]>,
}

impl<'a> TriCursor<'a> {
    fn new(triangles: &'a [u16], segments: &'a [SegmentBase]) -> Self {
        let mut cursor = Self { triangles, segments, seg_idx: 0, v_off: 0, slice: &[], peeked: None };
        cursor.advance();
        cursor
    }

    #[inline]
    fn peek(&self) -> Option<[usize; 3]> {
        self.peeked
    }

    #[inline]
    fn advance(&mut self) {
        if let Some((&[a, b, c], rest)) = self.slice.split_first_chunk::<3>() {
            self.slice = rest;
            self.peeked = Some([self.v_off + usize::from(a), self.v_off + usize::from(b), self.v_off + usize::from(c)]);
            return;
        }
        self.advance_segment();
    }

    #[cold]
    fn advance_segment(&mut self) {
        while self.seg_idx < self.segments.len() {
            let seg = &self.segments[self.seg_idx];
            self.seg_idx += 1;
            let end = (seg.index_offset + seg.index_length).min(self.triangles.len());
            if seg.index_offset < end {
                self.v_off = seg.vertex_offset;
                let slice = &self.triangles[seg.index_offset..end];
                if let Some((&[a, b, c], rest)) = slice.split_first_chunk::<3>() {
                    self.slice = rest;
                    self.peeked =
                        Some([self.v_off + usize::from(a), self.v_off + usize::from(b), self.v_off + usize::from(c)]);
                    return;
                }
            }
        }
        self.slice = &[];
        self.peeked = None;
    }
}

#[inline]
fn emit_wall_quad<Src>(
    src: &[Src],
    w: usize,
    read: &impl Fn(&Src) -> ([i16; 2], u16, u16),
    out_vertices: &mut Vec<ExtrusionUnifiedVertex>,
    out_indices: &mut Vec<u16>,
    seg: &mut SegmentBase,
    positions: Option<&mut Vec<[i16; 2]>>,
) {
    let (p1, d1, feature) = read(&src[w]);
    if (d1 & 1) != 0 {
        return;
    }
    let (p2, d2, _) = read(&src[w + 1]);
    let dx = f32::from(p2[0]) - f32::from(p1[0]);
    let dy = f32::from(p2[1]) - f32::from(p1[1]);
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        return;
    }
    let inv_len = len_sq.sqrt().recip();
    let own = [-dy * inv_len, dx * inv_len];
    let (n1_bot, n2_bot) = if ((d1 | d2) & 2) == 0 {
        let n = pack_wall_normal_bottom(own);
        (n, n)
    } else {
        (pack_wall_normal_bottom(unpack_wall_normal(d1, own)), pack_wall_normal_bottom(unpack_wall_normal(d2, own)))
    };
    let n1_top = n1_bot | 1;
    let n2_top = n2_bot | 1;
    let base = seg.vertex_length as u16;
    // Corner order matches `fill_extrusion_vertices()`: `[1,0], [1,1], [0,0], [0,1]`.
    out_vertices.extend_from_slice(&[
        ExtrusionUnifiedVertex { pos: p2, normal_t: [n2_bot, feature] },
        ExtrusionUnifiedVertex { pos: p2, normal_t: [n2_top, feature] },
        ExtrusionUnifiedVertex { pos: p1, normal_t: [n1_bot, feature] },
        ExtrusionUnifiedVertex { pos: p1, normal_t: [n1_top, feature] },
    ]);
    if let Some(positions) = positions {
        positions.extend_from_slice(&[p2, p2, p1, p1]);
    }
    out_indices.extend_from_slice(&[base, base + 2, base + 1, base + 1, base + 2, base + 3]);
    seg.vertex_length += 4;
    seg.index_length += 6;
}

/// Slice-level triangle cursor for [`build_unified_pulled_indices`], avoiding
/// per-triangle `Option<[usize; 3]>` conversions and enabling bulk segment copies.
struct PulledTriCursor<'a> {
    triangles: &'a [u16],
    segments: &'a [SegmentBase],
    seg_idx: usize,
    v_off: usize,
    v_end: usize,
    slice: &'a [u16],
}

impl<'a> PulledTriCursor<'a> {
    fn new(triangles: &'a [u16], segments: &'a [SegmentBase]) -> Self {
        Self { triangles, segments, seg_idx: 0, v_off: 0, v_end: 0, slice: &[] }
    }

    fn ensure_slice(&mut self) -> bool {
        if self.slice.len() >= 3 {
            return true;
        }
        while self.seg_idx < self.segments.len() {
            let seg = &self.segments[self.seg_idx];
            self.seg_idx += 1;
            let end = (seg.index_offset + seg.index_length).min(self.triangles.len());
            if seg.index_offset + 3 <= end {
                self.v_off = seg.vertex_offset;
                self.v_end = seg.vertex_offset + seg.vertex_length;
                self.slice = &self.triangles[seg.index_offset..end];
                return true;
            }
        }
        self.slice = &[];
        false
    }

    fn emit_range<const STRIDE: u16, const SLOT: u16>(
        &mut self,
        range_start: usize,
        range_end: usize,
        out: &mut Vec<u16>,
    ) {
        while self.ensure_slice() {
            if self.v_off >= range_end {
                return;
            }
            // Modular u16 arithmetic matches `STRIDE * (v_off + v - range_start) + SLOT`
            // exactly because every emitted index fits in `0..=u16::MAX`.
            let delta = (self.v_off.wrapping_sub(range_start) as u16).wrapping_mul(STRIDE).wrapping_add(SLOT);
            let encode = |v: u16| v.wrapping_mul(STRIDE).wrapping_add(delta);
            if self.v_off >= range_start && self.v_end <= range_end {
                let len = self.slice.len() - self.slice.len() % 3;
                out.extend(self.slice[..len].iter().map(|&v| encode(v)));
                self.slice = &[];
                continue;
            }
            let lo = range_start.saturating_sub(self.v_off);
            let hi = range_end - self.v_off;
            while let Some((&[a, b, c], rest)) = self.slice.split_first_chunk::<3>() {
                let min_v = usize::from(a.min(b).min(c));
                if min_v >= hi {
                    return;
                }
                let max_v = usize::from(a.max(b).max(c));
                if min_v >= lo && max_v < hi {
                    out.extend_from_slice(&[encode(a), encode(b), encode(c)]);
                }
                self.slice = rest;
            }
        }
    }

    fn skip_before(&mut self, range_end: usize) {
        while self.ensure_slice() {
            if self.v_off >= range_end {
                return;
            }
            if self.v_end <= range_end {
                self.slice = &[];
                continue;
            }
            let hi = range_end - self.v_off;
            while let Some((&[a, b, c], rest)) = self.slice.split_first_chunk::<3>() {
                if usize::from(a.min(b).min(c)) >= hi {
                    return;
                }
                self.slice = rest;
            }
        }
    }
}

/// Builds combined roof+wall indices and draw ranges for storage-pulled unified
/// flat extrusions (`FILL_EXTRUSION_PULLED`). Each chunk addresses up to
/// [`MAX_UNIFIED_PULLED_VERTICES`] bucket vertices densely (`5 * local + 0..4`
/// for wall corners, `5 * local + 4` for roofs), falling back to wide roof-only
/// indexing ([`PULLED_ROOF_WIDE_BIT`]) for oversized polygons.
pub(crate) fn build_unified_pulled_indices<Src>(
    src: &[Src],
    read: impl Fn(&Src) -> ([i16; 2], u16),
    triangles: &[u16],
    triangle_segments: &[SegmentBase],
    centroids: &[([i16; 2], u32)],
) -> (Vec<u16>, Vec<DrawRange>) {
    let vertex_count = src.len();
    if vertex_count == 0 {
        return (Vec::new(), Vec::new());
    }
    let walls = vertex_count.saturating_sub(1);
    let roof_index_count: usize = triangle_segments.iter().map(|s| s.index_length).sum();
    let max_walls = vertex_count.saturating_sub(centroids.len());
    let mut indices = Vec::with_capacity((roof_index_count + max_walls * 6).next_multiple_of(2));
    let mut ranges = Vec::new();

    let mut cursor = PulledTriCursor::new(triangles, triangle_segments);
    let mut chunk_start = 0usize;
    let mut chunk_end = 0usize;

    let emit_walls = |start: usize, end: usize, indices: &mut Vec<u16>| {
        let wall_end = end.min(walls);
        if start >= wall_end {
            return;
        }
        for (local, pair) in src[start..=wall_end].windows(2).enumerate() {
            let (p1, word) = read(&pair[0]);
            if (word & 1) == 0 && p1 != read(&pair[1]).0 {
                let base = (PULLED_INDEX_STRIDE * local) as u16;
                indices.extend_from_slice(&[base, base + 2, base + 1, base + 1, base + 2, base + 3]);
            }
        }
    };

    let flush_chunk = |start: usize,
                       end: usize,
                       cursor: &mut PulledTriCursor<'_>,
                       indices: &mut Vec<u16>,
                       ranges: &mut Vec<DrawRange>| {
        if start >= end {
            return;
        }
        let first_index = indices.len() as u32;
        cursor.emit_range::<{ PULLED_INDEX_STRIDE as u16 }, 4>(start, end, indices);
        emit_walls(start, end, indices);
        let index_count = indices.len() as u32 - first_index;
        if index_count > 0 {
            ranges.push(DrawRange {
                first_index,
                index_count,
                base_vertex: 0,
                first_instance: start as u32,
                instance_count: 1,
            });
        }
    };

    let mut poly_start = 0usize;
    let mut wide_ranges: Vec<DrawRange> = Vec::new();
    for &(_, count) in centroids {
        let poly_len = count as usize;
        let poly_end = (poly_start + poly_len).min(vertex_count);

        if poly_len <= MAX_UNIFIED_PULLED_VERTICES {
            if poly_end - chunk_start > MAX_UNIFIED_PULLED_VERTICES {
                flush_chunk(chunk_start, chunk_end, &mut cursor, &mut indices, &mut ranges);
                chunk_start = poly_start;
            }
            chunk_end = poly_end;
        } else {
            flush_chunk(chunk_start, chunk_end, &mut cursor, &mut indices, &mut ranges);
            // Emit this oversized polygon's roof triangles in wide roof mode
            // (`1 * local`) and its walls in chunks of `MAX_UNIFIED_PULLED_VERTICES`.
            if poly_len <= MAX_SEGMENT_VERTICES {
                let first_index = indices.len() as u32;
                cursor.emit_range::<1, 0>(poly_start, poly_end, &mut indices);
                let index_count = indices.len() as u32 - first_index;
                if index_count > 0 {
                    wide_ranges.push(DrawRange {
                        first_index,
                        index_count,
                        base_vertex: 0,
                        first_instance: PULLED_ROOF_WIDE_BIT | (poly_start as u32),
                        instance_count: 1,
                    });
                }
            } else {
                cursor.skip_before(poly_end);
                // Polygons exceeding `MAX_SEGMENT_VERTICES` are never merged
                // into earlier segments by `Indexed::add`, so their segments
                // lie strictly within `[poly_start, poly_end]`.
                for seg in triangle_segments {
                    let seg_v_end = seg.vertex_offset + seg.vertex_length;
                    if seg.vertex_offset >= poly_start && seg_v_end <= poly_end && seg.index_length > 0 {
                        let end = (seg.index_offset + seg.index_length).min(triangles.len());
                        let first_index = indices.len() as u32;
                        indices.extend_from_slice(&triangles[seg.index_offset..end]);
                        let index_count = indices.len() as u32 - first_index;
                        wide_ranges.push(DrawRange {
                            first_index,
                            index_count,
                            base_vertex: 0,
                            first_instance: PULLED_ROOF_WIDE_BIT | (seg.vertex_offset as u32),
                            instance_count: 1,
                        });
                    }
                }
            }
            let wall_end = poly_end.min(walls);
            for w_start in (poly_start..wall_end).step_by(MAX_UNIFIED_PULLED_VERTICES) {
                let w_end = (w_start + MAX_UNIFIED_PULLED_VERTICES).min(wall_end);
                let first_index = indices.len() as u32;
                emit_walls(w_start, w_end, &mut indices);
                let index_count = indices.len() as u32 - first_index;
                if index_count > 0 {
                    ranges.push(DrawRange {
                        first_index,
                        index_count,
                        base_vertex: 0,
                        first_instance: w_start as u32,
                        instance_count: 1,
                    });
                }
            }
            chunk_start = poly_end;
            chunk_end = poly_end;
        }
        poly_start = poly_end;
    }
    flush_chunk(chunk_start, chunk_end, &mut cursor, &mut indices, &mut ranges);
    ranges.extend(wide_ranges);
    (indices, ranges)
}

type UnifiedQuadMesh = (Vec<ExtrusionUnifiedVertex>, Vec<u16>, Vec<SegmentBase>, Vec<([i16; 2], u32)>, Vec<[i16; 2]>);

/// Builds a compact unified roof+wall vertex and index buffer for backends
/// without storage-buffer vertex pulling (WebGL 2 / OpenGL ES). Only referenced
/// roof vertices and non-discarded, non-zero-length wall quads are emitted in a
/// single linear pass with pre-sized buffers.
pub(crate) fn build_unified_quad_mesh<Src>(
    src: &[Src],
    read: impl Fn(&Src) -> ([i16; 2], u16, u16),
    triangles: &[u16],
    triangle_segments: &[SegmentBase],
    centroids: &[([i16; 2], u32)],
    keep_positions: bool,
) -> UnifiedQuadMesh {
    let vertex_count = src.len();
    if vertex_count == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }

    let roof_index_count: usize = triangle_segments.iter().map(|s| s.index_length).sum();
    let mut real_walls = 0usize;
    let mut scan_start = 0usize;
    for &(_, count) in centroids {
        let poly_end = (scan_start + count as usize).min(vertex_count);
        let wall_end = poly_end.saturating_sub(1);
        for w in scan_start..wall_end {
            let (p1, d1, _) = read(&src[w]);
            if (d1 & 1) == 0 && p1 != read(&src[w + 1]).0 {
                real_walls += 1;
            }
        }
        scan_start = poly_end;
    }
    let vert_cap = vertex_count.saturating_sub(centroids.len()) + real_walls * 4;
    let mut out_vertices = Vec::with_capacity(vert_cap);
    let mut out_indices = Vec::with_capacity(roof_index_count + real_walls * 6);
    let mut out_segments: Vec<SegmentBase> = Vec::with_capacity(vert_cap / MAX_SEGMENT_VERTICES + 1);
    let mut out_centroids: Vec<([i16; 2], u32)> = Vec::with_capacity(centroids.len());
    let mut out_positions: Vec<[i16; 2]> = if keep_positions { Vec::with_capacity(vert_cap) } else { Vec::new() };

    // Flat per-vertex remap (`0` = unmapped, `seg_v + 1` = mapped). Because
    // polygon vertex ranges are disjoint, a single zero-init covers the tile.
    let mut remap: Vec<u32> = vec![0; vertex_count];
    let mut cursor = TriCursor::new(triangles, triangle_segments);

    let mut poly_start = 0usize;
    for &(centroid, count) in centroids {
        let poly_len = count as usize;
        let poly_end = (poly_start + poly_len).min(vertex_count);
        let wall_end = poly_end.saturating_sub(1);
        let before_verts = out_vertices.len();

        let max_poly_verts = poly_len.saturating_mul(5);
        if max_poly_verts <= MAX_SEGMENT_VERTICES {
            let seg = match out_segments.last_mut() {
                Some(last)
                    if last.vertex_offset + last.vertex_length == out_vertices.len()
                        && last.vertex_length + max_poly_verts <= MAX_SEGMENT_VERTICES =>
                {
                    last
                }
                _ => out_segments.push_mut(SegmentBase::new(out_vertices.len(), out_indices.len())),
            };

            while let Some(tri) = cursor.peek() {
                let min_v = tri[0].min(tri[1]).min(tri[2]);
                if min_v >= poly_end {
                    break;
                }
                let max_v = tri[0].max(tri[1]).max(tri[2]);
                if min_v >= poly_start && max_v < poly_end {
                    let mut idx_tri = [0u16; 3];
                    for (slot, &v) in idx_tri.iter_mut().zip(&tri) {
                        let mapped = remap[v];
                        if mapped != 0 {
                            *slot = (mapped - 1) as u16;
                        } else {
                            let seg_v = seg.vertex_length as u16;
                            remap[v] = u32::from(seg_v) + 1;
                            let (pos, _, feature) = read(&src[v]);
                            out_vertices.push(ExtrusionUnifiedVertex { pos, normal_t: [0, feature] });
                            if keep_positions {
                                out_positions.push(pos);
                            }
                            seg.vertex_length += 1;
                            *slot = seg_v;
                        }
                    }
                    out_indices.extend_from_slice(&idx_tri);
                    seg.index_length += 3;
                }
                cursor.advance();
            }

            for w in poly_start..wall_end {
                emit_wall_quad(
                    src,
                    w,
                    &read,
                    &mut out_vertices,
                    &mut out_indices,
                    seg,
                    keep_positions.then_some(&mut out_positions),
                );
            }
        } else {
            // Oversized polygon (>13,107 source vertices): emit roof triangles
            // via `Indexed::add` and wall quads in 16-bit chunks.
            let mut poly_roofs: Vec<[usize; 3]> = Vec::new();
            while let Some(tri) = cursor.peek() {
                let min_v = tri[0].min(tri[1]).min(tri[2]);
                if min_v >= poly_end {
                    break;
                }
                let max_v = tri[0].max(tri[1]).max(tri[2]);
                if min_v >= poly_start && max_v < poly_end {
                    poly_roofs.push(tri);
                }
                cursor.advance();
            }
            if !poly_roofs.is_empty() {
                let roof_first = out_vertices.len();
                for vertex in &src[poly_start..poly_end] {
                    let (pos, _, feature) = read(vertex);
                    out_vertices.push(ExtrusionUnifiedVertex { pos, normal_t: [0, feature] });
                    if keep_positions {
                        out_positions.push(pos);
                    }
                }
                let before_split = out_vertices.len();
                let mut indexed = Indexed { indexes: &mut out_indices, segments: &mut out_segments };
                indexed.add(
                    &mut out_vertices,
                    roof_first,
                    poly_roofs.iter().map(|tri| tri.map(|v| (v - poly_start) as u32)),
                );
                // Split copies are roof vertices, which ignore local ground height.
                if keep_positions && out_vertices.len() > before_split {
                    out_positions.resize(out_positions.len() + (out_vertices.len() - before_split), centroid);
                }
            }
            for w in poly_start..wall_end {
                let (p1, d1, _) = read(&src[w]);
                if (d1 & 1) != 0 || p1 == read(&src[w + 1]).0 {
                    continue;
                }
                let seg = match out_segments.last_mut() {
                    Some(last)
                        if last.vertex_offset + last.vertex_length == out_vertices.len()
                            && last.vertex_length + 4 <= MAX_SEGMENT_VERTICES =>
                    {
                        last
                    }
                    _ => out_segments.push_mut(SegmentBase::new(out_vertices.len(), out_indices.len())),
                };
                emit_wall_quad(
                    src,
                    w,
                    &read,
                    &mut out_vertices,
                    &mut out_indices,
                    seg,
                    keep_positions.then_some(&mut out_positions),
                );
            }
        }

        let emitted = (out_vertices.len() - before_verts) as u32;
        if emitted > 0 {
            out_centroids.push((centroid, emitted));
        }
        poly_start = poly_end;
    }

    out_segments.retain(|s| s.index_length > 0);
    if out_vertices.capacity() - out_vertices.len() > out_vertices.len() / 16 {
        out_vertices.shrink_to_fit();
    }
    if out_positions.capacity() - out_positions.len() > out_positions.len() / 16 {
        out_positions.shrink_to_fit();
    }
    (out_vertices, out_indices, out_segments, out_centroids, out_positions)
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
    /// Whether any layer sharing this bucket draws plain (non-patterned)
    /// extrusions, which use the unified flat roof+wall mesh on non-pulled backends.
    pub(crate) has_plain_layer: bool,
    /// Whether any layer sharing this bucket uses a pattern, requiring
    /// separate roof and wall buffers.
    pub(crate) has_pattern_layer: bool,
    /// Whether any layer sharing this bucket may darken the ground near walls,
    /// requiring the compact outline vertices even on non-pulled backends.
    pub(crate) keep_outline_for_ground: bool,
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
    /// Bitset of source vertices retained in compacted split wall quad buffers,
    /// used to align terrain `quad_heights` with `wall_quad_vertices`.
    #[wire(skip)]
    wall_quad_keep: Vec<u64>,
    /// Compact unified roof+wall vertices built on upload for backends without
    /// storage-buffer vertex pulling (8 bytes for both constant and data-driven).
    #[wire(skip)]
    pub(crate) unified_vertices: GeometryVec<ExtrusionUnifiedVertex>,
    /// True when the bucket has more than `u16::MAX` feature rows and must fall
    /// back from 16-bit `feature` unified quads to 32-bit split wall quads.
    #[wire(skip)]
    pub(crate) unified_feature_overflow: bool,
    /// Combined roof+wall indices for unified quad draws.
    #[wire(skip)]
    pub(crate) unified_indices: GeometryVec<u16>,
    #[wire(skip)]
    pub(crate) unified_ranges: Vec<DrawRange>,
    /// Polygon centroids aligned to `unified_vertices`.
    #[wire(skip)]
    pub(crate) unified_centroids: Vec<([i16; 2], u32)>,
    /// Positions aligned to `unified_vertices` when `keep_positions` is set.
    #[wire(skip)]
    pub(crate) unified_positions: Vec<[i16; 2]>,
    pub(crate) subdivision_granularity: SubdivisionGranularitySetting,

    pub(crate) paint_property_binders: LayerBinders<FillExtrusionBinders>,
}

/// The tile units in a meter at the center of `tile` on a Mercator map.
#[cfg(feature = "fill-extrusion-roof")]
pub(crate) use crate::layers::mercator_tile_units_per_meter;
pub(crate) use crate::layers::tile_units_per_ground_meter;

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
            has_plain_layer: true,
            has_pattern_layer: false,
            keep_outline_for_ground: false,
            positions: Vec::new(),
            position_bounds: ([0, 0], [0, 0]),
            triangles: GeometryVec::default(),
            triangle_segments: Vec::new(),
            wall_indices: GeometryVec::default(),
            wall_segments: Vec::new(),
            wall_quad_keep: Vec::new(),
            unified_vertices: GeometryVec::default(),
            unified_feature_overflow: false,
            unified_indices: GeometryVec::default(),
            unified_ranges: Vec::new(),
            unified_centroids: Vec::new(),
            unified_positions: Vec::new(),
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

    /// Whether source vertex `index` was retained in the compacted split wall
    /// quad buffer.
    #[must_use]
    pub(crate) fn keeps_wall_quad_vertex(&self, index: usize) -> bool {
        keeps_bit(&self.wall_quad_keep, index)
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
    #[cfg(not(feature = "fill-extrusion-roof"))]
    #[expect(clippy::unused_self, reason = "matches fill-extrusion-roof signature")]
    fn add_pitched(
        &mut self,
        _polygon: &GeometryCollection,
        _canonical: &CanonicalTileID,
        _style: &RoofStyle<'_>,
        _centroid: [i16; 2],
        _tessellator: &mut Tessellator,
    ) -> bool {
        false
    }

    #[cfg(feature = "fill-extrusion-roof")]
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
        let Some(caps) = up.caps() else {
            up.rows(&mut self.paint_property_binders);
            return;
        };
        let indexed = !self.row_vertices.is_empty();
        let flat = !self.has_pitched_roofs();
        let not_moved = !self.vertices.is_moved()
            && !self.row_vertices.is_moved()
            && !self.unified_indices.is_moved()
            && (!self.vertices.is_empty() || !self.row_vertices.is_empty());
        if not_moved && indexed && !caps.binds_vertex_buffers() {
            self.unified_feature_overflow = self.row_vertices.data().iter().any(|v| v.feature > u32::from(u16::MAX));
        }
        let build_unified_pulled = flat && self.has_plain_layer && caps.binds_vertex_buffers();
        let build_unified_quads =
            flat && self.has_plain_layer && !caps.binds_vertex_buffers() && !self.unified_feature_overflow;
        let needs_split = self.has_pitched_roofs() || self.has_pattern_layer || self.unified_feature_overflow;
        let needs_outline_buffer = build_unified_pulled || needs_split || self.keep_outline_for_ground;
        let needs_triangles_buffer = needs_split;
        let needs_split_wall_quads = needs_split && !instanced_walls(caps);

        if not_moved {
            if build_unified_pulled {
                let (indices, ranges) = if indexed {
                    build_unified_pulled_indices(
                        &self.row_vertices.data(),
                        |v| (v.pos, v.decimals_ed[0]),
                        &self.triangles.data(),
                        &self.triangle_segments,
                        &self.centroids,
                    )
                } else {
                    build_unified_pulled_indices(
                        &self.vertices.data(),
                        |v| (v.a1, v.a2[0]),
                        &self.triangles.data(),
                        &self.triangle_segments,
                        &self.centroids,
                    )
                };
                *self.unified_indices.get_mut() = indices;
                self.unified_ranges = ranges;
            }
            if build_unified_quads {
                let (verts, indices, segs, centroids, positions) = if indexed {
                    build_unified_quad_mesh(
                        &self.row_vertices.data(),
                        |v| (v.pos, v.decimals_ed[0], v.feature as u16),
                        &self.triangles.data(),
                        &self.triangle_segments,
                        &self.centroids,
                        self.keep_positions,
                    )
                } else {
                    build_unified_quad_mesh(
                        &self.vertices.data(),
                        |v| (v.a1, v.a2[0], 0),
                        &self.triangles.data(),
                        &self.triangle_segments,
                        &self.centroids,
                        self.keep_positions,
                    )
                };
                *self.unified_vertices.get_mut() = verts;
                *self.unified_indices.get_mut() = indices;
                self.unified_ranges = segs.iter().map(SegmentBase::range).collect();
                self.unified_centroids = centroids;
                self.unified_positions = positions;
            }
            if needs_split_wall_quads {
                let (indices, segments, keep, kept_count) = if indexed {
                    build_wall_indices(&self.row_vertices.data(), |v| (v.pos, v.decimals_ed[0]))
                } else {
                    build_wall_indices(&self.vertices.data(), |v| (v.a1, v.a2[0]))
                };
                *self.wall_indices.get_mut() = indices;
                self.wall_segments = segments;
                self.wall_quad_keep = keep;
                if kept_count > 0 {
                    let keep = &self.wall_quad_keep;
                    if indexed {
                        up.derive(&self.row_vertices, |v| wall_row_vertices(v, keep, kept_count));
                    } else {
                        up.derive(&self.vertices, |v| wall_quad_vertices(v, keep, kept_count));
                    }
                    if self.has_pitched_roofs() {
                        up.derive(&self.roofs, |r| wall_quad_roofs(r, keep, kept_count));
                    }
                }
            }
            let keep_split_positions = self.keep_positions && (build_unified_pulled || needs_split);
            let mut min = [i16::MAX; 2];
            let mut max = [i16::MIN; 2];
            let vertices = self.vertices.data();
            let rows = self.row_vertices.data();
            let positions = vertices.iter().map(|v| v.a1).chain(rows.iter().map(|v| v.pos));
            if keep_split_positions {
                self.positions.clear();
                self.positions.reserve(positions.size_hint().0);
            }
            for p in positions {
                min[0] = min[0].min(p[0]);
                min[1] = min[1].min(p[1]);
                max[0] = max[0].max(p[0]);
                max[1] = max[1].max(p[1]);
                if keep_split_positions {
                    self.positions.push(p);
                }
            }
            self.position_bounds = if min[0] > max[0] { ([0, 0], [0, 0]) } else { (min, max) };
        }
        if needs_outline_buffer {
            if indexed {
                up.vec(&mut self.row_vertices);
            } else {
                up.vec(&mut self.vertices);
            }
        } else {
            self.row_vertices = GeometryVec::default();
            self.vertices = GeometryVec::default();
        }
        if self.has_pitched_roofs() {
            up.vec(&mut self.roofs);
        }
        if needs_triangles_buffer {
            up.indexes(&mut self.triangles);
        } else {
            self.triangles = GeometryVec::default();
        }
        if !self.wall_segments.is_empty() {
            up.indexes(&mut self.wall_indices);
        }
        if build_unified_quads {
            up.vec(&mut self.unified_vertices);
        }
        if (build_unified_pulled || build_unified_quads) && !self.unified_ranges.is_empty() {
            up.indexes(&mut self.unified_indices);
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
        bucket.keep_outline_for_ground = cx.layers().iter().any(|layer| occludes_ground(&layer.style));
        bucket.has_pattern_layer = cx.layers().iter().any(|layer| has_pattern(&layer.style));
        bucket.has_plain_layer = cx.layers().iter().any(|layer| !has_pattern(&layer.style));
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
