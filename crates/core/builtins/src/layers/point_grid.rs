//! The instanced 3 by 3 grid drawn for large map-aligned circles and heatmap
//! kernels on the globe.
//!
//! Point buckets (`add_point_quads`) always store four vertices per point so
//! Mercator, viewport-aligned circles, zoomed-in globe tiles, and small
//! map-aligned points keep the single-quad fast path with no extra bucket
//! memory. When a tile's map-aligned points on the globe are large enough that
//! a single flat quad sags visibly under the sphere, the layer lazily creates a
//! second mesh that instances a shared 3 by 3 grid over the same layout, paint,
//! and terrain-height buffers at four times their stride, reading vertex 0 of
//! each point's quad once per point.

use mln_engine::draw::ground::{FrameGround, GroundHeights, height_binding};
use mln_engine::draw::{DrawRange, IndexBuffer, Mesh, Resources, VertexBinding, VertexBuffer};
use mln_engine::tile::UnwrappedTileID;
use mln_gfx::gfx_types::AttributeDataType::Float2;
use mln_gfx::shaders::program::Attribute;

/// The per-vertex grid coordinate in `[-1, 1]` read by the instanced point-grid
/// programs (`CIRCLE_GRID` and `HEATMAP_GRID`).
pub(crate) const EXTRUDE: Attribute = Attribute::new("extrude", Float2);

/// Cells along each axis of the curved point grid.
const GRID_CELLS: u16 = 3;
/// Vertices along each axis of the grid.
const GRID_SIDE: usize = GRID_CELLS as usize + 1;
/// Vertices in the grid template (`4 * 4`).
pub(crate) const GRID_VERTICES: usize = GRID_SIDE * GRID_SIDE;
/// Triangle indices in the grid template (`3 * 3 * 2 * 3`).
const GRID_INDEXES: u32 = GRID_CELLS as u32 * GRID_CELLS as u32 * 6;

/// Chord sag threshold, in screen pixels, above which a map-aligned point
/// switches from a single quad to the 3 by 3 grid on the globe.
///
/// A single quad whose corners sit on the sphere at angular radius `a` sinks at
/// its center by `R * (1 - cos(a * sqrt(2))) ≈ r² / R = r² * globe_extrude_scale`.
/// Half a pixel keeps curvature error sub-pixel while keeping small points and
/// zoomed-in tiles on single quads.
pub(crate) const MAX_QUAD_SAG_PX: f32 = 0.5;

/// Whether a map-aligned point of maximum screen radius `max_radius_px` sags
/// more than `max_sag_px` on a single quad at `globe_extrude_scale` (radians
/// per screen pixel) and `projection_transition`.
#[must_use]
pub(crate) fn needs_globe_grid(
    projection_transition: f32,
    globe_extrude_scale: f32,
    max_radius_px: f32,
    max_sag_px: f32,
) -> bool {
    projection_transition > 0.0
        && globe_extrude_scale > 0.0
        && max_radius_px > 0.0
        && max_radius_px * max_radius_px * globe_extrude_scale > max_sag_px
}

/// A vertex of the shared 3 by 3 point-grid template.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct PointGridVertex {
    extrude: [f32; 2],
}

mln_engine::vertex_attributes!(PointGridVertex { extrude => "extrude": Float2 });

/// The shared 16-vertex, 54-index 3 by 3 grid template instanced once per
/// point, built lazily on a layer's first subdivided globe draw.
pub(crate) struct PointGridTemplate {
    vertices: VertexBuffer,
    indexes: IndexBuffer,
}

impl PointGridTemplate {
    /// Builds the template buffers through `res`.
    pub(crate) fn new(res: &mut Resources<'_>) -> Self {
        let vertices = grid_vertices();
        let indexes = grid_indexes();
        PointGridTemplate { vertices: res.vertices(&vertices), indexes: res.indexes(&indexes) }
    }

    /// The per-vertex binding of the template's `extrude` coordinates.
    #[must_use]
    pub(crate) fn vertex_binding(&self) -> VertexBinding {
        VertexBinding::of::<PointGridVertex>(&self.vertices)
    }

    /// The template's triangle index buffer.
    #[must_use]
    pub(crate) fn indexes(&self) -> IndexBuffer {
        self.indexes.clone()
    }

    /// The instanced draw range for `point_count` points.
    #[must_use]
    pub(crate) fn range(point_count: usize) -> DrawRange {
        DrawRange {
            first_index: 0,
            index_count: GRID_INDEXES,
            base_vertex: 0,
            first_instance: 0,
            instance_count: point_count as u32,
        }
    }
}

fn grid_vertices() -> Vec<PointGridVertex> {
    let coords = [-1.0_f32, -1.0 / 3.0, 1.0 / 3.0, 1.0];
    let mut vertices = Vec::with_capacity(GRID_VERTICES);
    for &y in &coords {
        for &x in &coords {
            vertices.push(PointGridVertex { extrude: [x, y] });
        }
    }
    vertices
}

fn grid_indexes() -> Vec<u16> {
    let side = GRID_CELLS + 1;
    let mut indexes = Vec::with_capacity(GRID_INDEXES as usize);
    for y in 0..GRID_CELLS {
        for x in 0..GRID_CELLS {
            let lower = y * side + x;
            let upper = (y + 1) * side + x;
            indexes.extend_from_slice(&[lower, lower + 1, upper + 1, lower, upper, upper + 1]);
        }
    }
    indexes
}

/// WebGL limits `vertexAttribPointer` strides to 255 bytes; instanced bindings
/// whose `4 * stride` would exceed that use a compact per-point buffer instead.
pub(crate) const MAX_INSTANCED_STRIDE: usize = 255;

/// Whether stepping a quad buffer by four vertices per instance would exceed
/// [`MAX_INSTANCED_STRIDE`].
#[must_use]
pub(crate) const fn needs_compact_quad_paint(stride: usize) -> bool {
    stride * 4 > MAX_INSTANCED_STRIDE
}

/// Copies vertex 0 of every four-vertex quad from `data` (where each vertex is
/// `stride` bytes) into a tightly packed per-point buffer.
#[cfg(any(feature = "layer-circle", test))]
#[must_use]
pub(crate) fn compact_quad_bytes(data: &[u8], stride: usize) -> Vec<u8> {
    if stride == 0 {
        return Vec::new();
    }
    let quad_bytes = stride * 4;
    let mut out = Vec::with_capacity(data.len() / 4);
    for quad in data.chunks_exact(quad_bytes) {
        out.extend_from_slice(&quad[..stride]);
    }
    out
}

/// Steps `binding` by four vertices per instance, reading vertex 0 of each
/// point's quad (`add_point_quads`) once per point.
#[must_use]
pub(crate) fn per_quad(binding: VertexBinding) -> VertexBinding {
    debug_assert!(!needs_compact_quad_paint(binding.stride as usize));
    VertexBinding { stride: binding.stride * 4, ..binding }
}

/// A tile's point draw: its default single-quad mesh, an optional lazily
/// created instanced 3 by 3 grid mesh sharing the same buffers, and the
/// terrain heights shared by both.
pub(crate) struct PointDraw {
    quad: Mesh,
    grid: Option<Mesh>,
    heights: GroundHeights,
    heights_buffer: Option<VertexBuffer>,
}

impl PointDraw {
    /// A tile draw backed by `quad`, with no grid mesh or terrain heights yet.
    #[must_use]
    pub(crate) fn new(quad: Mesh) -> Self {
        PointDraw { quad, grid: None, heights: GroundHeights::default(), heights_buffer: None }
    }

    /// Updates paint attributes on the quad mesh and, if built, on the
    /// instanced grid mesh using `grid_paint`.
    pub(crate) fn set_paint(
        &self,
        res: &mut Resources<'_>,
        quad_paint: &VertexBinding,
        grid_paint: impl FnOnce(&mut Resources<'_>) -> VertexBinding,
    ) {
        self.quad.set_paint(res, quad_paint);
        if let Some(grid) = &self.grid {
            let binding = grid_paint(res);
            grid.set_paint(res, &binding);
        }
    }

    /// Over `ground`, samples the ground height under each point's center in
    /// `tile` (`centers` has one entry per point) and binds it to the quad mesh
    /// and, if built, the grid mesh.
    pub(crate) fn stand(
        &mut self,
        res: &mut Resources<'_>,
        ground: Option<&FrameGround>,
        tile: UnwrappedTileID,
        name: &'static str,
        centers: &[[i16; 2]],
    ) {
        let Some(ground) = ground.filter(|ground| !self.heights.is_valid_for(ground, tile)) else {
            return;
        };
        let bounds = point_bounds(centers.iter().copied());
        let tile_ground = ground.tile(tile);
        let mut heights = Vec::with_capacity(centers.len() * 4);
        for &[x, y] in centers {
            let height = tile_ground.height(glam::Vec2::new(f32::from(x), f32::from(y)));
            heights.extend([height; 4]);
        }
        if let Some(buffer) = self.heights.write_for(res, ground, tile, bounds, &heights) {
            let binding = height_binding(&buffer, name);
            self.quad.set_paint(res, &binding);
            if let Some(grid) = &self.grid {
                grid.set_paint(res, &per_quad(binding));
            }
            self.heights_buffer = Some(buffer);
        }
    }

    /// Returns the quad mesh when `use_grid` is false, or the instanced 3 by 3
    /// grid mesh when `use_grid` is true (building it once via `build_grid`,
    /// which receives the cached terrain-height buffer if any).
    pub(crate) fn mesh(
        &mut self,
        use_grid: bool,
        build_grid: impl FnOnce(Option<&VertexBuffer>) -> Option<Mesh>,
    ) -> &Mesh {
        if !use_grid {
            return &self.quad;
        }
        if self.grid.is_none() {
            self.grid = build_grid(self.heights_buffer.as_ref());
        }
        self.grid.as_ref().unwrap_or(&self.quad)
    }
}

fn point_bounds(mut points: impl Iterator<Item = [i16; 2]>) -> ([i16; 2], [i16; 2]) {
    let Some(first) = points.next() else {
        return ([0, 0], [0, 0]);
    };
    let (mut min, mut max) = (first, first);
    for [x, y] in points {
        min[0] = min[0].min(x);
        min[1] = min[1].min(y);
        max[0] = max[0].max(x);
        max[1] = max[1].max(y);
    }
    (min, max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_template_covers_unit_square_with_valid_indices() {
        let vertices = grid_vertices();
        let indexes = grid_indexes();
        assert_eq!(vertices.len(), GRID_VERTICES);
        assert_eq!(indexes.len(), GRID_INDEXES as usize);
        assert_eq!(vertices[0].extrude, [-1.0, -1.0]);
        assert_eq!(vertices[GRID_VERTICES - 1].extrude, [1.0, 1.0]);
        assert!(indexes.iter().all(|&i| usize::from(i) < vertices.len()));
    }

    #[test]
    fn needs_globe_grid_matches_sag_threshold() {
        // Globe radius at zoom z is about 81.5 * 2^z pixels (globe_extrude_scale ≈ 1 / R).
        let z1 = 1.0 / 163.0;
        let z2 = 1.0 / 326.0;
        let z3 = 1.0 / 652.0;
        let z5 = 1.0 / 2608.0;
        assert!(!needs_globe_grid(0.0, z1, 40.0, MAX_QUAD_SAG_PX));
        assert!(!needs_globe_grid(1.0, z1, 0.0, MAX_QUAD_SAG_PX));
        assert!(!needs_globe_grid(1.0, z2, 5.0, MAX_QUAD_SAG_PX));
        assert!(!needs_globe_grid(1.0, z5, 25.0, MAX_QUAD_SAG_PX));
        assert!(needs_globe_grid(1.0, z1, 24.0, MAX_QUAD_SAG_PX));
        assert!(needs_globe_grid(1.0, z3, 40.0, MAX_QUAD_SAG_PX));
        // A heatmap draws at half resolution.
        assert!(!needs_globe_grid(1.0, z2, 12.0 * 1.28, 2.0 * MAX_QUAD_SAG_PX));
        assert!(needs_globe_grid(1.0, z1, 60.0 * 1.28, 2.0 * MAX_QUAD_SAG_PX));
    }

    #[test]
    fn compact_quad_bytes_keeps_vertex_zero_of_each_quad_when_stride_exceeds_webgl_limit() {
        assert!(!needs_compact_quad_paint(60));
        assert!(needs_compact_quad_paint(64));
        assert!(needs_compact_quad_paint(72));
        // Two 4-vertex quads with 4-byte vertices.
        let data: Vec<u8> = [
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [5, 6, 7, 8],
            [5, 6, 7, 8],
            [5, 6, 7, 8],
        ]
        .into_iter()
        .flatten()
        .collect();
        assert_eq!(compact_quad_bytes(&data, 4), [1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
