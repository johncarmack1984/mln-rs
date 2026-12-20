//! A line integrates the Gaussian between its endpoints. Splitting
//! a segment at a vertex or tile boundary preserves the integral.
//!
//! A Gaussian convolved with a polygon is its solid fill minus a boundary
//! integral. In polar coordinates about the fragment, the Gaussian mass
//! beyond radius r per radian is exp(-r²/2) / (2π), in units of sigma.
//! Each directed edge subtracts that tail on the inside and adds it on the
//! outside. Oppositely directed edges of adjacent tile pieces cancel.
//!
//! Over terrain, a polygon is a mesh of triangles that stand on the ground,
//! and its heat is the sum of theirs. Where two triangles that share an
//! edge lie on either side of it on the screen, their strips of the edge
//! cancel. Where a ridge folds the mesh onto itself on the screen, the two
//! lie on one side, and their strips add up. So an edge that two triangles
//! share has one strip, which knows both third vertices and draws, for
//! both triangles, only where they fold.
//!
//! Adding many short edges to a fill loses their tails at half precision.
//! Keep points in red, multiples of 1/256 in green (exact through 8), and
//! the signed remainder in blue. On unsigned targets red and green store
//! positive and negative mass in units of the layer's density range. Blue
//! and alpha store the rounding residuals at 32 times that scale so short
//! edges can contribute less than a byte step.

use std::f64::consts::TAU;

use mln_engine::draw::{DrawRange, IndexBuffer, Resources, VertexAttribute, VertexBuffer};
use mln_engine::layer::binders::LayerBinders;
use mln_engine::layer::{GeometryVec, Upload};
use mln_engine::tile::geometry_tile_data::{clip_polygon_to_tile, limit_holes};
use mln_gfx::gfx_types::AttributeDataType;
use mln_style::bitmap::PremultipliedImage;
use mln_style::constants::EXTENT;
use mln_style::feature::{GeometryCollection, GeometryCoordinate, classify_rings, signed_area};
use mln_style::size::Size;

use super::bucket::HeatmapBinders;
use crate::layers::clip_lines::clip_to_box;
use crate::layers::subdivision::{subdivide_polygon_grid, subdivide_vertex_line};
use crate::layers::tessellator::Tessellator;

/// The four meshes share a program. Each instance supplies one triangle
/// or segment and one set of paint attributes, regardless of strip size.
#[derive(Clone, Copy, mln_wire::Wire)]
pub(crate) enum Shape {
    Fill,
    Boundary,
    /// Shared interior edges of a terrain mesh, drawn only on standing
    /// projections where adjacent triangles fold onto the same side.
    Fold,
    Line,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct ShapeInstance {
    a: [i16; 2],
    b: [i16; 2],
    c: [i16; 2],
}

mln_engine::vertex_attributes!(ShapeInstance {
    a => "start_pos": Short2,
    b => "end_pos": Short2,
    c => "third_pos": Short2,
});

impl ShapeInstance {
    fn new([a, b, c]: [GeometryCoordinate; 3]) -> Self {
        Self { a: [a.x, a.y], b: [b.x, b.y], c: [c.x, c.y] }
    }
}

/// The third vertex of the triangle across a strip's edge, from the start
/// to the end. A strip whose edge only one triangle has repeats its own
/// third vertex.
#[repr(transparent)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Neighbor {
    pos: [i16; 2],
}

mln_engine::vertex_attributes!(Neighbor { pos => "neighbor_pos": Short2 });

/// An instance's neighbor position where it has none: its third vertex.
pub(crate) const OWN_THIRD: VertexAttribute = VertexAttribute {
    name: "neighbor_pos",
    format: AttributeDataType::Short2,
    offset: std::mem::offset_of!(ShapeInstance, c) as u32,
};

#[derive(Clone, mln_wire::Wire)]
pub(crate) struct ShapeBucket {
    pub(crate) shape: Shape,
    pub(crate) instances: GeometryVec<ShapeInstance>,
    /// One for each instance, or none where no instance has a neighbor.
    pub(crate) neighbors: GeometryVec<Neighbor>,
    pub(crate) binders: LayerBinders<HeatmapBinders>,
    /// Each instance's start, end and third position, plus its neighbor when
    /// `has_neighbors()`, kept before the instances move so terrain heights
    /// and fallback masks can read them.
    #[wire(skip)]
    pub(crate) positions: Vec<[i16; 2]>,
}

impl ShapeBucket {
    pub(crate) fn new(shape: Shape, binders: LayerBinders<HeatmapBinders>) -> Self {
        Self {
            shape,
            binders,
            instances: GeometryVec::default(),
            neighbors: GeometryVec::default(),
            positions: Vec::new(),
        }
    }

    /// Whether each instance has a neighbor position of its own.
    pub(crate) fn has_neighbors(&self) -> bool {
        !self.neighbors.is_empty() && self.neighbors.len() == self.instances.len()
    }

    pub(crate) fn upload(&mut self, up: &mut Upload<'_>) {
        if up.caps().is_some() && !self.instances.is_moved() {
            if self.has_neighbors() {
                self.positions = self
                    .instances
                    .data()
                    .iter()
                    .zip(self.neighbors.data().iter())
                    .flat_map(|(v, n)| [v.a, v.b, v.c, n.pos])
                    .collect();
            } else {
                self.positions = self.instances.data().iter().flat_map(|v| [v.a, v.b, v.c]).collect();
            }
        }
        up.vec(&mut self.instances);
        if !self.neighbors.is_empty() {
            up.vec(&mut self.neighbors);
        }
        super::bucket::upload_paint(up, &mut self.binders);
    }

    pub(crate) fn add_lines(&mut self, geometry: &GeometryCollection, close: bool, granularity: u32, clip: bool) {
        for line in geometry.iter() {
            // Close the original ring before clipping. Closing a clipped
            // ring would draw a hot line down every tile boundary.
            let subdivided;
            let line = if granularity >= 2 || (close && line.first() != line.last()) {
                subdivided = subdivide_vertex_line(line, granularity, close);
                &subdivided
            } else {
                line
            };
            for pair in line.windows(2) {
                let segment = [pair[0], pair[1]];
                let [a, b] = if clip {
                    let Some(clipped) = clip_to_box(segment, 0, 0, EXTENT as i16, EXTENT as i16) else { continue };
                    clipped
                } else {
                    segment
                };
                self.segment([a, b]);
            }
        }
    }

    pub(crate) fn add_polygons(
        &mut self,
        edges: &mut Self,
        mut folds: Option<&mut Self>,
        geometry: &GeometryCollection,
        granularity: u32,
        clip: bool,
    ) {
        Tessellator::with_shared(|t| {
            for polygon in classify_rings(geometry) {
                if clip
                    && polygon
                        .iter()
                        .flatten()
                        .any(|p| !(0..=EXTENT as i16).contains(&p.x) || !(0..=EXTENT as i16).contains(&p.y))
                {
                    for part in classify_rings(&clip_polygon_to_tile(&polygon)) {
                        self.polygon(edges, folds.as_deref_mut(), part, granularity, t);
                    }
                } else {
                    self.polygon(edges, folds.as_deref_mut(), polygon, granularity, t);
                }
            }
        });
    }

    pub(super) fn triangle(&mut self, edges: &mut Self, points: [GeometryCoordinate; 3]) {
        if let Some([a, b, c]) = self.fill_triangle(points) {
            edges.instances.get_mut().extend([[a, b, c], [b, c, a], [c, a, b]].map(ShapeInstance::new));
        }
    }

    /// Fills the triangle, unless it has no area, and returns its points
    /// clockwise with y down (positive `signed_area`), which is back-facing in
    /// clip space.
    fn fill_triangle(&mut self, mut points: [GeometryCoordinate; 3]) -> Option<[GeometryCoordinate; 3]> {
        let winding = signed_area(&points);
        if winding == 0.0 {
            return None;
        }
        if winding < 0.0 {
            points.swap(0, 1);
        }
        self.instances.get_mut().push(ShapeInstance::new(points));
        Some(points)
    }

    /// Adds a strip for each edge of `triangles`, counterclockwise triangles
    /// of a mesh: shared opposite-direction edges go into `folds` with the
    /// adjacent triangle's third vertex as neighbor, and outer edges go into
    /// `self`.
    fn mesh_edges(&mut self, folds: &mut Self, triangles: &[[GeometryCoordinate; 3]]) {
        let key = |p: GeometryCoordinate| (p.x, p.y);
        let mut sides: Vec<_> = triangles.iter().flat_map(|&[a, b, c]| [[a, b, c], [b, c, a], [c, a, b]]).collect();
        sides.sort_unstable_by_key(|&[a, b, _]| (key(a).min(key(b)), key(a).max(key(b))));
        let outer = self.instances.get_mut();
        let (fold_instances, fold_neighbors) = (folds.instances.get_mut(), folds.neighbors.get_mut());
        let mut rest = sides.as_slice();
        while let [first, ..] = rest {
            let same = |side: &&[GeometryCoordinate; 3]| {
                (side[0] == first[0] && side[1] == first[1]) || (side[0] == first[1] && side[1] == first[0])
            };
            let count = rest.iter().take_while(same).count();
            let (group, tail) = rest.split_at(count);
            rest = tail;
            if let [[a, b, c], [b2, a2, d]] = *group
                && a == a2
                && b == b2
            {
                fold_instances.push(ShapeInstance::new([a, b, c]));
                fold_neighbors.push(Neighbor { pos: [d.x, d.y] });
                continue;
            }
            for &side in group {
                outer.push(ShapeInstance::new(side));
            }
        }
    }

    pub(super) fn segment(&mut self, [a, b]: [GeometryCoordinate; 2]) {
        if a != b {
            self.instances.get_mut().push(ShapeInstance::new([a, b, b]));
        }
    }

    fn polygon(
        &mut self,
        edges: &mut Self,
        folds: Option<&mut Self>,
        mut polygon: GeometryCollection,
        granularity: u32,
        t: &mut Tessellator,
    ) {
        let Some(outer) = polygon.first() else { return };
        let area = signed_area(outer);
        if area == 0.0 {
            return;
        }
        limit_holes(&mut polygon, 500);
        if let Some(folds) = folds {
            // A ridge can fold the projected surface back onto itself.
            // The triangles then overlap and both add heat. The edges
            // they share keep strips in `folds`, which smooth the fold.
            let mesh = subdivide_polygon_grid(&polygon, granularity, false, t);
            let triangles: Vec<_> = mesh
                .triangles
                .iter()
                .filter_map(|triangle| self.fill_triangle(triangle.map(|i| mesh.vertices[i as usize])))
                .collect();
            edges.mesh_edges(folds, &triangles);
            return;
        }
        let mut boundary = |a, b| {
            if a != b {
                let (a, b) = if area > 0.0 { (a, b) } else { (b, a) };
                edges.instances.get_mut().push(ShapeInstance::new([a, b, b]));
            }
        };
        let mut fill = |points: &[GeometryCoordinate], triangles: &[[u32; 3]]| {
            self.instances.get_mut().reserve(triangles.len());
            for tri in triangles {
                self.fill_triangle(tri.map(|i| points[i as usize]));
            }
        };
        if granularity >= 2 {
            let mesh = subdivide_polygon_grid(&polygon, granularity, true, t);
            fill(&mesh.vertices, &mesh.triangles);
            for [i, j] in mesh.lines {
                boundary(mesh.vertices[i as usize], mesh.vertices[j as usize]);
            }
        } else {
            let points: Vec<_> = polygon.iter().flatten().copied().collect();
            fill(&points, t.triangulate(&polygon));
            for ring in polygon.iter() {
                for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                    boundary(a, b);
                }
            }
        }
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Corner {
    corner: [i16; 2],
}
mln_engine::vertex_attributes!(Corner { corner => "corner": Short2 });

/// X selects the start (−), end (+) or third vertex (0). A fill has
/// Y = 0. Boundary strips use ±1 at the edge and ±2 at the strip's reach,
/// at most four sigma, which the vertex shader shortens where the edge's
/// tail stays below what a point kernel leaves out, and narrows at the
/// ends to the circle of that reach around each endpoint. They share the
/// fill's endpoints so the rasterizer chooses the side even when the
/// sample is exactly on an edge.
#[rustfmt::skip]
const POLYGON: [[i16;2];15] = [
    [-1,0], [1,0], [0,0],
    [-2,-1], [-1,-1], [1,-1], [2,-1], [-2,-2], [2,-2],
    [-2, 1], [-1, 1], [1, 1], [2, 1], [-2, 2], [2, 2],
];
#[rustfmt::skip]
const POLYGON_INDEXES: [u16;27] = [
    0, 1, 2,
    3, 4, 7,  4, 5, 7,   5, 8, 7,   5, 6, 8,
    9,10,13, 10,11,13,  11,14,13,  11,12,14,
];

/// The line grid steps by half the strip's reach (Y = 3..7) across the
/// strip and past each endpoint. The source line is already subdivided lengthwise.
/// Small kernels use only the four outer corners.
const LINE_COLUMNS: [i16; 6] = [-3, -2, -1, 1, 2, 3];
const LINE_ROWS: [i16; 5] = [3, 4, 5, 6, 7];

pub(crate) struct ShapeTemplate {
    pub(crate) vertices: VertexBuffer,
    pub(crate) indexes: IndexBuffer,
}

impl ShapeTemplate {
    pub(crate) const VERTEX_COUNT: usize = POLYGON.len() + LINE_COLUMNS.len() * LINE_ROWS.len();

    pub(crate) fn new(res: &mut Resources<'_>) -> Self {
        let mut vertices: Vec<_> = POLYGON.map(|corner| Corner { corner }).into();
        for y in LINE_ROWS {
            vertices.extend(LINE_COLUMNS.map(|x| Corner { corner: [x, y] }));
        }
        let mut indexes = POLYGON_INDEXES.to_vec();
        let cols = LINE_COLUMNS.len() as u16;
        let rows = LINE_ROWS.len() as u16;
        let mut quad = |x, y, width, height| {
            let a = POLYGON.len() as u16 + y * cols + x;
            let b = a + height * cols;
            indexes.extend([a, a + width, b + width, a, b + width, b]);
        };
        quad(0, 0, cols - 1, rows - 1);
        for y in 0..rows - 1 {
            for x in 0..cols - 1 {
                quad(x, y, 1, 1);
            }
        }
        Self { vertices: res.vertices(&vertices), indexes: res.indexes(&indexes) }
    }

    pub(crate) fn ranges(bucket: &ShapeBucket) -> Vec<DrawRange> {
        let range = |first_index, index_count| DrawRange {
            first_index,
            index_count,
            base_vertex: 0,
            first_instance: 0,
            instance_count: bucket.instances.len() as u32,
        };
        match bucket.shape {
            Shape::Fill => vec![range(0, 3)],
            Shape::Boundary | Shape::Fold => vec![range(3, 24)],
            Shape::Line => {
                let first = POLYGON_INDEXES.len() as u32;
                let cells = (LINE_COLUMNS.len() - 1) * (LINE_ROWS.len() - 1);
                vec![range(first, 6), range(first + 6, 6 * cells as u32)]
            }
        }
    }
}

/// Owen's T for an endpoint at tangential distance t and perpendicular
/// distance h. Columns sample u = t / (h + t), so the shader needs no atan.
/// Rows cover h in [0, 4] standard deviations. T is in [0, 1/4]. Store it
/// in two channels so linear filtering preserves small differences between
/// the two endpoints of a short edge. An RG sample decodes as
/// (256 R + G) / 1028, since 4 × 65535 / 255 = 1028.
///
/// The table is 33 texels on a side, which the shaders' lookups assume.
/// Neighboring fragments look up texels rows apart, so a larger table
/// misses in small texture caches. Linear filtering between these texels
/// stays within 0.0032 of T.
pub(crate) fn integral_table() -> PremultipliedImage {
    const SIDE: usize = 33;
    const SUBSTEPS: usize = 8;
    const STEP: f64 = 1.0 / (SIDE - 1) as f64;
    let mut image = PremultipliedImage::new(Size::new(SIDE as u32, SIDE as u32));
    let angles: [f64; SIDE] = std::array::from_fn(|i| {
        let u = i as f64 * STEP;
        u.atan2(1.0 - u)
    });
    let intervals: [[(f64, f64); SUBSTEPS]; SIDE - 1] = std::array::from_fn(|i| {
        let (start, end) = (angles[i], angles[i + 1]);
        let width = (end - start) / SUBSTEPS as f64;
        std::array::from_fn(|k| {
            let scale = (start + (k as f64 + 0.5) * width).cos().recip();
            (width / TAU, -0.5 * scale * scale)
        })
    });
    for (row, pixels) in image.data.as_chunks_mut::<{ 4 * SIDE }>().0.iter_mut().enumerate() {
        let h = 4.0 * row as f64 * STEP;
        let mut mass = 0.0;
        pixels[..4].copy_from_slice(&[0, 0, 0, 255]);
        for (pixel, subintervals) in pixels[4..].as_chunks_mut::<4>().0.iter_mut().zip(&intervals) {
            for &(width, exponent) in subintervals {
                mass += (h * h * exponent).exp() * width;
            }
            let [hi, lo] = ((mass * 4.0 * 65535.0).round() as u16).to_be_bytes();
            *pixel = [hi, lo, 0, 255];
        }
    }
    image
}
