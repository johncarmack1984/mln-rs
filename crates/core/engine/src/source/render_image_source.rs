// An image source draws one image, stretched over the quad of its
// coordinates, in the tiles that the quad covers: its render tiles, one in
// each world copy it draws in, which all show its one image tile.

use std::sync::Arc;

use mln_gfx::gpu::{Gpu, GpuErrorKind, TextureFormat};
use mln_style::bitmap::PremultipliedImage;
use mln_style::crs::{WorldBox, WorldMapping};
use mln_style::geo::LatLng;
use mln_style::geometry::Point;
use mln_style::range::Range;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::{Source, constants};

use crate::camera::tile_coordinate::TileCoordinatePoint;
use crate::draw::context::Context;
use crate::draw::identity::SimpleIdentity;
use crate::draw::indexes::{IndexBuffer, Indexes};
use crate::draw::range::DrawRange;
use crate::draw::store::Texture;
use crate::draw::texture2d::texture_size;
use crate::draw::vertices::VertexBuffer;
use crate::image::ImageFrame;
use crate::layer::layer_drawing::MadeFrom;
use crate::log_target;
use crate::render::tile::{RenderTile, TileContent};
use crate::source::render_source::{RenderSourceBase, RenderTileParameters, UploadStatus};
use crate::source::video_texture::VideoTexture;
use crate::source::{ImageOf, SourceImage, SourcePixels};
use crate::tile::UnwrappedTileID;
use crate::tile::tile_range::TileRange;
use crate::tile_store::tile_cover::{TileCoverParameters, tile_cover};
use crate::tile_store::tile_parameters::TileParameters;

// The mapping from the unit square onto the image's corners: the perspective
// terms of the projective warp and how far it is blended towards the
// bilinear one, as the "auto" warp blends them, after Heckbert,
// "Fundamentals of Texture Mapping and Image Warping" (1989), 2.2.3 and A.2.
#[derive(Clone, Copy, Debug)]
struct ImageWarp {
    perspective_x: f64,
    perspective_y: f64,
    blend: f64,
}

impl Default for ImageWarp {
    fn default() -> Self {
        ImageWarp { perspective_x: 0.0, perspective_y: 0.0, blend: 1.0 }
    }
}

/// The cells across a side of the grid that draws a warp blended towards
/// the bilinear one.
const BLENDED_WARP_CELLS: u32 = 16;

/// The deepest zoom whose tiles a tile id can name: its columns and rows
/// count to 2^32.
const MAX_TILE_ZOOM: u8 = 32;

fn is_parallelogram(corners: &[Point<i16>; 4]) -> bool {
    let [top_left, top_right, bottom_right, bottom_left] = corners.map(|p| (i32::from(p.x), i32::from(p.y)));
    top_left.0 + bottom_right.0 == top_right.0 + bottom_left.0
        && top_left.1 + bottom_right.1 == top_right.1 + bottom_left.1
}

/// The corner of a concave quad of `corners` (top left, top right, bottom
/// right, bottom left) that points into it, by its index; `None` for a
/// quad that isn't concave.
fn concave_corner(corners: &[Point<i16>; 4]) -> Option<usize> {
    let point = |i: usize| (i64::from(corners[i % 4].x), i64::from(corners[i % 4].y));
    // Which way the outline turns at each corner: a concave quad turns
    // against the other three at one.
    let turns = [0, 1, 2, 3].map(|i| {
        let ((ax, ay), (bx, by), (cx, cy)) = (point(i + 3), point(i), point(i + 1));
        ((bx - ax) * (cy - by) - (by - ay) * (cx - bx)).signum()
    });
    (0..4).find(|&i| turns[i] != 0 && (0..4).all(|j| j == i || turns[j] == -turns[i]))
}

fn image_warp(corners: &[Point<i16>; 4]) -> ImageWarp {
    const PROJECTIVE_FORESHORTENING: f64 = 4.0;
    const BILINEAR_FORESHORTENING: f64 = 512.0;
    // A parallelogram is warped affinely either way.
    if is_parallelogram(corners) {
        return ImageWarp::default();
    }
    let [top_left, top_right, bottom_right, bottom_left] = *corners;
    let (tl_x, tl_y) = (i32::from(top_left.x), i32::from(top_left.y));
    let (tr_x, tr_y) = (i32::from(top_right.x), i32::from(top_right.y));
    let (br_x, br_y) = (i32::from(bottom_right.x), i32::from(bottom_right.y));
    let (bl_x, bl_y) = (i32::from(bottom_left.x), i32::from(bottom_left.y));
    let sum_x = f64::from(tl_x - tr_x + br_x - bl_x);
    let sum_y = f64::from(tl_y - tr_y + br_y - bl_y);
    let right_x = f64::from(tr_x - br_x);
    let right_y = f64::from(tr_y - br_y);
    let down_x = f64::from(bl_x - br_x);
    let down_y = f64::from(bl_y - br_y);
    let determinant = right_x * down_y - right_y * down_x;
    let perspective_x = (sum_x * down_y - down_x * sum_y) / determinant;
    let perspective_y = (right_x * sum_y - sum_x * right_y) / determinant;
    // The homogeneous denominator at the four corners, normalized to one at
    // the top left; its spread is the foreshortening, and it stays finite
    // and positive only while the quad is a perspective view of the image.
    let denominators = [1.0, 1.0 + perspective_x, 1.0 + perspective_x + perspective_y, 1.0 + perspective_y];
    // The first largest and smallest, which comparisons with a NaN keep.
    let mut largest = denominators[0];
    let mut smallest = denominators[0];
    for &denominator in &denominators[1..] {
        if largest < denominator {
            largest = denominator;
        }
        if denominator < smallest {
            smallest = denominator;
        }
    }
    let foreshortening = largest / smallest;
    let blend_term = (1.0 - PROJECTIVE_FORESHORTENING / foreshortening)
        / (1.0 - PROJECTIVE_FORESHORTENING / BILINEAR_FORESHORTENING);
    let blend = if 0.0 < blend_term { blend_term } else { 0.0 };
    if !foreshortening.is_finite() || foreshortening < 1.0 || foreshortening > BILINEAR_FORESHORTENING || blend >= 1.0 {
        return ImageWarp::default();
    }
    ImageWarp { perspective_x, perspective_y, blend }
}

/// Where the raster shader puts the unit square that a draw's vertices span
/// (0 to `EXTENT` on both axes), in its tile's units: onto the quad of four
/// corners, warped by an `ImageWarp`. The shader evaluates the warp per
/// vertex and interpolates the texture coordinates projectively, so a
/// projective warp draws exactly on two triangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageQuad {
    /// The top left corner's x and y, and the top right's.
    pub coords_top: [f32; 4],
    /// The bottom left corner's x and y, and the bottom right's.
    pub coords_bottom: [f32; 4],
    /// The warp's perspective terms and its blend towards the bilinear warp,
    /// then padding.
    pub warp: [f32; 4],
}

impl ImageQuad {
    /// The quad of a tile itself, which draws the vertices where they are.
    pub const TILE: ImageQuad = {
        let extent = constants::EXTENT as f32;
        ImageQuad {
            coords_top: [0.0, 0.0, extent, 0.0],
            coords_bottom: [0.0, extent, extent, extent],
            warp: [0.0, 0.0, 1.0, 0.0],
        }
    };

    fn new(corners: &[Point<i16>; 4], warp: &ImageWarp) -> ImageQuad {
        let [top_left, top_right, bottom_right, bottom_left] = corners.map(|p| [f32::from(p.x), f32::from(p.y)]);
        ImageQuad {
            coords_top: [top_left[0], top_left[1], top_right[0], top_right[1]],
            coords_bottom: [bottom_left[0], bottom_left[1], bottom_right[0], bottom_right[1]],
            warp: [warp.perspective_x as f32, warp.perspective_y as f32, warp.blend as f32, 0.0],
        }
    }
}

fn to_vertex_coordinate(value: f64) -> i16 {
    mln_style::math::clamp_f64(value.round(), f64::from(i16::MIN), f64::from(i16::MAX)) as i16
}

// The unit square as a grid of `cells` x `cells`, textured edge to edge,
// which the raster shader puts on the image's quad, each cell split along
// its diagonal from the top right, or from the top left if `from_top_left`.
fn build_image_mesh(tile: &mut ImageTile, cells: u32, from_top_left: bool) {
    let rows = cells + 1;
    let extent = constants::EXTENT as u32;
    let mut vertices = Vec::with_capacity((rows * rows) as usize);
    for j in 0..rows {
        for i in 0..rows {
            let (x, y) = ((i * extent / cells) as u16, (j * extent / cells) as u16);
            vertices.push(RasterLayoutVertex::new(Point::new(x as i16, y as i16), Point::new(x, y)));
        }
    }
    let mut indices: Vec<u16> = Vec::with_capacity((cells * cells * 6) as usize);
    for j in 0..cells {
        for i in 0..cells {
            let top_left = (j * rows + i) as u16;
            let top_right = top_left.wrapping_add(1);
            let bottom_left = top_left.wrapping_add(rows as u16);
            let bottom_right = bottom_left.wrapping_add(1);
            if from_top_left {
                indices.extend_from_slice(&[top_left, top_right, bottom_right]);
                indices.extend_from_slice(&[top_left, bottom_right, bottom_left]);
            } else {
                indices.extend_from_slice(&[top_left, top_right, bottom_left]);
                indices.extend_from_slice(&[top_right, bottom_left, bottom_right]);
            }
        }
    }
    tile.set_mesh(vertices, indices);
}

/// A vertex of an image source's mesh: its position in tile units (`a1`,
/// the attribute `pos`), and where it samples the image (`a2`,
/// `texture_pos`), in the same units over the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct RasterLayoutVertex {
    pub a1: [i16; 2],
    pub a2: [u16; 2],
}

crate::vertex_attributes!(RasterLayoutVertex { a1 => "pos": Short2, a2 => "texture_pos": Short2 });

impl RasterLayoutVertex {
    /// The vertex at `p` that samples the image at `t`.
    #[must_use]
    pub fn new(p: Point<i16>, t: Point<u16>) -> RasterLayoutVertex {
        RasterLayoutVertex { a1: [p.x, p.y], a2: [t.x, t.y] }
    }
}

/// An image source's mesh in the context's stores, which the raster layers
/// that draw the source share: triangles over [`RasterLayoutVertex`]es.
pub struct ImageMesh {
    pub vertices: VertexBuffer,
    pub indexes: IndexBuffer,
    /// The draw call that draws the triangles.
    pub range: DrawRange,
}

/// Where an image tile's mesh is.
enum Mesh {
    /// It has none yet.
    None,
    /// Its vertices and indices, until their upload moves them.
    Data { vertices: Vec<RasterLayoutVertex>, indices: Vec<u16> },
    /// In the context's stores.
    Stored(ImageMesh),
}

/// What an image source shows in each of its tiles: its image (or shared GPU
/// texture when driven by dynamic frames), and the mesh of the unit square
/// that the image's quad puts in the tile. The raster layers that draw the
/// source share them.
pub struct ImageTile {
    id: SimpleIdentity,
    static_image: Option<Arc<PremultipliedImage>>,
    dynamic_texture: Option<Texture>,
    mesh: Mesh,
    /// Counts the changes of the mesh, after which the layers build their
    /// draws of the image again.
    generation: u64,
    /// The box of the quad's corners, in the tile units of the source's
    /// tiles' canonical tile: min x, min y, max x, max y.
    pub(crate) bounds: [i32; 4],
    /// Where the mesh's vertices draw, in the same units.
    pub(crate) quad: ImageQuad,
}

impl ImageTile {
    /// The tile of a static `image`, which it shares, without a mesh.
    #[must_use]
    fn new(image: Arc<PremultipliedImage>) -> Self {
        ImageTile {
            id: SimpleIdentity::new(),
            static_image: Some(image),
            dynamic_texture: None,
            mesh: Mesh::None,
            generation: 0,
            bounds: [0; 4],
            quad: ImageQuad::TILE,
        }
    }

    /// A dynamic tile whose standalone GPU texture is uploaded in place from
    /// [`RenderImageSource::frame`].
    #[must_use]
    fn new_dynamic() -> Self {
        ImageTile {
            id: SimpleIdentity::new(),
            static_image: None,
            dynamic_texture: None,
            mesh: Mesh::None,
            generation: 0,
            bounds: [0; 4],
            quad: ImageQuad::TILE,
        }
    }

    /// The tile's static CPU pixels, if it isn't dynamic.
    #[must_use]
    pub(crate) fn static_image(&self) -> Option<&Arc<PremultipliedImage>> {
        self.static_image.as_ref()
    }

    /// The shared GPU texture for a dynamic image source tile, once uploaded.
    #[must_use]
    pub(crate) fn dynamic_texture(&self) -> Option<&Texture> {
        self.dynamic_texture.as_ref()
    }

    /// Whether this tile is backed by dynamic frames rather than static pixels.
    #[must_use]
    fn is_dynamic(&self) -> bool {
        self.static_image.is_none()
    }

    /// The tile's identity, by which the layers keep the image's texture.
    #[must_use]
    pub(crate) fn id(&self) -> SimpleIdentity {
        self.id
    }

    /// What a layer's value of the tile is made from: its identity, with
    /// the number of times its mesh changed.
    #[must_use]
    pub(crate) fn stamp(&self) -> MadeFrom {
        (self.id, [self.generation, 0])
    }

    /// Whether the tile has a mesh.
    #[must_use]
    fn has_mesh(&self) -> bool {
        !matches!(self.mesh, Mesh::None)
    }

    /// Makes the mesh the triangles of `indices` over `vertices`.
    fn set_mesh(&mut self, vertices: Vec<RasterLayoutVertex>, indices: Vec<u16>) {
        self.mesh = Mesh::Data { vertices, indices };
        self.generation += 1;
    }

    /// The mesh in the context's stores, once its upload moved it.
    #[must_use]
    pub fn mesh(&self) -> Option<&ImageMesh> {
        match &self.mesh {
            Mesh::Stored(quads) => Some(quads),
            Mesh::Data { vertices, .. } => {
                debug_assert!(vertices.is_empty(), "an image source's mesh drawn before its upload");
                None
            }
            Mesh::None => None,
        }
    }

    /// Moves the mesh into `context`'s stores.
    fn upload_mesh(&mut self, context: &mut Context) {
        self.mesh = match std::mem::replace(&mut self.mesh, Mesh::None) {
            Mesh::Data { vertices, indices } if !vertices.is_empty() => {
                let range = DrawRange::indexes(indices.len());
                let vertices = context.add_vertices(vertices);
                Mesh::Stored(ImageMesh { vertices, indexes: context.add_indexes(Indexes::new(indices)), range })
            }
            mesh => mesh,
        };
    }

    /// Uploads `frame` into this dynamic tile's standalone GPU texture in
    /// place. Returns `true` when a transient GPU failure should be retried on
    /// the next frame.
    fn upload_frame(&mut self, gpu: &mut dyn Gpu, context: &mut Context, frame: &ImageFrame) -> bool {
        let size = texture_size(frame.size());
        if size.width.max(size.height) > context.caps().max_texture_size {
            context.fail("Dynamic image source frame exceeds max texture size".to_owned());
            return false;
        }
        let tex = self.dynamic_texture.get_or_insert_with(|| {
            // Advance the tile stamp when its texture first becomes available
            // so raster draw retention rebuilds any cached empty tile value.
            self.generation += 1;
            context.add_texture_with(|t| {
                t.set_size(size);
                t.set_format(TextureFormat::Rgba8Unorm);
            })
        });
        if let Err(error) = context.upload_image_frame(gpu, tex, frame) {
            context.fail(format!("Updating a dynamic image source failed: {error}"));
            return !matches!(error.kind(), GpuErrorKind::Invalid(_) | GpuErrorKind::Unsupported(_));
        }
        false
    }

    /// Uploads a video source's newest frame into this dynamic tile's
    /// standalone GPU texture.
    fn upload_video(&mut self, gpu: &mut dyn Gpu, context: &mut Context, video: &mut VideoTexture) -> UploadStatus {
        let status = video.upload(gpu, context, &mut self.dynamic_texture);
        if matches!(status, UploadStatus::Updated { rebound: true }) {
            self.generation += 1;
        }
        status
    }
}

/// Geometry derived from an image source's coordinates and the map's world
/// mapping, cached until either changes.
struct CachedImageGeometry {
    world: WorldMapping,
    coordinates: [LatLng; 4],
    /// Projected corners and bounds, or `None` when a corner is non-finite in
    /// `world`.
    projected: Option<ProjectedQuad>,
}

enum QuadResolution {
    Pending,
    Empty,
    Resolved(ResolvedQuad),
}

struct ProjectedQuad {
    tile_coordinates: [TileCoordinatePoint; 4],
    sw_point: TileCoordinatePoint,
    ne_point: TileCoordinatePoint,
    d_max: f64,
    zoom: u8,
    /// Tile cover and quad geometry, populated once the quad is large enough to
    /// draw. `Empty` caches an empty cover (outside latitude range or world square).
    resolved: QuadResolution,
}

struct ResolvedQuad {
    anchor_tile: UnwrappedTileID,
    tile_cover_ids: Vec<UnwrappedTileID>,
    geom_coords: [Point<i16>; 4],
    image_quad: ImageQuad,
    bounds: [i32; 4],
    /// Whether a non-globe view needs a subdivided grid (blended warp on a
    /// convex non-parallelogram quad).
    blended_grid: bool,
    /// Whether the mesh's cell diagonals split from top-left to bottom-right
    /// (for a quad concave at corner 0 or 2).
    split_from_top_left: bool,
}

impl CachedImageGeometry {
    fn project(world: &WorldMapping, coordinates: [LatLng; 4]) -> Self {
        let tile_coordinates: [TileCoordinatePoint; 4] = coordinates.map(|lat_lng| world.world_from_lat_lng(&lat_lng));
        let mut ne_point: TileCoordinatePoint = Point::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut sw_point: TileCoordinatePoint = Point::new(f64::INFINITY, f64::INFINITY);
        for point in &tile_coordinates {
            // A corner that a registered projection has no place for leaves the
            // image nowhere to draw.
            if !point.x.is_finite() || !point.y.is_finite() {
                return CachedImageGeometry { world: world.clone(), coordinates, projected: None };
            }
            sw_point.x = sw_point.x.min(point.x);
            ne_point.x = ne_point.x.max(point.x);
            sw_point.y = sw_point.y.min(point.y);
            ne_point.y = ne_point.y.max(point.y);
        }

        // Calculate the optimum zoom level to determine the tile ids to use
        // for transforms: the deepest whose tiles are no smaller than the
        // quad, as deep as a tile id goes.
        let dx = ne_point.x - sw_point.x;
        let dy = ne_point.y - sw_point.y;
        let d_max = dx.max(dy);
        let zoom = (-d_max.log2()).floor().clamp(0.0, f64::from(MAX_TILE_ZOOM)) as u8;

        CachedImageGeometry {
            world: world.clone(),
            coordinates,
            projected: Some(ProjectedQuad {
                tile_coordinates,
                sw_point,
                ne_point,
                d_max,
                zoom,
                resolved: QuadResolution::Pending,
            }),
        }
    }
}

impl ProjectedQuad {
    fn resolve(&mut self, world: &WorldMapping, coordinates: &[LatLng; 4]) -> Option<&ResolvedQuad> {
        if matches!(self.resolved, QuadResolution::Pending) {
            let resolved = (|| {
                let [lat_min, lat_max] = world.latitude_range();
                let outside_lat_range = coordinates.iter().all(|c| c.latitude() > lat_max)
                    || coordinates.iter().all(|c| c.latitude() < lat_min);
                let tile_cover_ids = if outside_lat_range {
                    Vec::new()
                } else {
                    TileRange::unwrapped_for_world_box(
                        world,
                        &WorldBox { min: self.sw_point, max: self.ne_point },
                        self.zoom,
                    )
                };
                // The cover is empty, for example, when the image lies wholly outside
                // the latitudes a Web Mercator map can show (beyond about ±85.05°), or
                // outside a registered projection's world square.
                let &anchor_tile = tile_cover_ids.first()?;

                // The corners in the units of the cover's first tile, rounded to the
                // nearest unit, so that an edge falls on the pixels the render tests'
                // expected images draw it on.
                let scale = 2.0f64.powi(i32::from(anchor_tile.canonical.z));
                let extent = f64::from(constants::EXTENT);
                let geom_coords = self.tile_coordinates.map(|point| {
                    let x = point.x * scale - f64::from(anchor_tile.canonical.x) - f64::from(anchor_tile.wrap) * scale;
                    let y = point.y * scale - f64::from(anchor_tile.canonical.y);
                    Point::new(to_vertex_coordinate(x * extent), to_vertex_coordinate(y * extent))
                });

                let warp = image_warp(&geom_coords);
                let concave = concave_corner(&geom_coords);
                let image_quad = ImageQuad::new(&geom_coords, &warp);
                let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
                for corner in &geom_coords {
                    let (x, y) = (i32::from(corner.x), i32::from(corner.y));
                    bounds = [bounds[0].min(x), bounds[1].min(y), bounds[2].max(x), bounds[3].max(y)];
                }

                Some(ResolvedQuad {
                    anchor_tile,
                    tile_cover_ids,
                    geom_coords,
                    image_quad,
                    bounds,
                    blended_grid: warp.blend > 0.0 && !is_parallelogram(&geom_coords) && concave.is_none(),
                    split_from_top_left: matches!(concave, Some(0 | 2)),
                })
            })();
            self.resolved = match resolved {
                Some(quad) => QuadResolution::Resolved(quad),
                None => QuadResolution::Empty,
            };
        }
        match &self.resolved {
            QuadResolution::Resolved(quad) => Some(quad),
            QuadResolution::Pending | QuadResolution::Empty => None,
        }
    }
}

pub(crate) struct RenderImageSource {
    pub(crate) base: RenderSourceBase,
    /// Reads the image from each version of the source.
    image_of: ImageOf,
    /// Cached result of `image_of(&base.style_source)`, updated only when
    /// `base.style_source` changes.
    source_image: Option<SourceImage>,
    /// Latest dynamic frame published for this source without reloading it.
    frame: Option<Arc<ImageFrame>>,
    /// Whether `frame` needs uploading into `tile`'s standalone GPU texture.
    frame_dirty: bool,
    /// Stream uploader for a video source feeding `tile`'s standalone GPU texture.
    video: Option<Box<VideoTexture>>,
    /// Projection- and coordinate-dependent quad geometry, cached until either
    /// changes.
    cached_geometry: Option<Box<CachedImageGeometry>>,
    tile: Option<Box<ImageTile>>,
    /// The tile the image draws in, in each world copy it draws in: one
    /// canonical tile under different wraps.
    tile_ids: Vec<UnwrappedTileID>,
    /// The tiles of `tile_ids` that the frame draws, and their order.
    render_tiles: Vec<RenderTile>,
    order: Vec<usize>,
    mesh_corners: [Point<i16>; 4],
    mesh_cells: u32,
}

impl RenderImageSource {
    #[must_use]
    pub(crate) fn new(style_source: Source, image_of: ImageOf) -> Self {
        let source_image = image_of(&style_source);
        RenderImageSource {
            base: RenderSourceBase::new(style_source),
            image_of,
            source_image,
            frame: None,
            frame_dirty: false,
            video: None,
            cached_geometry: None,
            tile: None,
            tile_ids: Vec::new(),
            render_tiles: Vec::new(),
            order: Vec::new(),
            mesh_corners: [Point::new(0, 0); 4],
            mesh_cells: 0,
        }
    }

    /// Updates the dynamic frame bound to this source. Returns whether the
    /// frame changed, so terrain drapes can redraw.
    pub(crate) fn set_frame(&mut self, frame: Option<&Arc<ImageFrame>>) -> bool {
        let same = match (&self.frame, frame) {
            (None, None) => true,
            (Some(old), Some(new)) => Arc::ptr_eq(old, new),
            _ => false,
        };
        if same {
            return false;
        }
        self.frame = frame.cloned();
        self.frame_dirty = self.frame.is_some();
        if self.frame.is_none() && self.video.is_none() && self.tile.as_ref().is_some_and(|tile| tile.is_dynamic()) {
            self.tile = None;
        }
        true
    }

    /// Drops any GPU-backed dynamic frame and resets video upload state on
    /// context loss.
    pub(crate) fn clear_gpu_frames(&mut self) {
        if self.frame.as_ref().is_some_and(|frame| frame.is_gpu()) {
            self.frame = None;
            self.frame_dirty = false;
            if self.tile.as_ref().is_some_and(|tile| tile.is_dynamic()) {
                self.tile = None;
            }
        }
        if let Some(video) = &mut self.video {
            video.reset();
            if self.tile.as_ref().is_some_and(|tile| tile.is_dynamic()) {
                self.tile = None;
            }
        }
    }

    /// Whether the source's image has arrived. A source without an image
    /// (one made without a url) has nothing to load, so a still render of it
    /// finishes.
    fn loaded(&self) -> bool {
        match self.source_image.as_ref().and_then(|image| image.image.as_ref()) {
            Some(SourcePixels::Stream(frames)) => frames.is_settled(),
            Some(SourcePixels::Still(_)) => self.tile.is_some() || self.frame.is_some(),
            None => true,
        }
    }

    // A source that draws nowhere holds no frame back: the style tracks
    // the load of its image.
    pub(crate) fn is_loaded(&self) -> bool {
        !self.base.enabled || self.loaded()
    }

    pub(crate) fn update(&mut self, style_source: Source, needs_rendering: bool, parameters: &TileParameters<'_>) {
        if !Source::ptr_eq(&self.base.style_source, &style_source) {
            self.source_image = (self.image_of)(&style_source);
            self.base.style_source = style_source;
        }
        self.base.enabled = needs_rendering;
        if !needs_rendering {
            return;
        }

        let Some(source_image) = &self.source_image else {
            self.base.enabled = false;
            return;
        };
        let coords = source_image.coordinates;
        let stream = match source_image.image.as_ref() {
            Some(SourcePixels::Stream(frames)) => Some(Arc::clone(frames)),
            _ => None,
        };
        let static_image = match source_image.image.as_ref() {
            // Pixels that don't fill the image fail their upload, which reports it.
            Some(SourcePixels::Still(image)) if !image.size.is_empty() && !image.data.is_empty() => {
                Some(Arc::clone(image))
            }
            _ => None,
        };
        if stream.is_none() && self.frame.is_none() && static_image.is_none() {
            self.video = None;
            self.tile = None;
            self.base.enabled = false;
            return;
        }

        let view = parameters.view;
        let world = view.world();
        let cache_hit =
            self.cached_geometry.as_ref().is_some_and(|cached| cached.world == *world && cached.coordinates == coords);
        if !cache_hit {
            self.cached_geometry = Some(Box::new(CachedImageGeometry::project(world, coords)));
        }
        let Some(projected) = self.cached_geometry.as_mut().and_then(|cached| cached.projected.as_mut()) else {
            self.base.enabled = false;
            return;
        };

        // Only enable if the long side of the image is > 2 pixels. Resulting
        // in a display of at least 2 x 1 px image
        self.base.enabled = projected.d_max * 2.0f64.powf(view.zoom()) * constants::TILE_SIZE_D > 2.0;
        if !self.base.enabled {
            return;
        }

        let zoom = projected.zoom;
        let Some(quad) = projected.resolve(world, &coords) else {
            self.base.enabled = false;
            return;
        };
        let anchor_tile = quad.anchor_tile;
        self.tile_ids.clear();

        // A wrap does not move a tile on the globe, so the image draws once
        // there, in the world copy the cover chose.
        let globe = view.is_globe();
        // The image draws in each world copy whose quad overlaps the view's
        // tiles: while terrain draws, the terrain's, raised ground's too, as
        // every source covers the view then.
        let ideal_tiles = match parameters.terrain {
            Some(terrain) => terrain.tiles.iter().map(|tile| tile.id).collect(),
            None => tile_cover(
                &TileCoverParameters {
                    view,
                    zoom_tolerance: parameters.tile_lod_zoom_tolerance,
                    requested_zoom: None,
                    round_zoom: false,
                    max_content_elevation: 0.0,
                    // The image ends at its quad's edges.
                    content_overflows: false,
                },
                view.integer_zoom(),
                Range::new(0u8, zoom),
                None,
            ),
        };
        for tile in &ideal_tiles {
            for covering_tile in &quad.tile_cover_ids {
                if covering_tile.canonical == tile.canonical
                    || covering_tile.canonical.is_child_of(&tile.canonical)
                    || tile.canonical.is_child_of(&covering_tile.canonical)
                {
                    // The copy that puts this covering tile on the view's
                    // tile: where the quad crosses the antimeridian, the
                    // covering tile may lie in the world next to the
                    // first's, and one view tile may see two copies. A
                    // copy too many worlds from the first has no tile id.
                    let wrap = i32::from(tile.wrap) - i32::from(covering_tile.wrap) + i32::from(anchor_tile.wrap);
                    let Ok(wrap) = i16::try_from(wrap) else {
                        continue;
                    };
                    let wrapped_tile_id = UnwrappedTileID::with_wrap(wrap, anchor_tile.canonical);
                    if globe {
                        self.tile_ids.push(wrapped_tile_id);
                        break;
                    }
                    if !self.tile_ids.contains(&wrapped_tile_id) {
                        self.tile_ids.push(wrapped_tile_id);
                    }
                }
            }
            if globe && !self.tile_ids.is_empty() {
                break;
            }
        }

        self.base.enabled = !self.tile_ids.is_empty();
        if !self.base.enabled {
            return;
        }

        // A dynamic frame or video stream keeps one tile identity, mesh, and
        // standalone GPU texture across frame updates. A changed stream or
        // static image gets a new tile whose id tells the layers to rebind.
        let tile = if let Some(frames) = stream {
            let same_stream = self.video.as_ref().is_some_and(|video| video.is_same_stream(&frames));
            if same_stream {
                match &mut self.tile {
                    Some(tile) if tile.is_dynamic() => tile,
                    slot => slot.insert(Box::new(ImageTile::new_dynamic())),
                }
            } else {
                self.video = Some(Box::new(VideoTexture::new(frames)));
                self.tile.insert(Box::new(ImageTile::new_dynamic()))
            }
        } else if self.frame.is_some() {
            self.video = None;
            match &mut self.tile {
                Some(tile) if tile.is_dynamic() => tile,
                slot => {
                    self.frame_dirty = true;
                    slot.insert(Box::new(ImageTile::new_dynamic()))
                }
            }
        } else if let Some(image) = static_image {
            self.video = None;
            match &mut self.tile {
                Some(tile) if tile.static_image().is_some_and(|existing| Arc::ptr_eq(existing, &image)) => tile,
                slot => slot.insert(Box::new(ImageTile::new(image))),
            }
        } else {
            self.video = None;
            self.base.enabled = false;
            return;
        };

        // The globe bends the quad over the sphere with the tile mesh
        // granularity of its tile. Two triangles draw a parallelogram's
        // affine warp and a projective warp exactly; one blended towards the
        // bilinear warp is neither, and would bend along their diagonal, so
        // it draws on a grid. A concave quad's bilinear warp folds over
        // itself, out of the quad: it draws on two triangles split along the
        // diagonal inside it.
        let cells = if globe {
            SubdivisionGranularitySetting::globe().tile.granularity_for_zoom_level(anchor_tile.canonical.z)
        } else if quad.blended_grid {
            BLENDED_WARP_CELLS
        } else {
            1
        };
        if !tile.has_mesh() || quad.geom_coords != self.mesh_corners || cells != self.mesh_cells {
            build_image_mesh(tile, cells, quad.split_from_top_left);
            tile.quad = quad.image_quad;
            tile.bounds = quad.bounds;
            self.mesh_corners = quad.geom_coords;
            self.mesh_cells = cells;
        }
    }

    /// Makes a render tile of each tile the image draws in, once it has
    /// arrived. An image shrunk out of sight or out of view draws in none.
    pub(crate) fn update_render_tiles(&mut self, parameters: &RenderTileParameters<'_>) {
        self.render_tiles.clear();
        self.order.clear();
        // A playing video source can keep drawing its last frame while the
        // player replaces a frame the backend refused.
        if !self.base.enabled || self.tile.is_none() {
            return;
        }
        for (index, id) in self.tile_ids.iter().enumerate() {
            let mut tile = RenderTile::of_tile_id(*id, id.overscale_to(id.canonical.z), false);
            tile.set_projection(parameters.transform);
            self.render_tiles.push(tile);
            self.order.push(index);
        }
    }

    /// A disabled source's tile ids and corners may be of other
    /// coordinates: it draws in no tile.
    pub(crate) fn release_render_data(&mut self) {
        self.render_tiles.clear();
        self.order.clear();
    }

    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) -> UploadStatus {
        let Some(tile) = &mut self.tile else {
            return UploadStatus::Unchanged;
        };
        tile.upload_mesh(context);
        if let Some(video) = &mut self.video {
            return tile.upload_video(gpu, context, video);
        }
        if self.frame_dirty
            && tile.is_dynamic()
            && let Some(frame) = &self.frame
        {
            self.frame_dirty = tile.upload_frame(gpu, context, frame);
        }
        UploadStatus::Unchanged
    }

    pub(crate) fn render_tiles(&self) -> &[RenderTile] {
        &self.render_tiles
    }

    /// The tiles in the order they cover the image, for every order: they
    /// are copies of one tile.
    pub(crate) fn tile_order(&self) -> &[usize] {
        &self.order
    }

    pub(crate) fn tile_contents<'a>(&'a self, contents: &mut Vec<Option<TileContent<'a>>>) {
        let tile = self.tile.as_deref().map(TileContent::Image);
        contents.extend(self.render_tiles.iter().map(|_| tile));
    }

    pub(crate) fn dump_debug_logs(&self) {
        tracing::info!(
            target: log_target::GENERAL,
            source_id = self.base.style_source.id(),
            loaded = self.loaded(),
            "image source debug state",
        );
    }
}
