//! The ground a frame drew, as the map's camera reads it.

use std::cell::Cell;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{DVec2, DVec3, Vec2};
use mln_style::bitmap::PremultipliedImage;
use mln_style::crs::WorldMapping;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::hash::HashMap;
use mln_style::sort;
use mln_style::tile_id::CanonicalTileID;

use crate::camera::{Elevation, TileProjector, VerticalPerspectiveProjection, View};
use crate::geo::ScreenCoordinate;
use crate::render::terrain::cover::{TerrainCover, dem_contents, place_in, world_copy};
use crate::tile::dem::{self, DemCoords, DemUnpack};
use crate::tile::{DataTileID, OverscaledTileID, UnwrappedTileID};
use crate::tile_store::dem::DemContents;
use crate::tile_store::source_tiles::SourceTiles;

/// The DEM a terrain tile drew with.
struct DrawnDem {
    /// The DEM tile it read.
    id: DataTileID,
    /// The DEM tile's bordered image, `dim + 4` texels a side.
    image: Arc<PremultipliedImage>,
    /// Monotonic identity of `image`'s contents.
    image_id: u64,
    dim: u32,
    coords: DemCoords,
    /// The lowest and highest heights of the DEM tile's own pixels, in
    /// meters, not exaggerated.
    min: f32,
    max: f32,
}

/// Identity of one drawn terrain tile's DEM binding in [`TileGroundStamp`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct DrawnTileStamp {
    tile: OverscaledTileID,
    dem: Option<(DataTileID, DemCoords, u64)>,
}

/// Effective ground surface in one cell of a normalized [`TileGroundStamp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CellSurface {
    Uncovered,
    Flat,
    Dem(DataTileID, u64),
}

/// Minimal tensor-product partition of the queried world box into
/// [`CellSurface`] regions. Two terrain covers produce the same `SurfaceGrid`
/// if and only if they define the same effective surface at every point in the
/// box, making stamps invariant to terrain mesh LOD splits/merges even across
/// DEM seams and partially covered frustum edges.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SurfaceGrid {
    xs: Vec<u64>,
    ys: Vec<u64>,
    cells: Vec<CellSurface>,
}

/// Fallback stamp payload for full-globe antimeridian wrap, non-canonical DEM
/// coordinate bindings, or grids above the subdivision cap.
#[derive(Clone, Debug, PartialEq)]
struct DrawnStamp {
    tiles: Vec<DrawnTileStamp>,
    clearance: Vec<(CanonicalTileID, u64)>,
}

/// How [`TileGroundStamp`] identifies the ground surface over a tile's point
/// bounds.
#[derive(Clone, Debug, PartialEq)]
enum StampCoverage {
    /// Entire queried box resolves to one effective surface (the common case,
    /// kept inline without heap allocation).
    Uniform { x0_bits: u64, y0_bits: u64, cell: CellSurface },
    /// Multi-cell canonical grid of effective DEM/flat/uncovered surfaces over
    /// the queried box.
    Grid(Box<SurfaceGrid>),
    /// Full-globe antimeridian wrap, non-canonical DEM coordinate bindings, or
    /// grids above the subdivision cap.
    Drawn(Box<DrawnStamp>),
}

struct MatchedTile {
    idx: usize,
    z: u8,
    dx0: f64,
    dy0: f64,
    dx1: f64,
    dy1: f64,
}

struct SurfaceGridWork {
    rects: Vec<MatchedTile>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    grid: Vec<CellSurface>,
    kept_cols: Vec<usize>,
    kept_rows: Vec<usize>,
}

struct ElevationScratch {
    matched: Vec<usize>,
    grid_work: SurfaceGridWork,
}

impl ElevationScratch {
    const fn new() -> Self {
        ElevationScratch {
            matched: Vec::new(),
            grid_work: SurfaceGridWork {
                rects: Vec::new(),
                xs: Vec::new(),
                ys: Vec::new(),
                grid: Vec::new(),
                kept_cols: Vec::new(),
                kept_rows: Vec::new(),
            },
        }
    }
}

impl Default for ElevationScratch {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    static ELEVATION_SCRATCH: Cell<ElevationScratch> = const { Cell::new(ElevationScratch::new()) };
}

fn with_elevation_scratch<R>(f: impl FnOnce(&mut ElevationScratch) -> R) -> R {
    ELEVATION_SCRATCH.with(|cell| {
        let mut scratch = cell.take();
        let result = f(&mut scratch);
        cell.set(scratch);
        result
    })
}

/// Identity of the subset of a [`TerrainElevation`] surface that overlaps one
/// tile's sampled points, so adding or dropping distant terrain tiles does not
/// invalidate unaffected tiles' cached ground heights.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TileGroundStamp {
    unpack: DemUnpack,
    exaggeration_bits: u32,
    valid_y_bits: (u64, u64),
    full_globe: bool,
    coverage: StampCoverage,
}

/// A terrain tile as a frame drew it.
struct DrawnTile {
    id: OverscaledTileID,
    dem: Option<DrawnDem>,
    /// A resolved flat read rules out coarser clearance DEMs. A tile
    /// still waiting for data has no such observation.
    flat_at: Option<u8>,
    /// Whether the frame drew it: all but the tile under the center that
    /// the cover keeps undrawn ([`TerrainCover::center`]).
    drawn: bool,
}

/// The terrain's tiles as a frame drew them, with the DEM data each read,
/// sampled by the height rule the shaders follow, and the finest DEM data
/// loaded, which the map's camera stands on and keeps its eye above, the
/// same whichever camera drew the frame. It shares the DEM tiles' images, which
/// don't change once shared.
///
/// Outside the engine it is a read-only height lookup: through
/// [`Elevation`], or under a tile's points ([`TileGround`]).
pub struct TerrainElevation {
    /// Unique identifier for this immutable terrain surface, used by placement
    /// caches to detect ground changes without holding an extra `Arc`.
    id: u64,
    /// Nearest the center first, then the tile under the center when none
    /// drew there ([`TerrainCover::center`]).
    tiles: Vec<DrawnTile>,
    /// The zoom levels of the drawn tiles, finest first.
    zooms: Vec<u8>,
    /// Where each drawn tile is in `tiles`, the first of its world copies,
    /// which all read the same DEM.
    index: HashMap<CanonicalTileID, usize>,
    /// Where each drawn tile is in `tiles`, by its world copy.
    copies: HashMap<UnwrappedTileID, usize>,
    /// Bounds standing samples, including the borders and clearance DEMs.
    pub(super) height_limit: f32,
    /// [`Elevation::range`]'s.
    range: Option<(f64, f64)>,
    unpack: DemUnpack,
    exaggeration: f32,
    /// How the map's lng/lat maps to the world square the tiles are in.
    world: WorldMapping,
    /// Whether the terrain cover is on the full globe (`projection_transition >= 1`),
    /// where every drawn tile has wrap 0 and every world copy maps onto the same
    /// sphere.
    full_globe: bool,
    /// The DEM tiles with data that the terrain's source held when this
    /// ground was made, drawn or not, by their id (with image, dim, and
    /// monotonic `image_id`), and their zoom levels, finest first.
    clearance: HashMap<CanonicalTileID, (Arc<PremultipliedImage>, u32, u64)>,
    clearance_zooms: Vec<u8>,
}

impl fmt::Debug for TerrainElevation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[derive(Debug)]
        #[expect(dead_code, reason = "fields exist for derived Debug formatting")]
        struct TerrainElevation {
            tiles: usize,
            unpack: DemUnpack,
            exaggeration: f32,
        }
        fmt::Debug::fmt(
            &TerrainElevation { tiles: self.tiles.len(), unpack: self.unpack, exaggeration: self.exaggeration },
            f,
        )
    }
}

fn tile_elevation_range(tile: &DrawnTile, exaggeration: f32) -> (f64, f64) {
    tile.dem.as_ref().map_or((0.0, 0.0), |dem| {
        let (min, max) = (f64::from(dem.min * exaggeration), f64::from(dem.max * exaggeration));
        (min.min(max), min.max(max))
    })
}

fn drawn_tile_overlap_uv(
    id: OverscaledTileID,
    full_globe: bool,
    qx0: f64,
    qy0: f64,
    qx1: f64,
    qy1: f64,
) -> Option<(f64, f64, f64, f64)> {
    let dtiles = (1u64 << id.canonical.z) as f64;
    let dx0 = f64::from(id.wrap) + f64::from(id.canonical.x) / dtiles;
    let dx1 = f64::from(id.wrap) + (f64::from(id.canonical.x) + 1.0) / dtiles;
    let dy0 = f64::from(id.canonical.y) / dtiles;
    let dy1 = (f64::from(id.canonical.y) + 1.0) / dtiles;
    if dy0 > qy1 || dy1 < qy0 {
        return None;
    }
    let (ix0, ix1) = if full_globe {
        if qx1 - qx0 >= 1.0 {
            (dx0, dx1)
        } else {
            let c0 = qx0.floor();
            let c1 = qx1.floor();
            let o0 = (dx0 + c0 <= qx1 && dx1 + c0 >= qx0).then(|| ((dx0 + c0).max(qx0) - c0, (dx1 + c0).min(qx1) - c0));
            let o1 = (c1 != c0 && dx0 + c1 <= qx1 && dx1 + c1 >= qx0)
                .then(|| ((dx0 + c1).max(qx0) - c1, (dx1 + c1).min(qx1) - c1));
            match (o0, o1) {
                (Some((a0, a1)), Some((b0, b1))) => (a0.min(b0), a1.max(b1)),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => return None,
            }
        }
    } else if dx0 <= qx1 && dx1 >= qx0 {
        (dx0.max(qx0), dx1.min(qx1))
    } else {
        return None;
    };
    let span = dx1 - dx0;
    let u0 = ((ix0 - dx0) / span).clamp(0.0, 1.0);
    let u1 = ((ix1 - dx0) / span).clamp(0.0, 1.0);
    let v0 = ((dy0.max(qy0) - dy0) / span).clamp(0.0, 1.0);
    let v1 = ((dy1.min(qy1) - dy0) / span).clamp(0.0, 1.0);
    Some((u0, v0, u1, v1))
}

fn drawn_tile_overlaps_box(id: OverscaledTileID, full_globe: bool, qx0: f64, qy0: f64, qx1: f64, qy1: f64) -> bool {
    drawn_tile_overlap_uv(id, full_globe, qx0, qy0, qx1, qy1).is_some()
}

/// Whether `dem` maps `tile` to its canonical sub-rectangle inside `dem.id`.
fn is_canonical_dem_coords(tile: CanonicalTileID, dem: &DrawnDem) -> bool {
    let dem_id = dem.id.canonical;
    if tile.z < dem_id.z {
        return false;
    }
    let dz = tile.z - dem_id.z;
    if dz >= 32 {
        return false;
    }
    let scale = 1.0 / (1u32 << dz) as f32;
    let mask = (1u32 << dz) - 1;
    let expected = DemCoords { scale, offset: [(tile.x & mask) as f32 * scale, (tile.y & mask) as f32 * scale] };
    (tile.x >> dz) == dem_id.x && (tile.y >> dz) == dem_id.y && dem.coords == expected
}

/// World-square bounds `(x0, y0, x1, y1)` of a tile in its world copy.
fn tile_world_bounds(id: OverscaledTileID) -> (f64, f64, f64, f64) {
    let dtiles = (1u64 << id.canonical.z) as f64;
    let dx0 = f64::from(id.wrap) + f64::from(id.canonical.x) / dtiles;
    let dx1 = f64::from(id.wrap) + (f64::from(id.canonical.x) + 1.0) / dtiles;
    let dy0 = f64::from(id.canonical.y) / dtiles;
    let dy1 = (f64::from(id.canonical.y) + 1.0) / dtiles;
    (dx0, dy0, dx1, dy1)
}

/// Whether `(x, y)` falls in the tile box `(dx0, dy0, dx1, dy1)` under
/// [`TerrainElevation::drawn_tile_at`]'s half-open rule (closed on the bottom
/// edge of the world `y == 1.0`).
fn tile_box_contains(dx0: f64, dy0: f64, dx1: f64, dy1: f64, x: f64, y: f64) -> bool {
    dx0 <= x && x < dx1 && dy0 <= y && (y < dy1 || (y == 1.0 && dy1 == 1.0))
}

/// Conservative min/max exaggerated elevation across every DEM texel that
/// bilinear sampling over `uv` in `[u0..=u1, v0..=v1]` can touch. Returns
/// `None` when the sub-rectangle exceeds the per-tile scan cap so callers fall
/// back to the precomputed tile-wide `(dem.min, dem.max)`.
fn dem_subrect_range(
    dem: &DrawnDem,
    unpack: DemUnpack,
    exaggeration: f32,
    u0: f64,
    v0: f64,
    u1: f64,
    v1: f64,
) -> Option<(f64, f64)> {
    const MAX_SCAN_TEXELS: usize = 2048;

    let dim = f64::from(dem.dim);
    let stride = dem.dim as usize + 2 * crate::tile::dem_data::DEMData::BORDER as usize;
    let last = stride.checked_sub(1)?;
    let last_f = last as f64;
    let scale = f64::from(dem.coords.scale);
    let ox = f64::from(dem.coords.offset[0]);
    let oy = f64::from(dem.coords.offset[1]);

    // Match `crate::tile::dem::sample`: `coord = (uv * scale + offset) * dim + 1.5`,
    // touching integer texels `floor(coord)` and `floor(coord) + 1`.
    let cx0 = (u0 * scale + ox) * dim + 1.5;
    let cx1 = (u1 * scale + ox) * dim + 1.5;
    let cy0 = (v0 * scale + oy) * dim + 1.5;
    let cy1 = (v1 * scale + oy) * dim + 1.5;

    let tx0 = (cx0.floor().clamp(0.0, last_f)) as usize;
    let tx1 = ((cx1.floor() + 1.0).clamp(0.0, last_f)) as usize;
    let ty0 = (cy0.floor().clamp(0.0, last_f)) as usize;
    let ty1 = ((cy1.floor() + 1.0).clamp(0.0, last_f)) as usize;

    let count = (tx1 - tx0 + 1).checked_mul(ty1 - ty0 + 1)?;
    if count > MAX_SCAN_TEXELS || dem.image.data.len() < stride * stride * 4 {
        return None;
    }

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let data = &dem.image.data;
    for y in ty0..=ty1 {
        let row = y * stride;
        for x in tx0..=tx1 {
            let start = (row + x) * 4;
            let texel = [data[start], data[start + 1], data[start + 2], data[start + 3]];
            let h = unpack.decode(texel) * exaggeration;
            lo = lo.min(h);
            hi = hi.max(h);
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((f64::from(lo), f64::from(hi)))
}

/// The DEM that a tile of `cover` bound, as `dem`, the terrain source's
/// tiles, hold it.
fn drawn_dem(dem: Option<&SourceTiles>, bound: Option<(DataTileID, DemCoords)>) -> Option<DrawnDem> {
    let (id, coords) = bound?;
    let data = dem_contents(dem?.tile(&id)?)?.dem();
    let dim = u32::try_from(data.dim).ok()?;
    let (min, max) = data.range();
    Some(DrawnDem { id, image: Arc::clone(data.shared_image()), image_id: data.image_id(), dim, coords, min, max })
}

impl TerrainElevation {
    /// The ground of the tiles of `cover`, as they bound their DEM from
    /// `dem`, the terrain source's tiles, decoded by `unpack` and raised by
    /// `exaggeration`.
    pub(crate) fn new(
        cover: &TerrainCover,
        dem: Option<&SourceTiles>,
        unpack: DemUnpack,
        exaggeration: f32,
    ) -> TerrainElevation {
        let drawn = cover.tiles.iter().map(|tile| (tile, true));
        let tiles: Vec<DrawnTile> = drawn
            .chain(cover.center.iter().map(|tile| (tile, false)))
            .map(|(tile, drawn)| {
                let data = drawn_dem(dem, tile.dem);
                let flat_at = tile.dem.filter(|_| data.is_none()).map(|(id, _)| id.canonical.z);
                DrawnTile { id: tile.id, dem: data, flat_at, drawn }
            })
            .collect();
        TerrainElevation::of_drawn(tiles, unpack, exaggeration, cover.world.clone(), cover.full_globe)
    }

    /// The ground of a frame that drew `tile` alone, over `dem`, the DEM
    /// of `dem_id`, the tile or one of its ancestors, raised by
    /// `exaggeration`.
    #[cfg(feature = "bench")]
    pub(crate) fn of_tile(
        tile: OverscaledTileID,
        dem_id: OverscaledTileID,
        dem: &crate::tile::dem_data::DEMData,
        exaggeration: f32,
    ) -> Self {
        let (min, max) = dem.range();
        let image = Arc::clone(dem.shared_image());
        let dim = u32::try_from(dem.dim).unwrap_or(0);
        let dz = tile.canonical.z.saturating_sub(dem_id.canonical.z);
        let (tiles, mask) = ((1u32 << dz) as f32, (1u32 << dz) - 1);
        let (x, y) = ((tile.canonical.x & mask) as f32, (tile.canonical.y & mask) as f32);
        let coords = DemCoords { scale: 1.0 / tiles, offset: [x / tiles, y / tiles] };
        let dem_tile = DrawnDem { id: dem_id.data_id(), image, image_id: dem.image_id(), dim, coords, min, max };
        let tiles = vec![DrawnTile { id: tile, dem: Some(dem_tile), flat_at: None, drawn: true }];
        let mut ground = TerrainElevation::of_drawn(
            tiles,
            DemUnpack::of(dem.encoding),
            exaggeration,
            WorldMapping::default(),
            false,
        );
        ground.height_limit = dem.height_limit() * exaggeration.abs();
        ground
    }

    /// The ground of `tiles`, nearest the center first, decoded by `unpack`
    /// and raised by `exaggeration`, in the world square of `world`.
    fn of_drawn(
        tiles: Vec<DrawnTile>,
        unpack: DemUnpack,
        exaggeration: f32,
        world: WorldMapping,
        full_globe: bool,
    ) -> TerrainElevation {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let mut index = HashMap::default();
        let mut copies = HashMap::default();
        let mut zooms = Vec::new();
        let mut range: Option<(f64, f64)> = None;
        for (at, tile) in tiles.iter().enumerate().filter(|(_, tile)| tile.drawn) {
            index.entry(tile.id.canonical).or_insert(at);
            copies.insert(tile.id.to_unwrapped(), at);
            if !zooms.contains(&tile.id.canonical.z) {
                zooms.push(tile.id.canonical.z);
            }
            let (min, max) = tile_elevation_range(tile, exaggeration);
            range = Some(range.map_or((min, max), |(low, high)| (low.min(min), high.max(max))));
        }
        sort::sort_by(&mut zooms, |a, b| b.cmp(a));
        let (clearance, clearance_zooms) = (HashMap::default(), Vec::new());
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        TerrainElevation {
            id,
            tiles,
            zooms,
            index,
            copies,
            range,
            height_limit: 0.0,
            unpack,
            exaggeration,
            world,
            full_globe,
            clearance,
            clearance_zooms,
        }
    }

    /// Unique identity of this immutable terrain surface.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Conservative exaggerated elevation bounds `(min_m, max_m)` across the
    /// portions of all drawn terrain tiles intersecting the normalized
    /// world-square box `[min_x..=max_x, min_y..=max_y]`, or `None` if no drawn
    /// tile overlaps.
    ///
    /// When a coarse DEM tile only partially overlaps the box (for example a
    /// zoomed-in viewport inside a low-zoom DEM tile), scans the exact DEM
    /// texels covering the clipped overlap so bounds stay tight without missing
    /// intervening hills.
    #[must_use]
    pub(crate) fn range_in_world_box(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Option<(f64, f64)> {
        let qy0 = min_y.clamp(0.0, 1.0);
        let qy1 = max_y.clamp(0.0, 1.0);
        let mut range: Option<(f64, f64)> = None;
        for drawn in self.tiles.iter().filter(|drawn| drawn.drawn) {
            let Some((u0, v0, u1, v1)) = drawn_tile_overlap_uv(drawn.id, self.full_globe, min_x, qy0, max_x, qy1)
            else {
                continue;
            };
            let (min, max) = match &drawn.dem {
                None => (0.0, 0.0),
                Some(_) if u0 <= 0.0 && u1 >= 1.0 && v0 <= 0.0 && v1 >= 1.0 => {
                    tile_elevation_range(drawn, self.exaggeration)
                }
                Some(dem) => dem_subrect_range(dem, self.unpack, self.exaggeration, u0, v0, u1, v1)
                    .unwrap_or_else(|| tile_elevation_range(drawn, self.exaggeration)),
            };
            range = Some(range.map_or((min, max), |(low, high)| (low.min(min), high.max(max))));
        }
        range
    }

    /// World-square bounds `(qx0, qy0, qx1, qy1)` for inclusive tile-unit
    /// `bounds` inside `tile`, with `y` clamped to `[0.0, 1.0]`.
    fn query_world_box(tile: UnwrappedTileID, bounds: ([i16; 2], [i16; 2])) -> (f64, f64, f64, f64) {
        let tiles = (1u64 << tile.canonical.z) as f64;
        let extent = f64::from(mln_style::constants::EXTENT);
        let qx0 = f64::from(tile.wrap) + (f64::from(tile.canonical.x) + f64::from(bounds.0[0]) / extent) / tiles;
        let qx1 = f64::from(tile.wrap) + (f64::from(tile.canonical.x) + f64::from(bounds.1[0]) / extent) / tiles;
        let qy0 = ((f64::from(tile.canonical.y) + f64::from(bounds.0[1]) / extent) / tiles).clamp(0.0, 1.0);
        let qy1 = ((f64::from(tile.canonical.y) + f64::from(bounds.1[1]) / extent) / tiles).clamp(0.0, 1.0);
        (qx0, qy0, qx1, qy1)
    }

    /// Builds the minimal canonical [`StampCoverage`] over the closed world box
    /// `[qx0, qx1] × [qy0, qy1]` from `matched` (falling back to loaded
    /// `clearance` DEMs for points outside the drawn terrain frustum),
    /// returning `None` on full-globe wrap, if any covering tile uses
    /// non-canonical DEM coordinates, or when `uniform_only` is set and the
    /// box spans multiple distinct surfaces.
    fn build_surface_grid_with(
        &self,
        matched: &[usize],
        (qx0, qy0, qx1, qy1): (f64, f64, f64, f64),
        uniform_only: bool,
        work: &mut SurfaceGridWork,
    ) -> Option<StampCoverage> {
        const MAX_SURFACE_GRID_CELLS: usize = 1024;
        if self.full_globe || qx0 > qx1 || qy0 > qy1 {
            return None;
        }
        let SurfaceGridWork { rects, xs, ys, grid, kept_cols, kept_rows } = work;
        rects.clear();
        xs.clear();
        ys.clear();
        xs.push(qx0);
        if qx1 != qx0 {
            xs.push(qx1);
        }
        ys.push(qy0);
        if qy1 != qy0 {
            ys.push(qy1);
        }
        for &idx in matched {
            let id = self.tiles[idx].id;
            let (dx0, dy0, dx1, dy1) = tile_world_bounds(id);
            rects.push(MatchedTile { idx, z: id.canonical.z, dx0, dy0, dx1, dy1 });
            if dx0 > qx0 && dx0 < qx1 {
                xs.push(dx0);
            }
            if dx1 > qx0 && dx1 < qx1 {
                xs.push(dx1);
            }
            if dy0 > qy0 && dy0 < qy1 {
                ys.push(dy0);
            }
            if dy1 > qy0 && dy1 < qy1 {
                ys.push(dy1);
            }
        }
        let valid = self.world.valid_world_box();
        if !self.world.wraps() {
            if valid.min.x > qx0 && valid.min.x < qx1 {
                xs.push(valid.min.x);
            }
            if valid.max.x > qx0 && valid.max.x < qx1 {
                xs.push(valid.max.x);
            }
        }
        // Include boundaries of loaded clearance DEMs that overlap the queried
        // box so uncovered frustum corners resolve across DEM seams without
        // enumerating unloaded tiles at fine DEM zooms.
        if !self.clearance.is_empty() {
            let copy_first = qx0.floor() as i64;
            let copy_last = qx1.floor() as i64;
            if copy_last.saturating_sub(copy_first) > 2 {
                return None;
            }
            for &cid in self.clearance.keys() {
                let (cx0, cy0, cx1, cy1) = tile_world_bounds(OverscaledTileID::new(cid.z, 0, cid));
                if cy0 > qy1 || cy1 < qy0 {
                    continue;
                }
                let mut overlaps_x = false;
                for copy in copy_first..=copy_last {
                    let dx0 = copy as f64 + cx0;
                    let dx1 = copy as f64 + cx1;
                    if dx0 > qx1 || dx1 < qx0 {
                        continue;
                    }
                    overlaps_x = true;
                    if dx0 > qx0 && dx0 < qx1 {
                        xs.push(dx0);
                    }
                    if dx1 > qx0 && dx1 < qx1 {
                        xs.push(dx1);
                    }
                }
                if overlaps_x {
                    if cy0 > qy0 && cy0 < qy1 {
                        ys.push(cy0);
                    }
                    if cy1 > qy0 && cy1 < qy1 {
                        ys.push(cy1);
                    }
                }
            }
        }
        sort::sort_by(xs, f64::total_cmp);
        xs.dedup();
        sort::sort_by(ys, f64::total_cmp);
        ys.dedup();

        let cols = xs.len();
        let rows = ys.len();
        if rows.checked_mul(cols).is_none_or(|cells| cells > MAX_SURFACE_GRID_CELLS) {
            return None;
        }
        grid.clear();
        for &y in ys.iter() {
            for &x in xs.iter() {
                let mut best: Option<(usize, u8)> = None;
                for rect in rects.iter() {
                    if tile_box_contains(rect.dx0, rect.dy0, rect.dx1, rect.dy1, x, y)
                        && best.is_none_or(|(_, best_z)| rect.z > best_z)
                    {
                        best = Some((rect.idx, rect.z));
                    }
                }
                let cell = match best {
                    None => {
                        let in_x = self.world.wraps() || (valid.min.x..valid.max.x).contains(&x);
                        in_x.then(|| self.finest_clearance_dem(DVec2::new(x, y)))
                            .flatten()
                            .map_or(CellSurface::Uncovered, |(id, _, _, image_id)| {
                                CellSurface::Dem(DataTileID::new(id.z, id), image_id)
                            })
                    }
                    Some((idx, _)) => {
                        let drawn = &self.tiles[idx];
                        match &drawn.dem {
                            None => CellSurface::Flat,
                            Some(dem) => {
                                if !is_canonical_dem_coords(drawn.id.canonical, dem) {
                                    return None;
                                }
                                CellSurface::Dem(dem.id, dem.image_id)
                            }
                        }
                    }
                };
                grid.push(cell);
            }
        }

        // Drop redundant interior X breakpoints where adjacent columns match across all rows.
        kept_cols.clear();
        kept_cols.push(0);
        for c in 1..cols {
            let prev = *kept_cols.last().unwrap_or(&0);
            if (0..rows).any(|r| grid[r * cols + c] != grid[r * cols + prev]) {
                kept_cols.push(c);
            }
        }
        // Drop redundant interior Y breakpoints where adjacent rows match across all kept columns.
        kept_rows.clear();
        kept_rows.push(0);
        for r in 1..rows {
            let prev = *kept_rows.last().unwrap_or(&0);
            if kept_cols.iter().any(|&c| grid[r * cols + c] != grid[prev * cols + c]) {
                kept_rows.push(r);
            }
        }

        if kept_cols.len() == 1 && kept_rows.len() == 1 {
            return Some(StampCoverage::Uniform {
                x0_bits: xs[kept_cols[0]].to_bits(),
                y0_bits: ys[kept_rows[0]].to_bits(),
                cell: grid[kept_rows[0] * cols + kept_cols[0]],
            });
        }
        if uniform_only {
            return None;
        }
        let mut cells = Vec::with_capacity(kept_rows.len() * kept_cols.len());
        for &r in kept_rows.iter() {
            for &c in kept_cols.iter() {
                cells.push(grid[r * cols + c]);
            }
        }
        Some(StampCoverage::Grid(Box::new(SurfaceGrid {
            xs: kept_cols.iter().map(|&c| xs[c].to_bits()).collect(),
            ys: kept_rows.iter().map(|&r| ys[r].to_bits()).collect(),
            cells,
        })))
    }

    /// Identity of the drawn terrain tiles overlapping the inclusive tile-unit
    /// bounding box `bounds = ([min_x, min_y], [max_x, max_y])` inside `tile`.
    pub(crate) fn tile_stamp(&self, tile: UnwrappedTileID, bounds: ([i16; 2], [i16; 2])) -> TileGroundStamp {
        let (qx0, qy0, qx1, qy1) = Self::query_world_box(tile, bounds);

        let coverage = with_elevation_scratch(|scratch| {
            scratch.matched.clear();
            for (idx, drawn) in self.tiles.iter().enumerate() {
                if drawn.drawn && drawn_tile_overlaps_box(drawn.id, self.full_globe, qx0, qy0, qx1, qy1) {
                    scratch.matched.push(idx);
                }
            }
            if let Some(coverage) =
                self.build_surface_grid_with(&scratch.matched, (qx0, qy0, qx1, qy1), false, &mut scratch.grid_work)
            {
                coverage
            } else {
                let mut matched: Vec<DrawnTileStamp> = scratch
                    .matched
                    .iter()
                    .map(|&idx| {
                        let drawn = &self.tiles[idx];
                        let dem = drawn.dem.as_ref().map(|d| (d.id, d.coords, d.image_id));
                        DrawnTileStamp { tile: drawn.id, dem }
                    })
                    .collect();
                sort::sort_by(&mut matched, |a, b| a.tile.cmp(&b.tile));
                let mut clearance: Vec<(CanonicalTileID, u64)> = self
                    .clearance
                    .iter()
                    .filter(|&(&cid, _)| {
                        drawn_tile_overlaps_box(OverscaledTileID::new(cid.z, 0, cid), true, qx0, qy0, qx1, qy1)
                    })
                    .map(|(&cid, &(_, _, image_id))| (cid, image_id))
                    .collect();
                sort::sort_by(&mut clearance, |a, b| a.0.cmp(&b.0));
                StampCoverage::Drawn(Box::new(DrawnStamp { tiles: matched, clearance }))
            }
        });
        let valid = self.world.valid_world_box();
        TileGroundStamp {
            unpack: self.unpack,
            exaggeration_bits: self.exaggeration.to_bits(),
            valid_y_bits: (valid.min.y.to_bits(), valid.max.y.to_bits()),
            full_globe: self.full_globe,
            coverage,
        }
    }

    /// This ground, with the DEM tiles with data that `dem`, the terrain's
    /// source's tiles, holds, drawn or not, for [`Elevation::clearance_at`]
    /// and frustum-edge standing lookups.
    pub(crate) fn with_clearance(mut self, dem: Option<&SourceTiles>) -> TerrainElevation {
        for slot in dem.into_iter().flat_map(SourceTiles::slots) {
            let Some(data) = dem_contents(&slot.tile).map(DemContents::dem) else { continue };
            let Ok(dim) = u32::try_from(data.dim) else { continue };
            let id = slot.tile.id.canonical;
            self.height_limit = self.height_limit.max(data.height_limit() * self.exaggeration.abs());
            self.clearance.entry(id).or_insert_with(|| (Arc::clone(data.shared_image()), dim, data.image_id()));
            if !self.clearance_zooms.contains(&id.z) {
                self.clearance_zooms.push(id.z);
            }
        }
        sort::sort_by(&mut self.clearance_zooms, |a, b| b.cmp(a));
        self
    }

    /// The finest loaded DEM tile in `clearance` covering `world`.
    fn finest_clearance_dem(&self, world: DVec2) -> Option<(CanonicalTileID, &PremultipliedImage, u32, u64)> {
        if !world.x.is_finite() || self.clearance_zooms.is_empty() {
            return None;
        }
        let x = world_copy(world.x).1;
        let y = world.y.clamp(0.0, 1.0);
        self.clearance_zooms.iter().find_map(|&z| {
            let tiles = 1u64 << z;
            let tiles_f = tiles as f64;
            let max_coord = (tiles - 1) as f64;
            let (column, row) = ((x * tiles_f).floor().min(max_coord), (y * tiles_f).floor().min(max_coord));
            let id = CanonicalTileID::new(z, column as u32, row as u32);
            let (image, dim, image_id) = self.clearance.get(&id)?;
            Some((id, image.as_ref(), *dim, *image_id))
        })
    }

    /// The finest observation at this point, including flat ground.
    fn finest_height(&self, world: DVec2) -> Option<f64> {
        let flat_at = self.tile_at_world(world).and_then(|(tile, _)| tile.flat_at);
        let Some((id, image, dim, _)) = self.finest_clearance_dem(world) else {
            return flat_at.map(|_| 0.0);
        };
        if flat_at.is_some_and(|zoom| zoom >= id.z) {
            return Some(0.0);
        }
        let [u, v] = place_in(id, [world.x, world.y])?;
        Some(dem_height(image, dim, DemCoords::OWN, [u as f32, v as f32], self.unpack, self.exaggeration))
    }

    /// The ground height a standing feature reads at `world`: the drawn
    /// terrain tile's height when drawn there, otherwise the finest loaded
    /// clearance DEM so buffer points in frustum-culled neighbor tiles don't
    /// drop to sea level.
    fn standing_surface_at(&self, world: DVec2) -> Option<f64> {
        let valid = self.world.valid_world_box();
        if !(valid.min.y..=valid.max.y).contains(&world.y) {
            return None;
        }
        if let Some((tile, uv)) = self.drawn_tile_at(world, !self.full_globe) {
            return Some(self.height_of(tile, uv));
        }
        if !self.world.wraps() && !(valid.min.x..valid.max.x).contains(&world.x) {
            return None;
        }
        self.finest_height(world)
    }

    /// Whether `other` is the same ground: the same tiles, drawn or kept
    /// under the center, reading the same DEM images in the same places,
    /// decoded and raised alike.
    pub(crate) fn draws_as(&self, other: &TerrainElevation) -> bool {
        // A DEM image this holds can't be freed and its address reused, and
        // one that changes after it is shared is copied first, so equal
        // addresses are equal images.
        let same_dem =
            |a: &DrawnDem, b: &DrawnDem| a.id == b.id && a.coords == b.coords && Arc::ptr_eq(&a.image, &b.image);
        let same_tile = |a: &DrawnTile, b: &DrawnTile| {
            a.id == b.id
                && a.drawn == b.drawn
                && a.flat_at == b.flat_at
                && match (&a.dem, &b.dem) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_dem(a, b),
                    _ => false,
                }
        };
        self.unpack == other.unpack
            && self.exaggeration == other.exaggeration
            && self.world == other.world
            && self.full_globe == other.full_globe
            && self.tiles.len() == other.tiles.len()
            && self.tiles.iter().zip(&other.tiles).all(|(a, b)| same_tile(a, b))
    }

    /// The drawn tile at `world`, a Web Mercator point at zoom 0 whose y is
    /// within the world, and where in it, from 0 to 1 across, y down: the
    /// finest that has it ([`place_in`]'s, which puts a point on an edge
    /// between tiles in one of them). In `world`'s copy (`in_copy`), else in
    /// any copy: every world copy of a tile reads the same DEM.
    fn drawn_tile_at(&self, world: DVec2, in_copy: bool) -> Option<(&DrawnTile, [f32; 2])> {
        if !world.x.is_finite() {
            return None;
        }
        let (copy, x) = world_copy(world.x);
        // No tile is in a copy past the range of the wraps.
        let wrap = if in_copy { Some(i16::try_from(copy as i64).ok()?) } else { None };
        self.zooms.iter().find_map(|&z| {
            let tiles = (1u64 << z) as f64;
            let (u, v) = (x * tiles, world.y * tiles);
            // The world's bottom edge is in the last row's tiles.
            let (column, row) = (u.floor(), v.floor().min(tiles - 1.0));
            let canonical = CanonicalTileID::new(z, column as u32, row as u32);
            let at = match wrap {
                Some(wrap) => self.copies.get(&UnwrappedTileID::with_wrap(wrap, canonical)),
                None => self.index.get(&canonical),
            };
            Some((&self.tiles[*at?], [(u - column) as f32, (v - row) as f32]))
        })
    }

    /// The tile at `location`, and where in it: a drawn one, else the tile
    /// the cover keeps under the center. A world that doesn't wrap has no
    /// copies, and no ground outside its square.
    fn tile_at_location(&self, location: LatLng) -> Option<(&DrawnTile, [f32; 2])> {
        let world = self.world.world_from_lat_lng(&location);
        let valid = self.world.valid_world_box();
        if (!self.world.wraps() && !(valid.min.x..valid.max.x).contains(&world.x))
            || !(valid.min.y..=valid.max.y).contains(&world.y)
        {
            return None;
        }
        let world = DVec2::new(world.x, world.y.clamp(valid.min.y, valid.max.y));
        self.tile_at_world(world)
    }

    fn tile_at_world(&self, world: DVec2) -> Option<(&DrawnTile, [f32; 2])> {
        self.drawn_tile_at(world, false).or_else(|| {
            let center = self.tiles.last().filter(|tile| !tile.drawn)?;
            let [u, v] = place_in(center.id.canonical, [world.x, world.y])?;
            Some((center, [u as f32, v as f32]))
        })
    }

    /// [`Elevation::at`] and [`Elevation::min_at`] as the tiles, scanned in
    /// order, give them, which the index must agree with.
    #[cfg(test)]
    pub(crate) fn scanned(&self, location: LatLng) -> (Option<f64>, Option<f64>) {
        let world = self.world.world_from_lat_lng(&location);
        let found = self.tiles.iter().find_map(|tile| {
            let [u, v] = place_in(tile.id.canonical, [world.x, world.y])?;
            Some((tile, [u as f32, v as f32]))
        });
        found.map_or((None, None), |(tile, uv)| (Some(self.height_of(tile, uv)), Some(self.min_of(tile))))
    }

    /// [`Elevation::surface_at`] as the drawn tiles of `world`'s copy,
    /// scanned in order, give it, which the index must agree with.
    #[cfg(test)]
    pub(crate) fn scanned_surface(&self, world: DVec2) -> Option<f64> {
        let copy = world_copy(world.x).0;
        let found = self
            .tiles
            .iter()
            .filter(|tile| tile.drawn && (self.full_globe || f64::from(tile.id.wrap) == copy))
            .find_map(|tile| {
                let [u, v] = place_in(tile.id.canonical, [world.x, world.y])?;
                Some((tile, [u as f32, v as f32]))
            });
        let (tile, uv) = found?;
        Some(self.height_of(tile, uv))
    }

    /// The height `tile` draws at `uv`: its DEM's, or sea level where it
    /// draws flat.
    fn height_of(&self, tile: &DrawnTile, uv: [f32; 2]) -> f64 {
        tile.dem.as_ref().map_or(0.0, |dem| self.height(dem, uv))
    }

    /// The lowest height of the DEM `tile` reads, 0 for none.
    fn min_of(&self, tile: &DrawnTile) -> f64 {
        tile.dem.as_ref().map_or(0.0, |dem| f64::from(dem.min * self.exaggeration))
    }

    /// The height that `dem` gives at `uv` by the height rule, in meters with
    /// the exaggeration.
    fn height(&self, dem: &DrawnDem, uv: [f32; 2]) -> f64 {
        dem_height(&dem.image, dem.dim, dem.coords, uv, self.unpack, self.exaggeration)
    }
}

/// The height, in meters raised by `exaggeration`, that the DEM of `dim`
/// pixels a side whose bordered image is `image` gives at `uv` through
/// `coords`, decoded by `unpack`: the height rule of `crate::tile::dem`, which
/// the shaders follow.
pub(crate) fn dem_height(
    image: &PremultipliedImage,
    dim: u32,
    coords: DemCoords,
    uv: [f32; 2],
    unpack: DemUnpack,
    exaggeration: f32,
) -> f64 {
    let stride = dim as usize + 2 * crate::tile::dem_data::DEMData::BORDER as usize;
    let texel = |x: u32, y: u32| {
        let start = (y as usize * stride + x as usize) * 4;
        let texel: [u8; 4] = image.data[start..start + 4].try_into().unwrap_or_default();
        unpack.decode(texel)
    };
    f64::from(dem::sample(dim, coords, uv, texel) * exaggeration)
}

/// Pre-resolved affine sampler for one DEM tile with a 1-cell register cache.
/// Adjacent building vertices (especially rounded corners) typically fall in
/// the same DEM texel cell, turning 4 image loads and RGBA decodes into 3 FMAs.
struct DemCellSampler<'a> {
    data: &'a [u8],
    stride: usize,
    last: i32,
    sx: f64,
    ox: f64,
    sy: f64,
    oy: f64,
    w0: f32,
    w1: f32,
    w2: f32,
    base: f32,
    scale: f32,
    exaggeration: f32,
    last_x: i32,
    last_y: i32,
    h00: f32,
    h10: f32,
    h01: f32,
    h11: f32,
}

impl<'a> DemCellSampler<'a> {
    fn new(
        tile: UnwrappedTileID,
        copy: f64,
        dem_id: CanonicalTileID,
        image: &'a PremultipliedImage,
        dim: u32,
        unpack: DemUnpack,
        exaggeration: f32,
    ) -> Option<Self> {
        if dim == 0 || tile.canonical.z > 30 || dem_id.z > 30 {
            return None;
        }
        let stride = dim as usize + 2 * crate::tile::dem_data::DEMData::BORDER as usize;
        let required = stride.checked_mul(stride)?.checked_mul(4)?;
        let data = image.data.as_slice();
        if data.len() < required {
            return None;
        }
        let tile_scale = (1u64 << tile.canonical.z) as f64;
        let dem_scale = (1u64 << dem_id.z) as f64;
        let extent = f64::from(mln_style::constants::EXTENT);
        let dim_f = f64::from(dim);
        let ratio = dem_scale / tile_scale;
        let sx = (ratio / extent) * dim_f;
        let ox = ((f64::from(tile.canonical.x) / tile_scale + f64::from(tile.wrap) - copy) * dem_scale
            - f64::from(dem_id.x))
            * dim_f
            + 1.5;
        let oy = (f64::from(tile.canonical.y) * ratio - f64::from(dem_id.y)) * dim_f + 1.5;
        Some(DemCellSampler {
            data,
            stride,
            last: (dim + 3) as i32,
            sx,
            ox,
            sy: sx,
            oy,
            w0: unpack.weights[0],
            w1: unpack.weights[1],
            w2: unpack.weights[2],
            base: unpack.base,
            scale: unpack.scale,
            exaggeration,
            last_x: i32::MIN,
            last_y: i32::MIN,
            h00: 0.0,
            h10: 0.0,
            h01: 0.0,
            h11: 0.0,
        })
    }

    #[inline]
    fn sample(&mut self, point: [i16; 2]) -> f32 {
        let cx = (f64::from(point[0]) * self.sx + self.ox) as f32;
        let cy = (f64::from(point[1]) * self.sy + self.oy) as f32;
        let floor_x = cx.floor();
        let floor_y = cy.floor();
        let fx = cx - floor_x;
        let fy = cy - floor_y;
        let ix = floor_x as i32;
        let iy = floor_y as i32;
        if ix != self.last_x || iy != self.last_y {
            self.load_cell(ix, iy);
        }
        let top = self.h00 * (1.0 - fx) + self.h10 * fx;
        let bottom = self.h01 * (1.0 - fx) + self.h11 * fx;
        (top * (1.0 - fy) + bottom * fy) * self.exaggeration
    }

    #[inline(never)]
    fn load_cell(&mut self, ix: i32, iy: i32) {
        self.last_x = ix;
        self.last_y = iy;
        let x0 = ix.clamp(0, self.last) as usize;
        let x1 = (ix + 1).clamp(0, self.last) as usize;
        let y0 = iy.clamp(0, self.last) as usize;
        let y1 = (iy + 1).clamp(0, self.last) as usize;
        let r0 = y0 * self.stride;
        let r1 = y1 * self.stride;
        let decode = |idx: usize| -> f32 {
            let start = idx * 4;
            let Some(b) = self.data.get(start..start + 4) else {
                return 0.0;
            };
            (f32::from(b[0]) * self.w0 + f32::from(b[1]) * self.w1 + f32::from(b[2]) * self.w2 + self.base) * self.scale
        };
        self.h00 = decode(r0 + x0);
        self.h10 = decode(r0 + x1);
        self.h01 = decode(r1 + x0);
        self.h11 = decode(r1 + x1);
    }
}

/// One drawn terrain tile's footprint in the queried tile's `EXTENT` units.
struct DrawnTileBox {
    tx0: f64,
    ty0: f64,
    tx1: f64,
    ty1: f64,
    bottom_row: bool,
    dem_idx: Option<u8>,
}

impl DrawnTileBox {
    #[inline]
    fn contains(&self, px: f64, py: f64) -> bool {
        self.tx0 <= px && px < self.tx1 && self.ty0 <= py && (py < self.ty1 || (self.bottom_row && py == self.ty1))
    }
}

struct BoxedSampler<'a> {
    boxes: Vec<DrawnTileBox>,
    dems: Vec<DemCellSampler<'a>>,
    disjoint: bool,
    last_box: usize,
}

/// Pre-resolved terrain height sampler for a tile's point bounds.
///
/// Created once per tile via [`TileGround::sampler`] so batch sampling avoids
/// per-point world transforms, zoom loops, and hash lookups.
pub struct TileGroundSampler<'a>(SamplerKind<'a>);

enum SamplerKind<'a> {
    Flat,
    Single(DemCellSampler<'a>),
    Boxed(Box<BoxedSampler<'a>>),
    Fallback(TileGround<'a>),
}

impl TileGroundSampler<'_> {
    /// Height in meters (with exaggeration) at `point` in `EXTENT` tile units.
    #[inline]
    #[must_use]
    pub fn height(&mut self, point: [i16; 2]) -> f32 {
        match &mut self.0 {
            SamplerKind::Flat => 0.0,
            SamplerKind::Single(dem) => dem.sample(point),
            SamplerKind::Boxed(boxed) => {
                let px = f64::from(point[0]);
                let py = f64::from(point[1]);
                if boxed.disjoint
                    && let Some(b) = boxed.boxes.get(boxed.last_box)
                    && b.contains(px, py)
                {
                    return b.dem_idx.map_or(0.0, |i| boxed.dems[usize::from(i)].sample(point));
                }
                for (i, b) in boxed.boxes.iter().enumerate() {
                    if b.contains(px, py) {
                        boxed.last_box = i;
                        return b.dem_idx.map_or(0.0, |d| boxed.dems[usize::from(d)].sample(point));
                    }
                }
                0.0
            }
            SamplerKind::Fallback(ground) => ground.height(Vec2::new(f32::from(point[0]), f32::from(point[1]))),
        }
    }
}

/// The ground under a tile's points, as a frame drew it: what the layers
/// whose points the CPU places, as symbols, stand on.
#[derive(Clone, Copy, Debug)]
pub struct TileGround<'a> {
    ground: &'a TerrainElevation,
    tile: UnwrappedTileID,
}

impl<'a> TileGround<'a> {
    /// The ground of `ground` under the points of `tile`.
    #[must_use]
    pub fn new(ground: &'a TerrainElevation, tile: UnwrappedTileID) -> Self {
        TileGround { ground, tile }
    }

    /// Pre-resolves the DEM tile(s) covering inclusive tile-unit `bounds` for
    /// fast batch sampling via [`TileGroundSampler::height`].
    #[must_use]
    pub fn sampler(&self, bounds: ([i16; 2], [i16; 2])) -> TileGroundSampler<'a> {
        if bounds.0[0] > bounds.1[0]
            || bounds.0[1] > bounds.1[1]
            || self.tile.canonical.z > 30
            || self.ground.full_globe
        {
            return TileGroundSampler(SamplerKind::Fallback(*self));
        }
        let tiles = (1u64 << self.tile.canonical.z) as f64;
        let extent = f64::from(mln_style::constants::EXTENT);
        let qx0 =
            f64::from(self.tile.wrap) + (f64::from(self.tile.canonical.x) + f64::from(bounds.0[0]) / extent) / tiles;
        let qx1 =
            f64::from(self.tile.wrap) + (f64::from(self.tile.canonical.x) + f64::from(bounds.1[0]) / extent) / tiles;
        let raw_qy0 = (f64::from(self.tile.canonical.y) + f64::from(bounds.0[1]) / extent) / tiles;
        let raw_qy1 = (f64::from(self.tile.canonical.y) + f64::from(bounds.1[1]) / extent) / tiles;
        let valid = self.ground.world.valid_world_box();
        if raw_qy0 < valid.min.y
            || raw_qy1 > valid.max.y
            || qx0.floor() != qx1.floor()
            || (!self.ground.world.wraps() && (qx0 < valid.min.x || qx1 >= valid.max.x))
        {
            return TileGroundSampler(SamplerKind::Fallback(*self));
        }
        with_elevation_scratch(|scratch| {
            let matched = &mut scratch.matched;
            matched.clear();
            for (idx, drawn) in self.ground.tiles.iter().enumerate() {
                if drawn.drawn && drawn_tile_overlaps_box(drawn.id, false, qx0, raw_qy0, qx1, raw_qy1) {
                    matched.push(idx);
                }
            }
            if (matched.is_empty() || matched.iter().all(|&idx| self.ground.tiles[idx].dem.is_none()))
                && self.ground.clearance_zooms.is_empty()
            {
                return TileGroundSampler(SamplerKind::Flat);
            }
            let copy = qx0.floor();

            // Fast path: if the canonical surface grid collapses to a single DEM
            // (including frustum-culled corners served by the same loaded DEM),
            // skip all per-point box checks.
            if let Some(StampCoverage::Uniform { cell, .. }) =
                self.ground.build_surface_grid_with(matched, (qx0, raw_qy0, qx1, raw_qy1), true, &mut scratch.grid_work)
            {
                match cell {
                    CellSurface::Uncovered | CellSurface::Flat => return TileGroundSampler(SamplerKind::Flat),
                    CellSurface::Dem(dem_id, image_id) => {
                        let source = matched
                            .iter()
                            .find_map(|&idx| {
                                let dem = self.ground.tiles[idx].dem.as_ref()?;
                                (dem.id == dem_id && dem.image_id == image_id).then_some((dem.image.as_ref(), dem.dim))
                            })
                            .or_else(|| {
                                let (image, dim, cid) = self.ground.clearance.get(&dem_id.canonical)?;
                                (*cid == image_id).then_some((image.as_ref(), *dim))
                            });
                        if let Some((image, dim)) = source
                            && let Some(cell) = DemCellSampler::new(
                                self.tile,
                                copy,
                                dem_id.canonical,
                                image,
                                dim,
                                self.ground.unpack,
                                self.ground.exaggeration,
                            )
                        {
                            return TileGroundSampler(SamplerKind::Single(cell));
                        }
                    }
                }
            }

            // Sort finest-zoom first to match `drawn_tile_at`.
            sort::sort_by(matched, |&a, &b| {
                self.ground.tiles[b].id.canonical.z.cmp(&self.ground.tiles[a].id.canonical.z)
            });

            let mut dem_keys: Vec<(DataTileID, u64)> = Vec::new();
            let mut dems: Vec<DemCellSampler<'a>> = Vec::new();
            let mut boxes: Vec<DrawnTileBox> = Vec::with_capacity(matched.len());
            let tile_wrap = f64::from(self.tile.wrap);
            let tile_x = f64::from(self.tile.canonical.x);
            let tile_y = f64::from(self.tile.canonical.y);
            let mut push_dem =
                |dem_id: DataTileID, image: &'a PremultipliedImage, dim: u32, image_id: u64| -> Option<u8> {
                    let key = (dem_id, image_id);
                    if let Some(pos) = dem_keys.iter().position(|&k| k == key) {
                        return Some(pos as u8);
                    }
                    let pos = u8::try_from(dems.len()).ok()?;
                    let cell = DemCellSampler::new(
                        self.tile,
                        copy,
                        dem_id.canonical,
                        image,
                        dim,
                        self.ground.unpack,
                        self.ground.exaggeration,
                    )?;
                    dem_keys.push(key);
                    dems.push(cell);
                    Some(pos)
                };

            for &idx in matched.iter() {
                let drawn = &self.ground.tiles[idx];
                let dem_idx = match &drawn.dem {
                    None => None,
                    Some(dem) => {
                        if !is_canonical_dem_coords(drawn.id.canonical, dem) {
                            return TileGroundSampler(SamplerKind::Fallback(*self));
                        }
                        let Some(pos) = push_dem(dem.id, dem.image.as_ref(), dem.dim, dem.image_id) else {
                            return TileGroundSampler(SamplerKind::Fallback(*self));
                        };
                        Some(pos)
                    }
                };
                let (dx0, dy0, dx1, dy1) = tile_world_bounds(drawn.id);
                boxes.push(DrawnTileBox {
                    tx0: ((dx0 - tile_wrap) * tiles - tile_x) * extent,
                    ty0: (dy0 * tiles - tile_y) * extent,
                    tx1: ((dx1 - tile_wrap) * tiles - tile_x) * extent,
                    ty1: (dy1 * tiles - tile_y) * extent,
                    bottom_row: dy1 == 1.0,
                    dem_idx,
                });
            }
            // Append overlapping clearance DEM tiles after drawn tiles (finest-zoom
            // first) so uncovered frustum corners resolve without falling back.
            if !self.ground.clearance.is_empty() {
                let Ok(wrap) = i16::try_from(copy as i64) else {
                    return TileGroundSampler(SamplerKind::Fallback(*self));
                };
                let mut clearance_hits: Vec<(&CanonicalTileID, &PremultipliedImage, u32, u64)> = Vec::new();
                for (cid, (image, dim, image_id)) in &self.ground.clearance {
                    if drawn_tile_overlaps_box(
                        OverscaledTileID::new(cid.z, wrap, *cid),
                        false,
                        qx0,
                        raw_qy0,
                        qx1,
                        raw_qy1,
                    ) {
                        clearance_hits.push((cid, image.as_ref(), *dim, *image_id));
                    }
                }
                sort::sort_by(&mut clearance_hits, |a, b| b.0.z.cmp(&a.0.z).then_with(|| a.0.cmp(b.0)));
                for (cid, image, dim, image_id) in clearance_hits {
                    let Some(pos) = push_dem(DataTileID::new(cid.z, *cid), image, dim, image_id) else {
                        return TileGroundSampler(SamplerKind::Fallback(*self));
                    };
                    let (dx0, dy0, dx1, dy1) = tile_world_bounds(OverscaledTileID::new(cid.z, wrap, *cid));
                    boxes.push(DrawnTileBox {
                        tx0: ((dx0 - tile_wrap) * tiles - tile_x) * extent,
                        ty0: (dy0 * tiles - tile_y) * extent,
                        tx1: ((dx1 - tile_wrap) * tiles - tile_x) * extent,
                        ty1: (dy1 * tiles - tile_y) * extent,
                        bottom_row: dy1 == 1.0,
                        dem_idx: Some(pos),
                    });
                }
            }

            // Check whether drawn boxes are mutually disjoint so `last_box` lookup
            // can short-circuit without checking finer-zoom predecessors.
            let mut disjoint = true;
            'overlap: for i in 0..boxes.len() {
                for j in (i + 1)..boxes.len() {
                    let (a, b) = (&boxes[i], &boxes[j]);
                    if a.tx0 < b.tx1 && b.tx0 < a.tx1 && a.ty0 < b.ty1 && b.ty0 < a.ty1 {
                        disjoint = false;
                        break 'overlap;
                    }
                }
            }
            TileGroundSampler(SamplerKind::Boxed(Box::new(BoxedSampler { boxes, dems, disjoint, last_box: 0 })))
        })
    }

    /// The height of the surface the frame drew at `point`, in `EXTENT`
    /// units of the tile, in meters with the exaggeration
    /// ([`Elevation::surface_at`], falling back to loaded DEM data for points
    /// outside the drawn terrain frustum); 0 where none is available. A point
    /// past the tile's edges reads the ground there.
    #[must_use]
    pub fn height(&self, point: Vec2) -> f32 {
        let tiles = (1u64 << self.tile.canonical.z) as f64;
        let extent = f64::from(mln_style::constants::EXTENT);
        let tile = DVec2::new(f64::from(self.tile.canonical.x), f64::from(self.tile.canonical.y));
        let world = (tile + point.as_dvec2() / extent) / tiles + DVec2::new(f64::from(self.tile.wrap), 0.0);
        self.ground.standing_surface_at(world).unwrap_or(0.0) as f32
    }

    /// How much of what stands at `point`, in `EXTENT` units of the tile,
    /// `elevation` meters up, the ground in front of it leaves in `view`, as
    /// the shaders' `ground_visibility` fades it: 1 where it doesn't show,
    /// where no ground nearer the camera shows at its screen point, or where
    /// that point is outside the view, down to 0 where the nearest ground
    /// there is in front of it by their ramp of depth; where that leaves
    /// less than 0.95, averaged with the same test of the screen point 0.01
    /// clip units above. The line of sight is sampled every 4 pixels across
    /// the ground, at most 512 times, and the ground it first passes under
    /// found by bisection.
    #[must_use]
    pub fn visibility(&self, view: &View, point: Point<f64>, elevation: f64) -> f64 {
        let tile = self.tile;
        let projector = TileProjector::new(view, &tile);
        let drawn = projector.project_as_drawn(&point, elevation);
        let size = view.size();
        let (width, view_height) = (f64::from(size.width), f64::from(size.height));
        // Where the point draws on the screen, from its top left; clip
        // space's y goes up.
        let screen =
            ScreenCoordinate::new((drawn.point.x + 1.0) * width * 0.5, (1.0 - drawn.point.y) * view_height * 0.5);
        if drawn.occluded
            || drawn.signed_distance_from_camera <= 0.0
            || !(0.0..=width).contains(&screen.x)
            || !(0.0..=view_height).contains(&screen.y)
        {
            return 1.0;
        }

        // The line of sight, as a line from the point to the eye, or to where
        // the near plane cuts it, through Mercator's tile units and meters, or
        // through the globe's unit-sphere space; and its point at `t`, from 0
        // at the point to 1, as a point of the tile and a height.
        let extent = f64::from(mln_style::constants::EXTENT);
        let tiles = (1u64 << tile.canonical.z) as f64;
        let to_tile = |x: f64, y: f64| {
            [
                ((x - f64::from(tile.wrap)) * tiles - f64::from(tile.canonical.x)) * extent,
                (y * tiles - f64::from(tile.canonical.y)) * extent,
            ]
        };
        let point_x = (f64::from(tile.canonical.x) + point.x / extent) / tiles + f64::from(tile.wrap);
        let globe = view.is_globe();
        let (start, end) = if globe {
            let surface = VerticalPerspectiveProjection::tile_coordinates_to_sphere(&point, &tile);
            (
                surface * (1.0 + elevation / VerticalPerspectiveProjection::GLOBE_RADIUS_METERS),
                view.globe_camera_position(),
            )
        } else {
            let Some((near, _)) = view.line_of_sight(&screen) else {
                return 1.0;
            };
            let [x, y] = to_tile(near.x, near.y);
            (DVec3::new(point.x, point.y, elevation), DVec3::new(x, y, near.z))
        };
        let at = |t: f64| {
            let q = start.lerp(end, t);
            if !globe {
                return ([q.x, q.y], q.z);
            }
            let (radius, n) = (q.length(), q.normalize());
            let location =
                LatLng::saturating(n.y.asin().to_degrees(), n.x.atan2(n.z).to_degrees(), WrapMode::Unwrapped);
            let p = view.world().world_from_lat_lng(&location);
            // In the world copy of the point.
            let x = p.x + (point_x - p.x).round();
            (to_tile(x, p.y), (radius - 1.0) * VerticalPerspectiveProjection::GLOBE_RADIUS_METERS)
        };
        let under = |t: f64| {
            let (point, ray) = at(t);
            f64::from(self.height(Vec2::new(point[0] as f32, point[1] as f32))) > ray
        };

        // The tile units that a logical pixel spans at the point.
        let pixels_to_tile_units = extent
            / (mln_style::constants::TILE_SIZE * 2f64.powf(view.zoom() - f64::from(tile.canonical.z)))
            * projector.map_aligned_scale_at(&point);
        let (eye, _) = at(1.0);
        let across = (eye[0] - point.x).hypot(eye[1] - point.y) / pixels_to_tile_units;
        let steps = (across / 4.0).ceil().clamp(1.0, 512.0) as u32;
        let Some(step) = (1..=steps).find(|&i| under(1.0 - f64::from(i) / f64::from(steps))) else {
            return 1.0;
        };
        let (mut above, mut below) =
            (1.0 - f64::from(step - 1) / f64::from(steps), 1.0 - f64::from(step) / f64::from(steps));
        for _ in 0..24 {
            let mid = f64::midpoint(above, below);
            if under(mid) { below = mid } else { above = mid }
        }
        let (ground, ray) = at(below);
        let ground = projector.project_as_drawn(&Point::new(ground[0], ground[1]), ray);

        // The shaders' `ground_depth_opacity` against the ground `distance`
        // from the camera, with its ramp's scale.
        let depth_opacity = |distance: f64| {
            let d = view_height / 25.0 * (1.0 / drawn.signed_distance_from_camera - 1.0 / distance) + 0.0001;
            1.0 - (-500.0 * d).clamp(0.0, 1.0)
        };
        let visibility = depth_opacity(ground.signed_distance_from_camera);
        if visibility > 0.95 {
            return 1.0;
        }
        // Partly hidden, averaged with the screen point 0.01 clip units
        // above, where the line of sight meets the nearest ground the frame
        // drew; 1 where that point is outside the view or meets none.
        let above = ScreenCoordinate::new(screen.x, screen.y - 0.005 * view_height);
        let hit = if above.y >= 0.0 { view.ground_at_pixel(&above, self.ground) } else { None };
        let above = match hit {
            Some(hit) => {
                // On the globe, in the world copy of the point.
                let x = if globe { hit.world.x + (point_x - hit.world.x).round() } else { hit.world.x };
                let [x, y] = to_tile(x, hit.world.y);
                depth_opacity(projector.project_as_drawn(&Point::new(x, y), hit.height).signed_distance_from_camera)
            }
            None => 1.0,
        };
        f64::midpoint(visibility, above)
    }
}

impl Elevation for TerrainElevation {
    fn world(&self) -> WorldMapping {
        self.world.clone()
    }

    fn at(&self, location: LatLng) -> Option<f64> {
        let (tile, uv) = self.tile_at_location(location)?;
        Some(self.height_of(tile, uv))
    }

    fn ground_at(&self, location: LatLng) -> Option<f64> {
        let world = self.world.world_from_lat_lng(&location);
        let valid = self.world.valid_world_box();
        let inside = (self.world.wraps() || (valid.min.x..valid.max.x).contains(&world.x))
            && (valid.min.y..=valid.max.y).contains(&world.y);
        inside.then(|| self.finest_height(DVec2::new(world.x, world.y))).flatten().or_else(|| self.at(location))
    }

    fn min_at(&self, location: LatLng) -> Option<f64> {
        let (tile, _) = self.tile_at_location(location)?;
        Some(self.min_of(tile))
    }

    fn surface_at(&self, world: DVec2) -> Option<f64> {
        let valid = self.world.valid_world_box();
        if !(valid.min.y..=valid.max.y).contains(&world.y) {
            return None;
        }
        let (tile, uv) = self.drawn_tile_at(world, !self.full_globe)?;
        Some(self.height_of(tile, uv))
    }

    fn clearance_at(&self, world: DVec2) -> Option<f64> {
        let valid = self.world.valid_world_box();
        if !(valid.min.y..=valid.max.y).contains(&world.y)
            || (!self.world.wraps() && !(valid.min.x..valid.max.x).contains(&world.x))
        {
            return None;
        }
        // The drawn tile's DEM, where the clearance's tiles have none.
        self.finest_height(world).or_else(|| {
            let (tile, uv) = self.drawn_tile_at(world, !self.full_globe)?;
            tile.dem.as_ref().map(|dem| self.height(dem, uv))
        })
    }

    fn range(&self) -> Option<(f64, f64)> {
        self.range
    }
}

#[cfg(test)]
mod tests {
    use mln_style::tileset::RasterEncoding;

    use super::*;
    use crate::render::terrain::cover::{ElevationRanges, TerrainTile};

    /// A point in a world copy past the range of the tiles' wraps has no
    /// surface, though a tile of the last copy in range drew: no copy of
    /// the point's stands in for it.
    #[test]
    fn a_point_in_a_copy_past_the_wraps_has_no_surface() {
        let tile =
            |wrap: i16| TerrainTile { id: OverscaledTileID::new(0, wrap, CanonicalTileID::new(0, 0, 0)), dem: None };
        let cover = TerrainCover {
            source_id: "dem".to_owned(),
            tile_size: 512,
            tiles: vec![tile(i16::MAX), tile(i16::MIN)],
            center: None,
            dem_tiles: Vec::new(),
            ranges: ElevationRanges::default(),
            world: WorldMapping::default(),
            full_globe: false,
        };
        let ground = TerrainElevation::new(&cover, None, DemUnpack::of(RasterEncoding::Terrarium), 1.0);
        for copy in [i16::MAX, i16::MIN] {
            assert_eq!(Some(0.0), ground.surface_at(DVec2::new(f64::from(copy) + 0.5, 0.5)), "copy {copy}");
        }
        for x in [f64::from(i16::MAX) + 1.5, 1e12, f64::from(i16::MIN) - 0.5, -1e12] {
            assert_eq!(None, ground.surface_at(DVec2::new(x, 0.5)), "x {x}");
        }
    }

    /// A tile drawn flat before any DEM loaded has a surface, at sea level,
    /// but no clearance.
    #[test]
    fn a_flat_tile_s_surface_is_not_loaded() {
        let tile = TerrainTile { id: OverscaledTileID::new(0, 0, CanonicalTileID::new(0, 0, 0)), dem: None };
        let cover = TerrainCover {
            source_id: "dem".to_owned(),
            tile_size: 512,
            tiles: vec![tile],
            center: None,
            dem_tiles: Vec::new(),
            ranges: ElevationRanges::default(),
            world: WorldMapping::default(),
            full_globe: false,
        };
        let ground = TerrainElevation::new(&cover, None, DemUnpack::of(RasterEncoding::Terrarium), 1.0);
        let point = DVec2::new(0.5, 0.5);
        assert_eq!(Some(0.0), ground.surface_at(point));
        assert_eq!(None, ground.clearance_at(point));
    }

    /// The clearance reads the finest DEM data held at a point, though the
    /// tile drawn there drew flat.
    #[test]
    fn the_clearance_reads_the_finest_dem_held() {
        let tile = TerrainTile { id: OverscaledTileID::new(0, 0, CanonicalTileID::new(0, 0, 0)), dem: None };
        let cover = TerrainCover {
            source_id: "dem".to_owned(),
            tile_size: 512,
            tiles: vec![tile],
            center: None,
            dem_tiles: Vec::new(),
            ranges: ElevationRanges::default(),
            world: WorldMapping::default(),
            full_globe: false,
        };
        let mut ground = TerrainElevation::new(&cover, None, DemUnpack::of(RasterEncoding::Terrarium), 1.0);
        // Terrarium heights everywhere in a DEM of 4 pixels a side (with a 2-pixel border).
        let dem = |[red, green]: [u8; 2], id: u64| {
            let texels = [red, green, 0, 255].repeat(8 * 8);
            (Arc::new(PremultipliedImage::from_vec(mln_style::size::Size::new(8, 8), texels)), 4, id)
        };
        ground.clearance.insert(CanonicalTileID::new(1, 0, 0), dem([131, 232], 1));
        ground.clearance.insert(CanonicalTileID::new(2, 0, 0), dem([135, 208], 2));
        ground.clearance_zooms = vec![2, 1];
        assert_eq!(Some(2000.0), ground.clearance_at(DVec2::new(0.1, 0.1)));
        assert_eq!(Some(1000.0), ground.clearance_at(DVec2::new(0.4, 0.4)));
        assert_eq!(None, ground.clearance_at(DVec2::new(0.6, 0.6)));
        assert_eq!(Some(0.0), ground.surface_at(DVec2::new(0.1, 0.1)));
        // In the finer tile, at about (0.08, 0.22) of the world.
        let location = LatLng::new(70.0, -150.0).unwrap();
        assert_eq!(Some(2000.0), ground.ground_at(location));
        assert_eq!(Some(0.0), ground.at(location));
    }

    /// `TileGround::height` and `TileGround::visibility` handle maximum
    /// canonical zoom 32 without overflowing 32-bit tile-count shifts.
    #[test]
    fn tile_ground_at_zoom_32_does_not_overflow() {
        let tile = TerrainTile { id: OverscaledTileID::new(0, 0, CanonicalTileID::new(0, 0, 0)), dem: None };
        let cover = TerrainCover {
            source_id: "dem".to_owned(),
            tile_size: 512,
            tiles: vec![tile],
            center: None,
            dem_tiles: Vec::new(),
            ranges: ElevationRanges::default(),
            world: WorldMapping::default(),
            full_globe: false,
        };
        let ground = TerrainElevation::new(&cover, None, DemUnpack::of(RasterEncoding::Terrarium), 1.0);
        let z32_center = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(32, 1u32 << 31, 1u32 << 31));
        let tile_ground = TileGround::new(&ground, z32_center);
        assert_eq!(0.0, tile_ground.height(Vec2::new(0.0, 0.0)));

        let mut state = crate::camera::TransformState::default();
        state.set_size(mln_style::size::Size::new(256, 256));
        let vis = tile_ground.visibility(state.view(), Point::new(0.0, 0.0), 0.0);
        assert!(vis.is_finite() && (0.0..=1.0).contains(&vis), "unexpected visibility {vis}");
    }

    /// `tile_stamp` depends only on the drawn terrain tiles overlapping the
    /// queried tile's point bounds, ignoring unrelated terrain tiles entering
    /// or leaving the cover and cover ordering changes.
    #[test]
    fn tile_stamp_ignores_unrelated_terrain_tiles_and_detects_overlapping_changes() {
        let tile = |z, x, y| TerrainTile { id: OverscaledTileID::new(z, 0, CanonicalTileID::new(z, x, y)), dem: None };
        let cover_of = |tiles| TerrainCover {
            source_id: "dem".to_owned(),
            tile_size: 512,
            tiles,
            center: None,
            dem_tiles: Vec::new(),
            ranges: ElevationRanges::default(),
            world: WorldMapping::default(),
            full_globe: false,
        };
        let target = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(2, 0, 0));
        let bounds = ([0, 0], [8192, 8192]);

        let g1 =
            TerrainElevation::new(&cover_of(vec![tile(2, 0, 0)]), None, DemUnpack::of(RasterEncoding::Terrarium), 1.0);
        let g2 = TerrainElevation::new(
            &cover_of(vec![tile(2, 3, 3), tile(2, 0, 0)]),
            None,
            DemUnpack::of(RasterEncoding::Terrarium),
            1.0,
        );
        let g3 = TerrainElevation::new(
            &cover_of(vec![tile(2, 0, 0), tile(2, 1, 0)]),
            None,
            DemUnpack::of(RasterEncoding::Terrarium),
            1.0,
        );
        let g4 =
            TerrainElevation::new(&cover_of(vec![tile(2, 0, 0)]), None, DemUnpack::of(RasterEncoding::Terrarium), 2.0);

        assert_eq!(g1.tile_stamp(target, bounds), g2.tile_stamp(target, bounds), "unrelated tile keeps stamp");
        assert_ne!(g1.tile_stamp(target, bounds), g3.tile_stamp(target, bounds), "adjacent tile on edge changes stamp");
        assert_ne!(g1.tile_stamp(target, bounds), g4.tile_stamp(target, bounds), "exaggeration changes stamp");
    }

    /// On the full globe, a tile's buffer that crosses the antimeridian depends
    /// on the wrap-0 terrain tile on the far side of the seam.
    #[test]
    fn tile_stamp_on_full_globe_matches_across_antimeridian() {
        let tile = |z, x, y| TerrainTile { id: OverscaledTileID::new(z, 0, CanonicalTileID::new(z, x, y)), dem: None };
        let cover_of = |tiles| TerrainCover {
            source_id: "dem".to_owned(),
            tile_size: 512,
            tiles,
            center: None,
            dem_tiles: Vec::new(),
            ranges: ElevationRanges::default(),
            world: WorldMapping::default(),
            full_globe: true,
        };
        let target = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(2, 0, 0));
        let buffered = ([-64, 0], [8192, 8192]);
        let g1 =
            TerrainElevation::new(&cover_of(vec![tile(2, 0, 0)]), None, DemUnpack::of(RasterEncoding::Terrarium), 1.0);
        let g2 = TerrainElevation::new(
            &cover_of(vec![tile(2, 0, 0), tile(2, 3, 0)]),
            None,
            DemUnpack::of(RasterEncoding::Terrarium),
            1.0,
        );
        assert_ne!(
            g1.tile_stamp(target, buffered),
            g2.tile_stamp(target, buffered),
            "tile across antimeridian overlaps west buffer"
        );
    }

    /// `range_in_world_box` scans the DEM texels covering a partial overlap so
    /// an interior peak is captured conservatively while distant peaks outside
    /// the queried box do not inflate the elevation range.
    #[test]
    fn range_in_world_box_captures_interior_peak_and_excludes_distant_peak() {
        use crate::tile::dem_data::DEMData;

        let dim = 16usize;
        let encode_terrarium = |meters: f32| -> [u8; 4] {
            let v = (meters + 32768.0).clamp(0.0, 65535.99);
            let r = (v / 256.0).floor() as u8;
            let g = (v % 256.0).floor() as u8;
            let b = ((v - v.floor()) * 256.0).floor() as u8;
            [r, g, b, 255]
        };
        let mut pixels = vec![0u8; dim * dim * 4];
        for y in 0..dim {
            for x in 0..dim {
                // Interior hill at (4, 4) = 500 m; distant peak at (14, 14) = 3000 m; valley = 100 m.
                let h = if (x, y) == (4, 4) {
                    500.0
                } else if (x, y) == (14, 14) {
                    3000.0
                } else {
                    100.0
                };
                let start = (y * dim + x) * 4;
                pixels[start..start + 4].copy_from_slice(&encode_terrarium(h));
            }
        }
        let image = PremultipliedImage::from_vec(mln_style::size::Size::new(dim as u32, dim as u32), pixels);
        let dem = DEMData::new(&image, RasterEncoding::Terrarium).expect("valid DEM");
        let id = OverscaledTileID::new(0, 0, CanonicalTileID::new(0, 0, 0));
        let (min, max) = dem.range();
        let drawn_dem = DrawnDem {
            id: id.data_id(),
            image: Arc::clone(dem.shared_image()),
            image_id: dem.image_id(),
            dim: dim as u32,
            coords: DemCoords::OWN,
            min,
            max,
        };
        let ground = TerrainElevation::of_drawn(
            vec![DrawnTile { id, dem: Some(drawn_dem), flat_at: None, drawn: true }],
            DemUnpack::of(RasterEncoding::Terrarium),
            1.0,
            WorldMapping::default(),
            false,
        );

        // Query box over the northwest quadrant [0.0..0.5, 0.0..0.5] contains the
        // 500 m interior hill (even though its edges and center are 100 m) and
        // excludes the 3000 m distant peak at (14, 14).
        let (lo, hi) = ground.range_in_world_box(0.0, 0.0, 0.5, 0.5).expect("overlaps tile");
        assert!((lo - 100.0).abs() < 1.0, "expected valley floor ~100 m, got {lo}");
        assert!((hi - 500.0).abs() < 1.0, "expected interior peak ~500 m, got {hi}");

        // Full-tile query returns the complete range including the 3000 m peak.
        let (full_lo, full_hi) = ground.range_in_world_box(0.0, 0.0, 1.0, 1.0).expect("overlaps tile");
        assert!((full_lo - 100.0).abs() < 1.0, "expected full lo ~100 m, got {full_lo}");
        assert!((full_hi - 3000.0).abs() < 1.0, "expected full hi ~3000 m, got {full_hi}");
    }

    /// Terrain mesh splits/merges over the same canonical DEM(s) keep
    /// `tile_stamp` unchanged, while DEM content changes or finer DEMs
    /// invalidate it; `TileGroundSampler` matches `TileGround::height`.
    #[test]
    fn tile_stamp_and_sampler_collapse_mesh_lod_over_same_dems() {
        use crate::tile::dem_data::DEMData;

        let make_dem = |bias: f32| {
            let dim = 8usize;
            let mut pixels = vec![0u8; dim * dim * 4];
            for y in 0..dim {
                for x in 0..dim {
                    let h = bias + (x as f32) * 20.0 + (y as f32) * 35.0;
                    let v = (h + 32768.0).clamp(0.0, 65535.99);
                    let start = (y * dim + x) * 4;
                    pixels[start..start + 4].copy_from_slice(&[
                        (v / 256.0).floor() as u8,
                        (v % 256.0).floor() as u8,
                        ((v - v.floor()) * 256.0).floor() as u8,
                        255,
                    ]);
                }
            }
            let image = PremultipliedImage::from_vec(mln_style::size::Size::new(dim as u32, dim as u32), pixels);
            DEMData::new(&image, RasterEncoding::Terrarium).expect("valid DEM")
        };
        let drawn = |tz: u8, tx: u32, ty: u32, dem_id: CanonicalTileID, dem: &DEMData| {
            let dz = tz - dem_id.z;
            let scale = 1.0 / (1u32 << dz) as f32;
            let mask = (1u32 << dz) - 1;
            let coords = DemCoords { scale, offset: [(tx & mask) as f32 * scale, (ty & mask) as f32 * scale] };
            let (min, max) = dem.range();
            DrawnTile {
                id: OverscaledTileID::new(tz, 0, CanonicalTileID::new(tz, tx, ty)),
                dem: Some(DrawnDem {
                    id: DataTileID::new(dem_id.z, dem_id),
                    image: Arc::clone(dem.shared_image()),
                    image_id: dem.image_id(),
                    dim: dem.dim as u32,
                    coords,
                    min,
                    max,
                }),
                flat_at: None,
                drawn: true,
            }
        };
        let build = |tiles| {
            TerrainElevation::of_drawn(
                tiles,
                DemUnpack::of(RasterEncoding::Terrarium),
                1.1,
                WorldMapping::default(),
                false,
            )
        };

        let dem_a = make_dem(100.0);
        let dem_a_updated = make_dem(200.0);
        let dem_b = make_dem(500.0);
        let dem_a_id = CanonicalTileID::new(12, 654, 1583);
        let dem_b_id = CanonicalTileID::new(12, 655, 1583);

        // Coarse z16 vs split z17 terrain tiles all reading dem_a.
        let g_coarse = build(vec![
            drawn(16, 10478, 25334, dem_a_id, &dem_a),
            drawn(16, 10478, 25335, dem_a_id, &dem_a),
            drawn(16, 10479, 25334, dem_a_id, &dem_a),
            drawn(16, 10479, 25335, dem_a_id, &dem_a),
        ]);
        let g_split = build(vec![
            drawn(16, 10478, 25334, dem_a_id, &dem_a),
            drawn(16, 10478, 25335, dem_a_id, &dem_a),
            drawn(17, 20958, 50668, dem_a_id, &dem_a),
            drawn(17, 20959, 50668, dem_a_id, &dem_a),
            drawn(17, 20958, 50669, dem_a_id, &dem_a),
            drawn(17, 20959, 50669, dem_a_id, &dem_a),
            drawn(16, 10479, 25335, dem_a_id, &dem_a),
        ]);
        let g_changed = build(vec![
            drawn(16, 10478, 25334, dem_a_id, &dem_a_updated),
            drawn(16, 10478, 25335, dem_a_id, &dem_a_updated),
            drawn(16, 10479, 25334, dem_a_id, &dem_a_updated),
            drawn(16, 10479, 25335, dem_a_id, &dem_a_updated),
        ]);

        let tile = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(17, 20957, 50669));
        let bounds = ([-256, -256], [8448, 8448]);
        assert_eq!(
            g_coarse.tile_stamp(tile, bounds),
            g_split.tile_stamp(tile, bounds),
            "mesh LOD split over same DEM keeps stamp"
        );
        assert_ne!(
            g_coarse.tile_stamp(tile, bounds),
            g_changed.tile_stamp(tile, bounds),
            "new DEM image_id invalidates stamp"
        );

        let tg = TileGround::new(&g_split, tile);
        let mut sampler = tg.sampler(bounds);
        for &pt in &[[-256, -256], [0, 0], [100, 200], [4096, 4096], [8192, 8192], [8448, 8448]] {
            let expected = tg.height(Vec2::new(f32::from(pt[0]), f32::from(pt[1])));
            let actual = sampler.height(pt);
            assert!((actual - expected).abs() < 1e-3, "single-DEM mismatch at {pt:?}: {actual} vs {expected}");
        }

        // Tile straddling the seam between dem_a (x=654) and dem_b (x=655).
        let seam_tile = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(17, 20959, 50669));
        let g_seam_1 = build(vec![
            drawn(16, 10479, 25334, dem_a_id, &dem_a),
            drawn(16, 10479, 25335, dem_a_id, &dem_a),
            drawn(16, 10480, 25334, dem_b_id, &dem_b),
            drawn(16, 10480, 25335, dem_b_id, &dem_b),
        ]);
        let g_seam_2 = build(vec![
            drawn(17, 20958, 50668, dem_a_id, &dem_a),
            drawn(17, 20959, 50668, dem_a_id, &dem_a),
            drawn(17, 20958, 50669, dem_a_id, &dem_a),
            drawn(17, 20959, 50669, dem_a_id, &dem_a),
            drawn(16, 10479, 25335, dem_a_id, &dem_a),
            drawn(16, 10480, 25334, dem_b_id, &dem_b),
            drawn(16, 10480, 25335, dem_b_id, &dem_b),
        ]);
        assert_eq!(
            g_seam_1.tile_stamp(seam_tile, bounds),
            g_seam_2.tile_stamp(seam_tile, bounds),
            "mesh LOD split over same pair of disjoint DEMs keeps stamp"
        );
        let tg_seam = TileGround::new(&g_seam_2, seam_tile);
        let mut seam_sampler = tg_seam.sampler(bounds);
        for &pt in &[[-256, 0], [0, 0], [4096, 4096], [8191, 4096], [8192, 4096], [8448, 8448]] {
            let expected = tg_seam.height(Vec2::new(f32::from(pt[0]), f32::from(pt[1])));
            let actual = seam_sampler.height(pt);
            assert!((actual - expected).abs() < 1e-3, "multi-DEM mismatch at {pt:?}: {actual} vs {expected}");
        }

        // Partial coverage (NE corner uncovered): mesh split inside covered area
        // still keeps the stamp equal, and boxed sampler matches uncovered 0.0.
        let g_partial_1 = build(vec![
            drawn(16, 10478, 25334, dem_a_id, &dem_a),
            drawn(16, 10478, 25335, dem_a_id, &dem_a),
            drawn(17, 20958, 50669, dem_a_id, &dem_a),
            drawn(17, 20958, 50670, dem_a_id, &dem_a),
        ]);
        let g_partial_2 = build(vec![
            drawn(16, 10478, 25334, dem_a_id, &dem_a),
            drawn(17, 20956, 50670, dem_a_id, &dem_a),
            drawn(17, 20957, 50670, dem_a_id, &dem_a),
            drawn(17, 20956, 50671, dem_a_id, &dem_a),
            drawn(17, 20957, 50671, dem_a_id, &dem_a),
            drawn(17, 20958, 50669, dem_a_id, &dem_a),
            drawn(17, 20958, 50670, dem_a_id, &dem_a),
        ]);
        assert_eq!(
            g_partial_1.tile_stamp(tile, bounds),
            g_partial_2.tile_stamp(tile, bounds),
            "partial cover mesh split keeps stamp"
        );
        assert_ne!(
            g_partial_1.tile_stamp(tile, bounds),
            g_coarse.tile_stamp(tile, bounds),
            "filling uncovered corner invalidates stamp"
        );
        let tg_partial = TileGround::new(&g_partial_2, tile);
        let mut partial_sampler = tg_partial.sampler(bounds);
        for &pt in &[[-256, -256], [4096, 4096], [8448, -256], [8448, 4096], [8448, 8448]] {
            let expected = tg_partial.height(Vec2::new(f32::from(pt[0]), f32::from(pt[1])));
            let actual = partial_sampler.height(pt);
            assert!((actual - expected).abs() < 1e-3, "partial mismatch at {pt:?}: {actual} vs {expected}");
        }

        // With the same DEM loaded in `clearance`, frustum-culled corners
        // resolve to that DEM rather than `Uncovered` / 0 m, so stamps stay
        // invariant and the sampler collapses to the single-DEM fast path.
        let mut g_partial_clearance = build(vec![
            drawn(16, 10478, 25334, dem_a_id, &dem_a),
            drawn(16, 10478, 25335, dem_a_id, &dem_a),
            drawn(17, 20958, 50669, dem_a_id, &dem_a),
            drawn(17, 20958, 50670, dem_a_id, &dem_a),
        ]);
        g_partial_clearance
            .clearance
            .insert(dem_a_id, (Arc::clone(dem_a.shared_image()), dem_a.dim as u32, dem_a.image_id()));
        g_partial_clearance.clearance_zooms = vec![dem_a_id.z];
        assert_eq!(
            g_partial_clearance.tile_stamp(tile, bounds),
            g_coarse.tile_stamp(tile, bounds),
            "clearance DEM keeps stamp stable when neighbor terrain tile is frustum-culled"
        );
        let culled_corner = [8448i16, -256i16];
        let expected_corner = TileGround::new(&g_coarse, tile).height(Vec2::new(8448.0, -256.0));
        let tg_clearance = TileGround::new(&g_partial_clearance, tile);
        assert_eq!(tg_clearance.height(Vec2::new(8448.0, -256.0)), expected_corner);
        assert!((tg_clearance.sampler(bounds).height(culled_corner) - expected_corner).abs() < 1e-3);

        // Coarse z0 standing tile with a single fine z14 clearance DEM stays
        // bounded to the loaded DEM's edges rather than subdividing all z14 tiles.
        let z0_tile = UnwrappedTileID::with_wrap(0, CanonicalTileID::new(0, 0, 0));
        let z14_dem = CanonicalTileID::new(14, 2616, 6332);
        let mut g_coarse_with_fine_dem = build(vec![]);
        g_coarse_with_fine_dem
            .clearance
            .insert(z14_dem, (Arc::clone(dem_a.shared_image()), dem_a.dim as u32, dem_a.image_id()));
        g_coarse_with_fine_dem.clearance_zooms = vec![z14_dem.z];
        let coarse_stamp = g_coarse_with_fine_dem.tile_stamp(z0_tile, ([0, 0], [8192, 8192]));
        match &coarse_stamp.coverage {
            StampCoverage::Uniform { .. } => {}
            StampCoverage::Grid(grid) => assert!(grid.cells.len() <= 16, "unexpected grid size: {}", grid.cells.len()),
            other @ StampCoverage::Drawn(_) => panic!("expected bounded grid, got {other:?}"),
        }

        // On full globe, tile_stamp tracks overlapping clearance DEMs so loading
        // or updating a fallback DEM invalidates cached heights.
        let build_globe = |tiles: Vec<DrawnTile>| {
            TerrainElevation::of_drawn(tiles, DemUnpack::of(dem_a.encoding), 1.0, WorldMapping::default(), true)
        };
        let g_globe_bare = build_globe(vec![drawn(16, 10478, 25334, dem_a_id, &dem_a)]);
        let mut g_globe_clearance = build_globe(vec![drawn(16, 10478, 25334, dem_a_id, &dem_a)]);
        g_globe_clearance
            .clearance
            .insert(dem_a_id, (Arc::clone(dem_a.shared_image()), dem_a.dim as u32, dem_a.image_id()));
        g_globe_clearance.clearance_zooms = vec![dem_a_id.z];
        let mut g_globe_updated = build_globe(vec![drawn(16, 10478, 25334, dem_a_id, &dem_a)]);
        g_globe_updated
            .clearance
            .insert(dem_a_id, (Arc::clone(dem_b.shared_image()), dem_b.dim as u32, dem_b.image_id()));
        g_globe_updated.clearance_zooms = vec![dem_a_id.z];
        assert_ne!(
            g_globe_bare.tile_stamp(tile, bounds),
            g_globe_clearance.tile_stamp(tile, bounds),
            "full-globe stamp detects added clearance DEM"
        );
        assert_ne!(
            g_globe_clearance.tile_stamp(tile, bounds),
            g_globe_updated.tile_stamp(tile, bounds),
            "full-globe stamp detects updated clearance DEM"
        );
    }
}
