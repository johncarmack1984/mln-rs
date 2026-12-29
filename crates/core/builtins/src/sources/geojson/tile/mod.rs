//! Cuts GeoJSON features into vector tiles, as geojson-vt does, from their
//! places in the world square that tile 0/0/0 covers, with y down.
//!
//! [`TileIndex`] takes the features once, simplifies their lines for its
//! maximum zoom and ranks each point by how much it matters, so that a tile
//! at any zoom keeps the points that matter at that zoom. It cuts tiles down
//! to a shallow zoom up front, and deeper ones on request, from the nearest
//! tile above that it kept the features of. [`cut_tile`] cuts one tile
//! without an index.
//!
//! A tile of the index that holds a part of a polygon holds the polygon
//! whole beside it, if it is under [`WHOLE_POLYGON_TILES`] tiles across and
//! has no more points than a building's footprint
//! ([`FeatureParts::whole_polygons`]): what a layer lays out over a whole
//! polygon, such as a pitched roof, then comes out the same in each tile
//! that the polygon reaches into.

mod clip;
mod convert;
mod geometry;
mod output;
mod simplify;

use std::borrow::Cow;
use std::sync::Arc;

use clip::{ClipResult, NONE_WHOLE, clip as clip_axis};
use geometry::{Bbox, FeaturePool, X, Y};
use mln_engine::tile::FeatureParts;
use mln_engine::tile::cut::WHOLE_POLYGON_TILES;
use mln_style::crs::WorldMapping;
use mln_style::hash::HashMap;
use mln_style::sources::geojson::SourceFeatures;
use output::{OutputScratch, Tile};
use parking_lot::{Mutex, RwLock};

use crate::sources::geojson::TileFeatures;

/// How tiles are cut and written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileOptions {
    /// How far simplifying may move a line, in tile units.
    pub tolerance: f64,
    /// The size of a tile, in tile units.
    pub extent: u16,
    /// How far past its edges a tile has its features, in tile units.
    pub buffer: u16,
    /// Whether a line's pieces say where along the line they start and end,
    /// for line gradients.
    pub line_metrics: bool,
}

impl Default for TileOptions {
    fn default() -> Self {
        TileOptions { tolerance: 3.0, extent: 4096, buffer: 64, line_metrics: false }
    }
}

impl TileOptions {
    /// How many tiles across a polygon has to be for a tile that holds a
    /// part of it not to hold the whole of it too: [`WHOLE_POLYGON_TILES`],
    /// or fewer with a buffer so wide that a whole polygon reaching into it
    /// could end past the coordinates a tile holds.
    fn whole_polygon_tiles(&self) -> f64 {
        let (extent, buffer) = (f64::from(self.extent), f64::from(self.buffer));
        ((f64::from(i16::MAX) - buffer) / extent - 1.0).clamp(0.0, f64::from(WHOLE_POLYGON_TILES))
    }
}

/// How a [`TileIndex`] cuts tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub tile: TileOptions,
    /// The deepest zoom with tiles, at most [`MAX_ZOOM`]. Its tiles keep
    /// every point.
    pub max_zoom: u8,
    /// The deepest zoom that the index cuts up front.
    pub index_max_zoom: u8,
    /// The most points that a tile cut up front keeps without being cut
    /// further.
    pub index_max_points: u32,
    /// Whether the world wraps around the antimeridian, so that a tile at
    /// its left or right edge has what lies past it, from the other side.
    /// A world that doesn't ends at the square's edges: the index cuts its
    /// features at the tile buffer around the square, and a tile past its
    /// last column is empty.
    pub wrap: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { tile: TileOptions::default(), max_zoom: 18, index_max_zoom: 5, index_max_points: 100_000, wrap: true }
    }
}

/// The deepest [`Options::max_zoom`]. A deeper one counts as this.
pub const MAX_ZOOM: u8 = 31;

/// Why a tile can't be cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("tile zoom {0} is past the maximum zoom")]
    ZoomPastMax(u8),
    #[error("tile row {y} is past the last row of zoom {z}")]
    RowPastEnd { z: u8, y: u32 },
}

/// A tile's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TileId {
    z: u8,
    x: u32,
    y: u32,
}

impl TileId {
    const ROOT: TileId = TileId { z: 0, x: 0, y: 0 };

    fn parent(self) -> Option<TileId> {
        (self.z > 0).then(|| TileId { z: self.z - 1, x: self.x / 2, y: self.y / 2 })
    }

    fn child(self, dx: u32, dy: u32) -> TileId {
        TileId { z: self.z + 1, x: self.x * 2 + dx, y: self.y * 2 + dy }
    }

    /// The tile below `self` on the way to `other`, which is below it.
    fn child_toward(self, other: TileId) -> TileId {
        let shift = other.z - self.z - 1;
        TileId { z: self.z + 1, x: other.x >> shift, y: other.y >> shift }
    }

    /// Whether `self` is `other` or above it.
    fn contains(self, other: TileId) -> bool {
        self.z <= other.z && other.x >> (other.z - self.z) == self.x && other.y >> (other.z - self.z) == self.y
    }
}

/// A tile that the index cut.
struct Node {
    features: Arc<FeatureParts>,
    bbox: Bbox,
    /// The features it was cut from, while the tiles below it aren't cut.
    /// Cutting them holds the lock, so that they're cut once.
    source: Mutex<FeaturePool>,
}

/// Scratch pools reused across siblings at each recursion depth of
/// [`TileIndex::cut_below`].
#[derive(Default)]
struct LevelScratch {
    column: FeaturePool,
    quadrant: FeaturePool,
}

#[derive(Default)]
struct CutScratch {
    free_levels: Vec<LevelScratch>,
    output: OutputScratch,
}

/// GeoJSON features, cut into tiles up to a maximum zoom. Tiles can be cut
/// from several threads at once.
pub struct TileIndex {
    options: Options,
    tiles: RwLock<HashMap<TileId, Arc<Node>>>,
}

impl std::fmt::Debug for TileIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileIndex").field("options", &self.options).finish_non_exhaustive()
    }
}

fn squared_tolerances(options: &Options) -> ([f64; MAX_ZOOM as usize + 1], usize) {
    let tile = &options.tile;
    let mut tolerances = [0.0; MAX_ZOOM as usize + 1];
    let len = usize::from(options.max_zoom) + 1;
    for (z, squared) in tolerances[..len].iter_mut().enumerate() {
        let tolerance = tile.tolerance / (f64::from(tile.extent) * 2f64.powi(z as i32));
        *squared = tolerance * tolerance;
    }
    (tolerances, len)
}

impl TileIndex {
    /// Indexes `features`, whose positions are their places in the world
    /// square, for tiles. It keeps what lies within the tile buffer above
    /// and below the square, and in a world that doesn't wrap, beside it.
    #[must_use]
    pub fn new(features: &[mln_style::feature::Feature<f64>], options: Options) -> Self {
        let options = Options { max_zoom: options.max_zoom.min(MAX_ZOOM), ..options };
        let (tolerances, len) = squared_tolerances(&options);
        let pool = convert::convert(features, &tolerances[..len], options.tile.line_metrics);
        Self::finish_build(pool, options)
    }

    /// Indexes a source in the map's world square, retaining its heights.
    pub(super) fn from_source(features: SourceFeatures, world: &WorldMapping, options: Options) -> Self {
        let options = Options { max_zoom: options.max_zoom.min(MAX_ZOOM), ..options };
        let (tolerances, len) = squared_tolerances(&options);
        let pool = convert::convert_source(features, world, &tolerances[..len], options.tile.line_metrics);
        Self::finish_build(pool, options)
    }

    fn finish_build(pool: FeaturePool, options: Options) -> Self {
        let tile = &options.tile;
        let buffer = f64::from(tile.buffer) / f64::from(tile.extent);
        let pool = if options.wrap {
            clip::wrap(pool, buffer, tile.line_metrics)
        } else {
            clip::clip_to_world::<X>(pool, buffer, tile.line_metrics)
        };
        let pool = clip::clip_to_world::<Y>(pool, buffer, tile.line_metrics);
        let index = TileIndex { options, tiles: RwLock::new(HashMap::default()) };
        let mut scratch = CutScratch::default();
        let bbox = pool.bbox();
        index.add(Cow::Owned(pool), bbox, TileId::ROOT, None, &mut scratch);
        index
    }

    /// The features of tile `x`, `y` at zoom `z`, cut now if they aren't
    /// yet. Columns wrap around a world that wraps; in one that doesn't, a
    /// tile past the last column is empty.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<Arc<TileFeatures>, Error> {
        self.parts(z, x, y).map(|parts| Arc::clone(&parts.features))
    }

    /// [`tile`](Self::tile), with the polygons whole that the tile holds a
    /// part of.
    pub fn parts(&self, z: u8, x: u32, y: u32) -> Result<Arc<FeatureParts>, Error> {
        if z > self.options.max_zoom {
            return Err(Error::ZoomPastMax(z));
        }
        let z2 = 1u64 << z;
        if u64::from(y) >= z2 {
            return Err(Error::RowPastEnd { z, y });
        }
        if !self.options.wrap && u64::from(x) >= z2 {
            return Ok(Arc::default());
        }
        // `x % z2` is less than `z2`, at most 2^31.
        let id = TileId { z, x: (u64::from(x) % z2) as u32, y };

        loop {
            let (ancestor, node) = {
                let tiles = self.tiles.read();
                if let Some(node) = tiles.get(&id) {
                    return Ok(Arc::clone(&node.features));
                }
                // The root tile is always there.
                let Some(nearest) = std::iter::successors(id.parent(), |t| t.parent())
                    .find_map(|t| tiles.get(&t).map(|node| (t, Arc::clone(node))))
                else {
                    return Ok(Arc::default());
                };
                nearest
            };
            let mut source = node.source.lock();
            // Another request may have cut the tiles below while this one
            // waited for the lock: then it starts over from them.
            if self.tiles.read().contains_key(&ancestor.child_toward(id)) {
                continue;
            }
            let features = std::mem::take(&mut *source);
            if !features.is_empty() {
                let mut scratch = CutScratch::default();
                self.cut_below(Cow::Owned(features), ancestor, node.bbox, Some(id), &mut scratch);
            }
            drop(source);
            return Ok(self.tiles.read().get(&id).map_or_else(Arc::default, |node| Arc::clone(&node.features)));
        }
    }

    /// Adds tile `id`, cut from `features`, and cuts the tiles below it: down
    /// to `target` with one, or down to the index's limits without.
    fn add(
        &self,
        features: Cow<'_, FeaturePool>,
        bbox: Bbox,
        id: TileId,
        target: Option<TileId>,
        scratch: &mut CutScratch,
    ) {
        if features.is_empty() {
            let node = Arc::new(Node {
                features: Arc::default(),
                bbox: Bbox::EMPTY,
                source: Mutex::new(FeaturePool::default()),
            });
            self.tiles.write().insert(id, node);
            return;
        }
        let options = &self.options;
        let tolerance = if id.z == options.max_zoom {
            0.0
        } else {
            options.tile.tolerance / (2f64.powi(i32::from(id.z)) * f64::from(options.tile.extent))
        };
        let whole_under = options.tile.whole_polygon_tiles() / 2f64.powi(i32::from(id.z));
        let tile = Tile::new(
            &features,
            id,
            options.tile.extent,
            tolerance,
            whole_under,
            options.tile.line_metrics,
            &mut scratch.output,
        );

        let deeper = id.z < options.max_zoom;
        let cut_below = deeper
            && match target {
                None => id.z < options.index_max_zoom && tile.num_points > options.index_max_points,
                Some(target) => id.z < target.z && id.contains(target),
            };
        let parts = FeatureParts {
            features: Arc::new(tile.features),
            whole_polygons: tile.whole_polygons,
            heights: tile.heights,
            line_distances: tile.line_distances,
        };
        if cut_below {
            let node = Arc::new(Node { features: Arc::new(parts), bbox, source: Mutex::new(FeaturePool::default()) });
            // A request that finds the tile before the tiles below it are cut
            // waits for them.
            let cutting = node.source.lock();
            self.tiles.write().insert(id, Arc::clone(&node));
            self.cut_below(features, id, bbox, target, scratch);
            drop(cutting);
        } else {
            let source = if deeper {
                let mut source = features.into_owned();
                source.shrink_to_fit();
                source
            } else {
                FeaturePool::default()
            };
            let node = Arc::new(Node { features: Arc::new(parts), bbox, source: Mutex::new(source) });
            self.tiles.write().insert(id, node);
        }
    }

    /// Cuts the four tiles below tile `id` from `features`, its features,
    /// which `bbox` bounds.
    fn cut_below(
        &self,
        features: Cow<'_, FeaturePool>,
        id: TileId,
        bbox: Bbox,
        target: Option<TileId>,
        scratch: &mut CutScratch,
    ) {
        let line_metrics = self.options.tile.line_metrics;
        let z2 = 2f64.powi(i32::from(id.z));
        let p = 0.5 * f64::from(self.options.tile.buffer) / f64::from(self.options.tile.extent);
        // The tiles below are half as wide.
        let whole = 0.5 * self.options.tile.whole_polygon_tiles() / z2;
        let mut level = scratch.free_levels.pop().unwrap_or_default();
        let mut features = Some(features);
        for dx in 0..2 {
            let x = f64::from(id.x) + 0.5 * f64::from(dx);
            let (x1, x2) = ((x - p) / z2, (x + 0.5 + p) / z2);
            let clipped = clip_axis::<X>(
                features.as_deref().unwrap_or(FeaturePool::empty()),
                x1,
                x2,
                bbox.min.x,
                bbox.max.x,
                whole,
                line_metrics,
                &mut level.column,
            );
            // Drop an owned parent pool once the second column no longer borrows it.
            if dx == 1 && !matches!(clipped, ClipResult::Borrowed) {
                features = None;
            }
            let (column, col_bbox) = match clipped {
                ClipResult::Borrowed => (features.as_deref().unwrap_or(FeaturePool::empty()), bbox),
                ClipResult::Empty => (FeaturePool::empty(), Bbox::EMPTY),
                ClipResult::Clipped(col_bbox) => (&level.column, col_bbox),
            };
            for dy in 0..2 {
                let y = f64::from(id.y) + 0.5 * f64::from(dy);
                let (y1, y2) = ((y - p) / z2, (y + 0.5 + p) / z2);
                let (quadrant, quad_bbox) = match clip_axis::<Y>(
                    column,
                    y1,
                    y2,
                    col_bbox.min.y,
                    col_bbox.max.y,
                    whole,
                    line_metrics,
                    &mut level.quadrant,
                ) {
                    ClipResult::Borrowed => (column, col_bbox),
                    ClipResult::Empty => (FeaturePool::empty(), Bbox::EMPTY),
                    ClipResult::Clipped(quad_bbox) => (&level.quadrant, quad_bbox),
                };
                self.add(Cow::Borrowed(quadrant), quad_bbox, id.child(dx, dy), target, scratch);
            }
        }
        scratch.free_levels.push(level);
    }
}

/// Cuts tile `x`, `y` at zoom `z` from `features`, whose positions are their
/// places in the world square, without an index. `wrap` also gives it what
/// lies past the antimeridian. `clip` cuts away what lies past its buffer;
/// without it, the tile also keeps what lies farther, up to the coordinates
/// that its layers' vertices hold, which is about two tiles before its edges
/// and one after them. A vertex past those would move onto them one axis at
/// a time, and bend its line. The tile has no polygon whole beside a part of it, as an index's
/// tiles do.
#[must_use]
pub fn cut_tile(
    features: &[mln_style::feature::Feature<f64>],
    z: u8,
    x: u32,
    y: u32,
    options: &TileOptions,
    wrap: bool,
    clip: bool,
) -> TileFeatures {
    let z2 = 2f64.powi(i32::from(z));
    let tolerance = options.tolerance / f64::from(options.extent) / z2;
    let buffer = f64::from(options.buffer) / f64::from(options.extent);
    let mut features = convert::convert(features, &[tolerance * tolerance], options.line_metrics);
    if wrap {
        features = clip::wrap(features, buffer, options.line_metrics);
    }
    // How far before and after the tile's edges a vertex holds a coordinate,
    // in tiles: half an `i16`'s range, as a vertex keeps a flag beside it. A
    // buffer wider than that is cut there too.
    let extent = f64::from(options.extent);
    let (before, after) = (-f64::from(i16::MIN / 2) / extent, f64::from(i16::MAX / 2) / extent - 1.0);
    let (before, after) =
        if clip || options.line_metrics { (buffer.min(before), buffer.min(after)) } else { (before, after) };
    let bbox = features.bbox();
    let line_metrics = options.line_metrics;
    let (x1, x2) = ((f64::from(x) - before) / z2, (f64::from(x) + 1.0 + after) / z2);
    let (y1, y2) = ((f64::from(y) - before) / z2, (f64::from(y) + 1.0 + after) / z2);
    let mut col_pool = FeaturePool::default();
    let (column, col_bbox) =
        match clip_axis::<X>(&features, x1, x2, bbox.min.x, bbox.max.x, NONE_WHOLE, line_metrics, &mut col_pool) {
            ClipResult::Borrowed => (&features, bbox),
            ClipResult::Empty => (FeaturePool::empty(), Bbox::EMPTY),
            ClipResult::Clipped(col_bbox) => (&col_pool, col_bbox),
        };
    let mut quad_pool = FeaturePool::default();
    let tile_features = match clip_axis::<Y>(
        column,
        y1,
        y2,
        col_bbox.min.y,
        col_bbox.max.y,
        NONE_WHOLE,
        line_metrics,
        &mut quad_pool,
    ) {
        ClipResult::Borrowed => column,
        ClipResult::Empty => FeaturePool::empty(),
        ClipResult::Clipped(_) => &quad_pool,
    };
    let mut out_scratch = OutputScratch::default();
    Tile::new(tile_features, TileId { z, x, y }, options.extent, tolerance, NONE_WHOLE, line_metrics, &mut out_scratch)
        .features
}

#[cfg(test)]
mod tests;
