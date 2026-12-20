//! Which terrain tiles cover the view, the DEM tiles they read, and the
//! elevation ranges that cull them and every source's tiles while terrain
//! draws.

use mln_style::constants;
use mln_style::crs::WorldMapping;
use mln_style::hash::{HashMap, HashSet};
use mln_style::range::Range;
use mln_style::tile_id::CanonicalTileID;

use crate::camera::View;
use crate::tile::dem::DemCoords;
use crate::tile::{DataTileID, OverscaledTileID};
use crate::tile_store::contents::Contents;
use crate::tile_store::dem::DemContents;
use crate::tile_store::loading::StandIn;
use crate::tile_store::source_tiles::SourceTiles;
use crate::tile_store::tile::Tile;
use crate::tile_store::tile_cover::{TileCoverParameters, covering_zoom_level, terrain_tile_cover};
use crate::worker::job::SourceKey;

/// The zoom levels terrain tiles have.
const TERRAIN_ZOOM_RANGE: Range<u8> = Range::new(0, 22);

/// The deepest zoom of the coarse DEM tiles the terrain loads for culling,
/// so that a far, coarse tile has a range before its own DEM tile loads.
const CULLING_DEM_MAX_ZOOM: u8 = 5;

/// The size in pixels of a terrain tile over a DEM of `dem_tile_size`: twice
/// as wide, so a tile at zoom z reads the DEM at z − 1.
pub(crate) fn terrain_tile_size(dem_tile_size: u16) -> u16 {
    dem_tile_size.saturating_mul(2)
}

/// The zoom of the DEM tile that a tile at zoom `z` reads: z − 1, within
/// the DEM's zoom levels `dem_zooms`. `None` where the DEM's lowest zoom is
/// deeper than the tile, which then reads no DEM, and for a DEM whose lowest
/// zoom is above its highest, which has no zoom to read.
pub(crate) fn dem_zoom(z: u8, dem_zooms: Range<u8>) -> Option<u8> {
    let zoom = z.saturating_sub(1).min(dem_zooms.max).max(dem_zooms.min);
    (zoom <= z && zoom <= dem_zooms.max).then_some(zoom)
}

/// The world copy of `x`, a Web Mercator x at zoom 0, and where it is
/// across that copy, from 0 up to but not including 1.
pub(crate) fn world_copy(x: f64) -> (f64, f64) {
    let copy = x.floor();
    let across = x - copy;
    // A hair west of a copy's west edge rounds to its east edge, which is
    // the next copy's west edge.
    if across < 1.0 { (copy, across) } else { (copy + 1.0, 0.0) }
}

/// Where `tile` has the point `world` of the world, in units of the world's
/// width, y down, from 0 to 1 across the tile; `None` outside it. Every
/// world copy of the tile has it. A point on an edge between two tiles is
/// in the one east or south of it, but on the world's bottom edge, which is
/// in the last row.
pub(crate) fn place_in(tile: CanonicalTileID, world: [f64; 2]) -> Option<[f64; 2]> {
    let [x, y] = world;
    let tiles = f64::from(1u32 << tile.z);
    let u = world_copy(x).1 * tiles - f64::from(tile.x);
    let v = y.clamp(0.0, 1.0) * tiles - f64::from(tile.y);
    let last_row = f64::from(tile.y) == tiles - 1.0;
    ((0.0..1.0).contains(&u) && ((0.0..1.0).contains(&v) || (last_row && v == 1.0))).then_some([u, v])
}

/// The contents of `tile`, a raster-dem source's tile, if it has a DEM with
/// data.
pub(crate) fn dem_contents(tile: &Tile) -> Option<&DemContents> {
    match tile.contents()? {
        Contents::Dem(dem) if dem.has_data() => Some(dem),
        _ => None,
    }
}

/// A missing tile constrains which ancestor can serve it. Its height
/// depends on which of those ancestors have since loaded.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Observation {
    Heights(f32, f32),
    Missing { lowest_zoom: Option<u8> },
}

/// How many DEM tiles' ranges [`ElevationRanges`] remembers before it
/// forgets those of the tiles its source no longer holds. Far more than one
/// view reads, ancestors and the source's cache included, so a camera at
/// rest never forgets twice.
pub(crate) const REMEMBERED_RANGES: usize = 8192;

/// The elevation range of the ground under tiles, from the DEM tiles that
/// have loaded.
///
/// It remembers the range of each DEM tile from the moment its data
/// loads, after its source lets go of the tile too, so the cover culls by
/// what has loaded, not by what it reads. A DEM tile whose range culls the
/// terrain tiles that read it, so that the terrain no longer reads it,
/// keeps culling them once its source lets it go, rather than leave them
/// to an ancestor's wider range, which keeps them, and flip for ever. It
/// forgets them all when the terrain's DEM is another tileset, and, past
/// [`REMEMBERED_RANGES`], those of the tiles the source no longer holds.
/// They are in meters as the DEM decodes them; the exaggeration applies
/// as they are read.
#[derive(Debug)]
pub(crate) struct ElevationRanges {
    /// The source of the DEM tiles whose ranges it holds, and the version
    /// of its data ([`SourceInfo::data_version`]).
    made_of: Option<(SourceKey, u64)>,
    dem_tiles: HashMap<CanonicalTileID, Observation>,
    /// Bounds of all observations at or below each quadtree node, including
    /// sea level for descendants that draw flat. Only widen until eviction.
    bounds: HashMap<CanonicalTileID, (f32, f32)>,
    /// The zoom levels of the DEM.
    dem_zooms: Range<u8>,
    max_overscale: Option<u8>,
    exaggeration: f64,
}

impl Default for ElevationRanges {
    /// No ranges, of a DEM of every zoom.
    fn default() -> Self {
        ElevationRanges {
            made_of: None,
            dem_tiles: HashMap::default(),
            bounds: HashMap::default(),
            dem_zooms: TERRAIN_ZOOM_RANGE,
            max_overscale: None,
            exaggeration: 1.0,
        }
    }
}

impl ElevationRanges {
    /// Remembers the source's responses, including cached tiles. A new
    /// source or data version invalidates all previous observations.
    pub(crate) fn update(
        &mut self,
        dem: &SourceTiles,
        dem_zooms: Range<u8>,
        max_overscale: Option<u8>,
        exaggeration: f64,
    ) {
        let made_of = (dem.info.key, dem.info.data_version);
        if self.made_of != Some(made_of) || self.dem_zooms != dem_zooms {
            *self = ElevationRanges { made_of: Some(made_of), dem_zooms, ..ElevationRanges::default() };
        }
        self.exaggeration = exaggeration;
        self.max_overscale = max_overscale;
        if self.dem_tiles.len() > REMEMBERED_RANGES {
            self.dem_tiles.clear();
            self.bounds.clear();
        }
        for slot in dem.slots() {
            let tile = &slot.tile;
            let id = tile.id.canonical;
            match (tile.contents(), tile.load.stand_in) {
                (Some(Contents::Dem(data)), _) if data.has_data() => {
                    let (min, max) = data.dem().range();
                    self.insert(id, min, max);
                }
                (Some(Contents::Empty), _) => self.insert(id, 0.0, 0.0),
                (_, StandIn::Missing { lowest_zoom }) => self.record(id, Observation::Missing { lowest_zoom }),
                _ => {}
            }
        }
    }

    /// Bounds on the ground of a leaf. A missing read can gain a parent
    /// on any update, even after the source releases the missing tile.
    pub(crate) fn range(&self, tile: CanonicalTileID) -> Option<(f64, f64)> {
        let zoom = dem_zoom(tile.z, self.dem_zooms)?;
        let own = tile.scaled_to(zoom);
        let stand_in = match self.dem_tiles.get(&own) {
            Some(&Observation::Heights(min, max)) => return Some(self.exaggerate((min, max))),
            Some(&Observation::Missing { lowest_zoom }) => StandIn::Missing { lowest_zoom },
            None => StandIn::Normal,
        };
        for z in stand_in.parent_zooms(zoom, self.dem_zooms.min, self.max_overscale) {
            if let Some(&Observation::Heights(min, max)) = self.dem_tiles.get(&tile.scaled_to(z)) {
                return Some(self.exaggerate((min, max)));
            }
        }
        matches!(stand_in, StandIn::Missing { .. }).then_some((0.0, 0.0))
    }

    fn exaggerate(&self, (min, max): (f32, f32)) -> (f64, f64) {
        (f64::from(min) * self.exaggeration, f64::from(max) * self.exaggeration)
    }

    /// A node can contain finer terrain even when it is a leaf of a
    /// source's cover. Include both the DEM it would read and the bounds
    /// of the finer observations in its footprint.
    pub(crate) fn culling_range(&self, tile: CanonicalTileID) -> Option<(f64, f64)> {
        if self.dem_tiles.is_empty() {
            return None;
        }
        let read = self.range(tile);
        let Some(&bounds) = self.bounds.get(&tile) else {
            return read;
        };
        let (min, max) = self.exaggerate(bounds);
        let (lo, hi) = read.unwrap_or_default();
        Some((lo.min(min), hi.max(max)))
    }

    /// How many DEM tiles' ranges it holds.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.dem_tiles.len()
    }

    pub(crate) fn insert(&mut self, dem: CanonicalTileID, min: f32, max: f32) {
        self.record(dem, Observation::Heights(min, max));
    }

    fn record(&mut self, dem: CanonicalTileID, observation: Observation) {
        if self.dem_tiles.insert(dem, observation) == Some(observation) {
            return;
        }
        // Sea level is a possible descendant height even for a missing
        // read. Its own range still follows whichever parent can serve it.
        let (min, max) = match observation {
            Observation::Heights(min, max) => (min.min(0.0), max.max(0.0)),
            Observation::Missing { .. } => (0.0, 0.0),
        };
        for z in (0..=dem.z).rev() {
            let bounds = self.bounds.entry(dem.scaled_to(z)).or_insert((f32::INFINITY, f32::NEG_INFINITY));
            if bounds.0 <= min && max <= bounds.1 {
                break;
            }
            *bounds = (bounds.0.min(min), bounds.1.max(max));
        }
    }
}

/// A tile of the terrain's surface, and the DEM it draws with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TerrainTile {
    pub(crate) id: OverscaledTileID,
    /// The source response serving this read and the mesh's coordinates
    /// within it. An empty response draws flat, as does an unresolved read
    /// (`None`) while the source loads.
    pub(crate) dem: Option<(DataTileID, DemCoords)>,
}

impl TerrainTile {
    /// The tile `id`, which has no DEM yet.
    fn new(id: OverscaledTileID) -> Self {
        TerrainTile { id, dem: None }
    }

    /// The DEM tiles the tile loads, in `dem_zooms`: the one it reads, and
    /// a coarser one whose range culls it while that loads.
    fn dem_reads(&self, dem_zooms: Range<u8>) -> impl Iterator<Item = DataTileID> {
        let z = self.id.canonical.z;
        let read = dem_zoom(z, dem_zooms);
        // Not `clamp`, which panics on a DEM whose lowest zoom is above its
        // highest; that one has no `read`.
        let culling = z.min(CULLING_DEM_MAX_ZOOM).min(dem_zooms.max).max(dem_zooms.min);
        let culling = read.filter(|&read| culling < read).map(|_| culling);
        let data_id = self.id.data_id();
        [read, culling].into_iter().flatten().map(move |zoom| data_id.scaled_to(zoom))
    }

    fn bind(&mut self, dem: Option<&SourceTiles>, dem_zooms: Range<u8>) {
        self.dem = dem_zoom(self.id.canonical.z, dem_zooms)
            .and_then(|own| dem?.terrain_read(&self.id.data_id().scaled_to(own)))
            .map(|id| (id, self.dem_coords(id.canonical.z)));
    }

    /// Where the tile is in its ancestor at zoom `z` (or itself).
    fn dem_coords(&self, z: u8) -> DemCoords {
        let canonical = self.id.canonical;
        let dz = canonical.z - z;
        let tiles = (1u32 << dz) as f32;
        let mask = (1u32 << dz) - 1;
        DemCoords {
            scale: 1.0 / tiles,
            offset: [(canonical.x & mask) as f32 / tiles, (canonical.y & mask) as f32 / tiles],
        }
    }
}

/// The terrain tiles that cover a view, the DEM tiles they read and what
/// culls them.
#[derive(Debug)]
pub(crate) struct TerrainCover {
    /// The id of the terrain's raster-dem source.
    pub(crate) source_id: String,
    /// The size of the tiles in pixels ([`terrain_tile_size`]).
    pub(crate) tile_size: u16,
    /// The tiles, nearest the center first.
    pub(crate) tiles: Vec<TerrainTile>,
    /// The tile under the view's center at the cover's zoom, while none of
    /// `tiles` is: the camera stands on its DEM. A camera below raised
    /// ground looks over it, culling every tile, until it stands on it.
    pub(crate) center: Option<TerrainTile>,
    /// The DEM tiles the source keeps loaded for the tiles and the center,
    /// whether or not a layer draws them, nearest the center first, each
    /// once.
    pub(crate) dem_tiles: Vec<DataTileID>,
    /// The ranges that cull the tiles, and every source's tiles; the next
    /// update's cover takes them over.
    pub(crate) ranges: ElevationRanges,
    /// How the view's lng/lat maps to the world square the tiles are in.
    pub(crate) world: WorldMapping,
    /// Whether the cover is on the full globe (`projection_transition >= 1`),
    /// where every tile lives at wrap 0 and all world copies wrap onto the same
    /// sphere.
    pub(crate) full_globe: bool,
}

impl TerrainCover {
    /// The terrain tiles of `view`, of the raster-dem source `source_id`
    /// with tiles of `dem_tile_size` and zoom levels `dem_zooms`, culled by
    /// `ranges`. The tiles bind no DEM until [`bind`].
    ///
    /// [`bind`]: Self::bind
    pub(crate) fn new(
        view: &View,
        source_id: &str,
        dem_tile_size: u16,
        dem_zooms: Range<u8>,
        ranges: ElevationRanges,
    ) -> Self {
        let tiles: Vec<TerrainTile> =
            cover_tiles(view, dem_tile_size, &ranges).into_iter().map(TerrainTile::new).collect();
        // In the world copy that tile 0/0/0 is, on the square's rows.
        let center = view.center_world();
        let x = if view.world().wraps() { center.x.rem_euclid(1.0) } else { center.x };
        let center = [x, center.y.clamp(0.0, 1.0)];
        let center = tiles.iter().all(|tile| place_in(tile.id.canonical, center).is_none()).then(|| {
            let z = cover_zoom(view, dem_tile_size);
            let tiles = f64::from(1u32 << z);
            let max = (1u32 << z) - 1;
            let (x, y) = ((center[0] * tiles) as u32, (center[1] * tiles) as u32);
            TerrainTile::new(OverscaledTileID::with_zxy(z, 0, z, x.min(max), y.min(max)))
        });
        let mut seen = HashSet::default();
        let dem_tiles = tiles
            .iter()
            .chain(&center)
            .flat_map(|tile| tile.dem_reads(dem_zooms))
            .filter(|id| seen.insert(*id))
            .collect();
        let tile_size = terrain_tile_size(dem_tile_size);
        let world = view.world().clone();
        let full_globe = view.projection_transition() >= 1.0;
        TerrainCover { source_id: source_id.to_owned(), tile_size, tiles, center, dem_tiles, ranges, world, full_globe }
    }

    /// Binds each tile's DEM from the tiles of `dem`, the terrain's source.
    pub(crate) fn bind(&mut self, dem: Option<&SourceTiles>) {
        for tile in self.tiles.iter_mut().chain(&mut self.center) {
            tile.bind(dem, self.ranges.dem_zooms);
        }
    }
}

/// The zoom the terrain covers `view` at, over a DEM of `dem_tile_size`,
/// before its tiles get coarser away from the camera.
fn cover_zoom(view: &View, dem_tile_size: u16) -> u8 {
    let tile_size = terrain_tile_size(dem_tile_size);
    covering_zoom_level(view.zoom(), false, tile_size).clamp(0, i32::from(TERRAIN_ZOOM_RANGE.max)) as u8
}

/// The terrain tiles of `view` over a DEM of `dem_tile_size`, culled by
/// `ranges`, nearest the center first.
pub(crate) fn cover_tiles(view: &View, dem_tile_size: u16, ranges: &ElevationRanges) -> Vec<OverscaledTileID> {
    let tile_size = terrain_tile_size(dem_tile_size);
    let zoom = view.zoom();
    let z = cover_zoom(view, dem_tile_size);
    let mut parameters = TileCoverParameters::new(view);
    // The surface is as fine as each tile's size on screen calls for,
    // whatever detail the map keeps of its sources.
    parameters.zoom_tolerance = 0.0;
    parameters.requested_zoom = Some(zoom + (constants::TILE_SIZE_D / f64::from(tile_size)).log2());
    terrain_tile_cover(&parameters, z, TERRAIN_ZOOM_RANGE, None, ranges)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A point a hair west of a world copy's west edge, which `x - x.floor()`
    /// rounds to the copy's east edge, is on the first column of the next
    /// copy, as the point on the edge is.
    #[test]
    fn a_point_a_hair_west_of_a_copy_is_on_the_next_copys_first_column() {
        for x in [-1e-17, -1.0 - 1e-17] {
            for z in [1, 3] {
                let last = (1u32 << z) - 1;
                assert_eq!(Some([0.0, 0.5]), place_in(CanonicalTileID::new(z, 0, 0), [x, 0.5 / f64::from(1u32 << z)]));
                assert_eq!(None, place_in(CanonicalTileID::new(z, last, 0), [x, 0.5 / f64::from(1u32 << z)]));
            }
        }
    }

    /// A point on an edge between two tiles is in one of them: the tile
    /// east of a column edge, and south of a row edge, but on the world's
    /// bottom edge, which is in the last row.
    #[test]
    fn a_point_on_an_edge_between_tiles_is_in_one_of_them() {
        let (north, south) = (CanonicalTileID::new(1, 0, 0), CanonicalTileID::new(1, 0, 1));
        assert_eq!(None, place_in(north, [0.25, 0.5]), "the equator");
        assert_eq!(Some([0.5, 0.0]), place_in(south, [0.25, 0.5]), "the equator");
        assert_eq!(Some([0.5, 1.0]), place_in(south, [0.25, 1.0]), "the world's bottom edge");
        assert_eq!(Some([0.5, 0.0]), place_in(north, [0.25, 0.0]), "the world's top edge");
        let (west, east) = (CanonicalTileID::new(1, 0, 0), CanonicalTileID::new(1, 1, 0));
        assert_eq!(None, place_in(west, [0.5, 0.25]));
        assert_eq!(Some([0.0, 0.5]), place_in(east, [0.5, 0.25]));
    }

    #[test]
    fn a_tile_takes_the_range_of_the_dem_tile_it_reads_or_its_nearest_known_ancestor() {
        let c = CanonicalTileID::new;
        let mut ranges = ElevationRanges::default();
        assert_eq!(None, ranges.range(c(3, 2, 2)));
        ranges.insert(c(1, 0, 0), -10.0, 100.0);
        ranges.insert(c(2, 1, 1), 5.0, 50.0);
        // (tile, range)
        let cases = [
            (c(3, 2, 2), Some((5.0, 50.0))),
            (c(4, 7, 7), Some((5.0, 50.0))),
            (c(3, 0, 3), Some((-10.0, 100.0))),
            // A tile reads the DEM a zoom coarser than its own.
            (c(2, 1, 1), Some((-10.0, 100.0))),
            (c(1, 1, 1), None),
            (c(0, 0, 0), None),
        ];
        for (tile, range) in cases {
            assert_eq!(range, ranges.range(tile), "{tile:?}");
        }
    }

    #[test]
    fn dem_tiles_deduplicate_across_world_copies() {
        use mln_style::geo::LatLng;
        use mln_style::size::Size;

        use crate::camera::transform::Transform;
        use crate::camera::{CameraOptions, ConstrainMode};

        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        transform.resize(Size::new(1024, 512)).unwrap();
        transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(0.0, 179.0).unwrap()),
            zoom: Some(0.5),
            ..Default::default()
        });
        let cover = TerrainCover::new(transform.view(), "dem", 256, Range::new(0, 14), ElevationRanges::default());
        assert!(cover.tiles.len() > 1, "expected multiple world copies of 0/0/0, got {:?}", cover.tiles);
        assert!(cover.tiles.iter().all(|tile| tile.id.canonical == CanonicalTileID::new(0, 0, 0)));
        assert_eq!(cover.dem_tiles, vec![DataTileID::from_zxy(0, 0, 0)]);
    }
}
