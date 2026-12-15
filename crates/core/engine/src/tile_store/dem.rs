//! raster-dem: what a DEM tile holds, and its border. Each DEM tile takes
//! its border from its eight neighbours' edges, so that hillshading is
//! seamless across tiles. Whenever a tile's DEM arrives, the store backfills
//! it and its renderable neighbours both ways, so a DEM that reloads refills
//! its border and theirs.

use crate::draw::identity::SimpleIdentity;
use crate::layer::ImageId;
use crate::layer::layer_drawing::MadeFrom;
use crate::tile::DataTileID;
use crate::tile::dem_data::DEMData;
use crate::tile_store::contents::Contents;

/// A raster-dem tile's DEM, which the tile backfills from its neighbours.
/// The layers and the terrain that read it make their textures and quads of it.
pub struct DemContents {
    id: SimpleIdentity,
    dem: DEMData,
    /// Counts the backfills of the DEM's border, after which what is made of
    /// the DEM is made again.
    generation: u64,
}

impl DemContents {
    #[must_use]
    pub(crate) fn new(dem: DEMData) -> Self {
        DemContents { id: SimpleIdentity::new(), dem, generation: 0 }
    }

    /// The contents' identity, by which the layers and the terrain keep what
    /// they make of them.
    #[must_use]
    pub fn id(&self) -> ImageId {
        ImageId::new(self.id)
    }

    #[must_use]
    pub fn dem(&self) -> &DEMData {
        &self.dem
    }

    /// The number of times the DEM's border changed.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// What a layer's value of a tile of these contents is made from: their
    /// identity, the active tile mask's stamp, and their DEM border generation.
    #[must_use]
    pub(crate) fn stamp(&self, mask: &crate::tile_store::tile_mask::TileMask) -> MadeFrom {
        (self.id, [mask.stamp(), self.generation])
    }

    /// Whether there is a DEM to draw.
    #[must_use]
    pub fn has_data(&self) -> bool {
        self.dem.image().valid()
    }

    /// Copies the edge of `border`, the tile's neighbour at `offset`, into
    /// the DEM's border, advancing `generation` only if pixels changed.
    pub(crate) fn backfill(&mut self, border: &DemContents, offset: Offset) {
        if self.dem.backfill_border(&border.dem, offset.dx, offset.dy) {
            self.generation += 1;
        }
    }
}

/// Where a neighbour is, in tiles: `dx` east and `dy` south.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Offset {
    pub(crate) dx: i8,
    pub(crate) dy: i8,
}

impl Offset {
    fn opposite(self) -> Offset {
        Offset { dx: -self.dx, dy: -self.dy }
    }
}

/// The neighbours of tile `id`, and where each is. When `wraps` is `true`,
/// horizontal neighbours wrap across the antimeridian by canonical column
/// arithmetic (except at zoom 0, where the east and west neighbour is the tile
/// itself). When `wraps` is `false`, columns outside `0..dim` have no
/// neighbour. Rows above the first and below the last never have tiles.
pub(crate) fn neighbors(id: DataTileID, wraps: bool) -> impl Iterator<Item = (Offset, DataTileID)> {
    let canonical = id.canonical;
    let dim = 1i64 << canonical.z;
    (-1i8..=1).flat_map(move |dy| (-1i8..=1).map(move |dx| Offset { dx, dy })).filter_map(move |offset| {
        let y = i64::from(canonical.y) + i64::from(offset.dy);
        if offset == (Offset { dx: 0, dy: 0 }) || !(0..dim).contains(&y) || (offset.dx != 0 && dim == 1) {
            return None;
        }
        let x_signed = i64::from(canonical.x) + i64::from(offset.dx);
        let x = if wraps {
            x_signed.rem_euclid(dim) as u32
        } else if (0..dim).contains(&x_signed) {
            x_signed as u32
        } else {
            return None;
        };
        let neighbor = DataTileID::with_zxy(id.overscaled_z, canonical.z, x, y as u32);
        Some((offset, neighbor))
    })
}

/// Backfills the DEM of `tile`, a raster-dem tile's contents, from the edge
/// of `border`, its neighbour's at `offset`, and `border`'s from `tile`'s, if
/// `border` is renderable.
pub(crate) fn backfill_pair(tile: &mut Contents, border: &mut Contents, offset: Offset) {
    let (Contents::Dem(tile), Contents::Dem(border)) = (tile, border) else {
        return;
    };
    tile.backfill(border, offset);
    border.backfill(tile, offset.opposite());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_wrapping_world_does_not_wrap_dem_neighbors_across_horizontal_edges() {
        let west_edge = DataTileID::from_zxy(2, 0, 1);
        let wrapped: Vec<_> = neighbors(west_edge, true).collect();
        let bounded: Vec<_> = neighbors(west_edge, false).collect();
        assert!(wrapped.iter().any(|(offset, id)| offset.dx == -1 && id.canonical.x == 3));
        assert!(!bounded.iter().any(|(offset, _)| offset.dx == -1));
        assert!(bounded.iter().all(|(_, id)| id.canonical.x <= 1));

        let east_edge = DataTileID::from_zxy(2, 3, 1);
        assert!(neighbors(east_edge, true).any(|(offset, id)| offset.dx == 1 && id.canonical.x == 0));
        assert!(!neighbors(east_edge, false).any(|(offset, _)| offset.dx == 1));
    }
}
