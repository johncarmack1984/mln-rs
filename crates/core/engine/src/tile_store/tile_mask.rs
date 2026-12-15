use mln_style::tile_id::CanonicalTileID;
use smallvec::SmallVec;

static WHOLE_PART: [CanonicalTileID; 1] = [CanonicalTileID { z: 0, x: 0, y: 0 }];

/// The parts of a raster or raster-dem tile's extent that should be drawn,
/// omitting sub-tiles covered by finer rendered tiles.
///
/// Relative tile IDs live in the tile's own coordinate space (`0/0/0` is the
/// whole tile). `Whole` and `Empty` allocate nothing on the heap; `Parts` keeps
/// up to four relative sub-tiles inline in sorted, deduplicated order.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TileMask {
    /// Draw the entire tile (`0/0/0`).
    #[default]
    Whole,
    /// The entire tile is occluded by finer tiles; draw nothing.
    Empty,
    /// Draw these sorted, deduplicated relative sub-tiles (neither empty nor
    /// `[0/0/0]`).
    Parts(SmallVec<[CanonicalTileID; 4]>),
}

impl TileMask {
    /// Normalizes a collection of relative sub-tile IDs into a canonical
    /// `TileMask`.
    #[must_use]
    pub fn from_parts(mut parts: SmallVec<[CanonicalTileID; 4]>) -> Self {
        if parts.is_empty() {
            return TileMask::Empty;
        }
        parts.sort_unstable();
        parts.dedup();
        if parts.as_slice() == WHOLE_PART {
            return TileMask::Whole;
        }
        TileMask::Parts(parts)
    }

    /// Whether this mask keeps the tile's whole extent (`0/0/0`).
    #[must_use]
    pub fn is_whole(&self) -> bool {
        matches!(self, TileMask::Whole)
    }

    /// Whether this mask draws nothing at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self, TileMask::Empty)
    }

    /// The relative sub-tiles kept by this mask (`&[0/0/0]` for `Whole`, `&[]`
    /// for `Empty`, or the sorted sub-tile slice for `Parts`).
    #[must_use]
    pub fn parts(&self) -> &[CanonicalTileID] {
        match self {
            TileMask::Whole => &WHOLE_PART,
            TileMask::Empty => &[],
            TileMask::Parts(parts) => parts.as_slice(),
        }
    }

    /// Iterates over the relative sub-tiles kept by this mask.
    pub fn iter(&self) -> std::slice::Iter<'_, CanonicalTileID> {
        self.parts().iter()
    }

    /// Deterministic 64-bit stamp for cache/drape invalidation: `0` for
    /// `Whole`, `1` for `Empty`, and a 63-bit FNV-1a hash with the high bit
    /// set for `Parts` so partial masks never collide with `Whole` or `Empty`
    /// without mutable generation counters.
    #[must_use]
    pub(crate) fn stamp(&self) -> u64 {
        match self {
            TileMask::Whole => 0,
            TileMask::Empty => 1,
            TileMask::Parts(parts) => {
                // FNV-1a over the canonical sorted sub-tile IDs.
                let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
                for id in parts {
                    for byte in [id.z].into_iter().chain(id.x.to_le_bytes()).chain(id.y.to_le_bytes()) {
                        hash ^= u64::from(byte);
                        hash = hash.wrapping_mul(0x0100_0000_01b3);
                    }
                }
                hash | (1 << 63)
            }
        }
    }
}

impl FromIterator<CanonicalTileID> for TileMask {
    fn from_iter<T: IntoIterator<Item = CanonicalTileID>>(iter: T) -> Self {
        Self::from_parts(iter.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a TileMask {
    type Item = &'a CanonicalTileID;
    type IntoIter = std::slice::Iter<'a, CanonicalTileID>;

    fn into_iter(self) -> Self::IntoIter {
        self.parts().iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_and_stamps() {
        let c = CanonicalTileID::new;
        assert_eq!(TileMask::Whole, [c(0, 0, 0)].into_iter().collect());
        assert_eq!(TileMask::Empty, std::iter::empty::<CanonicalTileID>().collect());
        let a: TileMask = [c(1, 1, 0), c(1, 0, 1), c(1, 1, 0)].into_iter().collect();
        let b: TileMask = [c(1, 0, 0), c(1, 1, 1)].into_iter().collect();
        assert_eq!(a.parts(), &[c(1, 0, 1), c(1, 1, 0)]);
        assert_ne!(TileMask::Whole.stamp(), TileMask::Empty.stamp());
        assert_ne!(a.stamp(), TileMask::Whole.stamp());
        assert_ne!(a.stamp(), b.stamp());
    }
}
