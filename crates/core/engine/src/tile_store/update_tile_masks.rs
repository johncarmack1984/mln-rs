use mln_style::tile_id::CanonicalTileID;
use smallvec::SmallVec;

use crate::tile::UnwrappedTileID;
use crate::tile_store::tile_mask::TileMask;

fn compute_tile_masks(
    root: &CanonicalTileID,
    ref_: &UnwrappedTileID,
    occluders: &[UnwrappedTileID],
    parts: &mut SmallVec<[CanonicalTileID; 4]>,
) {
    // If the reference or any of its children is occluded, we need to recurse.
    for (i, id) in occluders.iter().enumerate() {
        if ref_ == id {
            // The current tile is masked out, so we don't need to add it to
            // the mask set.
            return;
        }
        if id.is_child_of(ref_) {
            // There's at least one child tile that is masked out, so
            // recursively descend.
            for child in ref_.children() {
                compute_tile_masks(root, &child, &occluders[i..], parts);
            }
            return;
        }
    }

    // We couldn't find a child, so it's definitely a masked part. Compute
    // the difference between the root tile ID and the reference tile ID,
    // since TileMask elements are always relative.
    let diff_z = ref_.canonical.z - root.z;
    parts.push(CanonicalTileID::new(
        diff_z,
        ref_.canonical.x.wrapping_sub(root.x.wrapping_shl(u32::from(diff_z))),
        ref_.canonical.y.wrapping_sub(root.y.wrapping_shl(u32::from(diff_z))),
    ));
}

/// Computes a [`TileMask`] for each tile in `renderables` (sorted by id, each
/// paired with whether it needs masking), writing results into `out`.
///
/// A tile's mask describes the regions of the tile *not* covered by stricter
/// descendants in `occluders` (sorted by id: every rendered tile that draws or
/// shows empty, plus uncovered ideal regions). Tiles with `needs_mask == false`
/// receive [`TileMask::Whole`].
///
/// Precondition: every tile in `renderables` with `needs_mask == true` is also
/// present in `occluders`, so when all `occluders` share a single zoom level
/// no occluder can be a strict descendant of any masked tile.
pub(crate) fn update_tile_masks(
    renderables: &[(UnwrappedTileID, bool)],
    occluders: &[UnwrappedTileID],
    out: &mut Vec<TileMask>,
) {
    out.clear();
    out.reserve(renderables.len());

    // Fast path: when all occluders share a single zoom level (the common
    // steady-state frame), no occluder can be a strict descendant of any tile,
    // so every renderable tile draws whole with zero work.
    let single_zoom =
        occluders.first().is_none_or(|first| occluders.iter().all(|occ| occ.canonical.z == first.canonical.z));
    if single_zoom {
        out.resize(renderables.len(), TileMask::Whole);
        return;
    }

    let mut parts = SmallVec::<[CanonicalTileID; 4]>::new();
    for (id, needs_mask) in renderables {
        if !needs_mask {
            out.push(TileMask::Whole);
            continue;
        }
        // Only occluders strictly after `id` in the same wrap can be children
        // of `id`, since `occluders` is sorted by `(wrap, z, x, y)`.
        let start = occluders.partition_point(|occ| *occ <= *id);
        let rest = &occluders[start..];
        let children_end = rest.partition_point(|occ| occ.wrap == id.wrap);
        let candidates = &rest[..children_end];
        if candidates.is_empty() {
            out.push(TileMask::Whole);
            continue;
        }
        parts.clear();
        compute_tile_masks(&id.canonical, id, candidates, &mut parts);
        out.push(TileMask::from_parts(std::mem::take(&mut parts)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(z: u8, x: u32, y: u32) -> CanonicalTileID {
        CanonicalTileID::new(z, x, y)
    }

    fn u(z: u8, x: i64, y: i64) -> UnwrappedTileID {
        UnwrappedTileID::new(z, x, y)
    }

    /// Checks the masks of the tiles of `expected`, all used by rendered
    /// layers.
    fn validate(expected: Vec<(UnwrappedTileID, Vec<CanonicalTileID>)>) {
        let mut expected = expected;
        expected.sort_by_key(|a| a.0);
        let renderables: Vec<(UnwrappedTileID, bool)> = expected.iter().map(|(id, _)| (*id, true)).collect();
        let occluders: Vec<UnwrappedTileID> = expected.iter().map(|(id, _)| *id).collect();
        let mut masks = Vec::new();
        update_tile_masks(&renderables, &occluders, &mut masks);
        for ((id, mask), actual) in expected.iter().zip(masks) {
            let expected_mask: TileMask = mask.iter().copied().collect();
            assert_eq!(expected_mask, actual, "mask of {id:?}");
        }
    }

    #[test]
    fn a_tile_without_children_draws_whole() {
        validate(vec![(u(0, 0, 0), vec![c(0, 0, 0)])]);
        validate(vec![(u(4, 3, 8), vec![c(0, 0, 0)])]);
        validate(vec![(u(1, 0, 0), vec![c(0, 0, 0)]), (u(1, 1, 1), vec![c(0, 0, 0)])]);
        validate(vec![(u(1, 0, 0), vec![c(0, 0, 0)]), (u(2, 2, 3), vec![c(0, 0, 0)])]);
    }

    #[test]
    fn a_tile_covered_by_its_children_draws_nothing() {
        validate(vec![
            // Mask is empty (== not rendered!) because we have four covering
            // children.
            (u(0, 0, 0), vec![]),
            // All four covering children
            (u(1, 0, 0), vec![c(0, 0, 0)]),
            (u(1, 0, 1), vec![c(0, 0, 0)]),
            (u(1, 1, 0), vec![c(0, 0, 0)]),
            (u(1, 1, 1), vec![c(0, 0, 0)]),
        ]);
    }

    #[test]
    fn a_tile_draws_the_parts_its_children_leave_uncovered() {
        validate(vec![
            // Only render the three children that aren't covering the other
            // tile.
            (u(0, 0, 0), vec![c(1, 0, 1), c(1, 1, 0), c(1, 1, 1)]),
            (u(1, 0, 0), vec![c(0, 0, 0)]),
        ]);
    }

    #[test]
    fn descendants_at_several_zooms_carve_up_their_ancestors() {
        validate(vec![
            (u(0, 0, 0), vec![c(1, 0, 1), c(1, 1, 0), c(2, 2, 3), c(2, 3, 2), c(3, 6, 7), c(3, 7, 6)]),
            (UnwrappedTileID::with_wrap(0, c(1, 0, 0)), vec![c(0, 0, 0)]),
            (UnwrappedTileID::with_wrap(0, c(2, 2, 2)), vec![c(0, 0, 0)]),
            (UnwrappedTileID::with_wrap(0, c(3, 7, 7)), vec![c(0, 0, 0)]),
            (UnwrappedTileID::with_wrap(0, c(3, 6, 6)), vec![c(0, 0, 0)]),
        ]);

        validate(vec![
            (
                u(0, 0, 0),
                vec![
                    c(1, 0, 1),
                    c(1, 1, 0),
                    c(1, 1, 1),
                    c(2, 0, 0),
                    c(2, 0, 1),
                    c(2, 1, 0),
                    c(3, 2, 3),
                    c(3, 3, 2),
                    c(3, 3, 3),
                    c(4, 4, 5),
                    c(4, 5, 4),
                    c(4, 5, 5),
                ],
            ),
            (u(4, 4, 4), vec![c(0, 0, 0)]),
        ]);

        validate(vec![
            (u(12, 1028, 1456), vec![c(1, 1, 1), c(2, 3, 0), c(2, 3, 1)]),
            (u(13, 2056, 2912), vec![c(1, 0, 1), c(1, 1, 0), c(1, 1, 1)]),
            (u(13, 2056, 2913), vec![c(1, 0, 0), c(1, 1, 0), c(1, 1, 1)]),
            (u(14, 4112, 5824), vec![c(0, 0, 0)]),
            (u(14, 4112, 5827), vec![c(0, 0, 0)]),
            (u(14, 4114, 5824), vec![c(0, 0, 0)]),
            (u(14, 4114, 5825), vec![c(0, 0, 0)]),
        ]);
    }

    #[test]
    fn empty_and_uncovered_occluders_carve_ancestors_without_needing_masks() {
        let renderables = vec![(u(0, 0, 0), true), (u(1, 0, 0), false)];
        let occluders = vec![u(0, 0, 0), u(1, 0, 0), u(1, 1, 1)];
        let mut masks = Vec::new();
        update_tile_masks(&renderables, &occluders, &mut masks);
        assert_eq!(vec![[c(1, 0, 1), c(1, 1, 0)].into_iter().collect(), TileMask::Whole], masks);
    }
}
