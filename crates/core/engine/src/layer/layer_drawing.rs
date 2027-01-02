//! What the engine keeps of a layer's tiles between frames: its value of
//! each tile it draws, a value of the layer's type, in a [`TileMap`], which
//! also says what the tile's value was made from and what of that bucket's
//! vertex data changed since, and the tile's previous value, which the next
//! value the layer makes of the tile may take from. The frame and every
//! drape the layer draws in draw the same values.

use std::any::Any;
use std::marker::PhantomData;
use std::ops::BitOrAssign;

use mln_style::hash::HashMap;

use crate::draw::identity::SimpleIdentity;
use crate::tile::OverscaledTileID;
/// What of a bucket's vertex data changed since a tile's draws copied it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketChanges {
    /// The values of the paint properties that read feature state.
    pub paint: bool,
    /// The opacities that placement sets.
    pub opacity: bool,
    /// The positions that placement moves, such as of labels along lines or
    /// at variable anchors.
    pub dynamic: bool,
    /// Which triangles the bucket draws and in what order.
    pub sort: bool,
}

impl BucketChanges {
    /// Everything changed.
    pub const ALL: BucketChanges = BucketChanges { paint: true, opacity: true, dynamic: true, sort: true };

    /// Whether anything changed.
    #[must_use]
    pub fn any(self) -> bool {
        self != BucketChanges::default()
    }
}

impl BitOrAssign for BucketChanges {
    fn bitor_assign(&mut self, other: BucketChanges) {
        self.paint |= other.paint;
        self.opacity |= other.opacity;
        self.dynamic |= other.dynamic;
        self.sort |= other.sort;
    }
}

/// The buckets whose vertex data changed, by canonical bucket id (for feature
/// state / paint changes shared across all world copies) and by `(bucket, wrap)`
/// (for placement changes specific to one world copy).
#[derive(Default)]
pub struct ChangedBuckets {
    canonical: HashMap<SimpleIdentity, BucketChanges>,
    wrapped: HashMap<(SimpleIdentity, i16), BucketChanges>,
}

impl ChangedBuckets {
    /// Records that `changes` of `bucket` changed across every world copy.
    pub fn mark(&mut self, bucket: SimpleIdentity, changes: BucketChanges) {
        if changes.any() {
            *self.canonical.entry(bucket).or_default() |= changes;
        }
    }

    /// Records that `changes` of `bucket` changed for world copy `wrap`.
    pub fn mark_wrap(&mut self, bucket: SimpleIdentity, wrap: i16, changes: BucketChanges) {
        if changes.any() {
            *self.wrapped.entry((bucket, wrap)).or_default() |= changes;
        }
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.canonical.is_empty() && self.wrapped.is_empty()
    }

    /// Whether `bucket` changed globally or for world copy `wrap`.
    #[must_use]
    pub(crate) fn contains_for(&self, bucket: SimpleIdentity, wrap: i16) -> bool {
        self.canonical.contains_key(&bucket) || self.wrapped.contains_key(&(bucket, wrap))
    }

    fn get(&self, bucket: SimpleIdentity, wrap: i16) -> Option<BucketChanges> {
        let mut combined = BucketChanges::default();
        if let Some(&changes) = self.canonical.get(&bucket) {
            combined |= changes;
        }
        if let Some(&changes) = self.wrapped.get(&(bucket, wrap)) {
            combined |= changes;
        }
        combined.any().then_some(combined)
    }
}

/// What the tile showed a layer that its value was made from: the
/// identity of its bucket, or of its raster or raster-dem contents, with the
/// generations of their mask or mesh and of their DEM's border.
pub(crate) type MadeFrom = (SimpleIdentity, [u64; 2]);

/// What the engine keeps of a tile a layer draws, whatever the layer's type.
#[derive(Default)]
struct TileState {
    /// What the tile's value was made from, `None` until the engine first
    /// sees the tile show the layer something.
    made_from: Option<MadeFrom>,
    /// What of the bucket's vertex data changed since the draws copied it.
    changes: BucketChanges,
    /// Whether `Layer::tile` has already been called for the current
    /// `made_from` and layer evaluation (including when it returned `None`).
    tile_built: bool,
}

/// Maximum number of recently departed populated tiles retained per layer so
/// tiles rotating temporarily out of the view frustum (e.g. pitched orbits)
/// keep their GPU meshes, dynamic buffers, and bind groups without rebuilding.
const MAX_OFFSCREEN_TILES: usize = 32;

/// Non-generic metadata for recently departed tiles retained in a [`TileMap`].
#[derive(Default)]
struct OffscreenSet {
    ids: Vec<OverscaledTileID>,
    states: Vec<TileState>,
    stamps: Vec<u64>,
    clock: u64,
}

impl OffscreenSet {
    fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    fn next_stamp(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn store(&mut self, id: OverscaledTileID, state: TileState, stamp: u64) -> Option<usize> {
        if let Some(pos) = self.ids.iter().position(|&existing| existing == id) {
            if let Some(dst) = self.states.get_mut(pos) {
                *dst = state;
            }
            if let Some(dst) = self.stamps.get_mut(pos) {
                *dst = stamp;
            }
            Some(pos)
        } else {
            self.ids.push(id);
            self.states.push(state);
            self.stamps.push(stamp);
            None
        }
    }

    fn take(&mut self, id: &OverscaledTileID) -> Option<(usize, TileState)> {
        let pos = self.ids.iter().position(|existing| existing == id)?;
        self.ids.swap_remove(pos);
        self.stamps.swap_remove(pos);
        let state = self.states.swap_remove(pos);
        Some((pos, state))
    }

    fn evict_one(&mut self) -> Option<usize> {
        if self.ids.len() <= MAX_OFFSCREEN_TILES {
            return None;
        }
        let oldest = self.stamps.iter().enumerate().min_by_key(|&(_, &stamp)| stamp).map(|(index, _)| index)?;
        self.ids.swap_remove(oldest);
        self.stamps.swap_remove(oldest);
        self.states.swap_remove(oldest);
        Some(oldest)
    }

    fn clear(&mut self) {
        self.ids.clear();
        self.states.clear();
        self.stamps.clear();
    }

    fn shift_wraps(&mut self, wrap_delta: i16) {
        for id in &mut self.ids {
            *id = id.shifted(wrap_delta);
        }
    }

    fn mark_changed(&mut self, changed: &ChangedBuckets) {
        for (id, state) in self.ids.iter().zip(&mut self.states) {
            if let Some(changes) = state.made_from.and_then(|(bucket, _)| changed.get(bucket, id.wrap)) {
                state.changes |= changes;
            }
        }
    }

    fn reset_built(&mut self) {
        for state in &mut self.states {
            state.tile_built = false;
        }
    }
}

/// The frame's tiles a layer draws, in id order, each with its
/// [`TileState`]: the part of a [`TileMap`] that doesn't depend on what the
/// layer keeps of a tile.
#[derive(Default)]
struct TileSet {
    /// The tiles' ids, in order.
    ids: Vec<OverscaledTileID>,
    /// Each tile's state, at the tile's index.
    states: Vec<TileState>,
    /// Recently departed tiles retained for reuse if they re-enter the view.
    offscreen: OffscreenSet,
    /// How the tiles' indexes last changed.
    moves: TileMoves,
    /// The ids that `set_tiles` makes the set's; after it, the ids the set
    /// had, whose memory the next change reuses.
    incoming: Vec<OverscaledTileID>,
    /// The index after the tile that [`find`](Self::find) last found,
    /// where it looks first.
    next: usize,
}

/// How the indexes of a set's tiles change, as swaps of the values at them
/// that move the values of the tiles that stay to their new indexes.
#[derive(Default)]
struct TileMoves {
    /// The swaps: `swaps[..split]` before the values beyond `kept` leave, and
    /// the others after the new tiles' values fill the indexes up to `len`.
    swaps: Vec<(usize, usize)>,
    /// Indexes in the new tile set that were not present in the old set.
    entered: Vec<usize>,
    split: usize,
    kept: usize,
    len: usize,
}

impl TileMoves {
    /// Moves the kept tiles' values to `0..self.kept` and the departing tiles'
    /// values to `self.kept..`.
    fn apply_before<V>(&self, values: &mut [V]) {
        for &(a, b) in &self.swaps[..self.split] {
            values.swap(a, b);
        }
    }

    /// Grows `values` (already truncated to `self.kept`) to `self.len` with
    /// `fill()` and moves the kept tiles' values to their final indexes.
    fn apply_after<V>(&self, values: &mut Vec<V>, fill: impl FnMut() -> V) {
        values.resize_with(self.len, fill);
        for &(a, b) in &self.swaps[self.split..] {
            values.swap(a, b);
        }
    }
}

impl TileSet {
    /// Prepares `incoming` to become the set's tiles: computes `moves` and
    /// partitions `self.ids` and `self.states` so kept tiles sit in
    /// `0..moves.kept` and departing tiles sit in `moves.kept..`. Returns
    /// whether the tile set changed.
    fn prepare_set_tiles(&mut self) -> bool {
        // `self.ids` is already sorted and deduplicated, so an exact match
        // avoids sorting and deduplicating on the common unchanged-cover path.
        if self.ids == self.incoming {
            return false;
        }
        // The stable sort, which the renderer's other sorts of tile ids
        // share, allocates nothing for a frame's tens of tiles.
        self.incoming.sort();
        self.incoming.dedup();
        if self.ids == self.incoming {
            return false;
        }
        let (ids, incoming, moves) = (&self.ids, &self.incoming, &mut self.moves);
        moves.swaps.clear();
        moves.entered.clear();
        // The tiles that stay move to the front, in order, ahead of those
        // that leave...
        let mut kept = 0;
        for (old, _) in kept_tiles(ids, incoming) {
            if kept != old {
                moves.swaps.push((kept, old));
            }
            kept += 1;
        }
        moves.split = moves.swaps.len();
        moves.kept = kept;
        moves.len = incoming.len();
        // ...and then, from the last to the first, to their new indexes,
        // whose values are the new tiles' until then.
        let mut next_new = 0;
        for (rank, (_, new)) in kept_tiles(ids, incoming).enumerate() {
            moves.entered.extend(next_new..new);
            next_new = new + 1;
            if rank != new {
                moves.swaps.push((new, rank));
            }
        }
        moves.entered.extend(next_new..incoming.len());
        moves.swaps[moves.split..].reverse();
        moves.apply_before(&mut self.ids);
        moves.apply_before(&mut self.states);
        true
    }

    /// Moves the tiles' states to the tiles `wrap_delta` world copies east of
    /// theirs. The cover clamps root wraps tightly around the camera, so a wrap
    /// jump never overflows `i16` and shifting uniformly preserves sorted order.
    fn shift_wraps(&mut self, wrap_delta: i16) {
        for id in &mut self.ids {
            *id = id.shifted(wrap_delta);
        }
        self.offscreen.shift_wraps(wrap_delta);
    }

    /// The index of `tile_id`, if it is one of the set's.
    fn index_of(&self, tile_id: &OverscaledTileID) -> Option<usize> {
        self.ids.binary_search(tile_id).ok()
    }

    /// [`index_of`](Self::index_of), looking first at the index after the
    /// tile it last found: the engine readies a layer's tile values and the
    /// layer then makes its draws of them in the same order, the tiles' id
    /// order for most layer types.
    fn find(&mut self, tile_id: &OverscaledTileID) -> Option<usize> {
        let next = if self.next < self.ids.len() { self.next } else { 0 };
        let index = match self.ids.get(next) {
            Some(id) if id == tile_id => next,
            _ => self.index_of(tile_id)?,
        };
        self.next = index + 1;
        Some(index)
    }

    fn clear(&mut self) {
        self.ids.clear();
        self.states.clear();
        self.offscreen.clear();
    }

    fn mark_changed(&mut self, changed: &ChangedBuckets) -> bool {
        let mut any = false;
        for (id, state) in self.ids.iter().zip(&mut self.states) {
            if let Some(changes) = state.made_from.and_then(|(bucket, _)| changed.get(bucket, id.wrap)) {
                state.changes |= changes;
                any = true;
            }
        }
        self.offscreen.mark_changed(changed);
        any
    }

    fn reset_built(&mut self) {
        for state in &mut self.states {
            state.tile_built = false;
        }
        self.offscreen.reset_built();
    }

    fn clear_offscreen(&mut self) {
        self.offscreen.clear();
    }
}

/// The tiles of both `old` and `new`, sorted ids, each with its index in
/// `old` and in `new`, in order.
fn kept_tiles<'a>(
    old: &'a [OverscaledTileID],
    new: &'a [OverscaledTileID],
) -> impl Iterator<Item = (usize, usize)> + 'a {
    let mut old_index = 0;
    new.iter().enumerate().filter_map(move |(new_index, id)| {
        while old.get(old_index).is_some_and(|old_id| old_id < id) {
            old_index += 1;
        }
        (old.get(old_index) == Some(id)).then_some((old_index, new_index))
    })
}

/// Type-erased tile slot storing heap-boxed tile values (`Box<dyn Any>`),
/// keeping [`RawTileMap`] non-generic across all built-in and dynamic layers.
#[derive(Default)]
struct RawSlot {
    value: Option<Box<dyn Any>>,
    previous: Option<Box<dyn Any>>,
}

impl RawSlot {
    fn is_populated(&self) -> bool {
        self.value.is_some() || self.previous.is_some()
    }

    fn retire(&mut self) {
        if let Some(value) = self.value.take() {
            self.previous = Some(value);
        }
    }

    fn clear(&mut self) {
        self.value = None;
        self.previous = None;
    }
}

/// Non-generic storage backing every layer's per-tile values so tile-set
/// maintenance and offscreen caching compile once across every layer type.
#[derive(Default)]
pub(crate) struct RawTileMap {
    set: TileSet,
    /// Each tile's values, at the tile's index in the set.
    values: Vec<RawSlot>,
    /// Values of recently departed tiles, parallel to `set.offscreen`.
    offscreen_values: Vec<RawSlot>,
}

impl RawTileMap {
    pub(crate) fn clear_incoming(&mut self) {
        self.set.incoming.clear();
    }

    pub(crate) fn set_tiles_from_slice(&mut self, tiles: &[OverscaledTileID], retain_offscreen: bool) -> bool {
        self.set.incoming.clear();
        self.set.incoming.extend_from_slice(tiles);
        self.apply_set_tiles(retain_offscreen)
    }

    pub(crate) fn set_tiles_with_cache(
        &mut self,
        tiles: impl IntoIterator<Item = OverscaledTileID>,
        retain_offscreen: bool,
    ) -> bool {
        self.set.incoming.clear();
        self.set.incoming.extend(tiles);
        self.apply_set_tiles(retain_offscreen)
    }

    /// Applies the tile ids already collected into `self.set.incoming`.
    pub(crate) fn apply_set_tiles(&mut self, retain_offscreen: bool) -> bool {
        if !retain_offscreen && !self.set.offscreen.is_empty() {
            self.set.clear_offscreen();
            self.offscreen_values.clear();
        }
        if !self.set.prepare_set_tiles() {
            return false;
        }
        self.set.moves.apply_before(&mut self.values);
        let kept = self.set.moves.kept;
        let TileSet { ids, states, offscreen, moves, incoming, .. } = &mut self.set;
        if kept < self.values.len() {
            if retain_offscreen {
                let stamp = offscreen.next_stamp();
                for ((id, state), slot) in ids.drain(kept..).zip(states.drain(kept..)).zip(self.values.drain(kept..)) {
                    if slot.is_populated() {
                        if let Some(pos) = offscreen.store(id, state, stamp) {
                            if let Some(dst) = self.offscreen_values.get_mut(pos) {
                                *dst = slot;
                            }
                        } else {
                            self.offscreen_values.push(slot);
                        }
                    }
                }
            } else {
                ids.truncate(kept);
                states.truncate(kept);
                self.values.truncate(kept);
            }
        }
        std::mem::swap(ids, incoming);
        moves.apply_after(states, TileState::default);
        moves.apply_after(&mut self.values, RawSlot::default);
        if retain_offscreen && !offscreen.is_empty() {
            for &index in &moves.entered {
                let Some(&id) = ids.get(index) else { continue };
                if let Some((pos, state)) = offscreen.take(&id) {
                    if let Some(dst_state) = states.get_mut(index) {
                        *dst_state = state;
                    }
                    let slot = self.offscreen_values.swap_remove(pos);
                    if let Some(dst_slot) = self.values.get_mut(index) {
                        *dst_slot = slot;
                    }
                }
            }
            while let Some(evicted) = offscreen.evict_one() {
                self.offscreen_values.swap_remove(evicted);
            }
        }
        true
    }

    #[must_use]
    pub(crate) fn has_offscreen(&self) -> bool {
        !self.set.offscreen.is_empty()
    }

    pub(crate) fn retain_offscreen(&mut self, keep: &mut dyn FnMut(&OverscaledTileID) -> bool) {
        let offscreen = &mut self.set.offscreen;
        let mut i = 0;
        while i < offscreen.ids.len() {
            if keep(&offscreen.ids[i]) {
                i += 1;
            } else {
                offscreen.ids.swap_remove(i);
                offscreen.states.swap_remove(i);
                offscreen.stamps.swap_remove(i);
                self.offscreen_values.swap_remove(i);
            }
        }
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.set.ids.is_empty()
    }

    pub(crate) fn clear_tiles(&mut self) {
        self.set.clear();
        self.values.clear();
        self.offscreen_values.clear();
    }

    pub(crate) fn clear_offscreen(&mut self) {
        self.set.clear_offscreen();
        self.offscreen_values.clear();
    }

    pub(crate) fn shift_wraps(&mut self, wrap_delta: i16) {
        self.set.shift_wraps(wrap_delta);
    }

    pub(crate) fn mark_changed(&mut self, changed: &ChangedBuckets) -> bool {
        self.set.mark_changed(changed)
    }

    pub(crate) fn reset_built(&mut self) {
        self.set.reset_built();
    }

    pub(crate) fn clear(&mut self) {
        self.values.fill_with(RawSlot::default);
        self.set.offscreen.clear();
        self.offscreen_values.clear();
        self.set.reset_built();
    }

    pub(crate) fn retire(&mut self) {
        self.values.iter_mut().for_each(RawSlot::retire);
        self.set.offscreen.clear();
        self.offscreen_values.clear();
        self.set.reset_built();
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_tile(&self, tile_id: &OverscaledTileID) -> bool {
        self.set.index_of(tile_id).is_some()
    }

    #[inline]
    #[must_use]
    pub(crate) fn get_any(&self, tile_id: &OverscaledTileID) -> Option<&dyn Any> {
        self.values.get(self.set.index_of(tile_id)?)?.value.as_deref()
    }

    #[inline]
    #[must_use]
    pub(crate) fn get_any_at(&self, index: usize) -> Option<&dyn Any> {
        self.values.get(index)?.value.as_deref()
    }

    #[inline]
    pub(crate) fn get_any_mut(&mut self, tile_id: &OverscaledTileID) -> Option<&mut dyn Any> {
        self.values.get_mut(self.set.find(tile_id)?)?.value.as_deref_mut()
    }

    #[inline]
    pub(crate) fn get_box_mut(&mut self, tile_id: &OverscaledTileID) -> Option<&mut Box<dyn Any>> {
        self.values.get_mut(self.set.find(tile_id)?)?.value.as_mut()
    }

    pub(crate) fn drop_value(&mut self, tile_id: &OverscaledTileID) {
        if let Some(slot) = self.set.find(tile_id).and_then(|index| self.values.get_mut(index)) {
            slot.clear();
        }
    }

    pub(crate) fn entries_raw(&mut self) -> impl Iterator<Item = (OverscaledTileID, RawTileEntry<'_>)> {
        let TileSet { ids, states, .. } = &mut self.set;
        ids.iter()
            .enumerate()
            .zip(states)
            .zip(&mut self.values)
            .map(|(((index, &id), state), slot)| (id, RawTileEntry { index, state, slot }))
    }

    #[inline]
    pub(crate) fn take_changes_any(&mut self, tile_id: &OverscaledTileID) -> Option<(BucketChanges, &mut dyn Any)> {
        let index = self.set.find(tile_id)?;
        let changes = std::mem::take(&mut self.set.states.get_mut(index)?.changes);
        Some((changes, self.values.get_mut(index)?.value.as_deref_mut()?))
    }

    #[inline]
    pub(crate) fn entry_raw(&mut self, tile_id: &OverscaledTileID) -> Option<RawTileEntry<'_>> {
        let index = self.set.find(tile_id)?;
        Some(RawTileEntry { index, state: self.set.states.get_mut(index)?, slot: self.values.get_mut(index)? })
    }
}

/// Non-generic entry handle inside a [`RawTileMap`].
pub(crate) struct RawTileEntry<'a> {
    index: usize,
    state: &'a mut TileState,
    slot: &'a mut RawSlot,
}

impl RawTileEntry<'_> {
    #[inline]
    #[must_use]
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    #[inline]
    #[must_use]
    pub(crate) fn get_any(&self) -> Option<&dyn Any> {
        self.slot.value.as_deref()
    }

    #[inline]
    pub(crate) fn get_any_mut(&mut self) -> Option<&mut dyn Any> {
        self.slot.value.as_deref_mut()
    }

    pub(crate) fn set_any(&mut self, value: Option<Box<dyn Any>>) {
        self.slot.value = value;
    }

    pub(crate) fn retire(&mut self) {
        self.slot.retire();
        self.state.tile_built = false;
    }

    #[must_use]
    pub(crate) fn tile_built(&self) -> bool {
        self.state.tile_built
    }

    pub(crate) fn mark_tile_built(&mut self) {
        self.state.tile_built = true;
    }

    #[must_use]
    pub(crate) fn has_changes(&self) -> bool {
        self.state.changes.any()
    }

    pub(crate) fn take_previous_any(&mut self) -> Option<Box<dyn Any>> {
        self.slot.previous.take()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn made_from(&self) -> Option<MadeFrom> {
        self.state.made_from
    }

    pub(crate) fn show(&mut self, made_from: Option<MadeFrom>) -> bool {
        match made_from {
            None => {
                let changed = self.state.made_from.take().is_some() || self.slot.value.is_some();
                self.slot.clear();
                self.state.changes = BucketChanges::default();
                self.state.tile_built = false;
                changed
            }
            Some(made_from) if self.state.made_from != Some(made_from) => {
                if self.state.made_from.is_some() {
                    self.retire();
                }
                self.state.made_from = Some(made_from);
                self.state.changes = BucketChanges::default();
                self.state.tile_built = false;
                true
            }
            Some(_) => false,
        }
    }

    pub(crate) fn take_changes(&mut self) -> BucketChanges {
        std::mem::take(&mut self.state.changes)
    }
}

/// A layer's values of the frame's tiles, which the engine keeps, by tile id:
/// what each tile's value was made from and what of its bucket changed
/// since, and the value, a `T` of the layer's type, from when the layer
/// makes one ([`TypedLayer::tile`]). A value that the map retires, rather
/// than drops, stays as the tile's previous value until the layer makes the
/// tile's next one, which takes it, or the tile leaves.
///
/// [`TypedLayer::tile`]: crate::layer::render_layer::TypedLayer::tile
pub struct TileMap<T: 'static> {
    raw: RawTileMap,
    _marker: PhantomData<fn() -> T>,
}

impl<T: 'static> Default for TileMap<T> {
    fn default() -> Self {
        TileMap { raw: RawTileMap::default(), _marker: PhantomData }
    }
}

impl<T: 'static> TileMap<T> {
    pub(crate) fn raw_mut(&mut self) -> &mut RawTileMap {
        &mut self.raw
    }

    /// Makes `tiles`, the frame's tiles of the layer in any order, those the
    /// map has entries for, keeping entries for tiles it already had. When
    /// `retain_offscreen` is `true`, departed tiles are kept in a bounded
    /// offscreen cache and restored on re-entry; otherwise departing and
    /// existing offscreen entries are dropped immediately. Returns whether the
    /// active set of tiles changed.
    pub(crate) fn set_tiles_with_cache(
        &mut self,
        tiles: impl IntoIterator<Item = OverscaledTileID>,
        retain_offscreen: bool,
    ) -> bool {
        self.raw.clear_incoming();
        self.raw.set.incoming.extend(tiles);
        self.raw.apply_set_tiles(retain_offscreen)
    }

    /// Shorthand for [`set_tiles_with_cache`](Self::set_tiles_with_cache) with
    /// offscreen retention enabled.
    pub(crate) fn set_tiles(&mut self, tiles: impl IntoIterator<Item = OverscaledTileID>) -> bool {
        self.set_tiles_with_cache(tiles, true)
    }

    /// Whether the map currently holds any offscreen cached entries.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_offscreen(&self) -> bool {
        self.raw.has_offscreen()
    }

    /// Retains only offscreen cached entries whose tile id satisfies `keep`.
    #[cfg(test)]
    pub(crate) fn retain_offscreen(&mut self, mut keep: impl FnMut(&OverscaledTileID) -> bool) {
        self.raw.retain_offscreen(&mut keep);
    }

    /// Whether the map has no tiles.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Drops the entries of the tiles and any offscreen cached entries.
    pub(crate) fn clear_tiles(&mut self) {
        self.raw.clear_tiles();
    }

    /// Drops any offscreen cached entries while preserving active tiles.
    pub(crate) fn clear_offscreen(&mut self) {
        self.raw.clear_offscreen();
    }

    /// Moves the tiles' entries to the tiles `wrap_delta` world copies east
    /// of theirs.
    pub(crate) fn shift_wraps(&mut self, wrap_delta: i16) {
        self.raw.shift_wraps(wrap_delta);
    }

    /// Adds `changed` to the changes of the tiles whose values were made from
    /// a bucket in it. Returns whether any active tile in this map was
    /// affected.
    pub(crate) fn mark_changed(&mut self, changed: &ChangedBuckets) -> bool {
        self.raw.mark_changed(changed)
    }

    /// Marks every tile's cached value as needing a fresh `Layer::tile` check
    /// if it currently holds `None`.
    pub(crate) fn reset_built(&mut self) {
        self.raw.reset_built();
    }

    /// Drops the tiles' values, their previous ones, and any offscreen cached
    /// entries. The active tiles' entries stay.
    pub fn clear(&mut self) {
        self.raw.clear();
    }

    /// Makes the active tiles' values their previous ones and drops offscreen
    /// cached entries. The active tiles' entries stay.
    pub(crate) fn retire(&mut self) {
        self.raw.retire();
    }

    /// Whether `tile_id` is one of the frame's tiles of the layer.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_tile(&self, tile_id: &OverscaledTileID) -> bool {
        self.raw.has_tile(tile_id)
    }

    /// What the layer keeps of `tile_id`, if the tile is one of the frame's
    /// and the layer keeps anything of it.
    #[inline]
    #[must_use]
    pub fn get(&self, tile_id: &OverscaledTileID) -> Option<&T> {
        self.raw.get_any(tile_id)?.downcast_ref()
    }

    /// What the layer keeps of the tile at `index` (from [`TileEntry::index`]),
    /// if the layer keeps anything of it.
    #[inline]
    #[must_use]
    pub fn get_at(&self, index: usize) -> Option<&T> {
        self.raw.get_any_at(index)?.downcast_ref()
    }

    /// What the layer keeps of `tile_id`, if the tile is one of the frame's
    /// and the layer keeps anything of it.
    #[inline]
    pub fn get_mut(&mut self, tile_id: &OverscaledTileID) -> Option<&mut T> {
        self.raw.get_any_mut(tile_id)?.downcast_mut()
    }

    /// Drops what the layer keeps of `tile_id`, its previous value too.
    pub fn drop_value(&mut self, tile_id: &OverscaledTileID) {
        self.raw.drop_value(tile_id);
    }

    /// The tiles, in order, each with its entry handle.
    pub(crate) fn entries(&mut self) -> impl Iterator<Item = (OverscaledTileID, TileEntry<'_, T>)> {
        self.raw.entries_raw().map(|(id, raw)| (id, TileEntry { raw, _marker: PhantomData }))
    }

    /// The value of `tile_id`, with what of its bucket changed since the
    /// value last copied it, which the layer is about to copy again; `None`
    /// if the tile isn't one of the frame's or the layer keeps no value of
    /// it. Takes the changes either way.
    #[inline]
    pub fn take_changes(&mut self, tile_id: &OverscaledTileID) -> Option<(BucketChanges, &mut T)> {
        let (changes, value) = self.raw.take_changes_any(tile_id)?;
        Some((changes, value.downcast_mut()?))
    }

    /// The entry of `tile_id`, if the tile is one of the frame's.
    #[inline]
    pub fn entry(&mut self, tile_id: &OverscaledTileID) -> Option<TileEntry<'_, T>> {
        Some(TileEntry { raw: self.raw.entry_raw(tile_id)?, _marker: PhantomData })
    }
}

/// The entry of a tile in a [`TileMap`]. Allocates its boxed value only when
/// populated via [`set`](Self::set).
pub struct TileEntry<'a, T: 'static> {
    raw: RawTileEntry<'a>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: 'static> TileEntry<'_, T> {
    /// The entry's stable index within the current tile set, for O(1) lookup
    /// via [`TileMap::get_at`].
    #[inline]
    #[must_use]
    pub fn index(&self) -> usize {
        self.raw.index()
    }

    /// What the layer keeps of the tile, if anything.
    #[inline]
    #[must_use]
    pub fn get(&self) -> Option<&T> {
        self.raw.get_any()?.downcast_ref()
    }

    /// Mutable access to what the layer keeps of the tile, if anything.
    #[inline]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        self.raw.get_any_mut()?.downcast_mut()
    }

    /// Returns a mutable reference to what the layer keeps of the tile,
    /// populating it with `f` if empty.
    #[inline]
    pub fn get_or_insert_with(&mut self, f: impl FnOnce() -> T) -> Option<&mut T> {
        self.raw.slot.value.get_or_insert_with(|| Box::new(f())).downcast_mut()
    }

    /// Sets what the layer keeps of the tile.
    #[inline]
    pub fn set(&mut self, value: Option<T>) {
        self.raw.set_any(match value {
            Some(v) => Some(Box::new(v)),
            None => None,
        });
    }

    /// Makes the tile's value, if it has one, its previous one.
    #[inline]
    pub(crate) fn retire(&mut self) {
        self.raw.retire();
    }

    /// Whether `Layer::tile` has already been called for this tile's current
    /// `made_from` and layer evaluation.
    #[inline]
    #[must_use]
    pub(crate) fn tile_built(&self) -> bool {
        self.raw.tile_built()
    }

    /// Records that `Layer::tile` has been called for this tile.
    #[inline]
    pub(crate) fn mark_tile_built(&mut self) {
        self.raw.mark_tile_built();
    }

    /// Whether the tile's bucket has pending vertex-data changes.
    #[inline]
    #[must_use]
    pub(crate) fn has_changes(&self) -> bool {
        self.raw.has_changes()
    }

    /// Takes the tile's previous value, for the layer's next value of the
    /// tile.
    #[inline]
    pub(crate) fn take_previous(&mut self) -> Option<T> {
        self.raw.take_previous_any()?.downcast::<T>().ok().map(|v| *v)
    }

    /// What the tile's value was made from, if the engine saw it show the
    /// layer something.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn made_from(&self) -> Option<MadeFrom> {
        self.raw.made_from()
    }

    /// Records what the tile shows the layer: `made_from`, or `None` for
    /// nothing. The tile's value drops for nothing, with its previous one,
    /// and retires where it was made from something else, which drops the
    /// changes of what it was made from too. Returns whether what the tile
    /// shows changed.
    #[inline]
    pub(crate) fn show(&mut self, made_from: Option<MadeFrom>) -> bool {
        self.raw.show(made_from)
    }

    /// What of the tile's bucket changed since its value last copied it,
    /// which the layer is about to copy again.
    #[inline]
    pub fn take_changes(&mut self) -> BucketChanges {
        self.raw.take_changes()
    }
}

#[cfg(test)]
mod tests {
    use super::{BucketChanges, ChangedBuckets, TileMap};
    use crate::draw::identity::SimpleIdentity;
    use crate::tile::OverscaledTileID;

    /// Sets what `tiles` keeps of `tile_id` to `value`, if the tile is one
    /// of the map's; returns whether it is.
    fn set<T: 'static>(tiles: &mut TileMap<T>, tile_id: &OverscaledTileID, value: T) -> bool {
        tiles.entry(tile_id).map(|mut entry| entry.set(Some(value))).is_some()
    }

    /// The bucket that the value of `tile_id` in `tiles` was made from.
    fn bucket_of<T: 'static>(tiles: &mut TileMap<T>, tile_id: &OverscaledTileID) -> Option<SimpleIdentity> {
        Some(tiles.entry(tile_id)?.made_from()?.0)
    }

    /// Records that `tile_id` shows `bucket` in `tiles`; returns whether the
    /// tile is one of the map's.
    fn show<T: 'static>(tiles: &mut TileMap<T>, tile_id: &OverscaledTileID, bucket: SimpleIdentity) -> bool {
        tiles.entry(tile_id).map(|mut entry| entry.show(Some((bucket, [0, 0])))).is_some()
    }

    /// A tile's changes are those of the bucket its draws were built from,
    /// until the draws take them; a tile that leaves the frame
    /// takes its entry with it.
    #[test]
    fn changes_follow_the_tiles_bucket() {
        let (tile, other) = (OverscaledTileID::with_zxy(1, 0, 1, 1, 0), OverscaledTileID::with_zxy(1, 0, 1, 0, 0));
        let (bucket, other_bucket) = (SimpleIdentity::new(), SimpleIdentity::new());
        let mut tiles = TileMap::<()>::default();
        tiles.set_tiles([tile, other]);
        assert!(show(&mut tiles, &tile, bucket));
        assert!(show(&mut tiles, &tile, bucket));
        assert!(show(&mut tiles, &other, other_bucket));

        let mut changed = ChangedBuckets::default();
        changed.mark(bucket, BucketChanges { paint: true, ..BucketChanges::default() });
        changed.mark(bucket, BucketChanges { sort: true, ..BucketChanges::default() });
        tiles.mark_changed(&changed);

        let mut take = |tile_id| tiles.entry(tile_id).map(|mut entry| entry.take_changes());
        assert_eq!(Some(BucketChanges { paint: true, sort: true, ..BucketChanges::default() }), take(&tile));
        assert_eq!(Some(BucketChanges::default()), take(&tile));
        assert_eq!(Some(BucketChanges::default()), take(&other));

        tiles.set_tiles([other]);
        assert!(!tiles.has_tile(&tile));
        assert_eq!(Some(other_bucket), bucket_of(&mut tiles, &other));
        tiles.shift_wraps(1);
        assert_eq!(Some(other_bucket), bucket_of(&mut tiles, &other.unwrap_to(1)));
    }

    /// A tile that shows another bucket, or bucket of another generation,
    /// retires its value and drops the changes of the bucket before; one
    /// that shows nothing drops its value and its previous one.
    #[test]
    fn another_bucket_retires_the_value() {
        let tile = OverscaledTileID::with_zxy(1, 0, 1, 1, 0);
        let (bucket, other_bucket) = (SimpleIdentity::new(), SimpleIdentity::new());
        let mut tiles = TileMap::<u32>::default();
        tiles.set_tiles([tile]);
        assert!(set(&mut tiles, &tile, 1));
        assert!(show(&mut tiles, &tile, bucket));
        assert_eq!(Some(&1), tiles.get(&tile));
        let mut changed = ChangedBuckets::default();
        changed.mark(bucket, BucketChanges { paint: true, ..BucketChanges::default() });
        tiles.mark_changed(&changed);
        assert!(show(&mut tiles, &tile, other_bucket));
        assert!(tiles.get(&tile).is_none());
        assert_eq!(Some(BucketChanges::default()), tiles.entry(&tile).map(|mut entry| entry.take_changes()));
        assert_eq!(Some(1), tiles.entry(&tile).unwrap().take_previous());
        assert_eq!(None, tiles.entry(&tile).unwrap().take_previous());

        assert!(set(&mut tiles, &tile, 2));
        tiles.entry(&tile).unwrap().show(Some((other_bucket, [1, 0])));
        assert!(tiles.get(&tile).is_none());
        assert!(set(&mut tiles, &tile, 3));
        tiles.entry(&tile).unwrap().show(None);
        assert!(tiles.get(&tile).is_none());
        assert_eq!(None, tiles.entry(&tile).unwrap().take_previous());

        assert!(set(&mut tiles, &tile, 4));
        tiles.retire();
        assert!(tiles.get(&tile).is_none());
        assert_eq!(Some(4), tiles.entry(&tile).unwrap().take_previous());
    }

    /// Each tile keeps its value and bucket as tiles before and after it
    /// come and go, and in whatever order the frame gives the tiles.
    #[test]
    fn values_stay_with_their_tiles() {
        let ids: Vec<OverscaledTileID> = (0..6).map(|x| OverscaledTileID::with_zxy(3, 0, 3, x, 2)).collect();
        let mut tiles = TileMap::<u32>::default();
        tiles.set_tiles([ids[4], ids[1], ids[2]]);
        for &i in &[1, 2, 4] {
            assert!(set(&mut tiles, &ids[i], i as u32));
        }
        let bucket = SimpleIdentity::new();
        assert!(show(&mut tiles, &ids[2], bucket));
        tiles.set_tiles([ids[5], ids[2], ids[0], ids[4], ids[3]]);
        let values: Vec<Option<u32>> = ids.iter().map(|id| tiles.get(id).copied()).collect();
        assert_eq!(vec![None, None, Some(2), None, Some(4), None], values);
        assert_eq!(Some(bucket), bucket_of(&mut tiles, &ids[2]));
        assert!(set(&mut tiles, &ids[0], 0));
        tiles.set_tiles([ids[4], ids[0], ids[4]]);
        let values: Vec<Option<u32>> = ids.iter().map(|id| tiles.get(id).copied()).collect();
        assert_eq!(vec![Some(0), None, None, None, Some(4), None], values);
        assert!(!tiles.has_tile(&ids[2]));
    }

    /// Each tile keeps its value and bucket from any set of tiles to any
    /// other.
    #[test]
    fn values_stay_through_every_change() {
        let ids: Vec<OverscaledTileID> = (0..5).map(|x| OverscaledTileID::with_zxy(3, 0, 3, x, 2)).collect();
        let buckets: Vec<SimpleIdentity> = ids.iter().map(|_| SimpleIdentity::new()).collect();
        let subsets = |mask: u32| ids.iter().enumerate().filter(move |(i, _)| mask & (1 << i) != 0).map(|(_, id)| *id);
        let mut tiles = TileMap::<usize>::default();
        for from in 0..32 {
            for to in 0..32 {
                tiles.clear_tiles();
                tiles.set_tiles(subsets(from));
                for (i, id) in ids.iter().enumerate() {
                    show(&mut tiles, id, buckets[i]);
                    set(&mut tiles, id, i);
                }
                tiles.set_tiles(subsets(to).rev());
                let values: Vec<Option<usize>> = ids.iter().map(|id| tiles.get(id).copied()).collect();
                let expected: Vec<Option<usize>> =
                    (0..ids.len()).map(|i| (from & to & (1 << i) != 0).then_some(i)).collect();
                assert_eq!(expected, values, "from {from:05b} to {to:05b}");
                let kept_buckets: Vec<Option<SimpleIdentity>> =
                    ids.iter().map(|id| bucket_of(&mut tiles, id)).collect();
                let expected: Vec<Option<SimpleIdentity>> =
                    (0..ids.len()).map(|i| (from & to & (1 << i) != 0).then_some(buckets[i])).collect();
                assert_eq!(expected, kept_buckets, "from {from:05b} to {to:05b}");
            }
        }
    }

    /// What the layer keeps of a tile moves with the tile across a wrap jump,
    /// and as other tiles come and go, and goes when the tile leaves the frame
    /// or the map is cleared.
    #[test]
    fn caches_follow_their_tiles() {
        let (tile, other) = (OverscaledTileID::with_zxy(1, 0, 1, 1, 0), OverscaledTileID::with_zxy(1, 0, 1, 0, 0));
        let mut tiles = TileMap::<u32>::default();
        tiles.set_tiles([tile, other]);
        assert!(set(&mut tiles, &tile, 1));
        assert!(set(&mut tiles, &other, 2));
        assert!(!set(&mut tiles, &OverscaledTileID::with_zxy(1, 0, 1, 1, 1), 3));

        tiles.shift_wraps(1);
        let moved = tile.unwrap_to(1);
        assert_eq!(Some(&mut 1), tiles.get_mut(&moved));
        tiles.set_tiles([moved]);
        assert!(tiles.get_mut(&other.unwrap_to(1)).is_none());
        tiles.set_tiles([other, moved]);
        assert!(tiles.get_mut(&other).is_none());
        assert_eq!(Some(&1), tiles.get(&moved));
        tiles.set_tiles([moved]);
        assert_eq!(Some(&1), tiles.get(&moved));

        tiles.clear();
        assert!(tiles.has_tile(&moved));
        assert!(tiles.get(&moved).is_none());
    }

    /// A tile that leaves the frame keeps its cached value, bucket, and
    /// pending bucket changes until it re-enters or is evicted or cleared.
    #[test]
    fn offscreen_tiles_retain_values_and_changes_until_reentry() {
        let (tile, other) = (OverscaledTileID::with_zxy(4, 0, 4, 2, 3), OverscaledTileID::with_zxy(4, 0, 4, 5, 3));
        let bucket = SimpleIdentity::new();
        let mut tiles = TileMap::<u32>::default();
        tiles.set_tiles([tile, other]);
        assert!(show(&mut tiles, &tile, bucket));
        assert!(set(&mut tiles, &tile, 42));
        tiles.entry(&tile).unwrap().mark_tile_built();

        // Tile leaves the frame: no longer active, but cached offscreen.
        assert!(tiles.set_tiles([other]));
        assert!(!tiles.has_tile(&tile));

        // Bucket changes while offscreen accumulate without dirtying active tiles.
        let mut changed = ChangedBuckets::default();
        changed.mark(bucket, BucketChanges { dynamic: true, ..BucketChanges::default() });
        assert!(!tiles.mark_changed(&changed));

        // Re-entering restores the value, made_from, tile_built, and pending changes.
        assert!(tiles.set_tiles([tile, other]));
        assert_eq!(Some(&42), tiles.get(&tile));
        assert_eq!(Some(bucket), bucket_of(&mut tiles, &tile));
        assert!(tiles.entry(&tile).unwrap().tile_built());
        assert_eq!(
            Some(BucketChanges { dynamic: true, ..BucketChanges::default() }),
            tiles.entry(&tile).map(|mut entry| entry.take_changes())
        );

        // Wrap jumps move offscreen entries too.
        assert!(tiles.set_tiles([other]));
        tiles.shift_wraps(1);
        let shifted = tile.unwrap_to(1);
        assert!(tiles.set_tiles([shifted, other.unwrap_to(1)]));
        assert_eq!(Some(&42), tiles.get(&shifted));

        // `retire` drops offscreen entries so stale projections/styles don't return.
        assert!(tiles.set_tiles([other.unwrap_to(1)]));
        tiles.retire();
        assert!(tiles.set_tiles([shifted, other.unwrap_to(1)]));
        assert!(tiles.get(&shifted).is_none());
    }

    /// Offscreen retention is bounded and evicts the least-recently departed
    /// tiles once it exceeds the cap.
    #[test]
    fn offscreen_cache_evicts_least_recently_departed() {
        let total = super::MAX_OFFSCREEN_TILES + 10;
        let ids: Vec<OverscaledTileID> = (0..total).map(|i| OverscaledTileID::with_zxy(8, 0, 8, i as u32, 0)).collect();
        let mut tiles = TileMap::<usize>::default();

        for (i, &id) in ids.iter().enumerate() {
            tiles.set_tiles([id]);
            assert!(set(&mut tiles, &id, i));
        }
        // Move the final active tile offscreen too.
        tiles.set_tiles(std::iter::empty());

        // The oldest 10 departed tiles were evicted; the newest MAX_OFFSCREEN_TILES remain.
        tiles.set_tiles(ids.iter().copied());
        for (i, &id) in ids.iter().enumerate() {
            if i < 10 {
                assert_eq!(None, tiles.get(&id), "oldest tile {i} should be evicted");
            } else {
                assert_eq!(Some(&i), tiles.get(&id), "recent tile {i} should be retained");
            }
        }
    }

    /// Unpopulated `tile_built` slots are never stored in the offscreen cache
    /// so empty tiles cannot evict populated GPU tile data.
    #[test]
    fn offscreen_cache_skips_unpopulated_built_slots() {
        let populated = OverscaledTileID::with_zxy(6, 0, 6, 0, 0);
        let empty_ids: Vec<OverscaledTileID> =
            (1..=super::MAX_OFFSCREEN_TILES + 8).map(|i| OverscaledTileID::with_zxy(6, 0, 6, i as u32, 0)).collect();
        let mut tiles = TileMap::<u32>::default();

        tiles.set_tiles([populated]);
        assert!(set(&mut tiles, &populated, 99));
        tiles.set_tiles(std::iter::empty());

        for &id in &empty_ids {
            tiles.set_tiles([id]);
            tiles.entry(&id).unwrap().mark_tile_built();
            tiles.set_tiles(std::iter::empty());
        }

        // The empty built slots never entered the offscreen cache, so the
        // populated tile is still retained and the empty tiles start fresh.
        tiles.set_tiles([populated, empty_ids[0]]);
        assert_eq!(Some(&99), tiles.get(&populated));
        assert!(!tiles.entry(&empty_ids[0]).unwrap().tile_built());

        // Clearing an empty active set still drops offscreen entries.
        tiles.set_tiles(std::iter::empty());
        tiles.clear();
        tiles.set_tiles([populated]);
        assert_eq!(None, tiles.get(&populated));
    }

    /// Trimming offscreen entries drops departed tiles while preserving active ones.
    #[test]
    fn clear_offscreen_drops_cached_entries_and_keeps_active_tiles() {
        let active = OverscaledTileID::with_zxy(6, 0, 6, 0, 0);
        let departed = OverscaledTileID::with_zxy(6, 0, 6, 1, 0);
        let mut tiles = TileMap::<u32>::default();

        tiles.set_tiles([active, departed]);
        assert!(set(&mut tiles, &active, 1));
        assert!(set(&mut tiles, &departed, 2));

        tiles.set_tiles([active]);
        tiles.clear_offscreen();

        assert_eq!(Some(&1), tiles.get(&active));
        tiles.set_tiles([active, departed]);
        assert_eq!(Some(&1), tiles.get(&active));
        assert_eq!(None, tiles.get(&departed));
    }

    /// Uncached tile updates drop departing tiles immediately and clear any
    /// previously cached offscreen entries.
    #[test]
    fn set_tiles_uncached_drops_departing_and_existing_offscreen_entries() {
        let a = OverscaledTileID::with_zxy(6, 0, 6, 0, 0);
        let b = OverscaledTileID::with_zxy(6, 0, 6, 1, 0);
        let c = OverscaledTileID::with_zxy(6, 0, 6, 2, 0);
        let mut tiles = TileMap::<u32>::default();

        tiles.set_tiles([a, b]);
        assert!(set(&mut tiles, &a, 1));
        assert!(set(&mut tiles, &b, 2));
        // Depart `a` into offscreen cache while caching is active.
        tiles.set_tiles([b]);
        assert!(tiles.has_offscreen());

        // Switching to uncached drops both `a` (cached) and `b` (departing).
        tiles.set_tiles_with_cache([c], false);
        assert!(!tiles.has_offscreen());
        assert!(set(&mut tiles, &c, 3));

        tiles.set_tiles_with_cache([a, b, c], false);
        assert_eq!(None, tiles.get(&a));
        assert_eq!(None, tiles.get(&b));
        assert_eq!(Some(&3), tiles.get(&c));
    }

    /// Pruning offscreen entries drops evicted tiles while keeping still-cached ones.
    #[test]
    fn retain_offscreen_prunes_evicted_tiles_and_keeps_live_ones() {
        let active = OverscaledTileID::with_zxy(6, 0, 6, 0, 0);
        let kept = OverscaledTileID::with_zxy(6, 0, 6, 1, 0);
        let evicted = OverscaledTileID::with_zxy(6, 0, 6, 2, 0);
        let mut tiles = TileMap::<u32>::default();

        tiles.set_tiles([active, kept, evicted]);
        assert!(set(&mut tiles, &active, 1));
        assert!(set(&mut tiles, &kept, 2));
        assert!(set(&mut tiles, &evicted, 3));

        tiles.set_tiles([active]);
        tiles.retain_offscreen(|id| *id != evicted);

        tiles.set_tiles([active, kept, evicted]);
        assert_eq!(Some(&1), tiles.get(&active));
        assert_eq!(Some(&2), tiles.get(&kept));
        assert_eq!(None, tiles.get(&evicted));
    }
}
