//! What changed between two versions of a style, which the renderer reads
//! to find what to redo: [`StyleDiff`].

use std::cmp::Ordering;
use std::sync::Arc;

use crate::collections::VecMap;
use crate::layer::{Layer, LayerList};
use crate::source::{Source, SourceList};
use crate::style::Style;
use crate::{image, sort};

/// How a layer differs between two layer lists.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayerChange {
    /// Only in the new list.
    Added,
    /// Only in the old list.
    Removed,
    /// In both, as another type: a removal and an addition.
    Replaced,
    /// In both, with other values that only need evaluating again, or
    /// data-driven paint values that the tiles' buckets write anew.
    Restyled,
    /// In both, with other values that tiles are laid out with, so its
    /// source lays them out again.
    Relaid,
}

impl LayerChange {
    /// Whether the change needs the layer's tiles laid out again.
    #[must_use]
    pub fn relayouts(self) -> bool {
        matches!(self, LayerChange::Added | LayerChange::Replaced | LayerChange::Relaid)
    }

    /// Whether the layer leaves the old list's render layers.
    #[must_use]
    pub fn removes(self) -> bool {
        matches!(self, LayerChange::Removed | LayerChange::Replaced)
    }

    /// Whether the layer needs a new render layer.
    #[must_use]
    pub fn adds(self) -> bool {
        matches!(self, LayerChange::Added | LayerChange::Replaced)
    }

    /// Whether the layer keeps its render layer with new values.
    #[must_use]
    pub fn restyles(self) -> bool {
        matches!(self, LayerChange::Restyled | LayerChange::Relaid)
    }
}

/// Compares two layers with the same id, checking pointer equality before
/// inspecting type or layout differences.
#[inline]
fn diff_matched_layer(before: &Layer, after: &Layer) -> Option<LayerChange> {
    let (before, after) = (before.style(), after.style());
    if Arc::ptr_eq(before, after) {
        return None;
    }
    if !before.schema().same_schema(after.schema()) {
        return Some(LayerChange::Replaced);
    }
    Some(if before.relayout_difference(after) { LayerChange::Relaid } else { LayerChange::Restyled })
}

/// The layers that differ between two layer lists, indexed by position in
/// the new list. A layer whose style data is the same `Arc` in both lists
/// has no entry.
#[derive(Clone, Debug, Default)]
pub struct LayerChanges {
    /// Change for each layer in `new`, by its index in `new`. Empty when no
    /// layer in `new` changed.
    by_new_index: Vec<Option<LayerChange>>,
    /// Each changed layer in `new` (`Added`, `Replaced`, `Restyled`, or
    /// `Relaid`), as `(new_index, change)` in `new`'s drawing order.
    changed: Vec<(usize, LayerChange)>,
    /// Indices in `old` of removed layers, in `old`'s drawing order.
    removed: Vec<usize>,
    /// Populated when `order_changed` is true, with one entry per layer in
    /// `new`: `Some(old_index)` if its render layer is kept (unchanged,
    /// `Restyled`, or `Relaid`), or `None` if it is `Added` or `Replaced`.
    /// Empty when `!order_changed`.
    old_indices: Vec<Option<usize>>,
    /// Whether the layers in both lists are in another order, or a layer was
    /// added, removed or replaced: the drawing order needs building again.
    pub order_changed: bool,
}

impl LayerChanges {
    /// What changed from `old` to `new`. A layer found in both is matched by
    /// id, wherever it is: one that only moved has no entry, and sets
    /// `order_changed`.
    #[must_use]
    pub fn between(old: &Arc<LayerList>, new: &Arc<LayerList>) -> LayerChanges {
        if Arc::ptr_eq(old, new) {
            return LayerChanges::default();
        }
        let old_layers = old.as_slice();
        let new_layers = new.as_slice();
        if old_layers.is_empty() && new_layers.is_empty() {
            return LayerChanges::default();
        }

        // In-place layer edits share `places`, guaranteeing identical length,
        // ids, and positions.
        if old.places_ptr_eq(new) {
            return Self::between_same_order(old_layers, new_layers);
        }

        // Walk in lockstep from the front while layers are the same Arc or id.
        let min_len = old_layers.len().min(new_layers.len());
        let mut prefix = 0;
        while prefix < min_len {
            let (before, after) = (&old_layers[prefix], &new_layers[prefix]);
            if !Arc::ptr_eq(before.style(), after.style()) && before.id() != after.id() {
                break;
            }
            prefix += 1;
        }
        if prefix == old_layers.len() && prefix == new_layers.len() {
            return Self::between_same_order(old_layers, new_layers);
        }

        // Walk in lockstep from the back so a single edit near the front still
        // matches the trailing layers without hash lookups.
        let mut old_end = old_layers.len();
        let mut new_end = new_layers.len();
        while old_end > prefix && new_end > prefix {
            let (before, after) = (&old_layers[old_end - 1], &new_layers[new_end - 1]);
            if !Arc::ptr_eq(before.style(), after.style()) && before.id() != after.id() {
                break;
            }
            old_end -= 1;
            new_end -= 1;
        }

        // Either lengths differ or `old[prefix].id() != new[prefix].id()`, so
        // at least one layer was added, removed, or moved: order changed.
        let mut builder = LayerChangeBuilder::with_order_changed(new_layers.len());
        let mut removed = Vec::new();

        for (i, (before, after)) in old_layers[..prefix].iter().zip(&new_layers[..prefix]).enumerate() {
            builder.push_matched(before, after, i, i);
        }

        if old_end == prefix {
            for new_idx in prefix..new_end {
                builder.push_added(new_idx);
            }
        } else if new_end == prefix {
            removed.extend(prefix..old_end);
        } else {
            let mut matched_old = vec![false; old_end - prefix];
            for (offset, after) in new_layers[prefix..new_end].iter().enumerate() {
                let new_idx = prefix + offset;
                if let Some(old_idx) = old.index_of(after.id())
                    && let Some(slot) = old_idx.checked_sub(prefix).and_then(|o| matched_old.get_mut(o))
                    && let Some(before) = old_layers.get(old_idx)
                {
                    *slot = true;
                    builder.push_matched(before, after, old_idx, new_idx);
                } else {
                    builder.push_added(new_idx);
                }
            }
            for (offset, &matched) in matched_old.iter().enumerate() {
                if !matched {
                    removed.push(prefix + offset);
                }
            }
        }

        for (offset, (before, after)) in old_layers[old_end..].iter().zip(&new_layers[new_end..]).enumerate() {
            builder.push_matched(before, after, old_end + offset, new_end + offset);
        }

        LayerChanges {
            by_new_index: builder.by_new_index,
            changed: builder.changed,
            removed,
            old_indices: builder.old_indices,
            order_changed: true,
        }
    }

    /// Diffs two layer lists already known to have identical ids at every index.
    fn between_same_order(old_layers: &[Layer], new_layers: &[Layer]) -> LayerChanges {
        let new_len = new_layers.len();
        let mut by_new_index: Vec<Option<LayerChange>> = Vec::new();
        let mut changed: Vec<(usize, LayerChange)> = Vec::new();
        let mut order_changed = false;

        for (index, (before, after)) in old_layers.iter().zip(new_layers).enumerate() {
            let Some(change) = diff_matched_layer(before, after) else {
                continue;
            };
            if by_new_index.is_empty() {
                by_new_index.resize(new_len, None);
            }
            if let Some(slot) = by_new_index.get_mut(index) {
                *slot = Some(change);
            }
            changed.push((index, change));
            order_changed |= change == LayerChange::Replaced;
        }

        let old_indices = if order_changed {
            (0..new_len)
                .map(|i| (by_new_index.get(i).copied().flatten() != Some(LayerChange::Replaced)).then_some(i))
                .collect()
        } else {
            Vec::new()
        };

        LayerChanges { by_new_index, changed, removed: Vec::new(), old_indices, order_changed }
    }

    /// The change of the layer at `new_index` in the new list, if it changed.
    #[must_use]
    pub fn change_at(&self, new_index: usize) -> Option<LayerChange> {
        self.by_new_index.get(new_index).copied().flatten()
    }

    /// Each changed layer in the new list (`Added`, `Replaced`, `Restyled`, or
    /// `Relaid`) as `(new_index, change)`, in the new list's drawing order.
    #[must_use]
    pub fn changed(&self) -> &[(usize, LayerChange)] {
        &self.changed
    }

    /// Indices in the old list of layers that were removed, in the old list's
    /// drawing order.
    #[must_use]
    pub fn removed(&self) -> &[usize] {
        &self.removed
    }

    /// When `order_changed` is true, maps each index in the new list to its
    /// index in the old list if its render layer is kept, or `None` if it is
    /// `Added` or `Replaced`. Empty when `!order_changed`.
    #[must_use]
    pub fn old_indices(&self) -> &[Option<usize>] {
        &self.old_indices
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty() && self.removed.is_empty()
    }
}

struct LayerChangeBuilder {
    new_len: usize,
    by_new_index: Vec<Option<LayerChange>>,
    changed: Vec<(usize, LayerChange)>,
    old_indices: Vec<Option<usize>>,
}

impl LayerChangeBuilder {
    fn with_order_changed(new_len: usize) -> Self {
        Self { new_len, by_new_index: Vec::new(), changed: Vec::new(), old_indices: Vec::with_capacity(new_len) }
    }

    fn record(&mut self, new_idx: usize, change: LayerChange) {
        if self.by_new_index.is_empty() {
            self.by_new_index.resize(self.new_len, None);
        }
        if let Some(slot) = self.by_new_index.get_mut(new_idx) {
            *slot = Some(change);
        }
        self.changed.push((new_idx, change));
    }

    fn push_added(&mut self, new_idx: usize) {
        self.record(new_idx, LayerChange::Added);
        self.old_indices.push(None);
    }

    fn push_matched(&mut self, before: &Layer, after: &Layer, old_idx: usize, new_idx: usize) {
        match diff_matched_layer(before, after) {
            None => self.old_indices.push(Some(old_idx)),
            Some(LayerChange::Replaced) => {
                self.record(new_idx, LayerChange::Replaced);
                self.old_indices.push(None);
            }
            Some(change) => {
                self.record(new_idx, change);
                self.old_indices.push(Some(old_idx));
            }
        }
    }
}

/// The items, by id, that differ between two id-sorted lists of shared
/// values: sources or images.
pub struct ItemChanges<V> {
    /// Only in the new list, or in both as another kind (a source of
    /// another type).
    pub added: VecMap<String, V>,
    /// Only in the old list, or in both as another kind.
    pub removed: VecMap<String, V>,
    /// The new values of the items in both whose values differ.
    pub changed: VecMap<String, V>,
}

impl<V> Default for ItemChanges<V> {
    fn default() -> Self {
        ItemChanges { added: VecMap::new(), removed: VecMap::new(), changed: VecMap::new() }
    }
}

impl<V: Clone> ItemChanges<V> {
    /// Merges `old` and `new`, both sorted by id with unique ids. An item
    /// whose id is in both but that `same_kind` tells apart is removed and
    /// added; one that `same` tells apart is changed.
    fn between(
        old: &[V],
        new: &[V],
        id: impl Fn(&V) -> &str,
        same_kind: impl Fn(&V, &V) -> bool,
        same: impl Fn(&V, &V) -> bool,
    ) -> ItemChanges<V> {
        let (mut removed, mut added, mut changed) = (Vec::new(), Vec::new(), Vec::new());
        let (mut old_items, mut new_items) = (old.iter().peekable(), new.iter().peekable());
        loop {
            let order = match (old_items.peek(), new_items.peek()) {
                (None, None) => break,
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (Some(before), Some(after)) => id(before).cmp(id(after)),
            };
            match order {
                Ordering::Less => removed.extend(old_items.next()),
                Ordering::Greater => added.extend(new_items.next()),
                Ordering::Equal => {
                    let (Some(before), Some(after)) = (old_items.next(), new_items.next()) else { break };
                    if !same_kind(before, after) {
                        removed.push(before);
                        added.push(after);
                    } else if !same(before, after) {
                        changed.push(after);
                    }
                }
            }
        }
        // Each list is in id order, which the maps keep.
        let map = |items: Vec<&V>| items.into_iter().map(|item| (id(item).to_owned(), item.clone())).collect();
        ItemChanges { added: map(added), removed: map(removed), changed: map(changed) }
    }
}

impl<V> ItemChanges<V> {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.changed.is_empty()
    }
}

/// The sources of `list` in id order.
#[must_use]
pub fn sources_by_id(list: &SourceList) -> Vec<Source> {
    let mut sources: Vec<_> = list.iter().cloned().collect();
    sort::sort_by(&mut sources, |a, b| a.id().cmp(b.id()));
    sources
}

/// What a renderer has to redo to go from one version of a style to
/// another: the change class of each layer, source and image.
///
/// It compares the two versions, not the edits between them, so it answers
/// for however many versions came in between. Parts whose `Arc` is the same
/// in both come out empty without a walk. Light, sky and global state
/// aren't in it: a renderer compares them by their own pointers.
#[derive(Default)]
pub struct StyleDiff {
    pub layers: LayerChanges,
    /// A source of another type with the same id is removed and added.
    pub sources: ItemChanges<Source>,
    pub images: ItemChanges<Arc<image::StyleImage>>,
}

impl StyleDiff {
    /// What changed from `old` to `new`. `None` is a renderer with nothing
    /// yet, for which every layer, source and image of `new` is added.
    #[must_use]
    pub fn between(old: Option<&Style>, new: &Style) -> StyleDiff {
        let layers = match old {
            Some(old) => LayerChanges::between(old.layer_list(), new.layer_list()),
            None => LayerChanges::between(&Arc::default(), new.layer_list()),
        };

        let sources = match old {
            Some(old) if Arc::ptr_eq(old.sources(), new.sources()) => ItemChanges::default(),
            _ => ItemChanges::between(
                &old.map_or_default(|old| sources_by_id(old.sources())),
                &sources_by_id(new.sources()),
                Source::id,
                |before, after| before.info().name == after.info().name,
                Source::ptr_eq,
            ),
        };

        let images = match old {
            Some(old) if Arc::ptr_eq(old.images(), new.images()) => ItemChanges::default(),
            _ => ItemChanges::between(
                old.map_or(&[][..], |old| old.images().as_slice()),
                new.images(),
                |image| &image.id,
                |_, _| true,
                Arc::ptr_eq,
            ),
        };

        StyleDiff { layers, sources, images }
    }
}

#[cfg(test)]
#[path = "diff_test.rs"]
mod tests;
