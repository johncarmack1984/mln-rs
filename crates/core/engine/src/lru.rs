//! Bounded, optionally weighted O(1) LRU cache shared across storage and
//! worker caches.

use std::borrow::Borrow;
use std::hash::Hash;

use hashlink::LinkedHashMap;
use mln_style::hash::RandomState;

/// An O(1) least-recently-used cache bounded by both total entry weight
/// (`budget`) and entry count (`max_entries`).
pub(crate) struct Lru<K, V> {
    map: LinkedHashMap<K, (V, u64), RandomState>,
    weight: u64,
    budget: u64,
    max_entries: usize,
}

impl<K, V> Lru<K, V>
where
    K: Eq + Hash,
{
    /// A cache bounded by entry count (`max_entries`) with unbounded weight.
    #[must_use]
    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        Self::with_limits(u64::MAX, max_entries)
    }

    /// A cache bounded by total weight (`budget`) with unbounded entry count.
    #[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
    #[must_use]
    pub(crate) fn with_budget(budget: u64) -> Self {
        Self::with_limits(budget, usize::MAX)
    }

    /// A cache bounded by both total weight (`budget`) and entry count
    /// (`max_entries`).
    #[must_use]
    pub(crate) fn with_limits(budget: u64, max_entries: usize) -> Self {
        Lru { map: LinkedHashMap::with_hasher(RandomState::default()), weight: 0, budget, max_entries }
    }

    /// Current weight budget.
    #[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
    #[must_use]
    pub(crate) fn budget(&self) -> u64 {
        self.budget
    }

    /// Looks up `key` and marks it most recently used without cloning `key`.
    pub(crate) fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.map.to_back(key).map(|(value, _)| &*value)
    }

    /// Looks up `key` mutably and marks it most recently used without cloning
    /// `key`.
    #[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
    pub(crate) fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.map.to_back(key).map(|(value, _)| value)
    }

    /// Inserts or replaces `key` with `value` and `weight`, evicting least
    /// recently used entries until both `budget` and `max_entries` hold.
    ///
    /// Rejects entries whose own `weight` exceeds `budget` (or when
    /// `max_entries == 0`), removing any prior entry for `key` and returning
    /// `false`.
    pub(crate) fn try_insert(&mut self, key: K, value: V, weight: u64) -> bool {
        if self.max_entries == 0 || weight > self.budget {
            self.remove(&key);
            return false;
        }
        if let Some((_, old_weight)) = self.map.insert(key, (value, weight)) {
            self.weight = self.weight.saturating_sub(old_weight);
        }
        self.weight = self.weight.saturating_add(weight);
        while self.weight > self.budget || self.map.len() > self.max_entries {
            let Some((_, (_, evicted_weight))) = self.map.pop_front() else {
                break;
            };
            self.weight = self.weight.saturating_sub(evicted_weight);
        }
        true
    }

    /// Removes `key` from the cache if present.
    pub(crate) fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let (value, old_weight) = self.map.remove(key)?;
        self.weight = self.weight.saturating_sub(old_weight);
        Some(value)
    }

    /// Updates the weight budget and evicts oldest entries until the cache fits.
    #[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
    pub(crate) fn set_budget(&mut self, budget: u64) {
        self.budget = budget;
        if budget == 0 {
            self.clear();
        } else {
            while self.weight > self.budget {
                let Some((_, (_, evicted_weight))) = self.map.pop_front() else {
                    break;
                };
                self.weight = self.weight.saturating_sub(evicted_weight);
            }
        }
    }

    /// Visits every cached value mutably without changing recency order.
    #[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.map.values_mut().map(|(value, _)| value)
    }

    /// Removes all entries.
    #[cfg(all(feature = "memory-cache", not(target_family = "wasm")))]
    pub(crate) fn clear(&mut self) {
        self.map.clear();
        self.weight = 0;
    }
}
