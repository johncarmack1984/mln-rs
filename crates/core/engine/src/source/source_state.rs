// A render tile has no reference to its tile, so `coalesce_changes` takes
// the source's rendered tiles from the tile store to set their feature
// state.

use std::sync::{Arc, LazyLock};

use mln_style::collections::VecMap;
use mln_style::feature::FeatureState;
use mln_style::hash::HashMap;

#[cfg(test)]
use crate::layer::bucket::FeatureStates;
use crate::layer::bucket::LayerFeatureStates;
use crate::layer::layer_drawing::ChangedBuckets;

/// What holds a source's feature state: a tile's buckets.
pub(crate) trait FeatureStateTarget {
    /// The [`SourceFeatureState`] version the buckets hold; 0 for buckets
    /// that have none.
    fn feature_state_version(&mut self) -> &mut u64;
    /// Brings the buckets to `states`, and adds those whose vertex data that
    /// changed to `changed`.
    fn set_feature_state(&mut self, states: &LayerFeatureStates, changed: &mut ChangedBuckets);
}

/// The feature state of a map's sources, as the map's updates carry it: by
/// source ID, the state of each source layer's features, where the empty
/// source layer stands for none. A source without state has no entry. An
/// update shares the state of the sources it leaves alone with the update
/// before.
pub(crate) type FeatureStatesBySource = VecMap<String, SourceFeatureStates>;

/// A source's feature state, as of its newest change: a whole state, and the
/// changes made since it, newest first. A renderer that holds an older
/// value of the same source applies only the changes in between.
///
/// Cloning is cheap: the state and its changes are shared.
#[derive(Clone, Debug)]
pub struct SourceFeatureStates(Arc<StatesNode>);

#[derive(Debug)]
enum StatesNode {
    Whole(LayerFeatureStates),
    /// One feature's new state, empty for none.
    Change {
        source_layer: String,
        feature_id: String,
        state: FeatureState,
        previous: SourceFeatureStates,
    },
}

/// The empty whole state, which a dropping chain of changes leaves in each
/// node it takes apart.
static EMPTY: LazyLock<SourceFeatureStates> =
    LazyLock::new(|| SourceFeatureStates(Arc::new(StatesNode::Whole(LayerFeatureStates::default()))));

/// One feature's new state in a chain of changes.
struct Change<'a> {
    source_layer: &'a str,
    feature_id: &'a str,
    state: &'a FeatureState,
}

impl SourceFeatureStates {
    /// The state `states`, whole.
    #[must_use]
    pub(crate) fn new(states: LayerFeatureStates) -> Self {
        SourceFeatureStates(Arc::new(StatesNode::Whole(states)))
    }

    /// This state with the feature `feature_id` of `source_layer` taking
    /// `state`, the whole of its new state, empty for none.
    #[must_use]
    pub(crate) fn with_change(&self, source_layer: &str, feature_id: &str, state: FeatureState) -> Self {
        SourceFeatureStates(Arc::new(StatesNode::Change {
            source_layer: source_layer.to_owned(),
            feature_id: feature_id.to_owned(),
            state,
            previous: self.clone(),
        }))
    }

    /// Whether `self` and `other` are the same value, not just equal ones.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn ptr_eq(&self, other: &SourceFeatureStates) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// The feature's state, empty when it has none. Walks the changes since
    /// the whole state, so it costs as many steps as there are changes.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn get(&self, source_layer: &str, feature_id: &str) -> FeatureState {
        let mut node = self;
        loop {
            match &*node.0 {
                StatesNode::Whole(states) => {
                    return states
                        .get(source_layer)
                        .and_then(|layer| layer.get(feature_id))
                        .cloned()
                        .unwrap_or_default();
                }
                StatesNode::Change { source_layer: layer, feature_id: id, state, previous } => {
                    if layer == source_layer && id == feature_id {
                        return state.clone();
                    }
                    node = previous;
                }
            }
        }
    }

    /// The whole state this one builds on, and the changes since it, oldest
    /// first.
    fn base(&self) -> (&LayerFeatureStates, Vec<Change<'_>>) {
        let mut changes = Vec::new();
        let mut node = self;
        loop {
            match &*node.0 {
                StatesNode::Whole(states) => {
                    changes.reverse();
                    return (states, changes);
                }
                StatesNode::Change { source_layer, feature_id, state, previous } => {
                    changes.push(Change { source_layer, feature_id, state });
                    node = previous;
                }
            }
        }
    }

    /// The changes from `older` to this state, oldest first, or `None` when
    /// this state doesn't build on `older` through changes alone.
    fn changes_since(&self, older: &SourceFeatureStates) -> Option<Vec<Change<'_>>> {
        let mut changes = Vec::new();
        let mut node = self;
        while !Arc::ptr_eq(&node.0, &older.0) {
            let StatesNode::Change { source_layer, feature_id, state, previous } = &*node.0 else {
                return None;
            };
            changes.push(Change { source_layer, feature_id, state });
            node = previous;
        }
        changes.reverse();
        Some(changes)
    }
}

impl Drop for StatesNode {
    // A chain of changes drops one node at a time, not by recursion, which
    // a long chain would overflow the stack with.
    fn drop(&mut self) {
        let StatesNode::Change { previous, .. } = self else {
            return;
        };
        let mut next = std::mem::replace(previous, EMPTY.clone());
        // Each node this drop owns alone gives up its previous one before
        // it drops, so it drops without recursing.
        while let Ok(mut node) = Arc::try_unwrap(next.0) {
            let StatesNode::Change { previous, .. } = &mut node else {
                return;
            };
            next = std::mem::replace(previous, EMPTY.clone());
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct SourceFeatureState {
    current_states: LayerFeatureStates,
    state_changes: LayerFeatureStates,
    deleted_states: LayerFeatureStates,
    /// Goes up in each `coalesce_changes` call that has changes.
    version: u64,
    /// The state that [`set_states`](Self::set_states) last gave the source.
    given: Option<SourceFeatureStates>,
}

impl SourceFeatureState {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Makes the source's state `states`, `None` for no state, as of the next
    /// `coalesce_changes`, in place of whatever it held or had queued. A
    /// source given the same `states` again changes nothing, so a map's
    /// update can give every source its state each time. A state that builds
    /// on the one given before, by changes alone, costs only those changes.
    pub(crate) fn set_states(&mut self, states: Option<&SourceFeatureStates>) {
        let changes = match (&self.given, states) {
            (None, None) => return,
            (Some(given), Some(states)) if Arc::ptr_eq(&given.0, &states.0) => return,
            (Some(given), Some(states)) => states.changes_since(given),
            _ => None,
        };
        match changes {
            Some(changes) => {
                for change in changes {
                    self.retarget_feature(change.source_layer, change.feature_id, change.state);
                }
            }
            None => self.set_whole_states(states),
        }
        self.given = states.cloned();
    }

    /// Queues the changes and removals that take the current state to
    /// `states`, in place of whatever was queued.
    fn set_whole_states(&mut self, states: Option<&SourceFeatureStates>) {
        self.state_changes.clear();
        self.deleted_states.clear();
        let empty = LayerFeatureStates::default();
        let (base, changes) = states.map_or((&empty, Vec::new()), SourceFeatureStates::base);
        // The features the changes leave alone take their base state, and
        // each changed feature its newest.
        let changed: HashMap<(&str, &str), &FeatureState> =
            changes.iter().map(|change| ((change.source_layer, change.feature_id), change.state)).collect();
        let target_state = |source_layer: &str, feature_id: &str| -> Option<&FeatureState> {
            match changed.get(&(source_layer, feature_id)) {
                Some(state) => Some(*state),
                None => base.get(source_layer).and_then(|layer| layer.get(feature_id)),
            }
            .filter(|state| !state.is_empty())
        };

        for (source_layer, features) in base {
            for (feature_id, state) in features {
                if !changed.contains_key(&(source_layer.as_str(), feature_id.as_str())) {
                    self.queue_feature_diff(source_layer, feature_id, state);
                }
            }
        }
        for (&(source_layer, feature_id), state) in &changed {
            self.queue_feature_diff(source_layer, feature_id, state);
        }
        // The features whose state goes whole. An empty removal map would
        // remove the whole source layer, so each entry names its feature.
        for (source_layer, features) in &self.current_states {
            for (feature_id, current) in features {
                if !current.is_empty() && target_state(source_layer, feature_id).is_none() {
                    self.deleted_states
                        .entry(source_layer.clone())
                        .or_default()
                        .insert(feature_id.clone(), FeatureState::new());
                }
            }
        }
    }

    /// Queues what takes the feature's current state to `state`, which an
    /// empty state leaves to the removals of features whose state goes
    /// whole.
    fn queue_feature_diff(&mut self, source_layer: &str, feature_id: &str, state: &FeatureState) {
        let current = self.current_states.get(source_layer).and_then(|layer| layer.get(feature_id));
        let changed: FeatureState = state
            .iter()
            .filter(|(key, value)| current.and_then(|current| current.get(*key)) != Some(*value))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let removed: FeatureState = current
            .into_iter()
            .flat_map(|current| current.keys())
            .filter(|key| !state.contains_key(*key))
            .map(|key| (key.clone(), mln_style::feature::Value::default()))
            .collect();
        if !changed.is_empty() {
            self.state_changes.entry(source_layer.to_owned()).or_default().insert(feature_id.to_owned(), changed);
        }
        // An empty state removes every key below.
        if !removed.is_empty() && !state.is_empty() {
            self.deleted_states.entry(source_layer.to_owned()).or_default().insert(feature_id.to_owned(), removed);
        }
    }

    /// Makes the feature's state `state`, empty for none, in place of what
    /// was queued for it. Only the map's states are queued here, so no
    /// removal covers a whole source layer.
    fn retarget_feature(&mut self, source_layer: &str, feature_id: &str, state: &FeatureState) {
        if let Some(layer) = self.state_changes.get_mut(source_layer) {
            layer.remove(feature_id);
            if layer.is_empty() {
                self.state_changes.remove(source_layer);
            }
        }
        if let Some(layer) = self.deleted_states.get_mut(source_layer) {
            layer.remove(feature_id);
            if layer.is_empty() {
                self.deleted_states.remove(source_layer);
            }
        }
        self.queue_feature_diff(source_layer, feature_id, state);
        let current = self.current_states.get(source_layer).and_then(|layer| layer.get(feature_id));
        if state.is_empty() && current.is_some_and(|current| !current.is_empty()) {
            self.deleted_states
                .entry(source_layer.to_owned())
                .or_default()
                .insert(feature_id.to_owned(), FeatureState::new());
        }
    }

    #[must_use]
    pub(crate) fn state(&self, source_layer_id: Option<&str>, feature_id: &str) -> FeatureState {
        let source_layer = source_layer_id.unwrap_or("");
        let current = self
            .current_states
            .get(source_layer)
            .and_then(|layer_states| layer_states.get(feature_id))
            .cloned()
            .unwrap_or_default();
        let changes = self
            .state_changes
            .get(source_layer)
            .and_then(|layer_states| layer_states.get(feature_id))
            .cloned()
            .unwrap_or_default();
        // A queued removal never covers a key with a queued change, so the
        // result is the current state less the removals, plus the changes.
        let mut result = changes;
        let deleted_keys =
            self.deleted_states.get(source_layer).and_then(|layer_deletions| layer_deletions.get(feature_id));
        if !deleted_keys.is_some_and(VecMap::is_empty) {
            for (key, value) in current {
                if !deleted_keys.is_some_and(|deleted_keys| deleted_keys.contains_key(&key)) {
                    result.entry(key).or_insert(value);
                }
            }
        }
        result
    }

    /// Folds the queued changes and deletions into the current states and
    /// brings each tile's buckets up to date. A tile that holds the previous
    /// version gets this frame's changes; a tile with new buckets, or one that
    /// was not rendered in a frame with changes, gets the whole state; a tile
    /// that is up to date gets nothing.
    /// The buckets whose vertex data that changed go in `changed`.
    /// `for_each_tile` calls the function it is given with each tile; a tile
    /// it passes more than once gets nothing after the first.
    pub(crate) fn coalesce_changes<T: FeatureStateTarget>(
        &mut self,
        for_each_tile: impl FnOnce(&mut dyn FnMut(&mut T)),
        changed: &mut ChangedBuckets,
    ) {
        let mut changes: LayerFeatureStates = LayerFeatureStates::default();
        let state_changes = std::mem::take(&mut self.state_changes);
        for (source_layer, layer_state_changes) in &state_changes {
            let layer_states = changes.entry(source_layer.clone()).or_default();
            for (feature_id, feature_state_changes) in layer_state_changes {
                let current =
                    self.current_states.entry(source_layer.clone()).or_default().entry(feature_id.clone()).or_default();
                for (state_key, state_val) in feature_state_changes {
                    current.insert(state_key.clone(), state_val.clone());
                }
                layer_states.insert(feature_id.clone(), current.clone());
            }
        }

        let deleted_states = std::mem::take(&mut self.deleted_states);
        for (source_layer, layer_deleted_states) in &deleted_states {
            let layer_states = changes.entry(source_layer.clone()).or_default();
            let current_layer = self.current_states.entry(source_layer.clone()).or_default();
            for (feature_id, deleted_keys) in layer_deleted_states {
                let delete_whole_feature_state = deleted_keys.is_empty();
                let current = current_layer.entry(feature_id.clone()).or_default();
                if delete_whole_feature_state {
                    *current = FeatureState::new();
                } else {
                    for state_key in deleted_keys.keys() {
                        current.remove(state_key);
                    }
                }
                layer_states.insert(feature_id.clone(), current.clone());
            }
        }

        if !changes.is_empty() {
            self.version += 1;
        }

        for_each_tile(&mut |tile| {
            let tile_version = *tile.feature_state_version();
            if tile_version == self.version {
                return;
            }
            let previous = !changes.is_empty() && tile_version != 0 && tile_version + 1 == self.version;
            tile.set_feature_state(if previous { &changes } else { &self.current_states }, changed);
            *tile.feature_state_version() = self.version;
        });
    }

    /// The state the source's buckets show, as of the last
    /// `coalesce_changes`.
    pub(crate) fn current_states(&self) -> &LayerFeatureStates {
        &self.current_states
    }

    /// The version of `current_states`.
    pub(crate) fn version(&self) -> u64 {
        self.version
    }
}

#[cfg(test)]
#[expect(clippy::disallowed_types, reason = "single-threaded test harness")]
mod tests {
    use std::cell::RefCell;

    use mln_style::feature::Value;

    use super::*;

    struct StubTile {
        version: u64,
        applied: RefCell<Vec<LayerFeatureStates>>,
    }

    impl StubTile {
        fn new() -> Self {
            StubTile { version: 0, applied: RefCell::default() }
        }

        fn applied(&self, i: usize) -> LayerFeatureStates {
            self.applied.borrow()[i].clone()
        }

        fn applied_count(&self) -> usize {
            self.applied.borrow().len()
        }

        /// The states that the tile was given, each feature's last.
        fn drawn(&self) -> FeatureStates {
            let mut drawn = FeatureStates::default();
            for applied in self.applied.borrow().iter() {
                drawn.extend(applied.get("layer").cloned().unwrap_or_default());
            }
            drawn.retain(|_, state| !state.is_empty());
            drawn
        }
    }

    /// The options for one feature's state that `states_of` combines.
    fn feature_states() -> Vec<FeatureState> {
        let entries: [&[(&str, &str)]; 5] =
            [&[], &[("a", "x")], &[("a", "y")], &[("a", "x"), ("b", "x")], &[("b", "y")]];
        entries
            .iter()
            .map(|entries| {
                entries.iter().map(|(key, text)| ((*key).to_owned(), Value::String((*text).to_owned()))).collect()
            })
            .collect()
    }

    /// The source layer `layer` whose features take `states`, as a map's
    /// update carries it, and its features.
    fn states_of(states: &[&FeatureState]) -> (SourceFeatureStates, FeatureStates) {
        let features: FeatureStates = FEATURES
            .iter()
            .zip(states)
            .filter(|(_, state)| !state.is_empty())
            .map(|(feature, state)| ((*feature).to_owned(), (*state).clone()))
            .collect();
        let layers = if features.is_empty() {
            LayerFeatureStates::default()
        } else {
            [("layer".to_owned(), features.clone())].into_iter().collect()
        };
        (SourceFeatureStates::new(layers), features)
    }

    impl FeatureStateTarget for StubTile {
        fn feature_state_version(&mut self) -> &mut u64 {
            &mut self.version
        }
        fn set_feature_state(&mut self, states: &LayerFeatureStates, _changed: &mut ChangedBuckets) {
            self.applied.borrow_mut().push(states.clone());
        }
    }

    fn hover() -> FeatureState {
        let mut state = FeatureState::new();
        state.insert("hover".to_owned(), Value::Bool(true));
        state
    }

    fn render_frame(state: &mut SourceFeatureState, tiles: &mut [&mut StubTile]) {
        state.coalesce_changes::<StubTile>(
            |apply| tiles.iter_mut().for_each(|tile| apply(tile)),
            &mut ChangedBuckets::default(),
        );
    }

    // Each frame, a tile gets the changes since it last drew, or the whole
    // state when it draws for the first time.
    #[test]
    fn a_tile_gets_each_change_once() {
        let mut state = SourceFeatureState::new();
        let mut a = StubTile::new();
        let mut b = StubTile::new();

        let (s1, _) = states_of(&[&hover(), &FeatureState::new()]);
        state.set_states(Some(&s1));
        render_frame(&mut state, &mut [&mut a]);
        assert_eq!(a.applied_count(), 1);
        assert_eq!(a.applied(0)["layer"]["1"].get("hover"), Some(&Value::Bool(true)));

        // Nothing changed: nothing is applied again.
        render_frame(&mut state, &mut [&mut a]);
        assert_eq!(a.applied_count(), 1);

        // A tile rendered for the first time gets the stored state.
        render_frame(&mut state, &mut [&mut a, &mut b]);
        assert_eq!(b.applied_count(), 1);
        assert_eq!(b.applied(0)["layer"]["1"].get("hover"), Some(&Value::Bool(true)));
        assert_eq!(a.applied_count(), 1);

        // A tile that is up to date gets only the change.
        let s2 = s1.with_change("layer", "2", hover());
        state.set_states(Some(&s2));
        render_frame(&mut state, &mut [&mut a]);
        assert_eq!(a.applied_count(), 2);
        assert_eq!(a.applied(1)["layer"].len(), 1);
        assert_eq!(a.applied(1)["layer"]["2"].get("hover"), Some(&Value::Bool(true)));

        // A tile that was not rendered when the state changed gets the whole
        // state.
        render_frame(&mut state, &mut [&mut a, &mut b]);
        assert_eq!(a.applied_count(), 2);
        assert_eq!(b.applied_count(), 2);
        assert_eq!(b.applied(1)["layer"].len(), 2);

        // A removal and a change in the same frame both reach the tile.
        let s3 = s2.with_change("layer", "1", FeatureState::new()).with_change("layer", "3", hover());
        state.set_states(Some(&s3));
        render_frame(&mut state, &mut [&mut a, &mut b]);
        assert_eq!(a.applied_count(), 3);
        assert!(a.applied(2)["layer"]["1"].is_empty());
        assert_eq!(a.applied(2)["layer"]["3"].get("hover"), Some(&Value::Bool(true)));
    }

    // A re-laid-out tile has new buckets and gets the whole state again.
    #[test]
    fn coalesce_changes_after_relayout() {
        let mut state = SourceFeatureState::new();
        let mut a = StubTile::new();

        let (s1, _) = states_of(&[&hover(), &FeatureState::new()]);
        state.set_states(Some(&s1));
        render_frame(&mut state, &mut [&mut a]);
        let s2 = s1.with_change("layer", "2", hover());
        state.set_states(Some(&s2));
        a.version = 0;
        render_frame(&mut state, &mut [&mut a]);
        assert_eq!(a.applied_count(), 2);
        assert_eq!(a.applied(1)["layer"].len(), 2);
    }

    const FEATURES: [&str; 2] = ["1", "2"];

    fn assert_state(state: &SourceFeatureState, expected: &FeatureStates, context: &str) {
        for feature in FEATURES {
            let expected = expected.get(feature).cloned().unwrap_or_default();
            assert_eq!(state.state(Some("layer"), feature), expected, "feature {feature}, {context}");
        }
    }

    #[test]
    fn given_states_replace_what_the_source_held() {
        let mut state = SourceFeatureState::new();
        let mut tile = StubTile::new();
        let (first, _) = states_of(&[&hover(), &hover()]);
        state.set_states(Some(&first));
        render_frame(&mut state, &mut [&mut tile]);
        assert_eq!(1, tile.applied_count());
        assert_eq!(2, tile.drawn().len());

        // The same state again changes nothing.
        state.set_states(Some(&first));
        render_frame(&mut state, &mut [&mut tile]);
        assert_eq!(1, tile.applied_count());

        // Feature 2 loses its state, and the tile gets only that change.
        let (second, _) = states_of(&[&hover(), &FeatureState::new()]);
        state.set_states(Some(&second));
        assert!(state.state(Some("layer"), "2").is_empty());
        render_frame(&mut state, &mut [&mut tile]);
        assert_eq!(2, tile.applied_count());
        assert_eq!(vec!["2"], tile.applied(1)["layer"].keys().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(1, tile.drawn().len());

        // No state takes the rest, and a tile seen for the first time draws
        // none.
        state.set_states(None);
        let mut fresh = StubTile::new();
        render_frame(&mut state, &mut [&mut tile, &mut fresh]);
        assert!(tile.drawn().is_empty());
        assert!(fresh.drawn().is_empty());
        assert!(state.state(Some("layer"), "1").is_empty());
    }

    /// `base` with each `(feature, state)` of `changes` applied as a change.
    fn changed(base: &SourceFeatureStates, changes: &[(&str, &FeatureState)]) -> SourceFeatureStates {
        changes
            .iter()
            .fold(base.clone(), |states, (feature, state)| states.with_change("layer", feature, (*state).clone()))
    }

    // From every state to every other through a chain of two changes, given
    // one at a time with or without a render between, or together, the
    // source holds and draws the newest state, as a whole state would leave
    // it.
    #[test]
    fn changes_since_the_given_state_apply_as_the_whole_state_would() {
        let options = feature_states();
        let starts: Vec<_> =
            options.iter().flat_map(|one| options.iter().map(move |two| states_of(&[one, two]))).collect();
        for (start, start_expected) in &starts {
            for first in FEATURES {
                for first_state in &options {
                    for second in FEATURES {
                        for second_state in &options {
                            for between in ["render", "no render", "together"] {
                                let mut state = SourceFeatureState::new();
                                let mut tile = StubTile::new();
                                state.set_states(Some(start));
                                render_frame(&mut state, &mut [&mut tile]);
                                let one = changed(start, &[(first, first_state)]);
                                if between != "together" {
                                    state.set_states(Some(&one));
                                }
                                if between == "render" {
                                    render_frame(&mut state, &mut [&mut tile]);
                                }
                                let two = changed(&one, &[(second, second_state)]);
                                state.set_states(Some(&two));
                                let mut expected = start_expected.clone();
                                for (feature, feature_state) in [(first, first_state), (second, second_state)] {
                                    if feature_state.is_empty() {
                                        expected.remove(feature);
                                    } else {
                                        expected.insert(feature.to_owned(), feature_state.clone());
                                    }
                                }
                                let context = format!(
                                    "from {start_expected:?}: {first} to {first_state:?}, then {second} to \
                                     {second_state:?}, {between}"
                                );
                                assert_state(&state, &expected, &format!("before rendering, {context}"));
                                render_frame(&mut state, &mut [&mut tile]);
                                assert_state(&state, &expected, &format!("after rendering, {context}"));
                                assert_eq!(tile.drawn(), expected, "drawn, {context}");
                            }
                        }
                    }
                }
            }
        }
    }

    // A tile that holds the previous frame gets only the changed feature.
    #[test]
    fn a_change_reaches_the_tiles_alone() {
        let mut state = SourceFeatureState::new();
        let mut tile = StubTile::new();
        let (start, _) = states_of(&[&hover(), &hover()]);
        state.set_states(Some(&start));
        render_frame(&mut state, &mut [&mut tile]);
        state.set_states(Some(&changed(&start, &[("2", &FeatureState::new())])));
        render_frame(&mut state, &mut [&mut tile]);
        assert_eq!(2, tile.applied_count());
        assert_eq!(vec!["2"], tile.applied(1)["layer"].keys().map(String::as_str).collect::<Vec<_>>());
    }

    // Dropping a long chain of changes doesn't overflow the stack.
    #[test]
    fn a_long_chain_of_changes_drops() {
        let mut states = SourceFeatureStates::new(LayerFeatureStates::default());
        for index in 0..1_000_000 {
            states = states.with_change("layer", "1", if index % 2 == 0 { hover() } else { FeatureState::new() });
        }
        drop(states);
    }
}
