//! The collision index of a placement: the shapes placed so far, which each
//! shape placed after them may not collide with, and the features they stand
//! for, which rendered-feature queries of the placement find.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use glam::{DVec2, Vec2};
use mln_style::feature::{GeometryCoordinate, GeometryCoordinates};
use mln_style::geometry::Point;
use mln_style::hash::{HashMap, HashSet};
use smallvec::SmallVec;

use super::grid::{Aabb, Grid, Shape};
use crate::camera::View;
use crate::geo::ScreenCoordinate;
use crate::geo::intersection_tests::polygon_intersects_polygon;
use crate::map::MapMode;
use crate::query::feature_index::{FeatureIndex, IndexedSubfeature};
use crate::tile::OverscaledTileID;
use crate::worker::job::SourceKey;

/// Allocates a globally unique non-zero `bucket_instance_id` shared across all
/// placement participants (`SymbolPlacement` and `DynamicPlacement`) so their
/// [`RetainedQueryData`] entries never collide in [`CollisionIndex`].
#[must_use]
pub fn next_bucket_instance_id() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

/// How far the grid reaches past each edge of the viewport, in pixels.
/// Shapes that cross into the viewport change what shows near its edge, so
/// the padding moves most of those changes offscreen; more padding steadies
/// what shows, and costs more.
const VIEWPORT_PADDING_DEFAULT: f32 = 100.0;
/// The padding of a still image of a tile, which must be much larger so
/// that what crosses the tile's borders isn't cut off.
const VIEWPORT_PADDING_FOR_STATIC_TILES: f32 = 1024.0;
/// The width of a grid cell, in pixels.
const CELL_SIZE: f32 = 25.0;

fn find_viewport_padding(view: &View, map_mode: MapMode) -> f32 {
    if map_mode == MapMode::Tile {
        return VIEWPORT_PADDING_FOR_STATIC_TILES;
    }
    if view.pitch() == 0.0 { VIEWPORT_PADDING_DEFAULT } else { VIEWPORT_PADDING_DEFAULT * 2.0 }
}

/// How a shape may overlap the shapes placed before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Overlap {
    /// Collides with every shape.
    #[default]
    Never,
    /// Collides with none.
    Always,
    /// Collides only with the shapes placed with `Never`.
    Cooperative,
}

/// The collision groups a layer is in ([`StyleLayerType::collision_groups`]),
/// as a placement knows them: its layers that are in the same groups have
/// the same one, and its [`CollisionIndex`] holds which of them collide.
///
/// [`StyleLayerType::collision_groups`]: mln_style::layer::StyleLayerType::collision_groups
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollisionGroup(u16);

impl CollisionGroup {
    /// The groups of every layer of a placement whose layers all collide,
    /// as in an index outside the engine's placements
    /// ([`CollisionIndex::new`]).
    pub const ALL: CollisionGroup = CollisionGroup(0);
}

/// Which of a placement's [`CollisionGroup`]s collide.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Collisions {
    /// How many words a row of `bits` takes.
    stride: usize,
    /// A row per group, with a bit for each group it collides with. Empty
    /// where every group collides with every group.
    bits: Vec<u64>,
}

impl Collisions {
    /// The groups `group` collides with, a bit each: `None` for every
    /// group, as for a group that isn't one of the placement's.
    fn row(&self, group: CollisionGroup) -> Option<&[u64]> {
        if self.stride == 0 {
            return None;
        }
        let start = usize::from(group.0) * self.stride;
        self.bits.get(start..start + self.stride)
    }
}

/// Whether `row` has the bit of the group `id`.
fn collides_with(row: &[u64], id: u16) -> bool {
    row.get(usize::from(id / 64)).is_some_and(|word| word >> (id % 64) & 1 != 0)
}

/// The collision group name for layers that omit `symbol-collision-groups`
/// or include `"default"`.
const DEFAULT_COLLISION_GROUP: &str = "default";

/// A collision group among those of a placement's layers.
#[derive(Clone, PartialEq, Eq)]
enum GroupName<'a> {
    /// The default group (`"default"`, or unset), with the map's
    /// cross-source collisions.
    Default,
    /// The default group on a source, without cross-source collisions.
    DefaultOn(&'a str),
    /// A named group other than `"default"`.
    Named(Cow<'a, str>),
}

/// The collision groups of a placement's layers.
pub(crate) struct CollisionGroups<'a> {
    cross_source_collisions: bool,
    names: SmallVec<[GroupName<'a>; 4]>,
    /// The layers' distinct sets of groups, each a [`CollisionGroup`]: the
    /// groups by their indexes in `names`, in order.
    sets: SmallVec<[SmallVec<[usize; 2]>; 4]>,
}

impl<'a> CollisionGroups<'a> {
    pub(crate) fn new(cross_source_collisions: bool) -> Self {
        CollisionGroups { cross_source_collisions, names: SmallVec::new(), sets: SmallVec::new() }
    }

    /// The groups of a layer on `source` whose resolved collision groups are
    /// `named`, or the default group when `None`.
    pub(crate) fn get(&mut self, source: &'a str, named: Option<Cow<'a, [String]>>) -> CollisionGroup {
        let mut set = SmallVec::<[usize; 2]>::new();
        match named {
            Some(Cow::Borrowed(named)) => {
                set.extend(named.iter().map(|name| self.named(source, Cow::Borrowed(name.as_str()))));
            }
            Some(Cow::Owned(named)) => {
                set.extend(named.into_iter().map(|name| self.named(source, Cow::Owned(name))));
            }
            None => set.push(self.name(self.default_name(source))),
        }
        set.sort_unstable();
        set.dedup();
        let index = self.sets.iter().position(|held| *held == set).unwrap_or_else(|| {
            self.sets.push(set);
            self.sets.len() - 1
        });
        CollisionGroup(index as u16)
    }

    fn default_name(&self, source: &'a str) -> GroupName<'a> {
        if self.cross_source_collisions { GroupName::Default } else { GroupName::DefaultOn(source) }
    }

    fn named(&mut self, source: &'a str, name: Cow<'a, str>) -> usize {
        let group = if name == DEFAULT_COLLISION_GROUP { self.default_name(source) } else { GroupName::Named(name) };
        self.name(group)
    }

    fn name(&mut self, name: GroupName<'a>) -> usize {
        self.names.iter().position(|held| *held == name).unwrap_or_else(|| {
            self.names.push(name);
            self.names.len() - 1
        })
    }

    /// Writes which of the layers' groups collide to `collisions`: those
    /// that share a group.
    pub(crate) fn collisions(&self, collisions: &mut Collisions) {
        let stride = self.sets.len().div_ceil(64);
        collisions.bits.clear();
        collisions.bits.resize(self.sets.len() * stride, 0);
        let mut all = true;
        for (row, a) in self.sets.iter().enumerate() {
            for (column, b) in self.sets.iter().enumerate() {
                let shared = a.iter().any(|name| b.contains(name));
                all &= shared;
                if shared {
                    collisions.bits[row * stride + column / 64] |= 1 << (column % 64);
                }
            }
        }
        if all {
            collisions.bits.clear();
        }
        collisions.stride = if all { 0 } else { stride };
    }
}

/// What a shape inserted in a [`CollisionIndex`] stands for.
#[derive(Clone, Copy)]
pub struct Item<'a> {
    /// The feature, as queries return it.
    pub feature: &'a IndexedSubfeature,
    /// The record of the feature's bucket ([`CollisionIndex::retain`]),
    /// which queries look the feature up in.
    pub record: u32,
    /// How the shape was placed, which a later shape placed with
    /// [`Overlap::Cooperative`] reads.
    pub overlap: Overlap,
    /// Whether the shape stays out of the way of the shapes placed after
    /// it: they don't collide with it, and queries still find it.
    pub ignore_placement: bool,
    /// Where the shape's symbol stands, if it hides behind the ground as
    /// the shaders draw it: the point of its tile it draws at, in tile units
    /// (translated), and its height, in meters. Queries don't find a shape
    /// that the ground in front of that point hides.
    pub stands_at: Option<(Point<f64>, f64)>,
}

/// What queries of a placement read of a bucket whose shapes it placed.
#[derive(Debug)]
pub struct RetainedQueryData {
    pub bucket_instance_id: u32,
    pub feature_index: Option<Arc<FeatureIndex>>,
    pub tile_id: OverscaledTileID,
    /// The tile's source, whose feature state queries return.
    pub source: SourceKey,
    /// The order of the bucket's features as the bucket last sorted them,
    /// for a bucket whose features sort by their position.
    pub feature_sort_order: Option<Arc<Vec<usize>>>,
}

/// Hot per-shape collision metadata stored inline in `collision_grid`.
/// Cold query fields live once per inserted item in [`CollisionIndex::features`],
/// avoiding cloning `IndexedSubfeature` (and its `Arc<str>` fields) for every
/// collision circle along a line label.
#[derive(Clone, Copy, Debug)]
struct PlacedShape {
    feature: u32,
    collision_group_id: u16,
    overlap_mode: Overlap,
}

/// The shapes a placement places, in viewport pixels plus
/// [`viewport_padding`](Self::viewport_padding) on each side: one grid that
/// later shapes collide with, and one of the shapes placed with
/// [`Item::ignore_placement`], which they don't. It keeps the query data of
/// the buckets whose shapes it holds.
pub struct CollisionIndex {
    view: View,
    /// The viewport's size, in pixels.
    size: DVec2,

    viewport_padding: f32,
    /// Which of the groups of the placement's layers collide.
    collisions: Collisions,
    collision_grid: Grid<PlacedShape>,
    ignored_grid: Grid<u32>,
    /// One entry per [`insert`](Self::insert) call with at least one shape,
    /// referenced by index from `collision_grid` and `ignored_grid`.
    features: Vec<IndexedSubfeature>,

    screen_right_boundary: f32,
    screen_bottom_boundary: f32,
    grid_right_boundary: f32,
    grid_bottom_boundary: f32,

    retained_query_data: HashMap<u32, RetainedQueryData>,
}

impl CollisionIndex {
    /// An empty collision index of `view` in `map_mode`.
    #[must_use]
    pub fn new(view: &View, map_mode: MapMode) -> Self {
        CollisionIndex::reusing(view, map_mode, None)
    }

    /// An empty collision index, as [`new`](Self::new) makes, that reuses
    /// the grids of `previous`, an index placement no longer reads.
    /// Placement makes one for every placement, and the grids keep their
    /// allocations across resets.
    pub(crate) fn reusing(view: &View, map_mode: MapMode, previous: Option<CollisionIndex>) -> Self {
        let viewport_padding = find_viewport_padding(view, map_mode);
        let size = view.size();
        // The grid covers the viewport and its padding on each side.
        let width = size.width as f32;
        let height = size.height as f32;
        let grid_width = width + 2.0 * viewport_padding;
        let grid_height = height + 2.0 * viewport_padding;
        let grid_size = Vec2::new(grid_width, grid_height);
        let (collision_grid, ignored_grid, features, retained_query_data) = match previous {
            Some(mut previous) => {
                previous.collision_grid.reset(grid_size, CELL_SIZE);
                previous.ignored_grid.reset(grid_size, CELL_SIZE);
                previous.features.clear();
                previous.retained_query_data.clear();
                (previous.collision_grid, previous.ignored_grid, previous.features, previous.retained_query_data)
            }
            None => (Grid::new(grid_size, CELL_SIZE), Grid::new(grid_size, CELL_SIZE), Vec::new(), HashMap::default()),
        };
        CollisionIndex {
            view: view.clone(),
            size: DVec2::new(f64::from(size.width), f64::from(size.height)),
            viewport_padding,
            collisions: Collisions::default(),
            collision_grid,
            ignored_grid,
            features,
            screen_right_boundary: width + viewport_padding,
            screen_bottom_boundary: height + viewport_padding,
            grid_right_boundary: grid_width,
            grid_bottom_boundary: grid_height,
            retained_query_data,
        }
    }

    /// Which of the groups of the placement's layers collide.
    pub(crate) fn collisions(&self) -> &Collisions {
        &self.collisions
    }

    /// Has the groups of the placement's layers collide as `collisions`
    /// says, before the layers place.
    pub(crate) fn set_collisions(&mut self, collisions: &Collisions) {
        self.collisions.clone_from(collisions);
    }

    /// The view the index places in.
    #[must_use]
    pub fn view(&self) -> &View {
        &self.view
    }

    /// How far the grid reaches past each edge of the viewport, in pixels:
    /// where a shape at the viewport's top-left corner is.
    #[must_use]
    pub fn viewport_padding(&self) -> f32 {
        self.viewport_padding
    }

    /// Where `x` and `y`, a point in normalized device coordinates (y up),
    /// are in the grid (y down).
    #[inline]
    #[must_use]
    pub fn to_grid(&self, x: f64, y: f64) -> Vec2 {
        let viewport_padding = f64::from(self.viewport_padding);
        Vec2::new(
            (f64::midpoint(x, 1.0) * self.size.x + viewport_padding) as f32,
            (f64::midpoint(-y, 1.0) * self.size.y + viewport_padding) as f32,
        )
    }

    /// `shape`, in the grid, in pixels from the viewport's top-left corner.
    #[must_use]
    pub fn to_viewport(&self, shape: Shape) -> Shape {
        let padding = Vec2::splat(self.viewport_padding);
        match shape {
            Shape::Box(aabb) => Shape::Box(Aabb::new(aabb.min - padding, aabb.max - padding)),
            Shape::Circle { center, radius } => Shape::Circle { center: center - padding, radius },
        }
    }

    /// Whether `bounds` are wholly outside the viewport, in its padding or
    /// past it.
    #[inline]
    #[must_use]
    pub fn is_offscreen(&self, bounds: &Aabb) -> bool {
        bounds.max.x < self.viewport_padding
            || bounds.min.x >= self.screen_right_boundary
            || bounds.max.y < self.viewport_padding
            || bounds.min.y >= self.screen_bottom_boundary
    }

    /// Whether `bounds` reach into the grid. A shape outside it can't place,
    /// though [`collides`](Self::collides) doesn't say so.
    #[inline]
    #[must_use]
    pub fn is_inside_grid(&self, bounds: &Aabb) -> bool {
        bounds.max.x >= 0.0
            && bounds.min.x < self.grid_right_boundary
            && bounds.max.y >= 0.0
            && bounds.min.y < self.grid_bottom_boundary
    }

    /// Whether `shape`, of a layer in `group` and placed with `overlap`,
    /// collides with a shape placed before it, of a layer whose group
    /// collides with `group`.
    #[inline]
    #[must_use]
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    pub fn collides(&self, shape: &Shape, overlap: Overlap, group: CollisionGroup) -> bool {
        let row = self.collisions.row(group);
        let collides = |placed: &PlacedShape| row.is_none_or(|row| collides_with(row, placed.collision_group_id));
        match overlap {
            Overlap::Never => self.collision_grid.any(shape, collides),
            Overlap::Always => false,
            Overlap::Cooperative => {
                self.collision_grid.any(shape, |placed| placed.overlap_mode == Overlap::Never && collides(placed))
            }
        }
    }

    /// Inserts `shapes`, which stand for `item`, in `group`.
    #[inline]
    #[cfg_attr(mln_opt_speed, optimize(speed))]
    pub fn insert(&mut self, shapes: &[Option<Shape>], item: &Item<'_>, group: CollisionGroup) {
        let mut iter = shapes.iter().flatten();
        let Some(&first) = iter.next() else {
            return;
        };
        let Ok(feature_idx) = u32::try_from(self.features.len()) else {
            return;
        };
        self.features.push(IndexedSubfeature {
            bucket_instance_id: item.record,
            collision_group_id: group.0,
            overlap_mode: item.overlap,
            stands_at: item.stands_at,
            ..item.feature.clone()
        });
        if item.ignore_placement {
            self.ignored_grid.insert(feature_idx, first);
            for &shape in iter {
                self.ignored_grid.insert(feature_idx, shape);
            }
        } else {
            let placed = PlacedShape { feature: feature_idx, collision_group_id: group.0, overlap_mode: item.overlap };
            self.collision_grid.insert(placed, first);
            for &shape in iter {
                self.collision_grid.insert(placed, shape);
            }
        }
    }

    /// Keeps `data` for queries of the features of the bucket of `record`,
    /// unless the index keeps the bucket's already.
    pub fn retain(&mut self, record: u32, data: impl FnOnce() -> RetainedQueryData) {
        self.retained_query_data.entry(record).or_insert_with(data);
    }

    /// Has queries return the features of the bucket of `record` in
    /// `order`, if the index keeps its query data.
    pub fn set_query_order(&mut self, record: u32, order: Option<&Arc<Vec<usize>>>) {
        if let Some(retained) = self.retained_query_data.get_mut(&record) {
            retained.feature_sort_order = order.cloned();
        }
    }

    /// The query data of a bucket instance; `Err` if there is none.
    pub(crate) fn query_data(&self, record: u32) -> Result<&RetainedQueryData, String> {
        self.retained_query_data.get(&record).ok_or_else(|| format!("no query data of the bucket instance {record}"))
    }

    /// The features whose shapes `query_geometry`, in viewport pixels,
    /// touches and `shows` takes, by their record.
    pub(crate) fn query_rendered(
        &self,
        query_geometry: &[ScreenCoordinate],
        shows: impl Fn(&IndexedSubfeature) -> bool,
    ) -> HashMap<u32, Vec<IndexedSubfeature>> {
        let mut result: HashMap<u32, Vec<IndexedSubfeature>> = HashMap::default();
        if query_geometry.is_empty() || (self.collision_grid.is_empty() && self.ignored_grid.is_empty()) {
            return result;
        }

        // The query in the grid, as integers for the intersection tests, and
        // its bounding box.
        let mut integer_query = GeometryCoordinates::with_capacity(query_geometry.len());
        let mut envelope = Aabb::new(Vec2::INFINITY, Vec2::NEG_INFINITY);
        for point in query_geometry {
            let point = Vec2::new(point.x as f32, point.y as f32) + self.viewport_padding;
            integer_query.push(Point::new(point.x as i16, point.y as i16));
            envelope.min = envelope.min.min(point);
            envelope.max = envelope.max.max(point);
        }
        let envelope = Shape::Box(envelope);

        let features = self
            .collision_grid
            .query(&envelope)
            .map(|(placed, shape)| (&self.features[placed.feature as usize], shape))
            .chain(self.ignored_grid.query(&envelope).map(|(&idx, shape)| (&self.features[idx as usize], shape)));
        let mut seen_buckets: HashMap<u32, HashSet<usize>> = HashMap::default();
        for (feature, shape) in features {
            // Skip already seen features.
            let seen_features = seen_buckets.entry(feature.bucket_instance_id).or_default();
            if seen_features.contains(&feature.index) {
                continue;
            }

            if !polygon_intersects_box(&integer_query, &shape.bounds()) || !shows(feature) {
                continue;
            }

            seen_features.insert(feature.index);
            result.entry(feature.bucket_instance_id).or_default().push(feature.clone());
        }

        result
    }
}

/// Whether `polygon`, in integer grid pixels, touches `bbox`, whose corners
/// truncate to integers as the polygon's points did: the test is accurate to a
/// pixel.
fn polygon_intersects_box(polygon: &[GeometryCoordinate], bbox: &Aabb) -> bool {
    let (min_x, min_y) = (bbox.min.x as i16, bbox.min.y as i16);
    let (max_x, max_y) = (bbox.max.x as i16, bbox.max.y as i16);
    let corners =
        [Point::new(min_x, min_y), Point::new(max_x, min_y), Point::new(max_x, max_y), Point::new(min_x, max_y)];
    polygon_intersects_polygon(polygon, &corners)
}

#[cfg(test)]
mod tests {
    use mln_style::size::Size;

    use super::*;

    fn feature() -> IndexedSubfeature {
        IndexedSubfeature {
            index: 0,
            source_layer_name: Arc::from(""),
            bucket_leader_id: Arc::from(""),
            sort_index: 0,
            bucket_instance_id: 0,
            collision_group_id: 0,
            overlap_mode: Overlap::Never,
            stands_at: None,
        }
    }

    fn collision_index() -> CollisionIndex {
        let mut state = crate::camera::TransformState::default();
        state.set_size(Size::new(512, 512));
        CollisionIndex::new(state.view(), MapMode::Static)
    }

    fn insert(index: &mut CollisionIndex, overlap: Overlap, group: CollisionGroup) {
        let projected = [Some(Shape::Box(Aabb::new(Vec2::splat(100.0), Vec2::splat(200.0))))];
        let feature = feature();
        let item = Item { feature: &feature, record: 1, overlap, ignore_placement: false, stands_at: None };
        index.insert(&projected, &item, group);
    }

    fn collides(index: &CollisionIndex, overlap: Overlap, group: CollisionGroup) -> bool {
        let projected = Shape::Box(Aabb::new(Vec2::splat(150.0), Vec2::splat(250.0)));
        index.collides(&projected, overlap, group)
    }

    const ALL: CollisionGroup = CollisionGroup::ALL;

    #[test]
    fn modes_collide_with_a_never_box() {
        let mut index = collision_index();
        insert(&mut index, Overlap::Never, ALL);
        assert!(collides(&index, Overlap::Never, ALL));
        assert!(!collides(&index, Overlap::Always, ALL));
        assert!(collides(&index, Overlap::Cooperative, ALL));
    }

    #[test]
    fn only_never_collides_with_an_overlapping_box() {
        for placed in [Overlap::Always, Overlap::Cooperative] {
            let mut index = collision_index();
            insert(&mut index, placed, ALL);
            assert!(collides(&index, Overlap::Never, ALL), "never over {placed:?}");
            assert!(!collides(&index, Overlap::Always, ALL), "always over {placed:?}");
            assert!(!collides(&index, Overlap::Cooperative, ALL), "cooperative over {placed:?}");
        }
    }

    /// The groups of layers on `source` that set `named`, top to bottom,
    /// and which of them collide.
    fn groups(cross_source_collisions: bool, layers: &[(&str, Option<&[&str]>)]) -> (Vec<CollisionGroup>, Collisions) {
        let named: Vec<Option<Vec<String>>> = layers
            .iter()
            .map(|(_, named)| named.map(|named| named.iter().map(|&name| name.to_owned()).collect()))
            .collect();
        let mut groups = CollisionGroups::new(cross_source_collisions);
        let layers = layers
            .iter()
            .zip(&named)
            .map(|((source, _), named)| groups.get(source, named.as_deref().map(Cow::Borrowed)))
            .collect();
        let mut collisions = Collisions::default();
        groups.collisions(&mut collisions);
        (layers, collisions)
    }

    /// Whether a shape of `later` collides with one of `earlier` placed
    /// before it, both placed with `overlap`, as `collisions` says.
    fn group_collides(
        collisions: &Collisions,
        overlap: Overlap,
        earlier: CollisionGroup,
        later: CollisionGroup,
    ) -> bool {
        let mut index = collision_index();
        index.set_collisions(collisions);
        insert(&mut index, Overlap::Never, earlier);
        collides(&index, overlap, later)
    }

    #[test]
    fn layers_collide_where_they_share_a_group() {
        let (layers, collisions) = groups(
            true,
            &[("a", Some(&["pins"])), ("a", Some(&["labels"])), ("a", Some(&["labels", "pins"])), ("a", Some(&[]))],
        );
        let [pins, labels, both, none] = layers[..] else { panic!("four layers") };
        for overlap in [Overlap::Never, Overlap::Cooperative] {
            let collides = |earlier, later| group_collides(&collisions, overlap, earlier, later);
            assert!(collides(pins, pins), "{overlap:?}");
            assert!(!collides(pins, labels), "{overlap:?}");
            assert!(collides(pins, both) && collides(both, pins) && collides(labels, both), "{overlap:?}");
            assert!(!collides(none, none) && !collides(both, none) && !collides(none, both), "{overlap:?}");
        }
    }

    #[test]
    fn layers_that_set_no_groups_share_one_or_one_per_source() {
        let unset: [(&str, Option<&[&str]>); 3] = [("a", None), ("b", None), ("a", None)];
        let (layers, collisions) = groups(true, &unset);
        let collides = |earlier, later| group_collides(&collisions, Overlap::Never, earlier, later);
        assert!(collides(layers[0], layers[1]) && collides(layers[0], layers[2]));

        let (layers, collisions) = groups(false, &unset);
        let collides = |earlier, later| group_collides(&collisions, Overlap::Never, earlier, later);
        assert!(collides(layers[0], layers[2]));
        assert!(!collides(layers[0], layers[1]));
    }

    /// A layer's names are other groups than the one of the layers that
    /// set none, whatever it is named after, except `"default"`.
    #[test]
    fn a_named_group_is_not_the_group_of_layers_that_set_none() {
        let (layers, collisions) = groups(false, &[("a", None), ("b", Some(&["a"])), ("a", Some(&["a"]))]);
        let collides = |earlier, later| group_collides(&collisions, Overlap::Never, earlier, later);
        assert!(!collides(layers[0], layers[1]));
        assert!(collides(layers[1], layers[2]), "named groups cross sources");
    }

    #[test]
    fn default_group_name_matches_omitting_the_property() {
        let (layers, collisions) = groups(
            true,
            &[
                ("a", None),
                ("a", Some(&["default"])),
                ("b", Some(&["default"])),
                ("a", Some(&["default", "pins"])),
                ("b", Some(&["pins"])),
                ("a", Some(&["labels"])),
                ("a", Some(&[])),
            ],
        );
        let [unset_a, default_a, default_b, both, pins_b, labels_a, none] = layers[..] else { panic!("seven layers") };
        assert_eq!(unset_a, default_a);
        assert_eq!(unset_a, default_b);
        let collides = |earlier, later| group_collides(&collisions, Overlap::Never, earlier, later);
        assert!(collides(unset_a, default_b));
        assert!(collides(both, unset_a) && collides(both, pins_b));
        assert!(!collides(both, labels_a) && !collides(both, none) && !collides(none, none));

        // Without cross-source collisions, `"default"` stays scoped to its source while named groups cross sources.
        let (layers, collisions) = groups(
            false,
            &[
                ("a", None),
                ("a", Some(&["default"])),
                ("b", None),
                ("b", Some(&["default"])),
                ("a", Some(&["default", "pins"])),
                ("b", Some(&["pins"])),
            ],
        );
        let [unset_a, default_a, unset_b, default_b, both_a, pins_b] = layers[..] else { panic!("six layers") };
        assert_eq!(unset_a, default_a);
        assert_eq!(unset_b, default_b);
        let collides = |earlier, later| group_collides(&collisions, Overlap::Never, earlier, later);
        assert!(collides(unset_a, default_a) && collides(unset_b, default_b));
        assert!(!collides(default_a, default_b) && !collides(unset_a, default_b));
        assert!(collides(both_a, unset_a) && collides(both_a, pins_b));
        assert!(!collides(both_a, unset_b) && !collides(both_a, default_b));
    }

    /// More groups than a word of the index's rows holds.
    #[test]
    fn many_groups_collide_only_with_themselves() {
        let names: Vec<String> = (0..130).map(|i| i.to_string()).collect();
        let named: Vec<[&str; 1]> = names.iter().map(|name| [name.as_str()]).collect();
        let layers: Vec<(&str, Option<&[&str]>)> = named.iter().map(|named| ("a", Some(&named[..]))).collect();
        let (layers, collisions) = groups(true, &layers);
        let collides = |earlier, later| group_collides(&collisions, Overlap::Never, earlier, later);
        for (earlier, later) in [(0, 0), (0, 64), (64, 64), (64, 129), (129, 129), (129, 0)] {
            assert_eq!(collides(layers[earlier], layers[later]), earlier == later, "{earlier} then {later}");
        }
    }

    #[test]
    fn multi_shape_insert_shares_one_feature_entry_and_queries_both_grids() {
        let mut index = collision_index();
        let f1 = IndexedSubfeature { index: 7, ..feature() };
        let shapes = [
            Some(Shape::Circle { center: Vec2::new(150.0, 150.0), radius: 10.0 }),
            None,
            Some(Shape::Circle { center: Vec2::new(180.0, 150.0), radius: 10.0 }),
        ];
        index.insert(
            &shapes,
            &Item { feature: &f1, record: 1, overlap: Overlap::Never, ignore_placement: false, stands_at: None },
            ALL,
        );
        assert_eq!(index.features.len(), 1);

        let f2 = IndexedSubfeature { index: 9, ..feature() };
        let ignored = [Some(Shape::Box(Aabb::new(Vec2::new(145.0, 145.0), Vec2::new(155.0, 155.0))))];
        index.insert(
            &ignored,
            &Item { feature: &f2, record: 2, overlap: Overlap::Never, ignore_placement: true, stands_at: None },
            ALL,
        );
        assert_eq!(index.features.len(), 2);

        let pad = f64::from(index.viewport_padding());
        let query = [
            ScreenCoordinate::new(140.0 - pad, 140.0 - pad),
            ScreenCoordinate::new(190.0 - pad, 140.0 - pad),
            ScreenCoordinate::new(190.0 - pad, 160.0 - pad),
            ScreenCoordinate::new(140.0 - pad, 160.0 - pad),
        ];
        let found = index.query_rendered(&query, |_| true);
        assert_eq!(found.get(&1).map(|v| v.iter().map(|f| f.index).collect::<Vec<_>>()), Some(vec![7]));
        assert_eq!(found.get(&2).map(|v| v.iter().map(|f| f.index).collect::<Vec<_>>()), Some(vec![9]));
    }
}
