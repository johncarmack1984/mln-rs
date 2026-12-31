//! The placement contract: which of the frame's labels and other marks
//! show, each where it collides with nothing placed before it, and how they
//! fade between placements. A tile-mode placement can record what it placed
//! ([`PlacedSymbolData`]).
//!
//! A layer type whose layers place registers a participant, a [`Placement`],
//! with
//! [`RegistryBuilder::add_placing_layer_type::<P>()`](crate::RegistryBuilder::add_placing_layer_type),
//! which registers its layer type too. Each renderer makes one of each
//! type's and calls it for the layers of the type that the frame draws.
//!
//! The engine owns what is the same for every participant: the schedule,
//! which decides when to place and keeps the clock that what shows fades
//! on; each placement's [`CollisionIndex`], with its grids, padding, overlap
//! rule ([`Overlap`]), collision groups and the query data of the buckets
//! whose shapes it holds; the order the layers place in; committing a
//! placement; tile mode's records, and the shapes a placement tested, which
//! a frame's layer can ask for ([`TestedShape`]). A participant owns what its type
//! places: it turns its layers' features into [`Shape`]s, decides which
//! shows, and keeps what each showed as, which its layers draw. It reads
//! the frame's buckets by their [`BucketKey`]s ([`LaidBuckets`]), and where
//! terrain draws, stands its marks on the ground the frame drew
//! ([`TerrainElevation`]).
//!
//! Each frame, the engine calls every participant:
//!
//! 1. [`collect`](Placement::collect), in the frame's update of each layer
//!    of its type, once the layer's own update found its tiles.
//! 2. [`prepare`](Placement::prepare), with the layers that place, which
//!    brings what the participant keeps up to date with the frame's buckets
//!    and says whether its own inputs changed since the current placement.
//! 3. When the schedule places: [`begin`](Placement::begin); in tile mode
//!    [`place_crossing`](Placement::place_crossing); for each layer of every
//!    type, topmost first, [`place`](Placement::place); and then
//!    [`commit`](Placement::commit). In a continuous map, a type with
//!    nothing to place forgets its buckets and its placement instead.
//! 4. [`update`](Placement::update), which brings its buckets to the
//!    current placement.
//!
//! A still image places every frame, and every type forgets its buckets after
//! it. The layers place topmost first, so a layer's shapes give way to those
//! of the layers above it, whatever their types, that share a collision
//! group with it ([`StyleLayerType::collision_groups`]). Layers that omit the
//! property share the `"default"` group, or without the map's cross-source
//! collisions, one per source.
//!
//! [`StyleLayerType::collision_groups`]: mln_style::layer::StyleLayerType::collision_groups
//!
//! A continuous map places when its schedule is due and placing would show
//! something else: the view, the map mode, the style's transitions, the
//! layers' collision groups or the ground changed; the sources hold tiles that
//! wait for placement to fade them out; what showed was still fading; or a
//! participant says so ([`Prepared::changed`]).

mod dynamic;
mod grid;
mod index;
mod point_box;
mod run;
mod schedule;

use std::time::Duration;

pub(crate) use self::dynamic::DynamicPlacement;
pub use self::grid::{Aabb, Shape};
pub use self::index::{CollisionGroup, CollisionIndex, Item, Overlap, RetainedQueryData, next_bucket_instance_id};
pub use self::point_box::{
    CollisionBoundaries, IntersectStatus, OpacityState, PERSPECTIVE_RATIO_CUTOFF, PlacedTile, PointBoxParams,
    ProjectedAnchor, ProjectedBox, intersect_tile_edges, project_anchor, project_point_box, project_tile_boundaries,
    tile_skew_vectors, to_viewport,
};
#[cfg(feature = "bench")]
pub use self::run::PlacingLayers;
pub(crate) use self::run::{ErasedPlacement, Placements, participant};
#[cfg(feature = "bench")]
pub(crate) use self::run::{place_alone, placing_layers};
pub(crate) use self::schedule::{PlacementController, PlacementInputs};
use crate::camera::View;
pub use crate::draw::identity::SimpleIdentity;
use crate::layer::bucket::{Bucket, ErasedBucket};
pub(crate) use crate::layer::layer_drawing::ChangedBuckets;
use crate::layer::layer_type::EvaluatedLayer;
use crate::layer::render_layer::Layer;
use crate::map::MapMode;
use crate::render::terrain::TerrainElevation;
use crate::render::tile::FrameTile;
use crate::tile::DataTileID;
pub use crate::worker::job::SourceKey;

/// Drops inactive `(bucket_id, wrap)` entries from `states`.
///
/// When `migrate_wraps` is true (on the globe, where a canonical tile occupies
/// one wrap at a time), returns the departing state per `bucket_id` (breaking
/// ties deterministically toward wrap 0) so the caller can transfer its
/// placement identity to the tile's new wrap.
pub fn extract_departing_states<S>(
    states: &mut mln_style::hash::HashMap<(SimpleIdentity, i16), S>,
    active: &mln_style::hash::HashSet<(SimpleIdentity, i16)>,
    migrate_wraps: bool,
) -> mln_style::hash::HashMap<SimpleIdentity, (i16, S)> {
    let mut departing = mln_style::hash::HashMap::default();
    if !migrate_wraps {
        states.retain(|key, _| active.contains(key));
        return departing;
    }
    for ((bucket_id, old_wrap), state) in states.extract_if(|key, _| !active.contains(key)) {
        match departing.entry(bucket_id) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert((old_wrap, state));
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let existing_wrap = slot.get().0;
                if (old_wrap.abs(), old_wrap) < (existing_wrap.abs(), existing_wrap) {
                    slot.insert((old_wrap, state));
                }
            }
        }
    }
    departing
}

/// A placing layer type's part of placement. Per layer, it turns the
/// features of the layer's tiles into [`Shape`]s, shows those that collide
/// with nothing in the placement's [`CollisionIndex`] and inserts them, and
/// it keeps what each of its items showed as, which its buckets draw. The
/// module's comment says when the engine calls each hook.
pub trait Placement: Default + 'static {
    /// The layer type whose layers place.
    type Layer: Layer;

    /// Collects what the participant places and draws of `tiles`, the
    /// frame's tiles of `layer` in the order the layer draws them, each with
    /// what it holds for the layer. Returns whether the layer places: the
    /// engine then gives it to [`place`](Self::place) by `layer.key`. What
    /// the participant collected is the frame's; it drops the last frame's
    /// in [`begin_frame`](Self::begin_frame).
    fn collect(&mut self, layer: &CollectCx<'_, Self::Layer>, tiles: &[FrameTile<'_, Self::Layer>]) -> bool;

    /// Drops what the participant collected of the last frame's layers,
    /// before the frame's layers update.
    fn begin_frame(&mut self);

    /// Readies the frame's placement, before the schedule decides whether
    /// to place: brings what the participant keeps of `layers`, those of its
    /// layers that place, bottom to top, up to date with the frame's
    /// buckets, and says what of its own inputs changed since the current
    /// placement.
    fn prepare(&mut self, layers: &[PlacingLayer], cx: &mut PrepareCx<'_>) -> Prepared;

    /// Begins a placement: in a continuous map it places against the
    /// current one, which it replaces; in a still image against none.
    fn begin(&mut self, cx: &mut PlaceCx<'_>);

    /// Tile mode's first round: places what of `layers`' items crosses the
    /// borders of its tile, or a neighbor's, so that the tiles on either
    /// side agree on it. [`place`](Self::place) then places the rest.
    fn place_crossing(&mut self, _layers: &[PlacingLayer], _cx: &mut PlaceCx<'_>) {}

    /// Places `layer`'s items: each shows where its shapes collide with
    /// nothing of the layer's [group](PlacingLayer::group) in `cx.index`,
    /// which it then inserts them in.
    fn place(&mut self, layer: &PlacingLayer, cx: &mut PlaceCx<'_>);

    /// Ends the placement: it is now the current one. Returns what it
    /// changed of what shows.
    fn commit(&mut self, cx: &mut CommitCx<'_>) -> Placed;

    /// Brings the buckets of the frame's layers of the type to the current
    /// placement, each frame after the schedule placed or didn't.
    fn update(&mut self, cx: &mut UpdateCx<'_>);

    /// Forgets what the participant keeps of its layers' buckets from frame
    /// to frame: the renderer's tiles went, or the frame is a still image's,
    /// which keeps none.
    fn forget_buckets(&mut self);

    /// Forgets the current placement: the engine dropped it, so what it
    /// showed is gone.
    fn forget_placement(&mut self);

    /// Drops offscreen cached placement state while preserving active tiles.
    fn clear_offscreen(&mut self) {}

    /// Shifts wrap-keyed placement state by `wrap_delta` world copies east when
    /// the camera's longitude wraps across the antimeridian.
    fn handle_wrap_jump(&mut self, _wrap_delta: i16) {}
}

/// A layer that a [`Placement`] collects in the frame's update.
pub struct CollectCx<'a, L: Layer> {
    /// What the engine gives the layer to [`Placement::place`] by.
    pub key: usize,
    /// The layer's values of the frame.
    pub values: &'a EvaluatedLayer<L::Style>,
    /// The tiles of the layer's source, if it has tiles.
    pub source: Option<SourceKey>,
}

/// A layer that places in the frame, as the engine gives it to a
/// [`Placement`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacingLayer {
    /// The layer's [`CollectCx::key`].
    pub key: usize,
    /// The layer's position among the frame's placing layers of every
    /// type, topmost first, which the order of their shapes follows.
    pub position: usize,
    /// The layer's collision groups, which its shapes collide in.
    pub group: CollisionGroup,
}

/// What a [`Placement::prepare`] reads.
pub struct PrepareCx<'a> {
    /// The view the frame draws.
    pub view: &'a View,
    /// The map's mode.
    pub mode: MapMode,
    /// The ground the frame's marks stand on, where terrain draws.
    pub ground: Option<&'a TerrainElevation>,
    /// The buckets of the frame's tiles.
    pub buckets: &'a dyn LaidBuckets,
}

/// What a [`Placement`] reads and changes while it places.
pub struct PlaceCx<'a> {
    /// The placement's shapes so far, which those placed now may not
    /// collide with.
    pub index: &'a mut CollisionIndex,
    /// The view placed in.
    pub view: &'a View,
    /// The map's mode: in [`MapMode::Tile`], the placement has a crossing
    /// round ([`Placement::place_crossing`]) before the rest.
    pub mode: MapMode,
    /// The ground the marks stand on, where terrain draws.
    pub ground: Option<&'a TerrainElevation>,
    /// The buckets of the frame's tiles.
    pub buckets: &'a dyn LaidBuckets,
    /// The records of what a tile-mode placement placed, while the
    /// renderer collects them.
    pub records: Option<&'a mut Vec<PlacedSymbolData>>,
    /// The shapes the placement tests, while a layer of the frame reads
    /// them ([`Evaluation::reads_collision_shapes`]).
    ///
    /// [`Evaluation::reads_collision_shapes`]: crate::layer::render_layer::Evaluation::reads_collision_shapes
    pub tested: Option<&'a mut Vec<TestedShape>>,
}

/// What a [`Placement::commit`] reads.
pub struct CommitCx<'a> {
    /// The map's mode: a continuous map fades what shows from the placement
    /// before, a still image shows it at once.
    pub mode: MapMode,
    /// How far the fade of the placement this one replaces had come: 0 as
    /// it started, 1 and past once it was done.
    pub fade: f32,
    /// The buckets of the frame's tiles.
    pub buckets: &'a dyn LaidBuckets,
}

/// What a [`Placement::update`] reads and changes.
pub struct UpdateCx<'a> {
    /// The view the frame draws.
    pub view: &'a View,
    /// The map's mode.
    pub mode: MapMode,
    /// Whether the frame placed, or dropped the placement.
    pub placed: bool,
    /// The ground the current placement's marks stand on, where terrain
    /// draws.
    pub ground: Option<&'a TerrainElevation>,
    /// The current placement's index, whose query data the participant
    /// keeps up to date with how its buckets sort their features.
    pub index: &'a mut CollisionIndex,
    /// The buckets of the frame's tiles.
    pub buckets: &'a dyn LaidBuckets,
    /// The buckets whose vertices changed, which the draws that copied them
    /// copy again.
    pub changed: &'a mut ChangedBuckets,
    /// Dynamic atlas images visible in the current placement.
    pub visible_images: &'a mut mln_style::hash::HashSet<String>,
}

/// What a [`Placement::prepare`] says of the participant's own inputs: the
/// engine compares the rest (the module's comment lists it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prepared {
    /// Whether the participant can place items it couldn't before, which in
    /// a flat view shortens the wait of a continuous map for its next
    /// placement to `Prepared::SOON`.
    pub added: bool,
    /// Whether placing now would place from other inputs than the current
    /// placement did, which a continuous map places again for.
    pub changed: bool,
}

impl Prepared {
    /// How soon after a placement a flat view places again where a
    /// participant [added](Self::added) items: new items usually come from
    /// several tiles in a row, which the short wait places together.
    pub(crate) const SOON: Duration = Duration::from_millis(30);
}

/// What a placement changed of what shows, which the schedule of a
/// continuous map reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    /// Whether what shows changed from the placement it replaces, which
    /// starts its fade.
    pub changed: bool,
    /// Whether everything that shows or hides was at the end of its fade
    /// when the placement was made. A placement that wasn't places again,
    /// once due, to bring it there.
    pub settled: bool,
}

/// A placement that changed nothing and is settled.
impl Default for Placed {
    fn default() -> Self {
        Placed { changed: false, settled: true }
    }
}

impl std::ops::BitOrAssign for Placed {
    /// The placement of both: changed where either changed, settled where
    /// both are.
    fn bitor_assign(&mut self, other: Placed) {
        self.changed |= other.changed;
        self.settled &= other.settled;
    }
}

/// A shape that a placement tested for a mark, which a debug overlay draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TestedShape {
    /// The shape, in pixels from the view's top-left corner
    /// ([`CollisionIndex::to_viewport`]).
    pub shape: Shape,
    /// Whether the mark placed. A mark that collided, or that hides for
    /// another reason, such as a part it waits for, didn't.
    pub placed: bool,
}

/// What a tile-mode placement placed of a symbol, which a tool reads to
/// check that neighboring tiles agree.
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedSymbolData {
    /// Contents of the label
    pub key: String,
    /// If symbol contains text, text collision box in viewport coordinates
    pub text_collision_box: Option<Aabb>,
    /// If symbol contains icon, icon collision box in viewport coordinates
    pub icon_collision_box: Option<Aabb>,
    /// Symbol text was placed
    pub text_placed: bool,
    /// Symbol icon was placed
    pub icon_placed: bool,
    /// Symbol text or icon collision box intersects tile borders
    pub intersects_tile_border: bool,
    /// The viewport padding, which is where the tile's top-left corner is,
    /// in x and in y.
    pub viewport_padding: f32,
    /// Layer id (leader of the symbol layout group)
    pub layer: String,
}

/// Where a canonical bucket is in the tile store: its source, its canonical
/// tile (`DataTileID`), its slot hint, and its index among the tile's buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BucketKey {
    pub bucket: usize,
    pub slot: Option<usize>,
    pub tile: DataTileID,
    pub source: SourceKey,
}

/// The buckets of the frame's tiles, by key.
pub trait LaidBuckets {
    /// The identity of the bucket at `key`, which its draws' changes name.
    fn id(&self, key: &BucketKey) -> Option<SimpleIdentity>;
    fn bucket(&self, key: &BucketKey) -> Option<&dyn ErasedBucket>;
}

impl dyn LaidBuckets + '_ {
    /// The bucket at `key`, if it is there and is a `B`.
    pub fn get<B: Bucket>(&self, key: &BucketKey) -> Option<&B> {
        self.bucket(key)?.downcast_ref()
    }
}
