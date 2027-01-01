//! The tile store owns every tiled source's tiles, the workers their jobs
//! run on, the glyph and image stores and atlas their dependencies resolve
//! through, and the inbox where what arrives for them waits.
//!
//! A tile's job lays out its data, or decodes its image, for one generation
//! of its inputs. Each change of an input takes a new generation from the
//! source's counter, and a reply applies only if it names the current one.
//! A job that answers `NeedsDeps` waits until the stores have its glyphs and
//! images, packed into the atlas, and runs again with their positions.

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use mln_style::collections::VecMap;
use mln_style::error::Error;
use mln_style::hash::{HashMap, HashSet};
use mln_style::range::Range;
use mln_style::sort;
use mln_style::tile_id::CanonicalTileID;
use mln_style::tileset::RasterEncoding;
use mln_style::time::Instant;

use crate::Registry;
use crate::draw::context::Context;
use crate::draw::dynamic_texture_atlas::DynamicTextureAtlas;
use crate::draw::identity::SimpleIdentity;
use crate::exec::pool::TaskGroup;
use crate::image::image_store::{ImageDependencies, ImageStore, ImageWait};
use crate::layer::bucket::ErasedBucket;
use crate::layer::dynamic::DynamicLayerType;
use crate::layer::layer_resource::{DrawResourceRef, HeldResources};
use crate::layer::tile_layout::{LayoutParams, Resolved};
use crate::placement::{BucketKey, LaidBuckets};
use crate::render::events::RendererEvent;
use crate::render::orchestrator::drop_on_workers;
use crate::render::tile::RenderTile;
use crate::source::erased::ErasedOrigin;
use crate::source::source_state::SourceFeatureState;
use crate::source::{Cover, TileKind};
use crate::storage::FileSource;
use crate::text::glyph_store::{GlyphStore, GlyphUse};
use crate::tile::cut::{Ancestor, Cut, CutData};
use crate::tile::{DataTileID, TileData};
use crate::tile_store::contents::{Answer, Contents, TileAtlases};
use crate::tile_store::inbox::{Inbox, InboxSender, TileEvent, Waker};
use crate::tile_store::layer_resources::{LayerResourceStore, LoadCx};
use crate::tile_store::loading::Load;
use crate::tile_store::pipeline::{LayoutWork, LoadedGeometry, Pipeline, ResolvedAuxTile, Resume, Waiting};
use crate::tile_store::source_tiles::{Slot, SourceTiles};
use crate::tile_store::tile::{Tile, TileLoadOrder, TileOperation};
use crate::worker::job::{DataKey, JobId, JobResult, SourceKey, SourceStyle, TileKey};
use crate::worker::tile_workers::{Jobs, Lane, ReplyBody, TileWorkers};

const CONTINUOUS_INGEST_BUDGET: Duration = Duration::from_millis(2);
const CONTINUOUS_UPLOAD_BUDGET: usize = 32;

struct PendingReply {
    lane: Lane,
    id: JobId,
    body: ReplyBody,
}

#[derive(Default)]
struct IngestBudget {
    enabled: bool,
    replies: usize,
    upload_units: usize,
    elapsed: Duration,
    used_in_update: bool,
    notified_backlog: bool,
}

impl IngestBudget {
    fn reset(&mut self) {
        self.replies = 0;
        self.upload_units = 0;
        self.elapsed = Duration::ZERO;
        self.used_in_update = false;
        self.notified_backlog = false;
    }

    fn exhausted(&self) -> bool {
        self.enabled
            && self.replies > 0
            && (self.elapsed >= CONTINUOUS_INGEST_BUDGET || self.upload_units >= CONTINUOUS_UPLOAD_BUDGET)
    }

    fn record(&mut self, elapsed: Duration, upload_units: usize) {
        self.replies += 1;
        self.elapsed += elapsed;
        self.upload_units = self.upload_units.saturating_add(upload_units);
    }
}

enum AuxResolution {
    Pending,
    Ready(Vec<ResolvedAuxTile>),
}

#[derive(Debug)]
pub(crate) enum StoreEvent {
    /// A tile changed: the renderer needs a frame to show it.
    Changed,
    Error {
        error: Error,
    },
    Action {
        op: TileOperation,
        tile: DataTileID,
        source: String,
        error: Option<Error>,
    },
}

/// The parts of the store a source's tiles work with.
pub(crate) struct StoreContext {
    pub(crate) inbox: InboxSender,
    pub(crate) jobs: Jobs,
    pub(crate) glyphs: GlyphStore,
    pub(crate) images: ImageStore,
    pub(crate) atlas: DynamicTextureAtlas,
    pub(crate) layer_resources: LayerResourceStore,
    /// The layer types that layout resource names resolve against.
    registry: Arc<Registry>,
    /// The renderer's workers, which free what tiles let go of.
    pub(crate) pool: TaskGroup,
    /// Where glyphs and layer resources load from.
    pub(crate) file_source: Option<Arc<dyn FileSource>>,
    events: Vec<StoreEvent>,
    /// What the glyph, image and layer resource stores reported, in the
    /// order they did.
    resource_events: Vec<RendererEvent>,
}

impl StoreContext {
    pub(crate) fn changed(&mut self) {
        self.events.push(StoreEvent::Changed);
    }

    pub(crate) fn error(&mut self, source: &str, tile: DataTileID, error: Error) {
        self.events.push(StoreEvent::Action {
            op: TileOperation::Error,
            tile,
            source: source.to_owned(),
            error: Some(error.clone()),
        });
        self.events.push(StoreEvent::Error { error });
    }

    /// Reports that a layer of `tile`, which shows its other layers, failed
    /// with `error`.
    pub(crate) fn layer_error(&mut self, source: &str, tile: DataTileID, error: Error) {
        let source = source.to_owned();
        self.events.push(StoreEvent::Action { op: TileOperation::Error, tile, source, error: Some(error) });
    }

    pub(crate) fn action(&mut self, source: &str, tile: DataTileID, op: TileOperation) {
        self.events.push(StoreEvent::Action { op, tile, source: source.to_owned(), error: None });
    }

    /// Takes what the glyph, image and layer resource stores reported,
    /// after a call to one of them, so that their events keep the order they
    /// happened in.
    fn collect_resource_events(&mut self) {
        self.resource_events.extend(self.glyphs.take_events());
        self.resource_events.extend(self.images.take_events());
        self.resource_events.extend(self.layer_resources.take_events());
    }

    /// The resources of `refs`, files of `layer_type`, at the same indexes.
    pub(crate) fn hold_resources(&mut self, layer_type: &DynamicLayerType, refs: &[DrawResourceRef]) -> HeldResources {
        let cx = LoadCx { file_source: self.file_source.as_ref(), inbox: &self.inbox };
        let held = self.layer_resources.hold(layer_type, refs, &cx);
        self.collect_resource_events();
        held
    }

    /// The resources of the draw resources of the dynamic buckets in
    /// `contents`, which a tile is about to show.
    pub(crate) fn hold_contents_resources(&mut self, contents: &mut Contents) {
        let Some(geometry) = contents.geometry_mut() else { return };
        let cx = LoadCx { file_source: self.file_source.as_ref(), inbox: &self.inbox };
        geometry
            .result
            .layer_render_data
            .hold_resources(|layer_type, urls| self.layer_resources.hold(layer_type, urls, &cx));
        self.collect_resource_events();
    }

    /// Restarts transiently failed draw resources held by `geometry`'s dynamic
    /// buckets, and re-reports cached permanent failures for the active still
    /// request.
    pub(crate) fn retry_contents_resources(&mut self, geometry: &crate::tile_store::contents::GeometryContents) {
        let cx = LoadCx { file_source: self.file_source.as_ref(), inbox: &self.inbox };
        geometry.result.layer_render_data.retry_resources(|held| self.layer_resources.retry_held(held, &cx));
        self.collect_resource_events();
    }

    /// Re-reports cached permanent layout-resource failures for the active
    /// still request.
    pub(crate) fn report_permanent_layer_resource_failures<'a>(
        &mut self,
        resources: impl IntoIterator<Item = &'a Arc<crate::layer::layer_resource::LayerResource>>,
    ) {
        self.layer_resources.report_permanent_failures(resources);
        self.collect_resource_events();
    }

    /// The resume of `waiting`'s job, once the stores have all it needs or
    /// know them missing: packed into the atlas.
    pub(crate) fn resolve(&mut self, waiting: &mut Waiting) -> Option<Resume> {
        let Waiting { needs, wait, images: seen } = waiting;
        let revisions = (self.glyphs.revision(), self.images.revision(), self.layer_resources.revision());
        if wait.revisions == Some(revisions) {
            return None;
        }
        let glyphs = self.glyphs.resolve(
            &needs.glyphs,
            &mut wait.glyphs,
            self.file_source.as_ref(),
            &self.inbox,
            GlyphUse::Text,
        );
        let cx = LoadCx { file_source: self.file_source.as_ref(), inbox: &self.inbox };
        let images = self
            .images
            .request_sprites(
                &needs.images,
                &mut wait.images,
                &mut self.layer_resources,
                &cx,
                &mut self.glyphs,
                &mut wait.glyphs,
            )
            .and_then(|failed| self.images.resolve(&needs.images, &mut wait.images).map(|images| (images, failed)));
        let layer_resources =
            self.layer_resources.resolve(&needs.layer_resources, &mut wait.layer_resources, &self.registry, &cx);
        self.collect_resource_events();
        let (Some(mut glyphs), Some((images, failed)), Some(layer_resources)) = (glyphs, images, layer_resources)
        else {
            wait.revisions = Some((self.glyphs.revision(), self.images.revision(), self.layer_resources.revision()));
            return None;
        };

        glyphs.failed.extend(failed);
        let (glyph_page, mut image_page) =
            self.atlas.pack_tile(&glyphs.glyphs, &glyphs.color_glyphs, &images.icons, &images.patterns);
        let failed_sprite = self.images.record_scales(&needs.images, &mut image_page);
        let missing_images = image_page.missing(&needs.images);
        let atlases = TileAtlases {
            glyphs: glyph_page.lease,
            images: image_page.lease,
            pattern_positions: image_page.patterns.clone(),
        };
        let resolved = Resolved {
            glyphs: glyph_page.positions,
            shaping: glyphs.shaping,
            icons: image_page.icons,
            patterns: image_page.patterns,
            missing_images,
            layer_resources: layer_resources.resources,
        };
        let answer = Answer {
            resolved: Arc::new(resolved),
            atlases: Some(Rc::new(atlases)),
            failed_glyphs: glyphs.failed,
            failed_layer_resources: layer_resources.failed,
            held_layer_resources: std::mem::take(&mut wait.layer_resources.held),
            atlas_overflowed: glyph_page.overflowed,
            failed_sprite,
        };
        Some(Resume { known: std::mem::take(needs), answer, images: Arc::clone(seen) })
    }
}

/// What a source's tiles share.
pub(crate) struct SourceInfo {
    pub(crate) key: SourceKey,
    pub(crate) id: String,
    /// The kind of data the origin delivers.
    pub(crate) kind: TileKind,
    /// Where the tiles get their data; `None` only while one of its hooks
    /// has it.
    pub(crate) origin: Option<Box<dyn ErasedOrigin>>,
    /// What the tiles covered as the origin last said, or `None` while it
    /// has nothing to make tiles from.
    pub(crate) cover: Option<Cover>,
    /// Source layers with vertex heights. The origin can supply a range
    /// before any tile loads. Otherwise layouts widen it as tiles arrive.
    pub(crate) height_ranges: VecMap<String, Range<f32>>,
    /// How a raster-dem source's pixels encode elevations, as its origin
    /// last set it.
    pub(crate) dem_encoding: RasterEncoding,
    /// Grows each time the tiles are all let go of: those after are of
    /// another version of the source's data.
    pub(crate) data_version: u64,
    /// Loads and generations share it, so no two share a value.
    counter: u64,
    /// The tiles' jobs run on the render thread as soon as they're ready.
    pub(crate) synchronous: bool,
    /// Whether a plugin layer reads the source's raster tiles' texels, so
    /// that their images decode to texels in memory, not to a bitmap that
    /// only the GPU reads (`RasterImage::Bitmap`).
    pub(crate) raster_pixels: bool,
    /// Whether an absent tile can need a permanent ancestor fallback.
    pub(crate) sparse: bool,
    pub(crate) feature_state: SourceFeatureState,
}

impl SourceInfo {
    pub(crate) fn new(key: SourceKey, id: String, origin: Box<dyn ErasedOrigin>) -> Self {
        SourceInfo {
            key,
            id,
            kind: origin.kind(),
            origin: Some(origin),
            cover: None,
            height_ranges: VecMap::new(),
            dem_encoding: RasterEncoding::Mapbox,
            data_version: 0,
            counter: 0,
            synchronous: false,
            raster_pixels: false,
            sparse: true,
            feature_state: SourceFeatureState::new(),
        }
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.counter += 1;
        self.counter
    }

    /// A new tile `id`, which its origin has yet to start; `None` while the
    /// source has nothing to make tiles from.
    pub(crate) fn new_tile(&mut self, id: DataTileID, params: LayoutParams) -> Option<Tile> {
        self.cover?;
        let generation = self.next();
        Some(Tile::new(id, Load::new(), Pipeline::new(self.kind, self.dem_encoding, generation, params)))
    }

    pub(crate) fn tile_key(&self, tile: &Tile) -> TileKey {
        TileKey { source: self.key, id: tile.id }
    }
}

/// The source of `key` if its tile `key.id` satisfies `is`.
fn find(
    sources: &mut HashMap<SourceKey, SourceTiles>,
    key: TileKey,
    is: impl Fn(&Tile) -> bool,
) -> Option<&mut SourceTiles> {
    let source = sources.get_mut(&key.source)?;
    source.tile(&key.id).is_some_and(is).then_some(source)
}

#[derive(Default)]
struct LayerImages {
    used: HashSet<String>,
    pending: ImageDependencies,
    /// A new still retries failed downloads just as it does for tiles.
    failed: ImageDependencies,
    images: ImageWait,
    glyphs: crate::text::glyph_store::GlyphWait,
}

pub(crate) struct TileStore {
    layer_images: LayerImages,
    sources: HashMap<SourceKey, SourceTiles>,
    /// The sources in the style's order, which orders the tiles' jobs within
    /// a load order.
    order: Vec<SourceKey>,
    next_source: u64,
    cache_enabled: bool,
    inbox: Inbox,
    pending_replies: Vec<PendingReply>,
    ingest_budget: IngestBudget,
    ctx: StoreContext,
}

impl TileStore {
    /// A store whose jobs run on `workers`, which frees on `pool` and calls
    /// `wake` when something arrives for its tiles.
    pub(crate) fn new(
        workers: Box<dyn TileWorkers>,
        glyphs: GlyphStore,
        images: ImageStore,
        max_texture_size: u32,
        registry: Arc<Registry>,
        pool: TaskGroup,
        wake: Waker,
    ) -> Self {
        let inbox = Inbox::new(wake);
        let ctx = StoreContext {
            inbox: inbox.sender().clone(),
            jobs: Jobs::new(workers, inbox.sender()),
            glyphs,
            images,
            atlas: DynamicTextureAtlas::new(max_texture_size),
            layer_resources: LayerResourceStore::default(),
            registry,
            pool,
            file_source: None,
            events: Vec::new(),
            resource_events: Vec::new(),
        };
        TileStore {
            layer_images: LayerImages::default(),
            sources: HashMap::default(),
            order: Vec::new(),
            next_source: 0,
            cache_enabled: true,
            inbox,
            pending_replies: Vec::new(),
            ingest_budget: IngestBudget::default(),
            ctx,
        }
    }

    pub(crate) fn glyphs(&mut self) -> &mut GlyphStore {
        &mut self.ctx.glyphs
    }

    pub(crate) fn images(&self) -> &ImageStore {
        &self.ctx.images
    }

    pub(crate) fn set_sprites(&mut self, sprites: &[mln_style::sprite::Sprite]) {
        self.layer_images = LayerImages::default();
        let changed = self.ctx.images.set_sprites(sprites, &self.ctx.registry);
        if !changed.is_empty() {
            self.images_changed(&changed);
        }
    }

    pub(crate) fn images_mut(&mut self) -> &mut ImageStore {
        &mut self.ctx.images
    }

    /// The resources of `refs`, files held by a layer of `layer_type`, at the
    /// same indexes.
    pub(crate) fn hold_resources(&mut self, layer_type: &DynamicLayerType, refs: &[DrawResourceRef]) -> HeldResources {
        self.ctx.hold_resources(layer_type, refs)
    }

    pub(crate) fn atlas(&mut self) -> &mut DynamicTextureAtlas {
        &mut self.ctx.atlas
    }

    pub(crate) fn atlas_ref(&self) -> &DynamicTextureAtlas {
        &self.ctx.atlas
    }

    pub(crate) fn source_map(&self) -> &HashMap<SourceKey, SourceTiles> {
        &self.sources
    }

    pub(crate) fn split_for_update(
        &mut self,
    ) -> (&HashMap<SourceKey, SourceTiles>, &ImageStore, &mut DynamicTextureAtlas) {
        (&self.sources, &self.ctx.images, &mut self.ctx.atlas)
    }

    #[cfg(test)]
    pub(crate) fn inbox(&self) -> &InboxSender {
        &self.ctx.inbox
    }

    pub(crate) fn set_file_source(&mut self, file_source: Option<Arc<dyn FileSource>>) {
        self.ctx.file_source = file_source;
    }

    /// Runs the tiles' jobs in `workers`, where those in flight run again.
    pub(crate) fn set_workers(&mut self, workers: Box<dyn TileWorkers>) {
        self.drop_pending_replies();
        self.ctx.jobs.set_workers(workers, &self.ctx.inbox);
        self.ctx.layer_resources.workers_replaced();
        for source in self.sources.values_mut() {
            source.update_each(
                &mut self.ctx,
                |slot| slot.tile.pipeline.in_flight().is_some(),
                |tile| {
                    if let Some(lane) = tile.tile().pipeline.in_flight().map(|job| job.lane) {
                        tile.lane_lost(lane);
                    }
                },
            );
        }
    }

    /// Drops the current tile workers without scheduling replacement work, for
    /// browser teardown paths where the renderer itself may be forgotten (such
    /// as an abandoned target that keeps its GPU objects).
    #[cfg(target_family = "wasm")]
    pub(crate) fn release_workers(&mut self) {
        self.drop_pending_replies();
        self.ctx.jobs.set_workers(Box::new(crate::worker::tile_workers::InlineWorkers), &self.ctx.inbox);
    }

    /// Adds a source after the others in the style's order, whose tiles get
    /// their data from `origin`.
    pub(crate) fn add_source(&mut self, id: String, origin: Box<dyn ErasedOrigin>) -> SourceKey {
        self.next_source += 1;
        let key = SourceKey(self.next_source);
        let mut source = SourceTiles::new(SourceInfo::new(key, id, origin));
        source.set_cache_enabled(self.cache_enabled);
        self.sources.insert(key, source);
        self.order.push(key);
        key
    }

    pub(crate) fn remove_source(&mut self, key: SourceKey) {
        if let Some(mut source) = self.sources.remove(&key) {
            source.clear_all(&mut self.ctx);
        }
        self.order.retain(|other| *other != key);
    }

    pub(crate) fn clear(&mut self) {
        self.layer_images = LayerImages::default();
        self.drop_pending_replies();
        for key in std::mem::take(&mut self.order) {
            self.remove_source(key);
        }
    }

    /// The sources' tiles, in the style's order.
    #[cfg(feature = "bench")]
    pub(crate) fn sources(&self) -> impl Iterator<Item = &SourceTiles> + '_ {
        self.order.iter().filter_map(|key| self.sources.get(key))
    }

    pub(crate) fn source(&self, key: SourceKey) -> Option<&SourceTiles> {
        self.sources.get(&key)
    }

    pub(crate) fn source_mut(&mut self, key: SourceKey) -> Option<(&mut SourceTiles, &mut StoreContext)> {
        Some((self.sources.get_mut(&key)?, &mut self.ctx))
    }

    /// Readies the buckets of the tiles of `render_tiles`, render tiles of
    /// the source `key`, for the frame's draws (`SourceTiles::upload_at`).
    pub(crate) fn upload(&mut self, key: SourceKey, render_tiles: &[RenderTile], context: &mut Context) {
        let Some(tiles) = self.sources.get_mut(&key) else {
            return;
        };
        for render_tile in render_tiles {
            tiles.upload_at(&render_tile.data_id(), render_tile.slot(), &self.ctx.atlas, context);
        }
    }

    /// Shifts the world-copy wraps of every source's rendered entries and
    /// occluders when the camera's longitude wraps across the antimeridian.
    pub(crate) fn shift_rendered_wraps(&mut self, wrap_delta: i16) {
        for source in self.sources.values_mut() {
            source.shift_rendered_wraps(wrap_delta);
        }
    }

    pub(crate) fn take_events(&mut self) -> Vec<StoreEvent> {
        std::mem::take(&mut self.ctx.events)
    }

    /// What the glyph and image stores reported since the last call, oldest
    /// first.
    pub(crate) fn take_resource_events(&mut self) -> Vec<RendererEvent> {
        self.ctx.collect_resource_events();
        std::mem::take(&mut self.ctx.resource_events)
    }

    pub(crate) fn begin_update_ingest(&mut self, enabled: bool) {
        self.ingest_budget.enabled = enabled;
        if !enabled || self.ingest_budget.used_in_update {
            self.ingest_budget.reset();
        }
    }

    pub(crate) fn mark_update_ingested(&mut self) {
        self.ingest_budget.used_in_update = true;
    }

    pub(crate) fn reset_ingest_budget(&mut self) {
        self.ingest_budget.reset();
    }

    pub(crate) fn has_pending_replies(&self) -> bool {
        !self.pending_replies.is_empty()
    }

    fn drop_pending_replies(&mut self) {
        for reply in self.pending_replies.drain(..) {
            let _ = self.ctx.jobs.replied(&reply.id);
            drop_on_workers(&self.ctx.pool, reply.body);
        }
    }

    fn apply_tile_reply(&mut self, reply: PendingReply, account_budget: bool) {
        if !self.ctx.jobs.replied(&reply.id) {
            drop_on_workers(&self.ctx.pool, reply.body);
            return;
        }
        let JobId::Tile { tile, .. } = reply.id else {
            drop_on_workers(&self.ctx.pool, reply.body);
            return;
        };
        let running = |t: &Tile| t.pipeline.in_flight().is_some_and(|job| job.id == reply.id);
        match find(&mut self.sources, tile, running) {
            Some(source) => {
                let in_cover = source.is_in_cover(&tile.id);
                let started = (account_budget && self.ingest_budget.enabled).then(Instant::now);
                let upload_units = source
                    .update(&tile.id, &mut self.ctx, |tile| {
                        tile.apply_reply(reply.lane, reply.id, reply.body);
                        if in_cover && !tile.tile().pipeline.is_active() {
                            tile.refresh_if_stale();
                        }
                        tile.installed_upload_units()
                    })
                    .unwrap_or(0);
                if let Some(started) = started {
                    self.ingest_budget.record(started.elapsed(), upload_units);
                }
            }
            None => drop_on_workers(&self.ctx.pool, reply.body),
        }
    }

    /// Takes in what arrived for the tiles.
    pub(crate) fn receive(&mut self) {
        self.ctx.glyphs.update();
        self.ctx.collect_resource_events();
        while let Some(event) = self.inbox.next() {
            self.take(event);
        }
        for reply in self.ctx.layer_resources.sprites.drain(..) {
            self.ctx.images.receive_sprite(reply);
        }
        let sprites = self.ctx.images.take_changes();
        if !sprites.is_empty() {
            self.images_changed(&sprites);
        }
        while !self.ingest_budget.exhausted() && !self.pending_replies.is_empty() {
            let reply = self.pending_replies.remove(0);
            self.apply_tile_reply(reply, true);
        }
        if !self.pending_replies.is_empty() && !self.ingest_budget.notified_backlog {
            self.ingest_budget.notified_backlog = true;
            if !self.ctx.events.iter().any(|event| matches!(event, StoreEvent::Changed)) {
                self.ctx.changed();
            }
        }
        self.ctx.layer_resources.sweep();
        self.glyphs_recovered();
        self.layer_resources_recovered();
        self.reconcile_aux_dependents();
    }

    /// Lays out again the tiles that lacked glyphs of a range that has
    /// loaded since it failed.
    fn glyphs_recovered(&mut self) {
        let recovered = self.ctx.glyphs.take_recovered();
        if recovered.is_empty() {
            return;
        }
        for key in &self.order {
            if let Some(source) = self.sources.get_mut(key) {
                source.update_each(&mut self.ctx, |_| true, |tile| tile.glyphs_recovered(&recovered));
            }
        }
    }

    /// Lays out again the tiles that laid out without a file that has loaded
    /// since it failed.
    fn layer_resources_recovered(&mut self) {
        let recovered = self.ctx.layer_resources.take_recovered();
        if recovered.is_empty() {
            return;
        }
        for key in &self.order {
            if let Some(source) = self.sources.get_mut(key) {
                source.update_each(&mut self.ctx, |_| true, |tile| tile.layer_resources_recovered(&recovered));
            }
        }
    }

    /// Takes in one event for the tiles.
    fn take(&mut self, event: TileEvent) {
        match event {
            TileEvent::Load { tile, load, reply } => {
                if let Some(source) = find(&mut self.sources, tile, |tile| tile.load.awaits(load)) {
                    source.update(&tile.id, &mut self.ctx, |tile| tile.receive(reply));
                }
            }
            TileEvent::Reply { lane, id: id @ JobId::Tile { .. }, body } => {
                if matches!(&body, ReplyBody::Result(result) if matches!(**result, JobResult::Failed(_))) {
                    self.apply_tile_reply(PendingReply { lane, id, body }, false);
                } else {
                    self.pending_replies.push(PendingReply { lane, id, body });
                }
            }
            TileEvent::Reply { lane, id: id @ JobId::Resource(job_id), body } => {
                if !self.ctx.jobs.replied(&id) {
                    drop_on_workers(&self.ctx.pool, body);
                    return;
                }
                let Some(result) = self.ctx.jobs.decode(lane, body) else {
                    return;
                };
                let settled = self.ctx.layer_resources.take_decoded(job_id, result);
                self.ctx.collect_resource_events();
                if settled {
                    self.ctx.changed();
                }
            }
            TileEvent::LaneLost(lane) => {
                self.ctx.jobs.lost(lane);
                self.ctx.layer_resources.lane_lost(lane);
                for source in self.sources.values_mut() {
                    let holds = |slot: &Slot| slot.tile.pipeline.in_flight().is_some_and(|job| job.lane == lane);
                    source.update_each(&mut self.ctx, holds, |tile| tile.lane_lost(lane));
                }
            }
            TileEvent::Remote(event) => {
                if let Some(event) = self.ctx.jobs.receive(event) {
                    self.take(event);
                }
            }
            TileEvent::Glyphs { font_stack, range, id, result } => {
                self.ctx.glyphs.take_response(&font_stack, range, id, result);
                self.ctx.collect_resource_events();
            }
            TileEvent::DeviceFonts { font_stack, faces } => {
                self.ctx.glyphs.take_device_fonts(&font_stack, faces);
                self.ctx.collect_resource_events();
            }
            TileEvent::LayerResource { url, id, result } => {
                let settled = self.ctx.layer_resources.take_response(&url, id, result);
                self.ctx.collect_resource_events();
                if settled {
                    self.ctx.changed();
                }
            }
        }
    }

    /// Resolves external auxiliary tile inputs for a target tile at `canonical`.
    fn resolve_aux_tiles(&self, style: &SourceStyle, canonical: CanonicalTileID) -> AuxResolution {
        let external_aux = &style.transforms.external_aux;
        if external_aux.is_empty() {
            return AuxResolution::Ready(Vec::new());
        }
        let mut resolved = Vec::with_capacity(external_aux.len());
        for &aux_key in external_aux {
            let Some(aux_source) = self.sources.get(&aux_key) else {
                resolved.push(ResolvedAuxTile { source: aux_key, data: None, known_empty: true });
                continue;
            };
            let Some(cover) = aux_source.info.cover else {
                resolved.push(ResolvedAuxTile { source: aux_key, data: None, known_empty: true });
                continue;
            };
            if canonical.z < cover.zoom_range.min {
                resolved.push(ResolvedAuxTile { source: aux_key, data: None, known_empty: true });
                continue;
            }
            let aux_z = canonical.z.min(cover.zoom_range.max);
            let aux_canonical = if aux_z == canonical.z { canonical } else { canonical.scaled_to(aux_z) };
            if !aux_source.contains_in_bounds(&aux_canonical) {
                resolved.push(ResolvedAuxTile { source: aux_key, data: None, known_empty: true });
                continue;
            }
            let aux_id = DataTileID::new(aux_canonical.z, aux_canonical);
            let Some(aux_tile) = aux_source.tile(&aux_id) else {
                return AuxResolution::Pending;
            };
            if !aux_tile.is_settled() {
                return AuxResolution::Pending;
            }
            let loaded = aux_tile.pipeline.layout().and_then(|layout| layout.data.as_ref());
            match loaded {
                Some(loaded) => {
                    let known_empty = loaded.data.is_known_empty();
                    let data = if canonical.z > aux_canonical.z && !known_empty {
                        if let Some(cut) = Cut::of(&canonical, aux_canonical.z) {
                            let cut_data = CutData::new(Arc::new(Ancestor::new(loaded.data.clone())), cut);
                            LoadedGeometry {
                                key: DataKey { source: aux_key, tile: canonical, load: loaded.key.load },
                                data: TileData::Cut(Arc::new(cut_data)),
                            }
                        } else {
                            loaded.clone()
                        }
                    } else {
                        loaded.clone()
                    };
                    resolved.push(ResolvedAuxTile { source: aux_key, data: Some(data), known_empty });
                }
                None => {
                    resolved.push(ResolvedAuxTile { source: aux_key, data: None, known_empty: true });
                }
            }
        }
        AuxResolution::Ready(resolved)
    }

    /// Re-lays out cover tiles whose external auxiliary tile data has changed
    /// since their last layout attempt.
    fn reconcile_aux_dependents(&mut self) {
        let mut to_relayout: Vec<(SourceKey, DataTileID)> = Vec::new();
        for &target_key in &self.order {
            let Some(source) = self.sources.get(&target_key) else {
                continue;
            };
            if !source.source_style_ref().is_some_and(|style| style.transforms.has_external_aux()) {
                continue;
            }
            for tile in source.cover() {
                let Some(layout) = tile.pipeline.layout() else { continue };
                if layout.data.is_none() || matches!(layout.work, LayoutWork::Queued) {
                    continue;
                }
                let Some(style) = layout.style.as_ref() else { continue };
                if !style.transforms.has_external_aux() {
                    continue;
                }
                let AuxResolution::Ready(current) = self.resolve_aux_tiles(style, tile.id.canonical) else {
                    continue;
                };
                let changed = if layout.last_aux.len() == current.len() {
                    layout.last_aux.iter().zip(&current).any(|(old, new)| {
                        let new_key = new.data.as_ref().map(|loaded| loaded.key);
                        if old.source != new.source {
                            return true;
                        }
                        if old.data_key == new_key {
                            return false;
                        }
                        !(old.known_empty && new.known_empty && !style.transforms.runs_on_empty_aux(new.source))
                    })
                } else {
                    true
                };
                if changed {
                    to_relayout.push((target_key, tile.id));
                }
            }
        }
        for (source_key, id) in to_relayout {
            if let Some(source) = self.sources.get_mut(&source_key) {
                #[expect(
                    clippy::redundant_closure_for_method_calls,
                    reason = "TileMut::relayout does not satisfy the higher-ranked FnOnce bound directly"
                )]
                source.update(&id, &mut self.ctx, |tile| tile.relayout());
            }
        }
    }

    /// Standalone textures and background patterns have no tile wait.
    /// Reconcile their active per-layer dependencies after preparation and
    /// resolve on the next update.
    pub(crate) fn request_layer_images(&mut self, wants: &mut ImageDependencies, scale: u8) -> bool {
        if !self.ctx.images.has_sprite_providers() {
            wants.clear();
            self.layer_images = LayerImages::default();
            return false;
        }
        let layer = &mut self.layer_images;
        let mut discovered = false;
        for (id, want) in wants.iter() {
            // A new consumer can retry an earlier miss, even one first
            // reported by a tile. Continuous demand must not spin on it.
            if self.ctx.images.needs_sprite(id, scale, !layer.used.contains(id)) {
                let mut want = *want;
                want.scale = scale;
                discovered |= layer.pending.insert(id.clone(), want).is_none_or(|old| old.scale < scale);
            }
        }
        layer.used.clear();
        layer.used.extend(wants.drain().map(|(id, _)| id));
        layer.failed.retain(|id, _| layer.used.contains(id));
        let previous = layer.pending.len();
        layer.pending.retain(|id, _| layer.used.contains(id));
        if previous != layer.pending.len() {
            if layer.pending.is_empty() {
                layer.images = ImageWait::default();
                layer.glyphs = crate::text::glyph_store::GlyphWait::default();
            } else {
                layer.images.retain(&layer.pending);
            }
            self.ctx.layer_resources.sweep();
        }
        discovered
    }

    pub(crate) fn waiting_for_layer_images(&self) -> bool {
        !self.layer_images.pending.is_empty()
    }

    fn resolve_layer_images(&mut self) {
        let layer = &mut self.layer_images;
        if layer.pending.is_empty() {
            return;
        }
        let ctx = &mut self.ctx;
        let cx = LoadCx { file_source: ctx.file_source.as_ref(), inbox: &ctx.inbox };
        if let Some(failed_ranges) = ctx.images.request_sprites(
            &layer.pending,
            &mut layer.images,
            &mut ctx.layer_resources,
            &cx,
            &mut ctx.glyphs,
            &mut layer.glyphs,
        ) && ctx.images.resolve(&layer.pending, &mut layer.images).is_some()
        {
            for (id, request) in layer.pending.drain() {
                if ctx.images.retryable_sprite(&id) || (!failed_ranges.is_empty() && ctx.images.image(&id).is_none()) {
                    layer.failed.insert(id, request);
                }
            }
            layer.images = ImageWait::default();
            layer.glyphs = crate::text::glyph_store::GlyphWait::default();
            ctx.changed();
        }
    }

    /// Moves the tiles' work on, the view's first. Returns whether a tile of
    /// a synchronous source laid out.
    pub(crate) fn drive(&mut self) -> bool {
        self.reconcile_aux_dependents();
        self.ctx.images.sweep_sprites();
        self.resolve_layer_images();
        let StoreContext { layer_resources, jobs, inbox, .. } = &mut self.ctx;
        layer_resources.drive(jobs, inbox);
        let mut tiles: Vec<(TileLoadOrder, usize, DataTileID)> = Vec::new();
        for (index, key) in self.order.iter().enumerate() {
            if let Some(source) = self.sources.get(key) {
                tiles.extend(
                    source
                        .slots()
                        .filter(|slot| slot.tile.has_work())
                        .map(|slot| (slot.place().order(), index, slot.tile.id)),
                );
            }
        }
        sort::sort_by_key(&mut tiles, |(order, index, _)| (*order, *index));
        let mut laid_out = false;
        for (_, index, id) in tiles {
            let source_key = self.order[index];
            let style = self
                .sources
                .get(&source_key)
                .and_then(|source| source.tile(&id))
                .and_then(|tile| tile.pipeline.layout())
                .and_then(|layout| layout.style.as_ref())
                .filter(|style| style.transforms.has_external_aux())
                .cloned();
            let aux_tiles = if let Some(style) = style {
                match self.resolve_aux_tiles(&style, id.canonical) {
                    AuxResolution::Pending => continue,
                    AuxResolution::Ready(aux) => aux,
                }
            } else {
                Vec::new()
            };
            let Some(source) = self.sources.get_mut(&source_key) else {
                continue;
            };
            laid_out |= source
                .update(&id, &mut self.ctx, |tile| {
                    tile.drive_with_aux(&aux_tiles);
                    tile.installed
                })
                .unwrap_or(false);
        }
        let StoreContext { layer_resources, jobs, inbox, .. } = &mut self.ctx;
        layer_resources.drive(jobs, inbox);
        let changed = self.ctx.images.take_changes();
        if !changed.is_empty() {
            self.images_changed(&changed);
        }
        laid_out
    }

    /// Lays out again the tiles that the images in `changed`, added, removed
    /// or resized, touch.
    pub(crate) fn images_changed(&mut self, changed: &HashSet<String>) {
        let available = Arc::clone(self.ctx.images.available_images());
        for key in &self.order {
            if let Some(source) = self.sources.get_mut(key) {
                source.update_each(&mut self.ctx, |_| true, |tile| tile.images_changed(changed, &available));
            }
        }
    }

    /// Retries failed sprites, glyph ranges and tile loads.
    pub(crate) fn retry_failed(&mut self) {
        self.layer_images.pending.extend(self.layer_images.failed.drain());
        for key in &self.order {
            if let Some(source) = self.sources.get_mut(key) {
                // Not the methods' paths: those name one lifetime of `TileMut`.
                source.update_each(
                    &mut self.ctx,
                    |_| true,
                    |tile| {
                        tile.retry_failed_images_and_glyphs();
                    },
                );
                source.update_each(
                    &mut self.ctx,
                    |slot| !slot.place().is_cached(),
                    |tile| {
                        tile.retry_failed_load();
                    },
                );
            }
        }
    }

    /// Updates whether the store is serving a still-image request so cached
    /// permanent layer-resource failures are re-reported on each new still
    /// request.
    pub(crate) fn set_still_mode(&mut self, still: bool, new_request: bool) {
        self.ctx.layer_resources.set_still_mode(still, new_request);
    }

    /// Retries failed layout and draw resources of tiles in the active cover,
    /// after `update_sources` has reconciled which tiles are active vs cached.
    pub(crate) fn retry_active_layer_resources(&mut self) {
        for key in &self.order {
            if let Some(source) = self.sources.get_mut(key) {
                source.update_each(
                    &mut self.ctx,
                    |slot| !slot.place().is_cached(),
                    |tile| {
                        tile.retry_failed_layer_resources();
                        tile.retry_failed_draw_resources();
                    },
                );
            }
        }
    }

    pub(crate) fn images_used(&self) -> HashSet<String> {
        let mut used = self.layer_images.used.clone();
        for source in self.sources.values() {
            for slot in source.slots() {
                slot.tile.dependencies(|deps| used.extend(deps.images.keys().cloned()));
            }
        }
        used
    }

    pub(crate) fn has_fading_tiles(&self) -> bool {
        self.sources.values().any(SourceTiles::has_fading_tiles)
    }

    /// Whether a source's tile of the last update fades in or out.
    pub(crate) fn has_tile_fades(&self) -> bool {
        self.sources.values().any(SourceTiles::has_tile_fades)
    }

    pub(crate) fn set_cache_enabled(&mut self, enable: bool) {
        self.cache_enabled = enable;
        for source in self.sources.values_mut() {
            source.set_cache_enabled(enable);
        }
    }

    pub(crate) fn reduce_memory_use(&mut self) {
        for source in self.sources.values_mut() {
            source.reduce_memory_use(&mut self.ctx);
        }
        self.ctx.glyphs.reduce_memory_use();
    }

    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.ctx.jobs.is_idle() && self.pending_replies.is_empty()
    }
}

/// The buckets of the tiles' layouts.
impl LaidBuckets for TileStore {
    fn id(&self, key: &BucketKey) -> Option<SimpleIdentity> {
        Some(self.bucket(key)?.id())
    }

    fn bucket(&self, key: &BucketKey) -> Option<&dyn ErasedBucket> {
        let contents = self.sources.get(&key.source)?.contents_at(&key.tile, key.slot)?.geometry()?;
        contents.result.layer_render_data.bucket(key.bucket)
    }
}
