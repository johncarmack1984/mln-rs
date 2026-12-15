//! A tile's transitions. [`TileMut`] is the one place that settles a tile,
//! submits its jobs, replaces what it shows, and reports its actions: a
//! `StartParse` when its pipeline becomes active, an `EndParse` when contents
//! install (after a `StartParse` if none was reported), and a `Cancelled` when
//! an active tile is reset or let go of.

use std::any::Any;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_style::collections::VecSet;
use mln_style::error::Error;
use mln_style::hash::HashSet;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_wire::payload::Payload;

use crate::layer::layer_drawing::ChangedBuckets;
use crate::layer::tile_layout::{Dependencies, LayoutParams};
use crate::log_target;
use crate::render::orchestrator::drop_on_workers;
use crate::source::erased::ErasedOrigin;
use crate::storage::Data;
use crate::text::glyph_store::GlyphRanges;
use crate::tile::TileData;
use crate::tile_store::contents::{Answer, Contents, GeometryContents, LayoutResult, release};
use crate::tile_store::dem::DemContents;
use crate::tile_store::loading::{LoadStatus, StandIn, TileTimes};
use crate::tile_store::pipeline::{
    DecodeWork, DependencyWait, InFlight, Layout, LayoutWork, LoadedGeometry, Pipeline, Resume, Running, Waiting,
    outdated_by,
};
use crate::tile_store::raster::RasterContents;
use crate::tile_store::store::{SourceInfo, StoreContext};
use crate::tile_store::tile::{Shown, Tile, TileNecessity, TileOperation};
use crate::worker::job::{
    DataInput, DataKey, Job, JobId, JobResult, LayoutJob, LayoutOutput, Run, SourceStyle, TileKey,
};
use crate::worker::tile_workers::{InlineWorkers, Lane, ReplyBody};

/// A tile, its source and the store, borrowed for a transition.
pub(crate) struct TileMut<'a> {
    source: &'a mut SourceInfo,
    tile: &'a mut Tile,
    store: &'a mut StoreContext,
    /// Whether the tile's pipeline was active when its parse events last said so.
    was_active: bool,
    /// The tile showed new contents.
    pub(super) installed: bool,
}

impl<'a> TileMut<'a> {
    /// Runs `f` on `tile`, then reports `StartParse` if `f` left its pipeline
    /// active. Returns `f`'s result and whether the tile showed new contents.
    pub(super) fn with<R>(
        source: &'a mut SourceInfo,
        tile: &'a mut Tile,
        store: &'a mut StoreContext,
        f: impl FnOnce(&mut TileMut<'a>) -> R,
    ) -> (R, bool) {
        let was_active = tile.pipeline.is_active();
        let mut tile = TileMut { source, tile, store, was_active, installed: false };
        let result = f(&mut tile);
        tile.report();
        (result, tile.installed)
    }

    pub(crate) fn tile(&self) -> &Tile {
        self.tile
    }

    pub(crate) fn tile_kind(&self) -> crate::source::TileKind {
        self.source.kind
    }

    #[cfg(test)]
    pub(crate) fn parts(&mut self) -> (&mut SourceInfo, &mut Tile) {
        (self.source, self.tile)
    }

    pub(crate) fn tile_mut(&mut self) -> &mut Tile {
        self.tile
    }

    pub(crate) fn store(&self) -> &StoreContext {
        self.store
    }

    pub(crate) fn store_mut(&mut self) -> &mut StoreContext {
        self.store
    }

    pub(crate) fn key(&self) -> TileKey {
        self.source.tile_key(self.tile)
    }

    /// Runs `f` with the origin's state of the tile, out of the tile for
    /// it; nothing for a tile without one.
    pub(crate) fn with_state(&mut self, f: impl FnOnce(&mut dyn Any, &mut Self)) {
        let Some(mut state) = self.tile.load.state.take() else {
            return;
        };
        f(&mut *state, self);
        self.tile.load.state = Some(state);
    }

    /// Runs `f` with the source's origin and its state of the tile, out of
    /// the source and the tile for it; nothing while the origin is out for
    /// its update.
    fn with_origin(&mut self, f: impl FnOnce(&mut dyn ErasedOrigin, &mut dyn Any, &mut Self)) {
        let Some(mut origin) = self.source.origin.take() else {
            return;
        };
        self.with_state(|state, tile| f(&mut *origin, state, tile));
        self.source.origin = Some(origin);
    }

    /// Starts a new tile: from `copy`, of the tile in another world copy,
    /// it shows the copy's contents at once, and its origin may take them
    /// as its answer.
    pub(crate) fn start(&mut self, copy: Option<CopyStart<'_>>) {
        let mut origin_copy = None;
        if let Some(CopyStart { shown, answer, state }) = copy {
            self.tile.shown = Some(shown);
            self.installed = true;
            self.store.changed();
            origin_copy = state.map(|state| (state, answer));
        }
        if let Some(mut origin) = self.source.origin.take() {
            self.tile.load.source_version = origin.source_version();
            self.tile.load.state = Some(origin.start(origin_copy, self));
            self.source.origin = Some(origin);
        }
    }

    /// Starts a new load of the tile, returning its load id. A previously failed
    /// tile becomes loading again; a ready tile stays ready while a background
    /// revalidation runs.
    pub(crate) fn begin_load(&mut self) -> u64 {
        let load = self.source.next();
        self.tile.load.current = Some(load);
        if matches!(self.tile.load.status, LoadStatus::Failed { .. }) {
            self.tile.load.status = LoadStatus::Loading;
        }
        load
    }

    /// Settles a tile that starts from another world copy on the copy's
    /// contents, which it shows, as `answer` says.
    pub(crate) fn take_copy(&mut self, CopyAnswer { data, times }: CopyAnswer) {
        self.tile.load.status = LoadStatus::Ready;
        self.tile.load.stand_in = StandIn::Normal;
        self.tile.load.times = times;
        self.tile.load.tried_optional = true;
        if let Some(data) = data {
            if let Pipeline::Layout(layout) = &mut self.tile.pipeline {
                layout.data = Some(data);
                layout.queue(self.source.next());
                if self.source.synchronous {
                    self.run_inline();
                }
            }
        } else {
            // A raster, raster-dem, or empty geometry tile shows all it will:
            // its parse starts and ends at once.
            if !self.was_active {
                self.action(TileOperation::StartParse);
            }
            self.action(TileOperation::EndParse);
            self.was_active = self.tile.pipeline.is_active();
        }
    }

    /// Sets how much the cover needs the tile, notifying its origin on first
    /// assignment and whenever necessity changes.
    pub(crate) fn set_necessity(&mut self, necessity: TileNecessity) {
        let previous = self.tile.load.necessity.replace(necessity);
        if previous != Some(necessity) {
            self.with_origin(|origin, state, tile| origin.set_necessity(state, previous, tile));
        }
    }

    /// Refreshes the tile if its recorded source version lags behind its
    /// origin's [`source_version`](crate::source::TileOrigin::source_version).
    pub(crate) fn refresh_if_stale(&mut self) {
        let Some(version) = self.source.origin.as_deref().map(ErasedOrigin::source_version) else {
            return;
        };
        if self.tile.load.source_version == version {
            return;
        }
        self.with_origin(|origin, state, tile| {
            if origin.refresh(state, tile) {
                tile.tile.load.source_version = version;
            }
        });
    }

    /// Retries a required tile's failed loads.
    pub(crate) fn retry_failed_load(&mut self) {
        if self.tile.load.necessity() != TileNecessity::Required {
            return;
        }
        self.with_origin(|origin, state, tile| origin.retry(state, tile));
    }

    /// Takes in `reply`, which came for the tile's latest load.
    pub(crate) fn receive(&mut self, reply: Box<dyn Any + Send>) {
        self.with_origin(|origin, state, tile| origin.receive(state, reply, tile));
    }

    /// Takes in a geometry tile's `data`, which a load delivered: `None` for
    /// an empty tile (installed inline without a worker).
    pub(crate) fn take_data(&mut self, data: Option<TileData>) {
        let Pipeline::Layout(layout) = &mut self.tile.pipeline else {
            return;
        };
        self.tile.load.status = LoadStatus::Ready;
        self.tile.load.stand_in = StandIn::Normal;
        if let Some(data) = data {
            let key = DataKey { source: self.source.key, tile: self.tile.id.canonical, load: self.source.next() };
            layout.data = Some(LoadedGeometry { key, data });
            layout.queue(self.source.next());
            // A request that follows, such as for the network after the
            // cache's data, comes after the parse it starts.
            self.report();
            if self.source.synchronous {
                self.run_inline();
            }
        } else {
            layout.data = None;
            layout.clear_work(self.source.next());
            self.install(Some(Contents::Empty));
        }
    }

    /// Takes in a load's answer that the source has no tile here: a tile of
    /// another zoom level draws in its place.
    pub(crate) fn take_missing(&mut self) {
        self.take_missing_down_to(None);
    }

    /// Takes in a load's answer that the source has no tile here, optionally
    /// limiting stand-in ancestors to `lowest_zoom` and above. Installed inline
    /// without hitting workers.
    pub(crate) fn take_missing_down_to(&mut self, lowest_zoom: Option<u8>) {
        self.tile.load.status = LoadStatus::Ready;
        self.tile.load.stand_in = StandIn::Missing { lowest_zoom };
        let generation = self.source.next();
        match &mut self.tile.pipeline {
            Pipeline::Layout(layout) => {
                layout.data = None;
                layout.clear_work(generation);
            }
            Pipeline::Decode(decode) => {
                decode.clear_work(generation);
            }
        }
        self.install(None);
    }

    /// Takes in a raster or raster-dem tile's encoded image, which a load
    /// delivered. A tile without one installs `Contents::Empty` inline.
    pub(crate) fn take_image(&mut self, data: Option<Data>) {
        let generation = self.source.next();
        let Pipeline::Decode(decode) = &mut self.tile.pipeline else {
            return;
        };
        self.tile.load.status = LoadStatus::Ready;
        self.tile.load.stand_in = StandIn::Normal;
        if let Some(image) = data {
            decode.queue(generation, image);
            self.report();
        } else {
            decode.clear_work(generation);
            self.install(Some(Contents::Empty));
        }
    }

    /// Waits for a new answer while the previous data remains available for layout.
    pub(crate) fn reload(&mut self) {
        self.tile.load.status = LoadStatus::Loading;
    }

    /// A load found the tile's data unchanged.
    pub(crate) fn keep_data(&mut self) {
        self.tile.load.status = LoadStatus::Ready;
    }

    /// The tile couldn't load: it keeps what it shows.
    pub(crate) fn fail(&mut self, error: Error) {
        self.fail_load(error, false);
    }

    /// The tile's load failed and waits to be retried: it keeps what it shows,
    /// and the cache evicts it if it isn't renderable.
    pub(crate) fn fail_retrying(&mut self, error: Error) {
        self.fail_load(error, true);
    }

    fn fail_load(&mut self, error: Error, retrying: bool) {
        self.tile.load.status = LoadStatus::Failed { retrying };
        self.action(TileOperation::Error);
        self.store.error(&self.source.id, self.tile.id, error);
    }

    /// The tile couldn't lay out or decode what its origin delivered: it
    /// keeps what it shows, and the origin hears of it.
    fn fail_work(&mut self, error: Error) {
        if self.tile.load.status != LoadStatus::Loading {
            self.tile.load.status = LoadStatus::Failed { retrying: false };
        }
        self.action(TileOperation::Error);
        self.store.error(&self.source.id, self.tile.id, error);
        self.was_active = self.tile.pipeline.is_active();
        self.with_origin(|origin, state, tile| origin.failed(state, tile));
    }

    pub(crate) fn set_style(
        &mut self,
        style: &Arc<SourceStyle>,
        pixel_ratio: f32,
        granularity: SubdivisionGranularitySetting,
    ) {
        if let Pipeline::Layout(layout) = &mut self.tile.pipeline {
            layout.style = Some(Arc::clone(style));
            layout.params.pixel_ratio = pixel_ratio;
            layout.params.subdivision_granularity = granularity;
            if layout.data.is_some() {
                layout.queue(self.source.next());
                if self.source.synchronous {
                    self.run_inline();
                }
            }
        }
    }

    /// Lays the tile out again if the images in `changed` touch what it shows
    /// or its work. A first try's reply tells for itself.
    pub(crate) fn images_changed(&mut self, changed: &HashSet<String>, available: &VecSet<String>) {
        let names = |deps: &Dependencies| deps.images.keys().any(|id| changed.contains(id));
        let shown = self.tile.contents().and_then(Contents::geometry).is_some_and(|contents| names(&contents.deps));
        let work = self.tile.pipeline.layout().is_some_and(|layout| match &layout.work {
            LayoutWork::Running(Running { known: Some(known), .. }) | LayoutWork::Ready(Resume { known, .. }) => {
                names(known)
            }
            LayoutWork::Waiting(Waiting { needs, .. }) => {
                needs.unavailable_images.iter().any(|id| changed.contains(id) && available.contains(id))
                    || needs.images.keys().any(|id| changed.contains(id) && !available.contains(id))
            }
            LayoutWork::Running(_) | LayoutWork::Idle | LayoutWork::Queued | LayoutWork::Superseded { .. } => false,
        });
        if shown || work {
            self.relayout();
        }
    }

    /// Lays the tile out again if it lacked glyphs of a range that failed.
    pub(crate) fn retry_failed_glyphs(&mut self) {
        self.relayout_if_lacked(|answer| !answer.failed_glyphs.is_empty());
    }

    /// Lays the tile out again if it lacked glyphs of a range in
    /// `recovered`, ranges that loaded after failing.
    pub(crate) fn glyphs_recovered(&mut self, recovered: &GlyphRanges) {
        self.relayout_if_lacked(|answer| answer.failed_glyphs.iter().any(|range| recovered.contains(range)));
    }

    /// Retries failed layout resources for this tile: in place when the tile is
    /// waiting on dependencies, or by relaying out when a built/shown answer
    /// lacked one. Re-reports cached permanent failures for the active still
    /// request.
    pub(crate) fn retry_failed_layer_resources(&mut self) {
        if let Pipeline::Layout(layout) = &mut self.tile.pipeline
            && let LayoutWork::Waiting(waiting) = &mut layout.work
        {
            self.store.report_permanent_layer_resource_failures(waiting.wait.layer_resources.held.values());
            waiting.wait.layer_resources.retry();
            waiting.wait.revisions = None;
            return;
        }
        match self.tile.pipeline.layout().map(|layout| &layout.work) {
            Some(LayoutWork::Running(Running { answer, .. }) | LayoutWork::Ready(Resume { answer, .. })) => {
                self.store.report_permanent_layer_resource_failures(answer.held_layer_resources.values());
            }
            Some(LayoutWork::Idle) | None => {
                if let Some(geometry) = self.tile.contents().and_then(Contents::geometry) {
                    self.store.report_permanent_layer_resource_failures(geometry.answer.held_layer_resources.values());
                }
            }
            Some(LayoutWork::Queued | LayoutWork::Superseded { .. } | LayoutWork::Waiting(_)) => {}
        }
        self.relayout_if_lacked(|answer| {
            answer.failed_layer_resources.iter().any(|key| {
                answer.held_layer_resources.get(key).is_none_or(|resource| {
                    matches!(resource.state(), crate::layer::layer_resource::ResourceState::Failed { retry: true, .. })
                })
            })
        });
    }

    /// Restarts transiently failed draw resources held by the tile's shown
    /// buckets, when the tile isn't already replacing its layout.
    pub(crate) fn retry_failed_draw_resources(&mut self) {
        if !self.tile.pipeline.layout().is_some_and(|layout| matches!(layout.work, LayoutWork::Idle)) {
            return;
        }
        if let Some(geometry) = self.tile.contents().and_then(Contents::geometry) {
            self.store.retry_contents_resources(geometry);
        }
    }

    /// Lays the tile out again if its layout lacked a file in `recovered`,
    /// files that loaded after failing.
    pub(crate) fn layer_resources_recovered(&mut self, recovered: &VecSet<(String, u32, String)>) {
        self.relayout_if_lacked(|answer| {
            answer.failed_layer_resources.iter().any(|key| {
                recovered.iter().any(|(lt, kind, url)| key.layer_type == *lt && key.kind == *kind && key.url == *url)
            })
        });
    }

    /// Lays the tile out again if `lacked` holds for the tile's active answer:
    /// its in-flight/ready replacement when one exists, or its shown contents
    /// when `Idle`. Always marks a matching shown answer outdated so a
    /// `Queued` layout for data/style changes won't reuse its cached failure,
    /// while letting a `Waiting` layout consume recovery in place.
    fn relayout_if_lacked(&mut self, lacked: impl Fn(&Answer) -> bool) {
        let shown_lacked =
            self.tile.contents().and_then(Contents::geometry).is_some_and(|contents| lacked(&contents.answer));
        if shown_lacked && let Some(shown) = &mut self.tile.shown {
            shown.answer_outdated = true;
        }
        let should_relayout = match self.tile.pipeline.layout().map(|layout| &layout.work) {
            Some(LayoutWork::Running(Running { answer, .. }) | LayoutWork::Ready(Resume { answer, .. })) => {
                lacked(answer)
            }
            Some(LayoutWork::Idle) | None => shown_lacked,
            Some(LayoutWork::Queued | LayoutWork::Superseded { .. } | LayoutWork::Waiting(_)) => false,
        };
        if should_relayout {
            self.relayout();
        }
    }

    /// Resolves the dependencies the tile waits for, and starts its next job.
    pub(crate) fn drive(&mut self) {
        if let Pipeline::Layout(layout) = &mut self.tile.pipeline
            && let LayoutWork::Waiting(waiting) = &mut layout.work
            && let Some(resume) = self.store.resolve(waiting)
        {
            layout.work = LayoutWork::Ready(resume);
        }
        if self.source.synchronous {
            self.run_inline();
        } else if let Some((lane, run)) = self.next_job(false) {
            self.store.jobs.submit(lane, run, &self.store.inbox);
        }
    }

    pub(crate) fn apply_reply(&mut self, lane: Lane, id: JobId, body: ReplyBody) {
        let JobId::Tile { generation, .. } = id else {
            return;
        };
        if generation != self.tile.pipeline.generation() {
            // The superseded job finished: transition to Queued or Idle only
            // when the reply matches the tracked in-flight job id.
            match &mut self.tile.pipeline {
                Pipeline::Layout(layout) => {
                    if let LayoutWork::Superseded { job, requeue } = &layout.work
                        && job.id == id
                    {
                        layout.work = if *requeue { LayoutWork::Queued } else { LayoutWork::Idle };
                    }
                }
                Pipeline::Decode(decode) => {
                    if let DecodeWork::Superseded { job, next } = &mut decode.work
                        && job.id == id
                    {
                        decode.work = next.take().map_or(DecodeWork::Idle, DecodeWork::Queued);
                    }
                }
            }
            drop_on_workers(&self.store.pool, body);
        } else if let Some(result) = self.store.jobs.decode(lane, body) {
            self.apply_result(id, result);
        }
        // Else a reply of a worker lost since: the loss, which comes next,
        // runs the job again.
    }

    /// The worker of `lane` is gone: an in-flight job on it is abandoned and
    /// current work, if any, is queued to run again. Already-resolved
    /// `Waiting`/`Ready` states are preserved.
    pub(crate) fn lane_lost(&mut self, lane: Lane) {
        if self.tile.pipeline.in_flight().is_none_or(|job| job.lane != lane) {
            return;
        }
        let generation = self.source.next();
        match &mut self.tile.pipeline {
            Pipeline::Layout(layout) => {
                layout.generation = generation;
                layout.work = match std::mem::replace(&mut layout.work, LayoutWork::Idle) {
                    LayoutWork::Running(_) | LayoutWork::Superseded { requeue: true, .. } => LayoutWork::Queued,
                    LayoutWork::Superseded { requeue: false, .. } => LayoutWork::Idle,
                    other => other,
                };
            }
            Pipeline::Decode(decode) => {
                decode.generation = generation;
                decode.work = match std::mem::replace(&mut decode.work, DecodeWork::Idle) {
                    DecodeWork::Running { image, .. } => DecodeWork::Queued(image),
                    DecodeWork::Superseded { next, .. } => next.map_or(DecodeWork::Idle, DecodeWork::Queued),
                    other => other,
                };
            }
        }
    }

    pub(crate) fn action(&mut self, op: TileOperation) {
        self.store.action(&self.source.id, self.tile.id, op);
    }

    /// Emits `StartParse` if the tile's pipeline became active since it last
    /// said so.
    fn report(&mut self) {
        let active = self.tile.pipeline.is_active();
        if active && !self.was_active {
            self.action(TileOperation::StartParse);
        }
        self.was_active = active;
    }

    /// Shows `contents`, with the source's feature state applied.
    fn install(&mut self, contents: Option<Contents>) {
        let shown = contents.map(|mut contents| {
            self.store.hold_contents_resources(&mut contents);
            let mut version = 0;
            if let Some(geometry) = contents.geometry_mut() {
                // New buckets, which no draws copied yet.
                let mut changed = ChangedBuckets::default();
                geometry.set_feature_state(self.source.feature_state.current_states(), &mut changed);
                version = self.source.feature_state.version();
            }
            Shown::new(contents, version)
        });
        if let Some(old) = std::mem::replace(&mut self.tile.shown, shown) {
            release(old.contents, &self.store.pool);
        }
        // A parse nothing reported, such as an empty or missing tile installed
        // inline, starts and ends at once.
        if !self.was_active {
            self.action(TileOperation::StartParse);
        }
        self.action(TileOperation::EndParse);
        self.was_active = self.tile.pipeline.is_active();
        self.installed = true;
        self.store.changed();
    }

    /// Drops the tile's data and style, and leaves it waiting for new ones.
    pub(crate) fn reset(&mut self) {
        if self.was_active {
            self.action(TileOperation::Cancelled);
        }
        self.was_active = false;
        self.tile.load.status = LoadStatus::Loading;
        self.tile.load.stand_in = StandIn::Normal;
        let generation = self.source.next();
        if let Pipeline::Layout(layout) = &mut self.tile.pipeline {
            layout.data = None;
            layout.style = None;
            layout.clear_work(generation);
        }
    }

    /// Lays the tile out again, without the answer of the layout it shows.
    fn relayout(&mut self) {
        if let Some(shown) = &mut self.tile.shown {
            shown.answer_outdated = true;
        }
        if let Pipeline::Layout(layout) = &mut self.tile.pipeline
            && layout.data.is_some()
        {
            layout.queue(self.source.next());
            if self.source.synchronous {
                self.run_inline();
            }
        }
    }

    /// Runs the tile's jobs here until it shows contents or waits.
    fn run_inline(&mut self) {
        loop {
            self.report();
            let Some((_, run)) = self.next_job(true) else {
                break;
            };
            let reply = InlineWorkers::run(run);
            self.apply_result(reply.id, reply.result);
        }
    }

    /// Puts the tile's next job in flight, if it has one and a lane has room.
    fn next_job(&mut self, inline: bool) -> Option<(Lane, Run)> {
        let tile = self.source.tile_key(self.tile);
        let (lane, id, job, superseded) = match &mut self.tile.pipeline {
            Pipeline::Layout(layout) => {
                let layout: &mut Layout = layout;
                let (Some(data), Some(style)) = (&layout.data, &layout.style) else {
                    return None;
                };
                if !matches!(layout.work, LayoutWork::Queued | LayoutWork::Ready(_)) {
                    return None;
                }
                let (lane, cached) = if inline { (Lane(0), false) } else { self.store.jobs.place(data.key, false)? };
                let shown = self.tile.shown.as_ref();
                let (known, answer, images) = match std::mem::replace(&mut layout.work, LayoutWork::Queued) {
                    LayoutWork::Ready(Resume { known, answer, images }) => (Some(known), answer, images),
                    // A first try starts with the answer the tile shows,
                    // unless it is outdated.
                    LayoutWork::Idle
                    | LayoutWork::Queued
                    | LayoutWork::Running(_)
                    | LayoutWork::Superseded { .. }
                    | LayoutWork::Waiting(_) => {
                        let answer = shown
                            .filter(|shown| !shown.answer_outdated)
                            .and_then(|shown| shown.contents.geometry())
                            .map(|contents| contents.answer.clone())
                            .unwrap_or_default();
                        (None, answer, Arc::clone(self.store.images.available_images()))
                    }
                };
                let input = if cached {
                    DataInput::Cached(data.key)
                } else {
                    DataInput::Full { key: data.key, data: Some(data.data.clone()) }
                };
                let job = Job::Layout(LayoutJob {
                    style: Arc::clone(style),
                    available_images: Arc::clone(&images),
                    data: input,
                    // A world copy's contents have none of the layers that
                    // a first load fades in.
                    params: LayoutParams { first_load: shown.is_none_or(|shown| shown.world_copy), ..layout.params },
                    resolved: Arc::clone(&answer.resolved),
                });
                let id = JobId::Tile { tile, generation: layout.generation };
                let superseded = Arc::new(AtomicBool::new(false));
                let in_flight = InFlight { id, lane, superseded: Arc::clone(&superseded) };
                layout.work = LayoutWork::Running(Running { job: in_flight, known, answer, images });
                (lane, id, job, superseded)
            }
            Pipeline::Decode(decode) => {
                let DecodeWork::Queued(image) = &decode.work else {
                    return None;
                };
                let lane = if inline { Lane(0) } else { self.store.jobs.lane()? };
                let image = Arc::clone(image);
                let data = Payload::Shared(Arc::clone(&image));
                let job = match decode.dem {
                    Some(encoding) => Job::Dem { data, encoding },
                    None => Job::Raster { data, pixels: self.source.raster_pixels },
                };
                let id = JobId::Tile { tile, generation: decode.generation };
                let superseded = Arc::new(AtomicBool::new(false));
                let in_flight = InFlight { id, lane, superseded: Arc::clone(&superseded) };
                decode.work = DecodeWork::Running { job: in_flight, image };
                (lane, id, job, superseded)
            }
        };
        Some((lane, Run { id, job, superseded }))
    }

    /// Applies `result`, the reply to job `id` of the current generation.
    fn apply_result(&mut self, id: JobId, result: JobResult) {
        let JobId::Tile { generation, .. } = id else {
            return;
        };
        debug_assert_eq!(generation, self.tile.pipeline.generation(), "a reply of the current generation");
        let layout = match &mut self.tile.pipeline {
            Pipeline::Layout(layout) => layout,
            Pipeline::Decode(decode) => {
                decode.work = DecodeWork::Idle;
                return match result {
                    JobResult::Raster(image) => {
                        self.install(Some(Contents::Raster(RasterContents::new(image))));
                    }
                    JobResult::Dem(dem) => {
                        self.install(Some(Contents::Dem(DemContents::new(dem))));
                    }
                    JobResult::Failed(error) => self.fail_work(error),
                    JobResult::Laid(_) | JobResult::NeedsDeps(_) | JobResult::NeedsData | JobResult::Resource(_) => {
                        self.fail_work(Error::failed("a raster tile's decode answered as a layout"));
                    }
                };
            }
        };
        let Running { job: _, known, answer, images } = match std::mem::replace(&mut layout.work, LayoutWork::Queued) {
            LayoutWork::Running(running) => running,
            work => {
                layout.work = work;
                return;
            }
        };
        let available = self.store.images.available_images();
        if !Arc::ptr_eq(&images, available) && outdated_by(&result, &images, available) {
            // The reply branched on an image that came or went since: the
            // tile lays out again, without the answer it shows.
            drop_on_workers(&self.store.pool, result);
            layout.generation = self.source.next();
            if let Some(shown) = &mut self.tile.shown {
                shown.answer_outdated = true;
            }
            return;
        }
        match result {
            JobResult::Laid(LayoutOutput { mut result, deps }) => {
                layout.work = LayoutWork::Idle;
                // A first try's answer may be the layout before's, which can
                // hold more than this one uses.
                let answer = if known.is_none() {
                    answer.trimmed(&deps, &mut self.store.atlas).unwrap_or(answer)
                } else {
                    answer
                };
                let data = layout.data.as_ref().map(|loaded| loaded.data.clone());
                // The index crossed without its data, or with the tile's.
                if let Some(feature_index) = Arc::get_mut(&mut result.feature_index) {
                    feature_index.set_data(data);
                }
                self.install(Some(Contents::Geometry(Box::new(GeometryContents::new(result, answer, deps)))));
            }
            JobResult::NeedsDeps(needs)
                if known.as_ref().is_none_or(|known| {
                    needs.images.keys().any(|id| !known.images.contains_key(id))
                        || needs.unavailable_images.iter().any(|id| !known.unavailable_images.contains(id))
                }) =>
            {
                let wait = DependencyWait::default();
                layout.work = LayoutWork::Waiting(Waiting { needs, wait, images });
            }
            JobResult::NeedsData => {
                // A resume keeps its answer and generation; a first try runs
                // again with the images as they are then.
                layout.work = match known {
                    Some(known) => LayoutWork::Ready(Resume { known, answer, images }),
                    None => LayoutWork::Queued,
                };
                if let Some(data) = &layout.data {
                    self.store.jobs.forget(data.key);
                }
            }
            JobResult::NeedsDeps(_) => {
                layout.work = LayoutWork::Idle;
                tracing::error!(
                    target: log_target::GENERAL,
                    tile = %self.tile.id,
                    "A tile asked again for the dependencies it was given"
                );
                self.fail_work(Error::failed("a layout asked again for the dependencies it was given"));
            }
            JobResult::Failed(error) => {
                layout.work = LayoutWork::Idle;
                self.fail_work(error);
            }
            JobResult::Raster(_) | JobResult::Dem(_) | JobResult::Resource(_) => {
                layout.work = LayoutWork::Idle;
                self.fail_work(Error::failed("a geometry tile's layout answered as a decode"));
            }
        }
    }
}

/// What a new tile starts with from the tile in another world copy: what
/// that tile shows, what taking it settles the new tile on, and the origin's
/// state of the copy.
pub(crate) struct CopyStart<'a> {
    shown: Shown,
    answer: Option<CopyAnswer>,
    state: Option<&'a dyn Any>,
}

/// What a tile that takes its copy's contents as its answer settles on:
/// for a geometry tile with data, the data it lays out itself, and the times
/// of the copy's data.
pub(crate) struct CopyAnswer {
    data: Option<LoadedGeometry>,
    times: TileTimes,
}

impl<'a> CopyStart<'a> {
    /// A copy of `tile`, if it is renderable. A geometry tile's copy draws
    /// its buckets, apart from those of the layers that are placed: these
    /// hold what placement made of them where their tile is. A raster or
    /// raster-dem tile's copy has a bucket of its own, since each is masked
    /// where it is. Its answer is there while its contents are of its latest
    /// data: a geometry tile's data, which the new tile lays out itself, or
    /// an empty geometry, raster, or raster-dem tile without newer work active.
    pub(crate) fn of(tile: &'a Tile) -> Option<CopyStart<'a>> {
        let shown = tile.shown.as_ref()?;
        let contents = match &shown.contents {
            Contents::Geometry(contents) => {
                let layer_render_data = contents.result.layer_render_data.copy_where(|layer| !layer.entry().places());
                Contents::Geometry(Box::new(GeometryContents {
                    result: LayoutResult::new(layer_render_data, Arc::clone(&contents.result.feature_index)),
                    answer: contents.answer.clone(),
                    deps: Rc::clone(&contents.deps),
                    textures: contents.textures.clone(),
                    bucket_geometry: contents.bucket_geometry.clone(),
                }))
            }
            Contents::Raster(raster) => Contents::Raster(RasterContents::new(raster.image.clone())),
            Contents::Dem(dem) => Contents::Dem(DemContents::new(dem.dem().clone())),
            Contents::Empty => Contents::Empty,
        };
        let times = tile.load.times;
        let answer = match &tile.pipeline {
            Pipeline::Layout(layout) => match &layout.data {
                Some(data) => Some(CopyAnswer { data: Some(data.clone()), times }),
                None if matches!(shown.contents, Contents::Empty) && !tile.pipeline.is_active() => {
                    Some(CopyAnswer { data: None, times })
                }
                None => None,
            },
            // An image still to decode is newer than the one shown.
            Pipeline::Decode(_) => (!tile.pipeline.is_active()).then_some(CopyAnswer { data: None, times }),
        };
        let world_copy = matches!(contents, Contents::Geometry(_));
        Some(CopyStart {
            shown: Shown {
                contents,
                feature_state_version: shown.feature_state_version,
                answer_outdated: shown.answer_outdated,
                world_copy,
            },
            answer,
            state: tile.load.state.as_deref(),
        })
    }
}

/// Lets go of `tile`: its job needn't run, its origin's state of it drops,
/// which lets go of what it holds, and its contents are freed.
pub(crate) fn retire(source: &SourceInfo, mut tile: Tile, store: &mut StoreContext) {
    if tile.pipeline.is_active() {
        store.action(&source.id, tile.id, TileOperation::Cancelled);
    }
    if let Some(job) = tile.pipeline.in_flight() {
        job.superseded.store(true, Ordering::Relaxed);
    }
    drop(tile.load.state.take());
    if let Some(shown) = tile.shown.take() {
        release(shown.contents, &store.pool);
    }
}
