//! Runtime-thread map actor state, command execution, style loading, and flushing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use mln_builtins::CoalescedGeoJson;
use mln_engine::RendererEvent;
use mln_engine::camera::{CameraCommandId, LogicalExtent, TransitionEnd, ViewProjection};
use mln_engine::exec::event_queue::Waker;
use mln_engine::exec::queue::TimedTask;
use mln_engine::map::MapEvent;
use mln_style::StyleLoadError;
use mln_style::error::{Error, ErrorKind};
use mln_style::hash::HashMap;
use mln_style::time::Instant;

use super::shared::{Published, PublishedState, missing_map};
use super::{Applied, MapId, MapOptions};
use crate::completion::Resolver;
use crate::event::{EventMask, EventSource, RuntimeEvent, RuntimeEventKind};
use crate::render::{SessionId, SessionQueue, SessionShared, Worker, post_caller, run_core, run_core_in_task};
use crate::runtime::{CoreQueue, Outbox, RuntimeCore, post, post_at};

pub(super) enum StyleLoad {
    Url(String),
    Json(String),
}

/// A style load that hasn't completed.
pub(super) struct PendingStyle {
    pub(super) resolver: Resolver<Applied>,
    /// Whether the caller passed the style document, which then is the
    /// argument that fails to parse.
    pub(super) from_json: bool,
}

/// The render target slot owned by [`MapShared`].
pub(super) struct TargetSlot {
    pub(super) session: Arc<SessionShared>,
    /// True from [`MapShared::claim_and_post`] until [`MapShared::release_target_claim`].
    pub(super) claimed: bool,
    /// Deferred map removal waiting for the target to finish tearing down.
    pub(super) removal: Option<Resolver<()>>,
}

/// Binds a core-worker session `id` to `map_id` directly on `CoreQueue`.
pub(super) fn bind_core_on_queue(
    core: &mut RuntimeCore,
    map_id: MapId,
    sequence: u64,
    id: SessionId,
    awaited: Arc<AtomicU64>,
    extent: LogicalExtent,
    outbox: &mut Outbox,
) {
    if !core.maps.contains_key(&map_id) {
        run_core_in_task(core, id, |worker, turn| worker.bind_failed(missing_map(), turn), outbox);
        return;
    }
    let mut resized = None;
    apply_command(
        core,
        map_id,
        sequence,
        outbox,
        move |entry, _| entry.map.resize(extent),
        |_, result, _, _| {
            resized = Some(result);
        },
    );
    if let Some(resized) = resized {
        if resized.is_ok()
            && let Some(entry) = core.maps.get_mut(&map_id)
        {
            entry.session = Some(SessionLink::Core { id, notify_queued: false, awaited });
            entry.core_notified_update = entry.map.update_generation();
        }
        run_core_in_task(
            core,
            id,
            move |worker, turn| match resized {
                Ok(()) => worker.bound_core(map_id, turn),
                Err(error) => worker.bind_failed(error, turn),
            },
            outbox,
        );
    }
}

/// Forgets the session `id` on the runtime's thread, unless the map has
/// bound another since.
pub(crate) fn unbind(core: &mut RuntimeCore, map_id: MapId, id: SessionId) {
    if let Some(entry) = core.maps.get_mut(&map_id)
        && entry.session.as_ref().is_some_and(|link| link.id() == id)
    {
        entry.session = None;
    }
}

/// The render session bound to a map, as the runtime's thread knows it.
/// `awaited` is the session's first command that its demands wait for.
pub(crate) enum SessionLink {
    Core { id: SessionId, notify_queued: bool, awaited: Arc<AtomicU64> },
    Caller { id: SessionId, queue: SessionQueue, awaited: Arc<AtomicU64> },
}

impl SessionLink {
    pub(super) fn id(&self) -> SessionId {
        match self {
            SessionLink::Core { id, .. } | SessionLink::Caller { id, .. } => *id,
        }
    }
}

/// A still image on its way, whose outcome the next flush that finds it
/// reports.
pub(super) struct PendingStill {
    pub(super) resolver: Resolver<()>,
    /// Why the map refused the image, which the flush after the command
    /// reports.
    pub(super) refused: Option<Result<(), Error>>,
}

/// A still image's error as the handle reports it: a load failure is the
/// library's, whatever the core called it.
pub(super) fn still_image_error(error: Error) -> Error {
    match error.kind {
        ErrorKind::InvalidState => error,
        _ => Error::failed(error.message),
    }
}

/// A map on the runtime's thread.
pub(crate) struct MapEntry {
    pub(crate) map: mln_engine::Map,
    pub(super) published: Arc<Published>,
    pub(super) mask: EventMask,
    /// The sequence number of the last command that ran.
    pub(super) applied: u64,
    /// The last command and frame sample that ran while a burst held the
    /// map's updates back, which the session learns of once they show.
    pub(super) held_applied: Option<u64>,
    pub(super) held_sampled: Option<u64>,
    /// The last `update_generation` notified to a bound `CoreWorker` session.
    pub(super) core_notified_update: u64,
    /// The style load in progress.
    pub(super) pending_style: Option<PendingStyle>,
    pub(super) pending_still: Option<PendingStill>,
    /// The render session that draws the map.
    pub(super) session: Option<SessionLink>,
    /// Set while the map has reported something that no flush has taken.
    pub(super) flush_pending: FlushFlag,
    /// The camera commands whose change hasn't ended.
    pub(super) camera_commands: HashMap<CameraCommandId, Resolver<TransitionEnd>>,
    /// The GeoJSON data that commands set and that is still being built.
    pub(crate) geojson_updates: CoalescedGeoJson<Resolver<Applied>>,
    /// The repaint posted for when the map changes next on its own
    /// ([`mln_engine::map::Map::repaint_at`]).
    pub(super) repaint: Option<(Instant, TimedTask)>,
}

impl MapEntry {
    pub(crate) fn applied(&self) -> Applied {
        Applied {
            sequence: self.applied,
            generation: self.map.generation(),
            render_update_generation: self.map.pending_update_generation(),
        }
    }

    pub(crate) fn published(&self) -> &Arc<Published> {
        &self.published
    }

    pub(crate) fn clear_core_notify(&mut self) {
        if let Some(SessionLink::Core { notify_queued, .. }) = &mut self.session {
            *notify_queued = false;
        }
    }

    pub(super) fn notify_core(&mut self, queue: &CoreQueue) {
        if let Some(SessionLink::Core { id, notify_queued, .. }) = &mut self.session
            && !*notify_queued
        {
            *notify_queued = true;
            let id = *id;
            queue.post(move |core| run_core(core, id, Worker::on_core_map_update));
        }
    }
}

/// Whether a map reported something that no flush has taken: what its
/// reports waker sets. Reports that come before the flush they posted runs
/// share it.
#[derive(Clone, Default)]
pub(super) struct FlushFlag(Arc<AtomicBool>);

impl FlushFlag {
    /// The map `id`'s reports waker: it sets the flag, and posts a flush to
    /// `queue` when the flag was clear. The posted flush does nothing once
    /// another flush took the reports.
    pub(super) fn waker(&self, queue: &CoreQueue, id: MapId) -> Waker {
        let (flag, queue) = (self.clone(), queue.downgrade());
        Arc::new(move || {
            if !flag.0.swap(true, Ordering::SeqCst)
                && let Some(queue) = queue.upgrade()
            {
                let flag = flag.clone();
                post(&queue, move |core, outbox| {
                    if flag.is_set() {
                        flush(core, id, outbox);
                    }
                });
            }
        })
    }

    pub(super) fn is_set(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    pub(super) fn clear(&self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Builds the map `id` on the runtime's thread.
pub(crate) fn create(
    core: &mut RuntimeCore,
    id: MapId,
    options: &MapOptions,
    published: Arc<Published>,
    resolver: Resolver<Applied>,
    outbox: &mut Outbox,
) {
    let mut map = match core.context.create_map(options.map.clone()) {
        Ok(map) => map,
        Err(error) => return outbox.resolve(resolver, Err(error)),
    };
    let _ = published.updates.set(map.update_reader());
    let _ = published.frame_clock.set(map.frame_clock());
    let flush_pending = FlushFlag::default();
    map.set_waker(Some(flush_pending.waker(&core.queue, id)));
    published.applied.store(1, Ordering::SeqCst);
    core.maps.insert(
        id,
        MapEntry {
            map,
            published,
            mask: options.event_mask,
            applied: 1,
            held_applied: None,
            held_sampled: None,
            core_notified_update: 0,
            pending_style: None,
            pending_still: None,
            session: None,
            flush_pending,
            camera_commands: HashMap::default(),
            geojson_updates: CoalescedGeoJson::default(),
            repaint: None,
        },
    );
    flush(core, id, outbox);
    if let Some(entry) = core.maps.get(&id) {
        outbox.resolve(resolver, Ok(entry.applied()));
    }
}

/// Runs a command on the map `id`, which must be there: handles what came
/// before it, applies it, publishes the map's state, sends its events, and
/// runs `after` with what `apply` returned. Then it tells the map's render
/// session that the command ran, so `after` can send the session what the
/// session must see first. While a burst holds the map's updates back, it
/// tells the session once they show, so that no frame that waits for the
/// command draws the update before it.
pub(crate) fn apply_command<T>(
    core: &mut RuntimeCore,
    id: MapId,
    sequence: u64,
    outbox: &mut Outbox,
    apply: impl FnOnce(&mut MapEntry, &mut Outbox) -> T,
    after: impl FnOnce(&MapEntry, T, Applied, &mut Outbox),
) {
    // What the runtime's calls change, a flush in the same task takes. What
    // came since then, the map reported: the report posted a flush, or is
    // queued with its waker still on its way.
    if core.maps.get(&id).is_some_and(|entry| entry.flush_pending.is_set() || entry.map.has_reports()) {
        flush(core, id, outbox);
    }
    let Some(entry) = core.maps.get_mut(&id) else { return };
    let value = apply(entry, outbox);
    entry.applied = sequence;
    flush(core, id, outbox);
    let holding = core.holding_updates();
    let queue = core.queue.clone();
    let Some(entry) = core.maps.get_mut(&id) else { return };
    after(entry, value, entry.applied(), outbox);
    if holding {
        entry.held_applied = Some(sequence);
    } else {
        report_applied(entry, sequence, &queue);
    }
}

/// Tells the map's session that the command `sequence` ran, once a frame can
/// show it.
pub(super) fn report_applied(entry: &mut MapEntry, sequence: u64, queue: &CoreQueue) {
    entry.published.applied.store(sequence, Ordering::SeqCst);
    match &entry.session {
        Some(SessionLink::Caller { queue, awaited, .. }) if sequence >= awaited.load(Ordering::SeqCst) => {
            post_caller(queue, move |worker, turn| worker.map_applied(sequence, turn));
        }
        Some(SessionLink::Core { awaited, .. }) if sequence >= awaited.load(Ordering::SeqCst) => {
            entry.notify_core(queue);
        }
        _ => {}
    }
}

/// Tells the map's session that the map took the frame sample `sample`, once
/// a frame can show it.
pub(super) fn report_sampled(entry: &mut MapEntry, sample: u64, queue: &CoreQueue) {
    entry.published.sampled.fetch_max(sample, Ordering::SeqCst);
    match &entry.session {
        Some(SessionLink::Caller { queue, .. }) => {
            post_caller(queue, move |worker, turn| worker.map_sampled(sample, turn));
        }
        Some(SessionLink::Core { .. }) => entry.notify_core(queue),
        None => {}
    }
}

/// Tells the map's session what ran while a burst held the map's updates
/// back, now that they show.
pub(crate) fn report_held(entry: &mut MapEntry, queue: &CoreQueue) {
    let applied = entry.held_applied.take();
    let sampled = entry.held_sampled.take();
    if let Some(sequence) = applied {
        report_applied(entry, sequence, queue);
    }
    if let Some(sample) = sampled {
        report_sampled(entry, sample, queue);
    }
    if applied.is_some() {
        entry.notify_core(queue);
    }
}

/// Has the map `id` sample its animations at its frame clock's time for the
/// frame samples that demands asked for.
pub(super) fn sample_frame(core: &mut RuntimeCore, id: MapId, outbox: &mut Outbox) {
    let Some(entry) = core.maps.get(&id) else { return };
    // A demand from now on asks for another sample.
    entry.published.sample_queued.store(false, Ordering::SeqCst);
    let sample = entry.published.samples_requested.load(Ordering::SeqCst);
    if entry.flush_pending.is_set() || entry.map.has_reports() {
        flush(core, id, outbox);
    }
    let Some(entry) = core.maps.get_mut(&id) else { return };
    entry.map.sample_frame();
    flush(core, id, outbox);
    let holding = core.holding_updates();
    let queue = core.queue.clone();
    let Some(entry) = core.maps.get_mut(&id) else { return };
    if holding {
        entry.held_sampled = Some(sample);
    } else {
        report_sampled(entry, sample, &queue);
    }
}

/// Runs a command on the map `id` and completes with what `finish` makes of
/// its result and the map after it.
pub(crate) fn run_command<T, R: 'static>(
    core: &mut RuntimeCore,
    id: MapId,
    sequence: u64,
    apply: impl FnOnce(&mut MapEntry, &mut Outbox) -> Result<T, Error>,
    finish: impl FnOnce(T, &MapEntry) -> R,
    resolver: Resolver<R>,
    outbox: &mut Outbox,
) {
    if !core.maps.contains_key(&id) {
        return outbox.resolve(resolver, Err(missing_map()));
    }
    apply_command(core, id, sequence, outbox, apply, move |entry, result, _, outbox| {
        outbox.resolve(resolver, result.map(|value| finish(value, entry)));
    });
}

/// Starts a style load on the map `id`. Its completion waits for the load's
/// outcome, which a flush finds among the map's events.
pub(super) fn load_style(
    core: &mut RuntimeCore,
    id: MapId,
    sequence: u64,
    load: StyleLoad,
    resolver: Resolver<Applied>,
    outbox: &mut Outbox,
) {
    if !core.maps.contains_key(&id) {
        return outbox.resolve(resolver, Err(missing_map()));
    }
    // The flush before the load sends the outcomes of earlier loads to their
    // own completions.
    apply_command(
        core,
        id,
        sequence,
        outbox,
        move |entry, outbox| {
            let from_json = matches!(load, StyleLoad::Json(_));
            if let Some(previous) = entry.pending_style.replace(PendingStyle { resolver, from_json }) {
                outbox.resolve(previous.resolver, Err(Error::cancelled("another style load started")));
            }
            match load {
                StyleLoad::Url(url) => entry.map.set_style_url(&url),
                StyleLoad::Json(json) => {
                    let _ = entry.map.set_style_json(&json);
                }
            }
        },
        |_, (), _, _| {},
    );
}

/// Handles what the map's style and renderer reported, publishes its state
/// if it changed, and sends its events. A flush with nothing to handle and no
/// change to publish costs little, so callers flush whenever they may need
/// to.
pub(crate) fn flush(core: &mut RuntimeCore, id: MapId, outbox: &mut Outbox) {
    flush_inner(core, id, outbox, true);
}

/// Feeds renderer `events` directly into map `id` from a `CoreWorker` turn and
/// flushes in the same turn. When `notify_core` is `false`, the caller handles
/// any resulting update/still change inline.
pub(crate) fn flush_core_events(
    core: &mut RuntimeCore,
    id: MapId,
    events: Vec<RendererEvent>,
    outbox: &mut Outbox,
    notify_core: bool,
) {
    let Some(entry) = core.maps.get_mut(&id) else { return };
    for event in events {
        entry.map.handle_renderer_event(event);
    }
    flush_inner(core, id, outbox, notify_core);
}

pub(super) fn flush_inner(core: &mut RuntimeCore, id: MapId, outbox: &mut Outbox, notify_core: bool) {
    let holding = core.holding_updates();
    let Some(entry) = core.maps.get_mut(&id) else { return };
    // The flush takes what the map reported so far, and what it reports from
    // now on posts another.
    entry.flush_pending.clear();
    let events = entry.map.drain_events();
    // A held clock moves only when its holder moves it, so the system's
    // clock doesn't repaint the map.
    let repaint_at = entry.map.repaint_at().filter(|_| entry.map.frame_clock().held().is_none());
    if entry.repaint.as_ref().map(|(at, _)| *at) != repaint_at {
        if let Some((_, task)) = entry.repaint.take() {
            core.queue.cancel(task);
        }
        entry.repaint =
            repaint_at.map(|at| (at, post_at(&core.queue, at, move |core, outbox| repaint(core, id, outbox))));
    }
    // The GeoJSON data that waits for sources that left the style, by a
    // command or a style load, is cancelled before anything reports the
    // change.
    crate::style::reconcile(entry, outbox);
    let generation = entry.map.generation();
    // The camera commands that ended report the snapshot that shows them.
    let ends: Vec<_> = entry
        .map
        .drain_command_ends()
        .filter_map(|end| Some((entry.camera_commands.remove(&end.command)?, TransitionEnd { generation, ..end.end })))
        .collect();
    // Each change to the state grows the generation, so a snapshot of the
    // same generation shows the state as it is.
    let mut published = entry.published.state.lock();
    let snapshot = match &*published {
        Some(state) if state.snapshot.generation == generation => state.snapshot.clone(),
        _ => entry.map.snapshot(),
    };
    // The renderer's ground changes the map's conversions, though not
    // always its state.
    *published = Some(PublishedState { snapshot, event_mask: entry.mask, ground: entry.map.ground() });
    drop(published);

    let mut style_outcome = None;
    let from_json = entry.pending_style.as_ref().is_some_and(|pending| pending.from_json);
    for event in &events {
        match event {
            MapEvent::StyleLoaded => style_outcome = Some(Ok(())),
            MapEvent::LoadingFailed(StyleLoadError::Parse(message)) if from_json => {
                style_outcome = Some(Err(Error::invalid_argument(message)));
            }
            MapEvent::LoadingFailed(error) => style_outcome = Some(Err(Error::failed(error.message()))),
            _ => {}
        }
    }
    let style_outcome = style_outcome.map(|outcome| (outcome, entry.pending_style.take(), entry.applied()));
    let still_outcome = match &mut entry.pending_still {
        Some(pending) => pending
            .refused
            .take()
            .or_else(|| entry.map.take_still_image().map(|result| result.map_err(still_image_error))),
        None => None,
    };
    let still = still_outcome.and_then(|outcome| Some((outcome, entry.pending_still.take()?.resolver)));
    // The session demands a frame for the image while it waits, and lets
    // the demand go once it doesn't.
    let still_image = entry.pending_still.as_ref().and(entry.map.pending_still_image());
    let still_changed = entry.published.swap_pending_still_image(still_image) != still_image;
    let update_gen = entry.map.update_generation();
    let update_changed = !holding && update_gen != entry.core_notified_update;
    if update_changed {
        entry.core_notified_update = update_gen;
    }
    match &mut entry.session {
        Some(SessionLink::Core { id, notify_queued, .. }) => {
            if notify_core && (update_changed || still_changed) && !*notify_queued {
                *notify_queued = true;
                let id = *id;
                core.queue.post(move |core| run_core(core, id, Worker::on_core_map_update));
            }
        }
        Some(SessionLink::Caller { queue, .. }) if still_changed => {
            post_caller(queue, Worker::still_image_changed);
        }
        _ => {}
    }

    let mask = entry.mask;
    let events: Vec<RuntimeEvent> = events
        .into_iter()
        .map(RuntimeEventKind::Map)
        .filter(|kind| mask.contains(kind.event_type()))
        .map(|kind| RuntimeEvent { source: EventSource::Map { id, generation }, kind })
        .collect();
    core.send_events(events, outbox);
    for (resolver, end) in ends {
        outbox.resolve(resolver, Ok(end));
    }

    if let Some((outcome, Some(pending), applied)) = style_outcome {
        outbox.resolve(pending.resolver, outcome.map(|()| applied));
    }
    if let Some((outcome, resolver)) = still {
        outbox.resolve(resolver, outcome);
    }
}

/// Draws the map `id` once its last frame's time to change came.
pub(super) fn repaint(core: &mut RuntimeCore, id: MapId, outbox: &mut Outbox) {
    let Some(entry) = core.maps.get_mut(&id) else { return };
    entry.repaint = None;
    // A timer set before the clock was held doesn't move the held map.
    if entry.map.repaint_at().is_some() && entry.map.frame_clock().held().is_none() {
        entry.map.trigger_repaint();
    }
    flush(core, id, outbox);
}

/// Lets go of the map `id`, after sending the events it still had.
pub(super) fn remove(core: &mut RuntimeCore, id: MapId, done: Option<Resolver<()>>, outbox: &mut Outbox) {
    flush(core, id, outbox);
    if let Some(mut entry) = core.maps.remove(&id) {
        if let Some((_, task)) = entry.repaint.take() {
            core.queue.cancel(task);
        }
        entry.map.set_waker(None);
        // The handles, which may outlive the map, keep no ground or
        // registered projection alive.
        if let Some(state) = &mut *entry.published.state.lock() {
            state.ground = None;
            state.snapshot.view.projection = ViewProjection::mercator();
        }
        if let Some(pending) = entry.pending_style.take() {
            outbox.resolve(pending.resolver, Err(Error::cancelled("the map was released")));
        }
        if let Some(pending) = entry.pending_still.take() {
            outbox.resolve(pending.resolver, Err(Error::cancelled("the map was released")));
        }
        crate::style::release(&mut entry, outbox);
        // The map's camera changes end as closed as it drops, with no
        // snapshot to show them.
        entry.map.close_camera();
        for end in entry.map.drain_command_ends() {
            if let Some(resolver) = entry.camera_commands.remove(&end.command) {
                outbox.resolve(resolver, Ok(end.end));
            }
        }
    }
    if let Some(done) = done {
        outbox.resolve(done, Ok(()));
    }
}
