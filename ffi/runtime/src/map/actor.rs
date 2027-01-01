//! Runtime-thread map actor state, command execution, style loading, and flushing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use mln_builtins::CoalescedGeoJson;
use mln_engine::camera::{CameraCommandId, TransitionEnd};
use mln_engine::exec::event_queue::Waker;
use mln_engine::exec::queue::TimedTask;
use mln_engine::map::MapEvent;
use mln_style::StyleLoadError;
use mln_style::error::Error;
use mln_style::hash::HashMap;
use mln_style::time::Instant;

use super::shared::{Published, PublishedState, missing_map};
use super::{Applied, MapId, MapOptions};
use crate::completion::Resolver;
use crate::event::{EventMask, EventSource, RuntimeEvent, RuntimeEventKind};
use crate::render::{SessionId, SessionQueue, SessionShared, Worker};
use crate::runtime::{CoreQueue, Outbox, RuntimeCore, post, post_at};

pub(super) enum StyleLoad {
    Url(String),
    Inline(mln_wire::json::JsonInput),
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

/// Forgets the session `id` on the runtime's thread, unless the map has
/// bound another since, and releases GPU-backed dynamic frames that belonged
/// to the outgoing session's device.
pub(crate) fn unbind(core: &mut RuntimeCore, map_id: MapId, id: SessionId) {
    if let Some(entry) = core.maps.get_mut(&map_id)
        && entry.session.as_ref().is_some_and(|link| link.id == id)
    {
        entry.session = None;
        entry.map.clear_gpu_image_frames();
    }
}

/// Releases GPU-backed dynamic frames held by `map_id` while `id` is still its
/// bound session (e.g. after device or target loss before detach).
pub(crate) fn clear_gpu_frames(core: &mut RuntimeCore, map_id: MapId, id: SessionId) {
    if let Some(entry) = core.maps.get_mut(&map_id)
        && entry.session.as_ref().is_some_and(|link| link.id == id)
    {
        entry.map.clear_gpu_image_frames();
    }
}

/// The render session bound to a map, as the runtime's thread knows it.
/// `awaited` is the session's first command that its demands wait for.
pub(super) struct SessionLink {
    pub(super) id: SessionId,
    pub(super) queue: SessionQueue,
    pub(super) awaited: Arc<AtomicU64>,
}

/// A still-image completion reports resource errors as render failures.
pub(super) fn still_image_error(error: Error) -> Error {
    match error.kind() {
        mln_style::error::ErrorKind::InvalidState => error,
        _ => Error::failed(error.into_message()),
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
    /// The style load in progress.
    pub(super) pending_style: Option<PendingStyle>,
    pub(super) pending_still: Option<Resolver<()>>,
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
    /// The driver and map share this turn. Hold the reports wake while
    /// servicing and check for reports after rearming it, so a concurrent
    /// push either gets flushed now or schedules its own flush.
    pub(crate) fn collect_reports(&self, service: impl FnOnce()) -> bool {
        self.flush_pending.0.store(true, Ordering::SeqCst);
        service();
        self.flush_pending.clear();
        self.map.has_reports()
    }

    pub(crate) fn applied(&self) -> Applied {
        Applied {
            sequence: self.applied,
            generation: self.map.generation(),
            render_update_generation: self.map.pending_update_generation(),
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
            pending_style: None,
            pending_still: None,
            session: None,
            flush_pending,
            camera_commands: HashMap::default(),
            geojson_updates: CoalescedGeoJson::default(),
            repaint: None,
        },
    );
    flush_map(core, id, Some(resolver), outbox);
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
    let Some(entry) = core.maps.get_mut(&id) else { return };
    after(entry, value, entry.applied(), outbox);
    if holding {
        entry.held_applied = Some(sequence);
    } else {
        report_applied(entry, sequence);
    }
}

/// Tells the map's session that the command `sequence` ran, once a frame can
/// show it.
fn report_applied(entry: &MapEntry, sequence: u64) {
    entry.published.applied.store(sequence, Ordering::SeqCst);
    if let Some(link) = &entry.session
        && sequence >= link.awaited.load(Ordering::SeqCst)
    {
        link.queue.post(Worker::pump);
    }
}

fn report_sampled(entry: &MapEntry, sample: u64) {
    entry.published.sampled.fetch_max(sample, Ordering::SeqCst);
    if let Some(link) = &entry.session {
        link.queue.post(Worker::pump);
    }
}

/// Tells the map's session what ran while a burst held the map's updates
/// back, now that they show.
pub(crate) fn report_held(entry: &mut MapEntry) {
    if let Some(sequence) = entry.held_applied.take() {
        report_applied(entry, sequence);
    }
    if let Some(sample) = entry.held_sampled.take() {
        report_sampled(entry, sample);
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
    let Some(entry) = core.maps.get_mut(&id) else { return };
    if holding {
        entry.held_sampled = Some(sample);
    } else {
        report_sampled(entry, sample);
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
            let from_json = !matches!(load, StyleLoad::Url(_));
            if let Some(previous) = entry.pending_style.replace(PendingStyle { resolver, from_json }) {
                outbox.resolve(previous.resolver, Err(Error::cancelled("another style load started")));
            }
            match load {
                StyleLoad::Url(url) => entry.map.set_style_url(&url),
                StyleLoad::Inline(input) => {
                    let _ = entry.map.set_style_json(input);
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
    flush_map(core, id, None, outbox);
}

fn flush_map(core: &mut RuntimeCore, id: MapId, created: Option<Resolver<Applied>>, outbox: &mut Outbox) {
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
    let ground = entry.map.ground();
    let converter = entry.map.view_converter();
    let (old_state, ground_epoch, ground_changed) = {
        let mut published = entry.published.state.lock();
        let (snapshot, zoom_headroom) = match &*published {
            Some(state) if state.snapshot.generation == generation => (state.snapshot.clone(), state.zoom_headroom),
            _ => (entry.map.snapshot(), mln_engine::gestures::GestureCamera::zoom_headroom(&entry.map)),
        };
        let (ground_epoch, ground_changed) = match &*published {
            Some(state) if super::shared::same_ground(state.ground.as_ref(), ground.as_ref()) => {
                (state.ground_epoch, false)
            }
            Some(state) => (state.ground_epoch + 1, true),
            None => (1, true),
        };
        let old = published.replace(PublishedState {
            snapshot,
            zoom_headroom,
            event_mask: entry.mask,
            ground,
            ground_epoch,
            converter,
        });
        (old, ground_epoch, ground_changed)
    };
    drop(old_state);
    if ground_changed {
        let evicted = {
            let mut cache = entry.published.cached_view.lock();
            cache.ground_epoch = ground_epoch;
            cache.entry.take()
        };
        drop(evicted);
    }

    let mut style_outcome = None;
    let from_json = entry.pending_style.as_ref().is_some_and(|pending| pending.from_json);
    for event in &events {
        match event {
            MapEvent::StyleLoaded { .. } => style_outcome = Some(Ok(())),
            MapEvent::LoadingFailed(StyleLoadError::Parse(message)) if from_json => {
                style_outcome = Some(Err(Error::invalid_argument(message.clone())));
            }
            MapEvent::LoadingFailed(error) => style_outcome = Some(Err(Error::failed(error.message().to_owned()))),
            _ => {}
        }
    }
    let style_outcome = style_outcome.map(|outcome| (outcome, entry.pending_style.take(), entry.applied()));
    let still = entry
        .map
        .take_still_image()
        .and_then(|outcome| Some((outcome.map_err(still_image_error), entry.pending_still.take()?)));
    // Starting a still publishes an update. Ending it may not.
    if still.is_some()
        && let Some(link) = &entry.session
    {
        link.queue.post(Worker::still_image_changed);
    }

    // The creation reply describes the published map and introduces it to
    // the host before its first events.
    if let Some(resolver) = created {
        outbox.resolve(resolver, Ok(entry.applied()));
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
        let old_state = entry.published.state.lock().take();
        drop(old_state);
        let evicted = {
            let mut cache = entry.published.cached_view.lock();
            cache.closed = true;
            cache.entry.take()
        };
        drop(evicted);
        if let Some(pending) = entry.pending_style.take() {
            outbox.resolve(pending.resolver, Err(Error::cancelled("the map was released")));
        }
        if let Some(resolver) = entry.pending_still.take() {
            outbox.resolve(resolver, Err(Error::cancelled("the map was released")));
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
