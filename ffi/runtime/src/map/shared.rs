//! Shared cross-thread map state, published snapshots, and handle lifecycle.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use mln_engine::camera::{Elevation, FrameClock, LogicalExtent};
use mln_engine::map::{MapMode, MapSnapshot};
use mln_engine::{StillImageId, UpdateReader};
use mln_style::error::Error;
use mln_style::size::Size;
use mln_style::time::Instant;
use parking_lot::Mutex;

use super::actor::{TargetSlot, apply_command, remove, run_command, sample_frame, unbind};
use super::{Applied, MapId, MapOptions};
use crate::completion::{Reply, Resolver};
use crate::event::EventMask;
#[cfg(not(target_family = "wasm"))]
use crate::render::Driver;
use crate::render::{
    CoreWorkGuard, RenderSessionState, SessionId, SessionQueue, SessionShared, Turn, WorkId, Worker, post_caller,
    run_core_in_task,
};
use crate::runtime::{CoreTask, Outbox, RuntimeCore, RuntimeShared};

/// What the runtime's thread publishes for a map's handles.
pub(crate) struct Published {
    /// The map's snapshot and its ground as of its last flush, `None` until
    /// the map is built: one lock, so that a projection's view and ground
    /// come from the same flush.
    pub(super) state: Mutex<Option<PublishedState>>,
    /// The map's updates for its renderer, once the map is built.
    pub(super) updates: OnceLock<UpdateReader>,
    /// The sequence number of the last command that ran and whose changes a
    /// frame can show.
    pub(super) applied: AtomicU64,
    /// The map's frame clock, once the map is built: each frame demand sets
    /// it, unless it is held.
    pub(super) frame_clock: OnceLock<FrameClock>,
    /// The frame samples that demands asked for, numbered from 1, and the
    /// last that the map took and a frame can show.
    pub(super) samples_requested: AtomicU64,
    pub(super) sampled: AtomicU64,
    /// Whether a sample is on its way to the runtime's thread, which takes
    /// the demands that ask meanwhile.
    pub(super) sample_queued: AtomicBool,
    pub(super) event_mask: AtomicU64,
    /// The still image that waits for a frame, as the bits of its
    /// [`StillImageId`], or 0.
    pub(super) still_image: AtomicU64,
}

/// The map's state as of a flush.
pub(super) struct PublishedState {
    pub(super) snapshot: MapSnapshot,
    /// The events that the map reported as of the flush.
    pub(super) event_mask: EventMask,
    /// The ground the map draws (`mln_engine::map::Map::ground`).
    pub(super) ground: Option<Arc<dyn Elevation>>,
}

impl Published {
    /// The sequence number of the last command that ran and whose changes a
    /// frame can show.
    pub(crate) fn applied(&self) -> u64 {
        self.applied.load(Ordering::SeqCst)
    }

    /// The last frame sample that the map took and a frame can show.
    pub(crate) fn sampled(&self) -> u64 {
        self.sampled.load(Ordering::SeqCst)
    }

    /// Whether a camera command was still animating as of the map's last
    /// published state.
    pub(crate) fn animating(&self) -> bool {
        self.state.lock().as_ref().is_some_and(|state| state.snapshot.transition_in_progress)
    }

    /// The still image that waits for a frame, which the updates that ask
    /// for it carry, or `None` when none waits.
    pub(crate) fn pending_still_image(&self) -> Option<StillImageId> {
        NonZeroU64::new(self.still_image.load(Ordering::SeqCst)).map(StillImageId::new)
    }

    /// Sets the still image that waits for a frame, and returns the one
    /// that waited before.
    pub(super) fn swap_pending_still_image(&self, still_image: Option<StillImageId>) -> Option<StillImageId> {
        let bits = still_image.map_or(0, |still_image| still_image.get().get());
        NonZeroU64::new(self.still_image.swap(bits, Ordering::SeqCst)).map(StillImageId::new)
    }

    pub(crate) fn new(event_mask: EventMask) -> Self {
        Published {
            state: Mutex::new(None),
            updates: OnceLock::new(),
            applied: AtomicU64::new(0),
            frame_clock: OnceLock::new(),
            samples_requested: AtomicU64::new(0),
            sampled: AtomicU64::new(0),
            sample_queued: AtomicBool::new(false),
            event_mask: AtomicU64::new(event_mask.bits()),
            still_image: AtomicU64::new(0),
        }
    }
}

pub(crate) struct MapShared {
    pub(super) id: MapId,
    pub(super) runtime: Arc<RuntimeShared>,
    pub(super) mode: MapMode,
    /// The map's scale factor, an `f64`'s bits: the options' pixel ratio,
    /// until a resize sends another.
    pub(super) scale_factor: AtomicU64,
    pub(super) tile_cache_enabled: bool,
    pub(super) system_fonts: bool,
    pub(super) local_ideographs: bool,
    pub(super) text_language: Option<Arc<str>>,
    /// The current or most recent attached render target, if any.
    pub(super) target: Mutex<Option<TargetSlot>>,
    /// Monotonic counter for target generations across attach, resize, and
    /// target replacement on this map.
    pub(super) target_generation: AtomicU64,
    /// The sequence number of the last command sent. It stays locked while
    /// a command is numbered and posted, so the runtime's thread runs the
    /// map's commands in the order of their numbers.
    pub(super) sent: Mutex<u64>,
    /// Whether the handles refuse commands.
    pub(super) released: AtomicBool,
    /// Whether the map's removal was posted to the runtime's thread.
    pub(super) removed: AtomicBool,
    pub(super) published: Arc<Published>,
}

type TargetResize = (Arc<SessionShared>, Reply<Applied>);

impl MapShared {
    pub(crate) fn new(id: MapId, runtime: Arc<RuntimeShared>, options: &MapOptions, published: Arc<Published>) -> Self {
        MapShared {
            id,
            runtime,
            mode: options.map.map_mode,
            scale_factor: AtomicU64::new(options.map.scale_factor.to_bits()),
            tile_cache_enabled: options.map.tile_cache_enabled,
            system_fonts: options.map.system_fonts,
            local_ideographs: options.map.local_ideographs,
            text_language: options.map.text_language.as_deref().map(Arc::from),
            target: Mutex::new(None),
            target_generation: AtomicU64::new(0),
            sent: Mutex::new(1),
            released: AtomicBool::new(false),
            removed: AtomicBool::new(false),
            published,
        }
    }

    pub(crate) fn id(&self) -> MapId {
        self.id
    }

    pub(crate) fn next_target_generation(&self) -> u64 {
        self.target_generation.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(crate) fn is_released(&self) -> bool {
        self.released.load(Ordering::SeqCst)
    }

    pub(crate) fn sent_sequence(&self) -> u64 {
        *self.sent.lock()
    }

    /// Checks that the map is not released and the runtime is still running,
    /// numbers a command, and constructs & posts the task only once committed.
    /// If the map is released or the runtime stopped, `build` is never called.
    pub(crate) fn post_checked<F>(&self, build: impl FnOnce(MapId, u64) -> F) -> Result<(), Error>
    where
        F: FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static,
    {
        let rejected = self.post_checked_deferred(build)?;
        drop(rejected);
        Ok(())
    }

    /// Like [`post_checked`](Self::post_checked), returning any rejected task
    /// if the queue closed between `check_running` and posting so callers
    /// holding additional locks can drop it after unlocking.
    pub(crate) fn post_checked_deferred<F>(
        &self,
        build: impl FnOnce(MapId, u64) -> F,
    ) -> Result<Option<CoreTask>, Error>
    where
        F: FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static,
    {
        let mut sent = self.sent.lock();
        if self.released.load(Ordering::SeqCst) {
            return Err(released());
        }
        self.runtime.check_running()?;
        let id = self.id;
        *sent += 1;
        let sequence = *sent;
        let task = build(id, sequence);
        Ok(self.runtime.post_deferred(task))
    }

    /// Numbers a command and posts it to the runtime's thread.
    pub(crate) fn send<R: Send + 'static>(
        &self,
        reply: Reply<R>,
        command: impl FnOnce(&mut RuntimeCore, &mut Outbox, MapId, u64, Resolver<R>) + Send + 'static,
    ) -> Result<(), Error> {
        self.post_checked(move |id, sequence| {
            let resolver = reply.into_resolver();
            move |core: &mut RuntimeCore, outbox: &mut Outbox| command(core, outbox, id, sequence, resolver)
        })
    }

    /// Refuses the commands sent from now on. Fails when the map was
    /// released already.
    pub(super) fn close(&self) -> Result<(), Error> {
        let _sent = self.sent.lock();
        if self.released.swap(true, Ordering::SeqCst) {
            return Err(released());
        }
        Ok(())
    }

    /// Removes the closed map from its runtime's thread, after the commands
    /// sent before, once.
    pub(super) fn remove(&self, done: Option<Resolver<()>>) {
        if self.removed.swap(true, Ordering::SeqCst) {
            return;
        }
        let id = self.id;
        // A runtime that a panic stopped let go of the map already.
        self.runtime.remove_map(
            done,
            move |core, outbox, done| remove(core, id, done, outbox),
            |done| {
                if let Some(done) = done {
                    done.resolve(Ok(()));
                }
            },
        );
    }

    /// Reserves the map for `session`, runs `commit` (while holding the locks),
    /// and posts the bind task built by `build` in one atomic step under the
    /// target and sequence locks. Fails without calling `commit` or `build` if
    /// the map is released, already has a claimed target, or its runtime has
    /// stopped.
    pub(crate) fn claim_and_post<F>(
        &self,
        session: Arc<SessionShared>,
        commit: impl FnOnce() -> LogicalExtent,
        build: impl FnOnce(MapId, u64, LogicalExtent) -> F,
    ) -> Result<u64, Error>
    where
        F: FnOnce(&mut RuntimeCore, &mut Outbox) + Send + 'static,
    {
        let (sequence, rejected) = {
            let mut slot = self.target.lock();
            let mut sent = self.sent.lock();
            if self.released.load(Ordering::SeqCst) {
                return Err(released());
            }
            if slot.as_ref().is_some_and(|existing| existing.claimed) {
                return Err(Error::invalid_state("the map already has an attached render target"));
            }
            self.runtime.check_running()?;
            let extent = commit();
            *slot = Some(TargetSlot { session, claimed: true, removal: None });
            *sent += 1;
            let sequence = *sent;
            let task = build(self.id, sequence, extent);
            (sequence, self.runtime.post_deferred(task))
        };
        drop(rejected);
        Ok(sequence)
    }

    /// Marks the target `id` as no longer claiming the map so another target
    /// may attach, keeping its terminal snapshot readable until replaced, and
    /// removes the map when a release or dispose waited for it.
    pub(crate) fn release_target_claim(&self, id: SessionId) {
        let removal = {
            let mut slot = self.target.lock();
            match slot.as_mut() {
                Some(existing) if existing.session.id == id => {
                    existing.claimed = false;
                    existing.removal.take()
                }
                _ => None,
            }
        };
        if let Some(removal) = removal {
            self.remove(Some(removal));
        }
    }

    /// Returns the map's current or most recent target, if any.
    pub(crate) fn target(&self) -> Option<Arc<SessionShared>> {
        self.target.lock().as_ref().map(|slot| Arc::clone(&slot.session))
    }

    /// Post an unattached resize before a target can claim the map, or
    /// leave the reply uncommitted for the target that claimed it first.
    pub(super) fn resize_unattached_or_target(
        &self,
        extent: LogicalExtent,
        reply: Reply<Applied>,
    ) -> Result<Option<TargetResize>, Error> {
        let rejected = {
            let slot = self.target.lock();
            let mut sent = self.sent.lock();
            if self.is_released() {
                return Err(released());
            }
            if let Some(target) = slot.as_ref().filter(|target| target.claimed) {
                return Ok(Some((Arc::clone(&target.session), reply)));
            }
            let LogicalExtent { size, scale_factor } = extent;
            if size.is_empty() {
                return Err(Error::invalid_argument("logical size dimensions must be positive"));
            }
            mln_engine::map::validate_scale_factor(scale_factor)?;
            mln_engine::target::physical_size(size, scale_factor)?;
            self.runtime.check_running()?;
            self.scale_factor.store(scale_factor.to_bits(), Ordering::SeqCst);
            *sent += 1;
            let sequence = *sent;
            let id = self.id;
            let resolver = reply.into_resolver();
            self.runtime.post_deferred(move |core, outbox| {
                run_command(
                    core,
                    id,
                    sequence,
                    move |entry, _| entry.map.resize(extent),
                    |(), entry| entry.applied(),
                    resolver,
                    outbox,
                );
            })
        };
        drop(rejected);
        Ok(None)
    }

    /// Unbinds the target `id` from the map on the runtime's thread, after
    /// the commands sent before.
    pub(crate) fn unbind_session(&self, id: SessionId) {
        let map_id = self.id;
        // A runtime that shut down has no map to unbind from.
        self.runtime.post_or((), move |core, _, ()| unbind(core, map_id, id), |()| {});
    }

    /// Unbinds a caller-driven target `id` as [`unbind_session`](Self::unbind_session)
    /// does, then runs `then` on the target's thread.
    pub(crate) fn unbind_caller_session_then(
        &self,
        id: SessionId,
        queue: SessionQueue,
        then: impl FnOnce(&mut Worker, &mut Turn<'_>) + Send + 'static,
    ) {
        let map_id = self.id;
        let reply = SessionReply::new(queue, move |worker, _: Result<(), Error>, turn| then(worker, turn));
        // A runtime that shut down or stopped has no map to unbind from, and
        // the reply's drop runs `then`.
        self.runtime.post_or(
            reply,
            move |core, _, reply| {
                unbind(core, map_id, id);
                reply.send(Ok(()));
            },
            drop,
        );
    }

    /// For a frame demanded now: sets the map's frame clock, which its
    /// animations sample at and its camera commands start from, and while
    /// an animation runs, has the map sample it at this time. Returns the
    /// sample that the frame waits for, or 0 for none.
    pub(crate) fn frame_demanded(&self) -> u64 {
        let published = &self.published;
        if let Some(clock) = published.frame_clock.get() {
            clock.set(Some(Instant::now()));
        }
        if self.mode != MapMode::Continuous || !published.animating() {
            return 0;
        }
        let sample = published.samples_requested.fetch_add(1, Ordering::SeqCst) + 1;
        if !published.sample_queued.swap(true, Ordering::SeqCst) {
            let id = self.id;
            self.runtime.post_apart(move |core, outbox| sample_frame(core, id, outbox));
        }
        sample
    }

    /// Resizes the map to `size` at `scale_factor` and runs the change on the
    /// core-worker target in a single FIFO step on the runtime's queue.
    ///
    /// Runs `commit` only after the map and runtime checks pass, so failing
    /// synchronously never mutates session state or commits the caller's reply.
    /// Returns any rejected task (when the queue closed concurrently) so the
    /// caller can drop it after unlocking `shared.state`.
    pub(crate) fn resize_for_core_session<T: Send + 'static, F>(
        &self,
        size: Size,
        scale_factor: f64,
        shared: Arc<SessionShared>,
        commit: impl FnOnce() -> (WorkId, F),
    ) -> Result<Option<CoreTask>, Error>
    where
        F: FnOnce(&mut Worker, Result<Applied, Error>, &mut Turn<'_>) -> Result<T, Error> + Send + 'static,
    {
        self.post_checked_deferred(move |map_id, sequence| {
            let (work, change) = commit();
            self.scale_factor.store(scale_factor.to_bits(), Ordering::SeqCst);
            let mut guard = CoreWorkGuard::new(&shared, work);
            move |core: &mut RuntimeCore, outbox: &mut Outbox| {
                let id = shared.id;
                if shared.state.lock().lifecycle == RenderSessionState::Abandoned {
                    guard.disarm();
                    run_core_in_task(core, id, |_, _| {}, outbox);
                    return;
                }
                if !core.maps.contains_key(&map_id) {
                    guard.disarm();
                    if let Some(resolver) = shared.take_work::<T>(work) {
                        let shared = Arc::clone(&shared);
                        outbox.push(move || {
                            let _call = shared.enter_call();
                            resolver.resolve(Err(missing_map()));
                        });
                    }
                    return;
                }
                let mut outcome = None;
                apply_command(
                    core,
                    map_id,
                    sequence,
                    outbox,
                    move |entry, _| entry.map.resize(LogicalExtent::new(size, scale_factor)),
                    |_, resized, applied, _| {
                        outcome = Some(resized.map(|()| applied));
                    },
                );
                let result = outcome.unwrap_or_else(|| Err(missing_map()));
                run_core_in_task(
                    core,
                    id,
                    move |worker, turn| {
                        guard.disarm();
                        if let Some(resolver) = worker.take_work::<T>(work) {
                            let result = change(worker, result, turn);
                            turn.resolve(resolver, result);
                        }
                    },
                    outbox,
                );
            }
        })
    }

    /// Sends a command that resizes the map to `size` at `scale_factor`,
    /// then runs `resize` with its outcome on the thread of the caller-driven
    /// target that `queue` runs, before the target learns of any later
    /// command.
    ///
    /// Runs `commit` only after the map and runtime checks pass, and returns
    /// any rejected task so the caller can drop it after unlocking
    /// `shared.state`.
    pub(crate) fn resize_for_caller_session<F>(
        &self,
        size: Size,
        scale_factor: f64,
        queue: SessionQueue,
        commit: impl FnOnce() -> F,
    ) -> Result<Option<CoreTask>, Error>
    where
        F: FnOnce(&mut Worker, Result<Applied, Error>, &mut Turn<'_>) + Send + 'static,
    {
        self.post_checked_deferred(move |id, sequence| {
            let resize = commit();
            self.scale_factor.store(scale_factor.to_bits(), Ordering::SeqCst);
            let reply = SessionReply::new(queue, resize);
            move |core: &mut RuntimeCore, outbox: &mut Outbox| {
                if !core.maps.contains_key(&id) {
                    return reply.send(Err(missing_map()));
                }
                apply_command(
                    core,
                    id,
                    sequence,
                    outbox,
                    move |entry, _| entry.map.resize(LogicalExtent::new(size, scale_factor)),
                    move |_, resized, applied, _| reply.send(resized.map(|()| applied)),
                );
            }
        })
    }
}

impl Drop for MapShared {
    fn drop(&mut self) {
        let _ = self.close();
        let deferred = self.target.get_mut().take().and_then(|slot| slot.removal);
        self.remove(deferred);
    }
}

/// Tears down any active target and closes the map when the last external
/// [`Map`] handle drops.
pub(super) struct MapHandle {
    pub(super) shared: Arc<MapShared>,
}

impl Drop for MapHandle {
    fn drop(&mut self) {
        if self.shared.released.load(Ordering::SeqCst) {
            return;
        }
        let _ = self.shared.close();
        let target = self.shared.target();
        if let Some(target) = target {
            #[cfg(not(target_family = "wasm"))]
            let wait = target.driver == Driver::CoreWorker
                && !mln_engine::exec::thread::is_library_thread()
                && !target.is_released();
            #[cfg(target_family = "wasm")]
            let wait = false;
            if wait {
                let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
                let resolver = Reply::callback(move |_| {
                    let _ = tx.send(());
                })
                .into_resolver();
                if target.dispose(Some(resolver)).is_ok() {
                    let _ = rx.recv();
                }
            } else {
                let _ = target.dispose(None);
            }
        }
        let deferred = self.shared.target.lock().as_mut().and_then(|slot| slot.removal.take());
        self.shared.remove(deferred);
    }
}

pub(super) fn released() -> Error {
    Error::invalid_state("the map was released")
}

/// The error of a command whose map failed to be built, or was released
/// while the command was on its way.
pub(crate) fn missing_map() -> Error {
    Error::invalid_state("the map failed to be built or was released")
}

/// What a render session runs with the outcome of a command it waits for.
pub(super) type SessionCallback<T> = Box<dyn FnOnce(&mut Worker, Result<T, Error>, &mut Turn<'_>) + Send>;

/// What a render session waits for from a command on the runtime's thread:
/// `reply` runs on the session's thread with the command's outcome, or with
/// an error if the command drops without one, as when a panic stopped the
/// runtime.
pub(super) struct SessionReply<T: Send + 'static> {
    pub(super) queue: SessionQueue,
    pub(super) reply: Option<SessionCallback<T>>,
}

impl<T: Send + 'static> SessionReply<T> {
    pub(super) fn new(
        queue: SessionQueue,
        reply: impl FnOnce(&mut Worker, Result<T, Error>, &mut Turn<'_>) + Send + 'static,
    ) -> Self {
        SessionReply { queue, reply: Some(Box::new(reply)) }
    }

    pub(super) fn send(mut self, result: Result<T, Error>) {
        if let Some(reply) = self.reply.take() {
            post_caller(&self.queue, move |worker, turn| reply(worker, result, turn));
        }
    }
}

impl<T: Send + 'static> Drop for SessionReply<T> {
    fn drop(&mut self) {
        if let Some(reply) = self.reply.take() {
            let error = Error::cancelled("the runtime stopped before the command ran");
            post_caller(&self.queue, move |worker, turn| reply(worker, Err(error), turn));
        }
    }
}
