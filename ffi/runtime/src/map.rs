//! A handle to a map that lives on its runtime's thread.

mod actor;
mod shared;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use mln_engine::Registry;
use mln_engine::camera::{
    BoundOptions, Camera, CameraCommandId, CameraDelta, CameraFitArea, CameraFitOptions, CameraFitUpdate,
    CameraOptions, CameraUpdate, FreeCameraOptions, LogicalExtent, MapView, TileOptions, TransitionEnd,
    TransitionOutcome, ViewConverter, ViewportOptions,
};
use mln_engine::map::{FeatureState, FeatureStateSelector, MapMode, MapSnapshot};
use mln_engine::target::RendererFactory;
use mln_style::error::Error;
use mln_style::geo::LatLngBounds;
use parking_lot::Mutex;

pub(crate) use self::actor::{
    MapEntry, SessionLink, apply_command, create, flush, flush_core_events, report_held, run_command, unbind,
};
use self::actor::{PendingStill, StyleLoad, bind_core_on_queue, load_style, still_image_error};
use self::shared::{MapHandle, PublishedState, SessionReply, released};
pub(crate) use self::shared::{MapShared, Published, missing_map};
use crate::completion::{Reply, Resolver};
use crate::event::EventMask;
use crate::render::{AttachOptions, CoreFinishGuard, RenderTarget, SessionQueue, SessionShared, build_core};
use crate::runtime::{CoreQueue, Outbox, Runtime, RuntimeCore};

/// The ID of a map, unique within its runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MapId(pub u64);

/// How to create a map.
#[derive(Clone, Debug, Default)]
pub struct MapOptions {
    pub map: mln_engine::map::MapOptions,
    /// The events that the map reports.
    pub event_mask: EventMask,
}

/// What a map command left behind once it ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Applied {
    /// The command's place among the map's commands: the map's creation is
    /// 1, and each command takes the next number when it is sent.
    pub sequence: u64,
    /// The map's generation after the command: a snapshot with this
    /// generation or a later one includes the command.
    pub generation: u64,
    /// The map's update generation after the command: a frame that renders
    /// this update or a later one shows the command.
    pub render_update_generation: u64,
}

/// The camera, and the generation of the map that it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraQuery {
    pub generation: u64,
    pub camera: Camera,
}

/// A handle to a map, which lives on its runtime's thread and may have an
/// attached GPU render target.
///
/// Each command takes the next sequence number when it is sent and runs on
/// the runtime's thread after every command sent before it, to this map,
/// another map or the runtime. Its result is delivered to its [`Reply`], or
/// the call returns an error when it can't be sent, in which case the reply is
/// dropped without running. A command sent before the map is built waits for
/// it. `Clone` is another handle to the same map, and any thread may use one.
///
/// The map lives until [`release`](Self::release), [`dispose`](Self::dispose),
/// or until its last handle drops. A command on a released map fails with
/// [`ErrorKind::InvalidState`](mln_style::error::ErrorKind).
#[derive(Clone)]
pub struct Map {
    handle: Arc<MapHandle>,
}

impl std::fmt::Debug for Map {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Map").field("id", &self.shared().id).finish_non_exhaustive()
    }
}

impl PartialEq for Map {
    fn eq(&self, other: &Map) -> bool {
        Arc::ptr_eq(&self.handle, &other.handle)
    }
}

impl Eq for Map {}

impl Map {
    pub(crate) fn new(shared: MapShared) -> Self {
        Map { handle: Arc::new(MapHandle { shared: Arc::new(shared) }) }
    }

    pub(crate) fn shared(&self) -> &Arc<MapShared> {
        &self.handle.shared
    }

    /// Numbers a command and posts it to the runtime's thread.
    pub(crate) fn post<R: Send + 'static>(
        &self,
        reply: Reply<R>,
        command: impl FnOnce(&mut RuntimeCore, &mut Outbox, MapId, u64, Resolver<R>) + Send + 'static,
    ) -> Result<(), Error> {
        self.shared().send(reply, command)
    }

    #[must_use]
    pub fn id(&self) -> MapId {
        self.shared().id
    }

    /// When the map renders, as its options set it.
    #[must_use]
    pub fn mode(&self) -> MapMode {
        self.shared().mode
    }

    /// The runtime that the map lives on.
    #[must_use]
    pub fn runtime(&self) -> Runtime {
        Runtime { shared: Arc::clone(&self.shared().runtime) }
    }

    /// The sequence number of the last command sent to the map.
    #[must_use]
    pub fn sent_sequence(&self) -> u64 {
        self.shared().sent_sequence()
    }

    /// The sequence number of the last command that ran. While the
    /// runtime's thread runs several queued commands as one burst, they
    /// count once the frame that shows them all can.
    #[must_use]
    pub fn applied_sequence(&self) -> u64 {
        self.shared().published.applied.load(Ordering::SeqCst)
    }

    /// The map's state after the last command that ran, without waiting for
    /// the commands still on their way. To read the state after them, send a
    /// command and read the snapshot once it completes, or use a query such
    /// as [`camera`](Self::camera). Its `update_generation` counts the
    /// renderer's updates as they are when it is read, which can be later
    /// than the rest of the state.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) until the
    /// map is built, and after it is released.
    pub fn snapshot(&self) -> Result<MapSnapshot, Error> {
        self.snapshot_and_event_mask().map(|(snapshot, _)| snapshot)
    }

    /// The [`snapshot`](Self::snapshot) and the events that the map reported
    /// at the same point, so both show the same commands.
    ///
    /// Fails as [`snapshot`](Self::snapshot) does.
    pub fn snapshot_and_event_mask(&self) -> Result<(MapSnapshot, EventMask), Error> {
        let (mut snapshot, event_mask) = self.published(|state| (state.snapshot.clone(), state.event_mask))?;
        // The map publishes an update, which the renderer may draw at once,
        // before it copies the snapshot: count the updates as they are now, so
        // a frame never shows a later update than the snapshot.
        if let Some(updates) = self.shared().published.updates.get() {
            snapshot.update_generation = updates.generation();
        }
        Ok((snapshot, event_mask))
    }

    /// A converter for `view`, or for the map's view as of
    /// [`snapshot`](Self::snapshot) for `None`, on the ground the map drew
    /// then (`mln_engine::map::Map::ground`): it converts as the map does, in
    /// the view's projection, over terrain on the ground the renderer drew
    /// when `view` shares its coordinate system, else on the flat map. It is
    /// the caller's, and doesn't follow the map.
    ///
    /// Fails as [`snapshot`](Self::snapshot) does, and for `view` as
    /// [`MapView::to_state`](mln_engine::camera::MapView::to_state).
    pub fn view_converter(&self, view: Option<&MapView>) -> Result<ViewConverter, Error> {
        let (snapshot_view, ground) = self.published(|state| (state.snapshot.view.clone(), state.ground.clone()))?;
        Ok(ViewConverter::from_view(view.unwrap_or(&snapshot_view))?.with_ground(ground))
    }

    /// What `read` takes from the map's last flush. Fails with
    /// [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) until the map is
    /// built, and after it is released.
    fn published<T>(&self, read: impl FnOnce(&PublishedState) -> T) -> Result<T, Error> {
        if self.shared().released.load(Ordering::SeqCst) {
            return Err(released());
        }
        self.shared()
            .published
            .state
            .lock()
            .as_ref()
            .map(read)
            .ok_or_else(|| Error::invalid_state("the map isn't built"))
    }

    /// The events that the map reports, as of the last command that ran.
    #[must_use]
    pub fn event_mask(&self) -> EventMask {
        EventMask::from_bits(self.shared().published.event_mask.load(Ordering::SeqCst)).unwrap_or_default()
    }

    /// Sends a command that runs `apply` on the map's entry, and delivers
    /// what `finish` makes of its result and the map after it to `reply`.
    pub(crate) fn send<T: 'static, R: Send + 'static>(
        &self,
        reply: Reply<R>,
        apply: impl FnOnce(&mut MapEntry, &mut Outbox) -> Result<T, Error> + Send + 'static,
        finish: impl FnOnce(T, &MapEntry) -> R + Send + 'static,
    ) -> Result<(), Error> {
        self.post(reply, move |core, outbox, id, sequence, resolver| {
            run_command(core, id, sequence, apply, finish, resolver, outbox);
        })
    }

    /// A command that changes the map.
    pub(crate) fn command(
        &self,
        reply: Reply<Applied>,
        apply: impl FnOnce(&mut mln_engine::Map) -> Result<(), Error> + Send + 'static,
    ) -> Result<(), Error> {
        self.send(reply, move |entry, _| apply(&mut entry.map), |(), entry| entry.applied())
    }

    /// A command that reads the map.
    pub(crate) fn query<T: Send + 'static>(
        &self,
        reply: Reply<T>,
        read: impl FnOnce(&mut mln_engine::Map) -> Result<T, Error> + Send + 'static,
    ) -> Result<(), Error> {
        self.send(reply, move |entry, _| read(&mut entry.map), |value, _| value)
    }

    /// Runs `f` on the map itself, on the runtime's thread, in its place
    /// among the map's commands. It sees the effects of the commands sent
    /// before it. The map handles what `f` changed, and reports its events,
    /// before `reply` runs.
    pub fn with_core<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut mln_engine::map::Map) -> R + Send + 'static,
        reply: Reply<R>,
    ) -> Result<(), Error> {
        self.query(reply, move |map| Ok(f(map)))
    }

    /// Releases the map and any attached render target in order. `reply`
    /// reports once both the target (if attached) and the map have been torn
    /// down.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind)
    /// when the map was released already or while the host still holds an
    /// acquired frame from the map's render target.
    pub fn release(&self, reply: Reply<()>) -> Result<(), Error> {
        self.release_inner(|_| {}, false, false, reply)
    }

    /// Releases the map as [`release`](Self::release) does, calling
    /// `on_retiring` with the active target's attachment ID (if any) once
    /// release has been accepted and before teardown can resolve `reply`.
    pub fn release_with(&self, on_retiring: impl FnOnce(Option<u64>), reply: Reply<()>) -> Result<(), Error> {
        self.release_inner(on_retiring, false, false, reply)
    }

    /// Releases the map and any attached render target in any state, without
    /// waiting: a caller-driven target is abandoned immediately so teardown
    /// does not wait for another service call.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind)
    /// when the map was released already.
    pub fn dispose(&self, reply: Reply<()>) -> Result<(), Error> {
        self.release_inner(|_| {}, true, false, reply)
    }

    /// Releases the map in any state, abandoning any attached target without
    /// making further graphics calls (keeping its graphics objects until
    /// process exit), for host shutdown and GC finalizers.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind)
    /// when the map was released already.
    pub fn dispose_keeping_graphics(&self, reply: Reply<()>) -> Result<(), Error> {
        self.release_inner(|_| {}, true, true, reply)
    }

    /// Releases the map and any attached render target in any state, calling
    /// `on_retiring` with the retiring target's ID before starting teardown so
    /// FFI callers can keep a caller-driven target serviceable if teardown must
    /// still be driven to completion.
    pub fn dispose_with(
        &self,
        keep_graphics: bool,
        on_retiring: impl FnOnce(Option<u64>),
        reply: Reply<()>,
    ) -> Result<(), Error> {
        self.release_inner(on_retiring, true, keep_graphics, reply)
    }

    fn release_inner(
        &self,
        on_retiring: impl FnOnce(Option<u64>),
        force: bool,
        keep_graphics: bool,
        reply: Reply<()>,
    ) -> Result<(), Error> {
        struct FinishRelease<'a> {
            shared: &'a MapShared,
            session: Option<Arc<SessionShared>>,
            reply: Option<Reply<()>>,
            force: bool,
            keep_graphics: bool,
        }

        impl Drop for FinishRelease<'_> {
            fn drop(&mut self) {
                let Some(reply) = self.reply.take() else { return };
                let resolver = reply.into_resolver();
                let Some(session) = self.session.take() else {
                    self.shared.remove(Some(resolver));
                    return;
                };
                let unmatched = {
                    let mut slot = self.shared.target.lock();
                    if let Some(held) = slot.as_mut().filter(|held| held.claimed && held.session.id == session.id) {
                        held.removal = Some(resolver);
                        None
                    } else {
                        Some(resolver)
                    }
                };
                if let Some(resolver) = unmatched {
                    // The session finished detaching while `on_retiring` ran.
                    self.shared.remove(Some(resolver));
                    return;
                }
                session.finish_release_for_map(None, self.force, self.keep_graphics);
            }
        }

        let active = {
            let mut slot = self.shared().target.lock();
            if self.shared().released.load(Ordering::SeqCst) {
                return Err(released());
            }
            match slot.as_mut() {
                Some(held) if held.claimed => {
                    held.session.reserve_for_map_release(!force, keep_graphics)?;
                    self.shared().close()?;
                    Some(Arc::clone(&held.session))
                }
                _ => {
                    self.shared().close()?;
                    None
                }
            }
        };
        // Notify outside `target` so the hook can inspect `Map` without
        // deadlocking, and before publishing `held.removal` / queuing removal
        // so teardown cannot resolve `reply` before `on_retiring` returns.
        // `FinishRelease` ensures teardown still finishes if `on_retiring`
        // unwinds.
        let retiring_id = active.as_ref().map(|session| session.id.0);
        let _finish =
            FinishRelease { shared: self.shared(), session: active, reply: Some(reply), force, keep_graphics };
        on_retiring(retiring_id);
        Ok(())
    }

    // MARK: - Map

    /// Sets the map's size and scale factor. When a render target is attached,
    /// resizes both the map and the target in lockstep; otherwise updates the
    /// logical map. Fails with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for an
    /// empty size, invalid scale factor or physical size overflow, and with
    /// [`ErrorKind::Unsupported`](mln_style::error::ErrorKind) for a borrowed
    /// texture ring (which [`set_ring`](Self::set_ring) resizes).
    pub fn resize(&self, extent: LogicalExtent, reply: Reply<Applied>) -> Result<(), Error> {
        if let Some((target, reply)) = self.shared().resize_unattached_or_target(extent, reply)? {
            return Self::resize_target(&target, extent, reply);
        }
        Ok(())
    }

    /// Renders a new frame of a continuous map, even when nothing changed.
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) for a
    /// static or tile map, which renders only still images.
    pub fn request_repaint(&self, reply: Reply<Applied>) -> Result<(), Error> {
        if self.shared().mode != MapMode::Continuous {
            return Err(Error::invalid_state("map is not in continuous mode"));
        }
        self.command(reply, mln_engine::Map::request_repaint)
    }

    /// Holds the map's changes back from rendering until the matching
    /// [`end_command_group`](Self::end_command_group), so that they show in
    /// the same frame. Groups nest, and the changes show when the outermost
    /// group ends.
    pub fn begin_command_group(&self, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, |map| {
            map.begin_command_group();
            Ok(())
        })
    }

    /// Ends the group that [`begin_command_group`](Self::begin_command_group)
    /// began. Completes with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind)
    /// when no group is open.
    pub fn end_command_group(&self, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, mln_engine::Map::end_command_group)
    }

    /// Begins a command group that ends when the guard drops, or with
    /// [`CommandGroup::end`].
    pub fn command_group(&self) -> Result<CommandGroup, Error> {
        self.begin_command_group(Reply::ignore())?;
        Ok(CommandGroup { map: Some(self.clone()) })
    }

    /// Selects the events that the map reports.
    pub fn set_event_mask(&self, mask: EventMask, reply: Reply<Applied>) -> Result<(), Error> {
        self.send(
            reply,
            move |entry, _| {
                if entry.mask != mask {
                    entry.mask = mask;
                    entry.published.event_mask.store(mask.bits(), Ordering::SeqCst);
                    entry.map.record_change();
                }
                Ok(())
            },
            |(), entry| entry.applied(),
        )
    }

    // MARK: - Rendering

    /// Attaches a render session, which renders the map into `target`, and
    /// sizes the map to the target. A map has one session at a time. The
    /// session takes frame demands and other work at once, and runs them
    /// once `reply` reports it ready.
    pub fn attach_target(&self, target: RenderTarget, options: AttachOptions, reply: Reply<()>) -> Result<(), Error> {
        crate::render::attach(self, target, options, |_, _| {}, reply)
    }

    /// Attaches a render target as [`attach_target`](Self::attach_target) does,
    /// calling `on_claim` with the attachment ID and the map's claim sequence
    /// before a caller-driven target's driver-work wake may run.
    #[doc(hidden)]
    pub fn attach_target_with(
        &self,
        target: RenderTarget,
        options: AttachOptions,
        on_claim: impl FnOnce(u64, u64),
        reply: Reply<()>,
    ) -> Result<(), Error> {
        crate::render::attach(self, target, options, on_claim, reply)
    }

    /// Renders a still image of a static or tile map, once every resource
    /// that it needs has loaded. The map's attached render target draws it,
    /// and [`read_texture`](Self::read_texture) reads its pixels once `reply`
    /// reports success.
    pub fn request_still_image(&self, reply: Reply<()>) -> Result<(), Error> {
        if self.shared().mode == MapMode::Continuous {
            return Err(Error::invalid_state("the map is not in static or tile mode"));
        }
        self.post(reply, move |core, outbox, id, sequence, resolver| {
            if !core.maps.contains_key(&id) {
                return outbox.resolve(resolver, Err(missing_map()));
            }
            apply_command(
                core,
                id,
                sequence,
                outbox,
                move |entry, outbox| {
                    if entry.pending_still.is_some() {
                        let error = Error::invalid_state("the map is rendering a still image already");
                        return outbox.resolve(resolver, Err(error));
                    }
                    // The group holds back the update that the image needs.
                    if entry.map.command_group_depth() > 0 {
                        let error = Error::invalid_state("a still image can't render while a command group is open");
                        return outbox.resolve(resolver, Err(error));
                    }
                    let refused = entry.map.request_still_image().err().map(|error| Err(still_image_error(error)));
                    entry.pending_still = Some(PendingStill { resolver, refused });
                },
                |_, (), _, _| {},
            );
        })
    }

    /// Whether the map was released or disposed.
    pub(crate) fn is_released(&self) -> bool {
        self.shared().is_released()
    }

    pub(crate) fn core_queue(&self) -> CoreQueue {
        self.shared().runtime.queue()
    }

    pub(crate) fn runtime_thread(&self) -> std::thread::ThreadId {
        self.shared().runtime.thread()
    }

    /// The map's scale factor: device pixels per logical pixel. It is the
    /// pixel ratio of the map's options until [`resize`](Self::resize) sets
    /// another.
    #[must_use]
    pub fn scale_factor(&self) -> f64 {
        f64::from_bits(self.shared().scale_factor.load(Ordering::SeqCst))
    }

    pub(crate) fn tile_cache_enabled(&self) -> bool {
        self.shared().tile_cache_enabled
    }

    /// The renderer factory for targets attached to this map, carrying its
    /// runtime's shared caches, registry, pool, and this map's local-glyph
    /// configuration.
    pub(crate) fn renderer_factory(&self) -> RendererFactory {
        let local_glyphs =
            mln_engine::Map::local_glyphs_for(self.shared().system_fonts, self.shared().local_ideographs);
        self.shared()
            .runtime
            .renderer_factory
            .with_local_glyphs(local_glyphs)
            .with_text_language(self.shared().text_language.clone())
    }

    /// What the map parses its style against, its renderer draws and its
    /// tile workers lay out: its runtime's
    /// [`registry`](crate::Runtime::registry).
    #[must_use]
    pub fn registry(&self) -> &Arc<Registry> {
        self.shared().runtime.renderer_factory.registry()
    }

    /// Claims the map for a core-worker session, runs `commit`, and posts
    /// its build-and-bind task on the runtime's queue in one atomic step.
    pub(crate) fn claim_and_bind_core_session(
        &self,
        shared: Arc<SessionShared>,
        claim_gate: Arc<Mutex<()>>,
        commit: impl FnOnce() -> LogicalExtent,
    ) -> Result<u64, Error> {
        let session = Arc::clone(&shared);
        self.shared().claim_and_post(session, commit, move |map_id, sequence, extent| {
            let mut guard = CoreFinishGuard::new(&shared);
            move |core: &mut RuntimeCore, outbox: &mut Outbox| {
                guard.disarm();
                let id = shared.id;
                drop(claim_gate.lock());
                build_core(core, &shared, outbox);
                bind_core_on_queue(core, map_id, sequence, id, Arc::clone(&shared.awaited_command), extent, outbox);
            }
        })
    }

    /// On `wasm32`, claims the map and binds a core-worker target whose async
    /// WebGPU device is still being requested.
    #[cfg(target_family = "wasm")]
    pub(crate) fn claim_and_bind_core_session_preparing(
        &self,
        shared: Arc<SessionShared>,
        commit: impl FnOnce() -> LogicalExtent,
    ) -> Result<u64, Error> {
        let session = Arc::clone(&shared);
        self.shared().claim_and_post(session, commit, move |map_id, sequence, extent| {
            let mut guard = CoreFinishGuard::new(&shared);
            move |core: &mut RuntimeCore, outbox: &mut Outbox| {
                guard.disarm();
                let id = shared.id;
                core.core_sessions.insert(id, crate::render::CoreSession::Preparing(std::collections::VecDeque::new()));
                bind_core_on_queue(core, map_id, sequence, id, Arc::clone(&shared.awaited_command), extent, outbox);
            }
        })
    }

    /// Claims the map for a caller-driven session, runs `commit`, and posts
    /// the bind command in one atomic step.
    pub(crate) fn claim_and_bind_caller_session(
        &self,
        shared: Arc<SessionShared>,
        queue: SessionQueue,
        commit: impl FnOnce() -> LogicalExtent,
    ) -> Result<u64, Error> {
        let id = shared.id;
        let awaited = Arc::clone(&shared.awaited_command);
        self.shared().claim_and_post(shared, commit, move |map_id, sequence, extent| {
            let reply = SessionReply::new(queue.clone(), |worker, bound, turn| match bound {
                Ok((sequence, reader, events, published)) => {
                    worker.bound_caller(sequence, reader, events, published, turn);
                }
                Err(error) => worker.bind_failed(error, turn),
            });
            move |core: &mut RuntimeCore, outbox: &mut Outbox| {
                if !core.maps.contains_key(&map_id) {
                    return reply.send(Err(missing_map()));
                }
                let link = SessionLink::Caller { id, queue, awaited };
                apply_command(
                    core,
                    map_id,
                    sequence,
                    outbox,
                    move |entry, _| {
                        entry.session = Some(link);
                        let resized = entry.map.resize(extent);
                        (resized, entry.map.update_reader(), entry.map.renderer_events(), Arc::clone(&entry.published))
                    },
                    move |_, (resized, reader, events, published), _, _| {
                        reply.send(resized.map(|()| (sequence, reader, events, published)));
                    },
                );
            }
        })
    }

    // MARK: - Feature state

    pub fn set_feature_state(
        &self,
        selector: &FeatureStateSelector,
        state: FeatureState,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let _ = selector.key(true)?;
        let selector = selector.clone();
        self.command(reply, move |map| {
            let _ = map.set_feature_state(&selector, state)?;
            Ok(())
        })
    }

    /// The state of the feature that `selector` names, empty when it has
    /// none. Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
    /// for a selector without a feature.
    pub fn feature_state(&self, selector: &FeatureStateSelector, reply: Reply<FeatureState>) -> Result<(), Error> {
        let _ = selector.key(true)?;
        let selector = selector.clone();
        self.query(reply, move |map| map.feature_state(&selector))
    }

    /// Removes the state that `selector` selects: one key of a feature, all
    /// of a feature's state, or that of every feature in a source layer.
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
    /// for a state key without a feature.
    pub fn remove_feature_state(&self, selector: &FeatureStateSelector, reply: Reply<Applied>) -> Result<(), Error> {
        let _ = selector.key(false)?;
        let selector = selector.clone();
        self.command(reply, move |map| {
            let _ = map.remove_feature_state(&selector)?;
            Ok(())
        })
    }

    // MARK: - Style

    /// Loads the map's style from `url`.
    pub fn set_style_url(&self, url: impl Into<String>, reply: Reply<Applied>) -> Result<(), Error> {
        let url = url.into();
        if url.is_empty() {
            return Err(Error::invalid_argument("style URL must not be empty"));
        }
        self.load_style(StyleLoad::Url(url), reply)
    }

    /// Loads the map's style from JSON text.
    pub fn set_style_json(&self, json: impl Into<String>, reply: Reply<Applied>) -> Result<(), Error> {
        let json = json.into();
        if json.is_empty() {
            return Err(Error::invalid_argument("style JSON must not be empty"));
        }
        self.load_style(StyleLoad::Json(json), reply)
    }

    fn load_style(&self, load: StyleLoad, reply: Reply<Applied>) -> Result<(), Error> {
        self.post(reply, move |core, outbox, id, sequence, resolver| {
            load_style(core, id, sequence, load, resolver, outbox);
        })
    }

    /// The JSON of the style that the map loaded, without the changes made
    /// since.
    pub fn loaded_style_json(&self, reply: Reply<String>) -> Result<(), Error> {
        self.query(reply, |map| Ok(map.style().json().to_owned()))
    }

    /// The URL of the map's style, or `None` for a style loaded from JSON.
    pub fn style_url(&self, reply: Reply<Option<String>>) -> Result<(), Error> {
        self.query(reply, |map| Ok(map.style_url().filter(|url| !url.is_empty()).map(str::to_owned)))
    }

    /// Adds a source to the style from its JSON. See
    /// `mln_engine::map::Map::add_source_json` for the errors.
    pub fn add_style_source_json(
        &self,
        source_id: impl Into<String>,
        json: impl Into<String>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let (source_id, json) = (source_id.into(), json.into());
        self.command(reply, move |map| map.add_style_source_json(&source_id, &json))
    }

    /// Removes a source from the style.
    pub fn remove_style_source(&self, source_id: impl Into<String>, reply: Reply<Applied>) -> Result<(), Error> {
        let source_id = source_id.into();
        self.command(reply, move |map| map.remove_style_source(&source_id))
    }

    /// Adds a layer to the style from its JSON, below `before_layer_id` or
    /// above every layer.
    pub fn add_style_layer_json(
        &self,
        json: impl Into<String>,
        before_layer_id: Option<String>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let json = json.into();
        self.command(reply, move |map| map.add_style_layer_json(&json, before_layer_id.as_deref()))
    }

    /// Adds `layer` to the style, below `before_layer_id` or above every
    /// layer.
    pub fn add_style_layer(
        &self,
        layer: mln_style::layer::Layer,
        before_layer_id: Option<String>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.command(reply, move |map| map.add_style_layer(layer, before_layer_id.as_deref()))
    }

    /// Removes a layer from the style.
    pub fn remove_style_layer(&self, layer_id: impl Into<String>, reply: Reply<Applied>) -> Result<(), Error> {
        let layer_id = layer_id.into();
        self.command(reply, move |map| map.remove_style_layer(&layer_id))
    }

    /// A layer of the style as JSON, or `None` when the style has no such
    /// layer.
    pub fn style_layer_json(&self, layer_id: impl Into<String>, reply: Reply<Option<String>>) -> Result<(), Error> {
        let layer_id = layer_id.into();
        self.query(reply, move |map| Ok(map.style().layer_json(&layer_id)))
    }

    /// Sets a property of a layer to a JSON value.
    pub fn set_style_layer_property(
        &self,
        layer_id: impl Into<String>,
        name: impl Into<String>,
        json: impl Into<String>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let (layer_id, name, json) = (layer_id.into(), name.into(), json.into());
        self.command(reply, move |map| map.set_style_layer_property(&layer_id, &name, &json))
    }

    /// A property of a layer as JSON, or `None` when the layer doesn't set it.
    pub fn style_layer_property(
        &self,
        layer_id: impl Into<String>,
        name: impl Into<String>,
        reply: Reply<Option<String>>,
    ) -> Result<(), Error> {
        let (layer_id, name) = (layer_id.into(), name.into());
        self.query(reply, move |map| map.style().layer_property_json(&layer_id, &name))
    }

    /// Sets a root property of the style to a JSON value, without reloading.
    pub fn set_style_root_property(
        &self,
        name: impl Into<String>,
        json: impl Into<String>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let (name, json) = (name.into(), json.into());
        self.command(reply, move |map| map.set_style_root_property(&name, &json))
    }

    /// A root property of the style as JSON, or `None` when neither the
    /// style nor the map sets it.
    pub fn style_root_property(&self, name: impl Into<String>, reply: Reply<Option<String>>) -> Result<(), Error> {
        let name = name.into();
        self.query(reply, move |map| map.style_root_property(&name))
    }

    // MARK: - Camera

    /// A failed camera command ends its transition as cancelled.
    fn camera_command(
        &self,
        reply: Reply<Applied>,
        end: Option<Reply<TransitionEnd>>,
        apply: impl FnOnce(&mut mln_engine::Map) -> Result<CameraCommandId, Error> + Send + 'static,
    ) -> Result<(), Error> {
        self.shared().post_checked(move |id, sequence| {
            let resolver = reply.into_resolver();
            let end = end.map(Reply::into_resolver);
            move |core: &mut RuntimeCore, outbox: &mut Outbox| {
                run_command(
                    core,
                    id,
                    sequence,
                    move |entry, outbox| match (apply(&mut entry.map), end) {
                        (Ok(command), Some(end)) => {
                            entry.camera_commands.insert(command, end);
                            Ok(())
                        }
                        (Ok(_), None) => Ok(()),
                        (Err(error), end) => {
                            if let Some(end) = end {
                                let generation = entry.map.generation();
                                let cancelled = TransitionEnd {
                                    outcome: TransitionOutcome::Cancelled,
                                    generation,
                                    ..Default::default()
                                };
                                outbox.resolve(end, Ok(cancelled));
                            }
                            Err(error)
                        }
                    },
                    |(), entry| entry.applied(),
                    resolver,
                    outbox,
                );
            }
        })
    }

    /// Moves the camera to absolute values, by a jump, an ease or a flight.
    pub fn update_camera(&self, update: CameraUpdate, reply: Reply<Applied>) -> Result<(), Error> {
        self.camera_command(reply, None, move |map| Ok(map.update_camera(&update)))
    }

    /// Moves the camera as [`update_camera`](Self::update_camera) does, and
    /// calls `on_end` with how the change ended on the runtime's thread.
    pub fn update_camera_then(
        &self,
        update: CameraUpdate,
        on_end: impl FnOnce(Result<TransitionEnd, Error>) + Send + 'static,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.camera_command(reply, Some(Reply::callback(on_end)), move |map| Ok(map.update_camera(&update)))
    }

    /// Moves the camera relative to where it is, as a gesture does.
    pub fn apply_camera_delta(&self, delta: CameraDelta, reply: Reply<Applied>) -> Result<(), Error> {
        self.camera_command(reply, None, move |map| {
            map.apply_camera_delta(&delta).map_err(|error| Error::invalid_argument(error.to_string()))
        })
    }

    /// Applies `delta` as [`apply_camera_delta`](Self::apply_camera_delta)
    /// does, and calls `on_end` with how the change ended.
    pub fn apply_camera_delta_then(
        &self,
        delta: CameraDelta,
        on_end: impl FnOnce(Result<TransitionEnd, Error>) + Send + 'static,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.camera_command(reply, Some(Reply::callback(on_end)), move |map| {
            map.apply_camera_delta(&delta).map_err(|error| Error::invalid_argument(error.to_string()))
        })
    }

    /// Applies a gesture delta after filtering continuous axes through
    /// `detents` (`[zoom, bearing, pitch]`) against the map's live pose in
    /// command order.
    pub(crate) fn apply_gesture_delta(
        &self,
        delta: CameraDelta,
        detents: [Option<mln_engine::gestures::Detent>; 3],
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.camera_command(reply, None, move |map| map.apply_gesture_delta(&delta, detents))
    }

    /// The camera that fits `area` in the map's view, after the commands
    /// sent before.
    pub fn camera_for(
        &self,
        area: CameraFitArea,
        options: CameraFitOptions,
        reply: Reply<CameraOptions>,
    ) -> Result<(), Error> {
        self.query(reply, move |map| map.camera_for(&area, &options))
    }

    /// Moves the camera to the one that [`camera_for`](Self::camera_for)
    /// finds once the commands sent before have run.
    pub fn fit_camera(
        &self,
        area: CameraFitArea,
        update: &CameraFitUpdate,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let update = *update;
        self.camera_command(reply, None, move |map| map.fit_camera(&area, &update))
    }

    /// Fits the camera as [`fit_camera`](Self::fit_camera) does, and calls
    /// `on_end` with how the change ended.
    pub fn fit_camera_then(
        &self,
        area: CameraFitArea,
        update: &CameraFitUpdate,
        on_end: impl FnOnce(Result<TransitionEnd, Error>) + Send + 'static,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let update = *update;
        self.camera_command(reply, Some(Reply::callback(on_end)), move |map| map.fit_camera(&area, &update))
    }

    /// Stops every camera animation.
    pub fn cancel_camera_transitions(&self, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, |map| {
            map.cancel_transitions();
            Ok(())
        })
    }

    /// Stops the camera animations whose transition ID is `transition_id`.
    pub fn cancel_camera_transitions_with_id(&self, transition_id: u64, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, move |map| {
            map.cancel_transitions_with_id(transition_id);
            Ok(())
        })
    }

    /// The camera after the commands sent before.
    pub fn camera(&self, reply: Reply<CameraQuery>) -> Result<(), Error> {
        self.send(
            reply,
            |_, _| Ok(()),
            |(), entry| CameraQuery { generation: entry.map.generation(), camera: entry.map.camera() },
        )
    }

    /// The area that `camera` would show, with the fields that `camera`
    /// leaves out from the map's camera.
    pub fn lat_lng_bounds_for_camera(&self, camera: CameraOptions, reply: Reply<LatLngBounds>) -> Result<(), Error> {
        self.query(reply, move |map| map.lat_lng_bounds_for_camera_unwrapped(&camera))
    }

    /// Sets the limits on the camera.
    pub fn set_bounds(&self, bounds: &BoundOptions, reply: Reply<Applied>) -> Result<(), Error> {
        let bounds = *bounds;
        self.command(reply, move |map| map.set_bounds(&bounds))
    }

    /// Sets the camera's position and orientation in three dimensions.
    pub fn set_free_camera_options(&self, camera: FreeCameraOptions, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, move |map| {
            map.set_free_camera_options(&camera);
            Ok(())
        })
    }

    /// Sets how the map orients and constrains its view.
    pub fn set_viewport_options(&self, options: ViewportOptions, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, move |map| {
            map.set_viewport_options(&options);
            Ok(())
        })
    }

    /// Sets how the map picks the tiles to load.
    pub fn set_tile_options(&self, options: TileOptions, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, move |map| {
            map.set_tile_options(&options);
            Ok(())
        })
    }

    /// Changes the settings that `settings` sets, in one command.
    pub fn set_settings(&self, settings: &MapSettings, reply: Reply<Applied>) -> Result<(), Error> {
        let settings = *settings;
        self.send(
            reply,
            move |entry, _| {
                entry.map.apply_settings(&settings.map)?;
                if let Some(mask) = settings.event_mask
                    && entry.mask != mask
                {
                    entry.mask = mask;
                    entry.published.event_mask.store(mask.bits(), Ordering::SeqCst);
                    entry.map.record_change();
                }
                Ok(())
            },
            |(), entry| entry.applied(),
        )
    }
}

/// The settings that [`Map::set_settings`] changes. Each `None`, and each
/// member of the options that is `None`, keeps the map's current setting.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MapSettings {
    pub map: mln_engine::map::MapSettings,
    /// The events that the map reports.
    pub event_mask: Option<EventMask>,
}

/// A command group of a map that ends when it drops.
#[must_use = "the group ends when it drops"]
pub struct CommandGroup {
    map: Option<Map>,
}

impl CommandGroup {
    /// Ends the group, as [`Map::end_command_group`] does.
    pub fn end(mut self, reply: Reply<Applied>) -> Result<(), Error> {
        match self.map.take() {
            Some(map) => map.end_command_group(reply),
            None => Err(Error::invalid_state("the group ended already")),
        }
    }
}

impl Drop for CommandGroup {
    fn drop(&mut self) {
        if let Some(map) = self.map.take() {
            let _ = map.end_command_group(Reply::ignore());
        }
    }
}
