// The map owns its style versions, its transform and its style loader. An
// edit reacts in the call that makes it; the loader and the renderer report
// through queues that the map drains in `process_events`.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use geo_types::Geometry;
use mln_style::conversion::Convertible;
use mln_style::error::Error;
use mln_style::geo::{LatLng, LatLngBounds, WrapMode};
use mln_style::geometry::for_each_point;
use mln_style::hash::HashMap;
use mln_style::image::StyleImage;
use mln_style::size::Size;
use mln_style::source::convert_source;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::time::Instant;
use mln_style::types::ProjectionDefinition;
use mln_style::{Edit, HostTransitionSettings, Layer, MapProjection, Source, Style, StyleLoadError, StyleRegistry};
use parking_lot::Mutex;

use crate::camera::transform::{CameraCommandId, CommandEnd, FrameClock, TerrainGround, Transform, TransformEvent};
use crate::camera::{
    BoundOptions, Camera, CameraDelta, CameraError, CameraFitArea, CameraFitOptions, CameraFitUpdate, CameraLimits,
    CameraOptions, CameraUpdate, Elevation, LogicalExtent, TileOptions, TransformState, ViewConverter, ViewProjection,
    Viewport, ViewportOptions, fit,
};
use crate::context::Context;
use crate::exec::event_queue::{EventQueue, Waker};
use crate::exec::pool::Pool;
use crate::geo::{EdgeInsets, ScreenCoordinate};
use crate::gestures::PendingEnd;
use crate::map::events::{MapEvent, RenderFrameStatus};
use crate::map::feature_state::FeatureStateStore;
use crate::map::options::{MapOptions, UnusedStyleImagePolicy};
use crate::map::snapshot::{CameraBounds, FreeCamera, MapSnapshot, TileSettings};
use crate::map::style_loader::{LoadEvent, StyleLoader};
use crate::map::target::AttachedTarget;
use crate::map::{FeatureState, FeatureStateSelector, MapMode, TerrainOptions};
use crate::render::events::Repaint;
use crate::render::update_parameters::HostExpressionEpochs;
use crate::storage::FileSource;
#[cfg(not(target_family = "wasm"))]
use crate::storage::{Loader, ResourceOptions};
use crate::target::SurfaceOverlay;
use crate::text::glyph::{FontFace, FontFaces};
use crate::{
    Registry, RendererEvent, RendererEvents, RenderingStats, StillImageId, UpdateId, UpdateParameters, UpdateReader,
    UpdateSlot, log_target,
};

/// How many times the terrain may move the camera while a still image
/// waits, before the map stops following it for that image: a camera whose
/// ground changes with each move would otherwise never settle.
pub(crate) const MAX_GROUND_MOVES_PER_STILL: u32 = 8;

/// The camera options of `style`'s default camera, which the map jumps to
/// once the style loads, unless a camera command came first.
#[must_use]
pub fn style_camera(style: &Style) -> CameraOptions {
    let camera = style.default_camera();
    CameraOptions {
        center: camera.center,
        center_altitude: camera.center_altitude,
        zoom: camera.zoom,
        bearing: camera.bearing,
        pitch: camera.pitch,
        roll: camera.roll,
        ..CameraOptions::default()
    }
}

/// How long a continuous map waits to draw again after the first of a run
/// of frames that failed on the GPU, in case the failure passes.
const RETRY_DELAY: Duration = Duration::from_millis(200);

/// Where a still image that [`Map::render_still`] asked for stands.
#[derive(Debug, PartialEq)]
enum StillImage {
    None,
    /// Waits for a complete frame.
    Pending,
    /// Ended, until [`Map::take_still_image`] takes it.
    Ended(Result<(), Error>),
}

/// A single-owner map: its style, camera, feature state, updates, and an
/// optional attached GPU render target on one thread.
///
/// Created from a shared [`Context`] via [`Context::create_map`] (or
/// standalone via [`Map::new`] / [`Map::with_file_source`] for headless style
/// and camera work). Call [`set_target`](Self::set_target) to attach a GPU
/// target and draw frames directly with [`render`](Self::render) or
/// [`render_still`](Self::render_still); renderer events drain synchronously
/// into the map without an actor thread.
pub struct Map {
    // Drop order: tear down GPU target/renderer first, then style/requests,
    // then shared context.
    pub(super) attached: Option<AttachedTarget>,
    pub(super) overlay: Option<SurfaceOverlay>,

    updates: UpdateSlot,
    transform: Transform,

    mode: MapMode,
    scale_factor: f64,
    cross_source_collisions: bool,
    fade_duration: Option<Duration>,
    /// Whether the map went idle once: until it does, nothing fades.
    idled: bool,
    unused_style_image_policy: UnusedStyleImagePolicy,
    /// How the map draws its terrain.
    terrain: TerrainOptions,
    /// The ground of the terrain as the renderer last drew it, while
    /// terrain draws. Each update carries it, and the renderer completes a
    /// frame only of an update that carries its newest ground.
    elevation: Option<Arc<dyn Elevation>>,
    /// The terrain's moves of the camera while the still image waits.
    ground_moves: u32,

    /// The current version of the style.
    style: Arc<Style>,
    /// The faces that the map draws the style's text with: its
    /// `font-faces`, then the fallback faces in effect when it parsed.
    font_faces: Option<Arc<FontFaces>>,
    /// Loads the style's document, its sprites and its sources'
    /// descriptions.
    loader: StyleLoader,
    /// The state of the sources' features, which each update carries.
    feature_state: FeatureStateStore,
    /// Monotonic invalidation counters for `Dependency::HOST` expression
    /// functions, preserved across style reloads.
    host_expression_epochs: Arc<HostExpressionEpochs>,

    camera_mutated: bool,
    /// How the map picks the tiles to load, as its snapshot reports it.
    tile: TileSettings,
    loading: bool,
    renderer_fully_loaded: bool,
    /// When the last frame said the map changes next on its own, until an
    /// update goes out.
    repaint_at: Option<Instant>,
    /// Whether the last frame of a continuous map failed on the GPU.
    render_failing: bool,
    /// A still image that [`Map::request_still_image`] asked for, until it ends.
    still_image: StillImage,
    /// The last still image request, so the renderer can tell a new one.
    still_image_id: Option<StillImageId>,
    /// The `update_id` of the last update the map made.
    update_id: UpdateId,

    /// Grows with each change to the map's state.
    generation: u64,

    renderer_events: RendererEvents,
    /// What the map reports to its owner.
    events: EventQueue<MapEvent>,
    /// The ends of the camera commands, for its owner.
    command_ends: Vec<CommandEnd>,

    pub(super) tiles_dirty: Arc<AtomicBool>,
    pub(super) waker_slot: Arc<Mutex<Option<Waker>>>,
    pub(super) pending_gesture_ends: HashMap<CameraCommandId, PendingEnd>,
    pub(super) target_generation: u64,
    pub(super) system_fonts: bool,
    pub(super) local_ideographs: bool,
    pub(super) text_language: Option<Arc<str>>,
    pub(super) tile_cache_enabled: bool,

    /// Declared after `style`, so the style and its requests go first.
    file_source: Option<Arc<dyn FileSource>>,
    /// What the style parses against and its sources load through.
    registry: Arc<Registry>,
    /// Where the map's background work runs.
    pool: Pool,
    /// Shared [`Context`] when created via [`Context::create_map`].
    pub(super) context: Option<Context>,
}

impl std::fmt::Debug for Map {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Map")
            .field("has_target", &self.attached.is_some())
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        self.set_waker(None);
        self.close_camera();
        self.resolve_gesture_ends();
        if let Some(attached) = self.attached.take() {
            if attached.session.device_lost().is_some() {
                attached.session.abandon(false);
            } else {
                drop(attached.session.tear_down());
            }
        }
    }
}

impl Map {
    pub(crate) fn with_context(context: Context, options: &MapOptions) -> Result<Map, Error> {
        let size = options.size;
        if size.is_empty() {
            return Err(Error::invalid_argument("the map's size must not be empty"));
        }
        crate::map::validate_scale_factor(options.scale_factor)?;
        #[cfg(feature = "system-fonts")]
        if options.system_fonts {
            crate::text::system_fonts::prefetch();
        }
        let file_source = context.file_source();
        let registry = Arc::clone(context.registry());
        let pool = context.pool().clone();
        let mut map = Self::build(file_source, options, registry, &pool, Some(context))?;
        if let Some(json) = &options.fallback_font_faces {
            map.set_fallback_font_faces(json)?;
        } else if options.system_fonts {
            #[cfg(feature = "system-fonts")]
            map.set_fallback_font_face_list(crate::text::system_fonts::font_face().into_iter().collect());
        }
        Ok(map)
    }

    /// A map with a [`Loader`] of its own for the default
    /// `ResourceOptions`, whose style parses against and whose sources load
    /// through `registry`, and whose background work runs on `pool`.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for an empty `map_options.size`.
    #[cfg(not(target_family = "wasm"))]
    pub fn new(map_options: MapOptions, registry: Arc<Registry>, pool: &Pool) -> Result<Map, Error> {
        Self::with_resource_options(map_options, &ResourceOptions::default(), registry, pool)
    }

    /// A map with a [`Loader`] of its own for `resource_options`, as
    /// [`Map::new`].
    #[cfg(not(target_family = "wasm"))]
    pub fn with_resource_options(
        map_options: MapOptions,
        resource_options: &ResourceOptions,
        registry: Arc<Registry>,
        pool: &Pool,
    ) -> Result<Map, Error> {
        let loader: Arc<dyn FileSource> = Arc::new(Loader::new(resource_options, pool));
        Self::with_file_source(loader, map_options, registry, pool)
    }

    /// A map whose resources come from `file_source`, whose style parses
    /// against and whose sources load through `registry`, on `pool`.
    ///
    /// The renderer that draws the map must be given a registry filled by
    /// the same calls as `registry`: it finds a layer's type by name, and
    /// draws no layer whose type it lacks.
    #[expect(clippy::needless_pass_by_value, reason = "matches MapOptions ownership convention for map constructors")]
    pub fn with_file_source(
        file_source: Arc<dyn FileSource>,
        map_options: MapOptions,
        registry: Arc<Registry>,
        pool: &Pool,
    ) -> Result<Map, Error> {
        Self::build(file_source, &map_options, registry, pool, None)
    }

    fn build(
        file_source: Arc<dyn FileSource>,
        map_options: &MapOptions,
        registry: Arc<Registry>,
        pool: &Pool,
        context: Option<Context>,
    ) -> Result<Map, Error> {
        let events = EventQueue::new();
        let renderer_events = RendererEvents::new();
        let scale_factor = map_options.scale_factor;
        let pixel_ratio = crate::map::validate_scale_factor(scale_factor)?;
        let style = Arc::new(Style::new(Arc::clone(registry.style())));
        let loader = StyleLoader::new(Some(Arc::clone(&file_source)), pool, pixel_ratio);
        let mut transform = Transform::new(map_options.constrain_mode);
        transform.set_north_orientation(map_options.north_orientation);
        transform.set_center_clamped_to_ground(map_options.center_clamped_to_ground);
        let mut map = Map {
            attached: None,
            overlay: None,
            updates: UpdateSlot::new(),
            transform,
            mode: map_options.map_mode,
            scale_factor,
            cross_source_collisions: map_options.cross_source_collisions,
            fade_duration: map_options.fade_duration,
            idled: false,
            unused_style_image_policy: map_options.unused_style_image_policy,
            terrain: map_options.terrain,
            elevation: None,
            ground_moves: 0,
            style,
            font_faces: None,
            loader,
            feature_state: FeatureStateStore::default(),
            host_expression_epochs: Arc::default(),
            camera_mutated: false,
            tile: TileSettings {
                prefetch_zoom_delta: mln_style::constants::DEFAULT_PREFETCH_ZOOM_DELTA,
                lod_zoom_tolerance: crate::tile_store::DEFAULT_ZOOM_TOLERANCE,
                lod_zoom_shift: 0.0,
            },
            loading: false,
            renderer_fully_loaded: false,
            repaint_at: None,
            render_failing: false,
            still_image: StillImage::None,
            still_image_id: None,
            update_id: UpdateId::default(),
            generation: 1,
            renderer_events,
            events,
            command_ends: Vec::new(),
            tiles_dirty: Arc::new(AtomicBool::new(false)),
            waker_slot: Arc::new(Mutex::new(None)),
            pending_gesture_ends: HashMap::default(),
            target_generation: 0,
            system_fonts: map_options.system_fonts,
            local_ideographs: map_options.local_ideographs,
            text_language: map_options.text_language.as_deref().map(Arc::from),
            tile_cache_enabled: map_options.tile_cache_enabled,
            file_source: Some(file_source),
            registry,
            pool: pool.clone(),
            context,
        };
        map.share_projection_with_transform();
        map.transform.resize(map_options.size)?;
        Ok(map)
    }

    /// The shared [`Context`] this map was created from, if any.
    #[must_use]
    pub fn context(&self) -> Option<&Context> {
        self.context.as_ref()
    }

    /// Where the map's background work runs.
    #[must_use]
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// What the map's style parses against and its sources load through.
    #[must_use]
    pub fn registry(&self) -> &Arc<Registry> {
        &self.registry
    }

    /// Invalidates host-dependent (`Dependency::HOST`) expression functions so
    /// the renderer re-evaluates affected layers and re-lays out affected
    /// sources. Pass `None` (or an empty slice) to invalidate all
    /// host-dependent functions, or specific function names to invalidate only
    /// layers and sources that reference them.
    pub fn invalidate_expression_functions(&mut self, names: Option<&[&str]>) {
        let epochs = Arc::make_mut(&mut self.host_expression_epochs);
        match names {
            None | Some(&[]) => {
                epochs.all = epochs.all.wrapping_add(1);
            }
            Some(names) => {
                for &name in names {
                    let entry = epochs.by_name.entry(name.to_owned()).or_insert(0);
                    *entry = entry.wrapping_add(1);
                }
            }
        }
        self.on_update();
    }

    // MARK: - Renderer

    /// A reader of the updates that the map publishes for its renderer.
    #[must_use]
    pub fn update_reader(&self) -> UpdateReader {
        self.updates.reader()
    }

    /// The queue that the map's renderer reports its events to.
    #[must_use]
    pub fn renderer_events(&self) -> RendererEvents {
        self.renderer_events.clone()
    }

    /// Holds the map's updates back from its renderer until the matching
    /// [`end_command_group`](Self::end_command_group), so the changes in
    /// between show in the same frame. Groups nest, and the changes show
    /// when the outermost group ends.
    pub fn begin_command_group(&mut self) {
        self.updates.begin_group();
    }

    /// Ends the group that [`begin_command_group`](Self::begin_command_group)
    /// began. Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind)
    /// when no group is open.
    pub fn end_command_group(&mut self) -> Result<(), Error> {
        self.updates.end_group()
    }

    /// How many command groups are open.
    #[must_use]
    pub fn command_group_depth(&self) -> u32 {
        self.updates.group_depth()
    }

    /// Holds the map's updates back from its renderer, as a command group
    /// does, until [`release_updates`](Self::release_updates). The hold is
    /// apart from the groups: it doesn't nest, and
    /// [`command_group_depth`](Self::command_group_depth) doesn't count it.
    pub fn hold_updates(&mut self) {
        self.updates.hold();
    }

    /// Ends the hold that [`hold_updates`](Self::hold_updates) began. The
    /// changes show unless a command group still holds them.
    pub fn release_updates(&mut self) {
        self.updates.release();
    }

    // MARK: - Events

    /// Sets the waker notified (from any thread) whenever background style
    /// loading, tile layout, glyph loading, or an attached renderer produces
    /// work for [`process_events`](Self::process_events),
    /// [`drain_events`](Self::drain_events), or [`render`](Self::render).
    ///
    /// Events emitted synchronously by the map's own methods do not fire this
    /// waker.
    pub fn set_waker(&mut self, waker: Option<Waker>) {
        *self.waker_slot.lock() = waker.clone();
        self.loader.set_waker(waker.clone());
        self.renderer_events.set_waker(waker);
        self.events.set_waker(None);
    }

    /// Whether background style loading, tile/glyph work, or renderer events
    /// are waiting for [`process_events`](Self::process_events).
    #[must_use]
    pub fn has_reports(&self) -> bool {
        self.tiles_dirty.load(Ordering::Acquire) || self.loader.has_replies() || !self.renderer_events.is_empty()
    }

    /// Alias of [`set_waker`](Self::set_waker) for owners that drain map
    /// events after each local call and only want background reports to wake.
    pub fn set_reports_waker(&mut self, waker: Option<Waker>) {
        self.set_waker(waker);
    }

    /// Whether the map has background work, a running animation, a due
    /// scheduled repaint, or an unrendered update or target change.
    #[must_use]
    pub fn has_pending_update(&self) -> bool {
        if self.has_reports() {
            return true;
        }
        if self.mode == MapMode::Continuous {
            if self.is_animating() {
                return true;
            }
            if let Some(at) = self.repaint_at {
                let now = self.frame_clock().held().unwrap_or_else(Instant::now);
                if now >= at {
                    return true;
                }
            }
        }
        let latest = self.update_generation();
        self.attached.as_ref().map_or(latest > 0, |attached| attached.session.has_unrendered_change(latest))
    }

    /// Receives any finished tile/glyph replies into the attached renderer,
    /// drains renderer events synchronously into the map, and handles style
    /// loader replies. The map's reactions run here, and its [`MapEvent`]s
    /// wait for [`drain_events`](Self::drain_events).
    pub fn process_events(&mut self) {
        self.receive_tiles_and_drain();
        self.process_reports();
        self.resolve_gesture_ends();
    }

    pub(super) fn process_reports(&mut self) {
        loop {
            let replies = self.loader.take_replies();
            let renderer_events = self.renderer_events.take();
            if replies.is_empty() && renderer_events.is_empty() {
                break;
            }
            for reply in replies {
                let events = self.loader.on_reply(&self.registry, &self.style, reply);
                self.handle_load_events(events);
            }
            for event in renderer_events {
                self.handle_renderer_event(event);
            }
        }
    }

    /// Handles what the style and the renderer reported, as
    /// [`process_events`](Self::process_events) does, and takes the map's
    /// events, oldest first.
    pub fn drain_events(&mut self) -> Vec<MapEvent> {
        self.process_events();
        self.forward_camera_events();
        self.resolve_gesture_ends();
        self.events.take()
    }

    pub(super) fn resolve_gesture_ends(&mut self) {
        if self.pending_gesture_ends.is_empty() {
            return;
        }
        let generation = self.generation;
        self.forward_camera_events();
        self.command_ends.retain(|end| {
            if let Some(pending) = self.pending_gesture_ends.remove(&end.command) {
                pending.set(crate::camera::TransitionEnd { generation, ..end.end });
                false
            } else {
                true
            }
        });
    }

    fn emit(&mut self, event: MapEvent) {
        self.forward_camera_events();
        self.events.push(event);
    }

    /// Moves what the transform reported to the map's events, after the
    /// events before it, and to its command ends.
    fn forward_camera_events(&mut self) {
        for event in self.transform.drain_events() {
            match event {
                TransformEvent::CameraWillChange(change) => self.events.push(MapEvent::CameraWillChange(change)),
                TransformEvent::CameraIsChanging => self.events.push(MapEvent::CameraIsChanging),
                TransformEvent::CameraDidChange(change) => self.events.push(MapEvent::CameraDidChange(change)),
                TransformEvent::CommandEnded(end) => self.command_ends.push(end),
            }
        }
    }

    /// Drains the ends of the camera commands that ended since the last
    /// call, oldest first: each command's end comes once, unless the map
    /// drops while the command runs (see [`close_camera`](Self::close_camera)).
    /// They come with the camera events of the same calls, which
    /// [`drain_events`](Self::drain_events) takes. The map keeps its buffer
    /// for the ends that come next.
    pub fn drain_command_ends(&mut self) -> std::vec::Drain<'_, CommandEnd> {
        self.forward_camera_events();
        self.command_ends.drain(..)
    }

    /// Does what the loader's events ask, in their order.
    fn handle_load_events(&mut self, events: Vec<LoadEvent>) {
        for event in events {
            match event {
                LoadEvent::Loading => {
                    self.changed();
                    self.loading = true;
                    self.renderer_fully_loaded = false;
                    self.emit(MapEvent::LoadingStarted);
                }
                LoadEvent::Parsed(mut style, font_faces) => {
                    // The host's transition settings are the map's, so a
                    // style that loads keeps them.
                    let host_transition = self.style.host_transition_settings();
                    if style.host_transition_settings() != host_transition {
                        let _ = Arc::make_mut(&mut style).apply(Edit::SetHostTransitionSettings(host_transition));
                    }
                    self.retain_tile_sources(&mut style);
                    self.style = style;
                    self.font_faces = font_faces;
                    self.watch_sources();
                    // A style that loads takes every source's feature state
                    // with it.
                    self.feature_state.clear();
                    self.share_projection_with_transform();
                    self.on_update();
                }
                LoadEvent::Loaded => {
                    self.changed();
                    if !self.camera_mutated {
                        let camera = style_camera(&self.style);
                        self.jump_to(&camera);
                    }
                    self.emit(MapEvent::StyleLoaded);
                }
                LoadEvent::Failed(error) => self.emit(MapEvent::LoadingFailed(error)),
                LoadEvent::ResourceError(error) => self.on_resource_error(error),
                LoadEvent::SpriteRequested(sprite) => self.emit(MapEvent::SpriteRequested(sprite)),
                LoadEvent::SpriteImages(sprite, images) => {
                    // The update this publishes is for *-pattern properties.
                    let _ = self.apply_loaded(Edit::AddImages(images));
                    self.emit(MapEvent::SpriteLoaded(sprite));
                }
                LoadEvent::SpriteFailed(sprite, error) => {
                    // Unblocks the tiles that wait for the sprite.
                    self.on_update();
                    self.emit(MapEvent::SpriteError(sprite, error));
                }
                LoadEvent::SourceDescribed { load, result: Err(error) } => {
                    tracing::error!(target: log_target::STYLE, source_id = %load.id, error = %error, "Failed to load a source");
                    self.on_resource_error(error);
                }
                LoadEvent::SourceDescribed { load, result: Ok(description) } => {
                    let previous = self.style.source(&load.id).cloned();
                    let edit = Edit::SetSourceDescription {
                        id: load.id.to_string(),
                        instance: load.instance,
                        load: load.load,
                        description,
                    };
                    if !self.apply_loaded_changes(edit) {
                        // The source is loaded now, which the update says.
                        self.on_update();
                    }
                    if let (Some(previous), Some(source)) = (previous, self.style.source(&load.id))
                        && self
                            .registry
                            .source_type(source.info().name)
                            .is_some_and(|source_type| source_type.metadata_changed(&previous, source))
                    {
                        self.emit(MapEvent::SourceChanged { source_id: load.id.to_string() });
                        self.on_update();
                    }
                }
            }
        }
    }

    /// Loads the descriptions of the sources whose loads the loader hasn't
    /// seen, and gives the style the ones their types know without a fetch,
    /// before the version is published.
    fn watch_sources(&mut self) {
        let edits = self.loader.watch_sources(&self.registry, &self.style);
        if edits.is_empty() {
            return;
        }
        let style = Arc::make_mut(&mut self.style);
        for edit in edits {
            // A description that the loader found for the version can't fail.
            let _ = style.apply(edit);
        }
    }

    #[doc(hidden)]
    pub fn handle_renderer_event(&mut self, event: RendererEvent) {
        let continuous = self.mode == MapMode::Continuous;
        match event {
            RendererEvent::Invalidate => self.on_update(),
            RendererEvent::ResourceError(error) => self.on_resource_error(error),
            RendererEvent::RenderFrameStarted => {
                if continuous {
                    self.emit(MapEvent::RenderFrameStarted);
                }
            }
            RendererEvent::RenderFrameFinished {
                mode,
                repaint,
                placement_changed,
                still_image,
                update_id,
                stats,
                error,
            } => {
                self.repaint_at = match repaint {
                    Repaint::At(at) if continuous => Some(at),
                    Repaint::Idle | Repaint::Now | Repaint::At(_) => None,
                };
                match error {
                    Some(error) => self.on_render_failure(*error, still_image),
                    None => self.render_failing = false,
                }
                self.on_render_frame_finished(
                    mode,
                    repaint == Repaint::Now,
                    placement_changed,
                    still_image,
                    update_id,
                    stats,
                );
            }
            // The renderer completes a frame only of an update that carries
            // its newest ground, so the map answers new ground with one,
            // whether or not the camera moves onto it (`follow_terrain`).
            // The renderer tells it again of ground that an update in flight
            // already carries.
            RendererEvent::TerrainElevation(elevation) => {
                if let Some(told) = &elevation
                    && told.world() != *self.transform.view().world()
                {
                    return;
                }
                let held = match (&self.elevation, &elevation) {
                    (Some(held), Some(told)) => Arc::ptr_eq(held, told),
                    (held, told) => held.is_none() && told.is_none(),
                };
                if !held {
                    self.elevation = elevation;
                    self.on_update();
                }
            }
            RendererEvent::RenderMapStarted => {
                if continuous {
                    self.emit(MapEvent::RenderMapStarted);
                }
            }
            RendererEvent::RenderMapFinished => {
                if continuous && self.loading {
                    self.emit(MapEvent::RenderMapFinished(crate::RenderMode::Full));
                    self.loading = false;
                    self.emit(MapEvent::LoadingFinished);
                }
            }
            RendererEvent::StyleImageMissing(id) => {
                if self.style.image(&id).is_none() {
                    self.emit(MapEvent::StyleImageMissing { id });
                }
                self.on_update();
            }
            RendererEvent::UnusedStyleImages(ids) => {
                if self.unused_style_image_policy == UnusedStyleImagePolicy::Remove {
                    for id in ids {
                        if self.style.image(&id).is_some_and(|image| !image.keep_unused) {
                            let _ = self.apply_loaded(Edit::RemoveImage(id));
                        }
                    }
                }
            }
            RendererEvent::GlyphsRequested { font_stack, range } => {
                self.emit(MapEvent::GlyphsRequested { font_stack, range });
            }
            RendererEvent::GlyphsLoaded { font_stack, range } => {
                self.emit(MapEvent::GlyphsLoaded { font_stack, range });
            }
            RendererEvent::GlyphsError { font_stack, range, error } => {
                self.emit(MapEvent::GlyphsError { font_stack, range, error });
            }
            RendererEvent::TileAction { op, id, source_id } => self.emit(MapEvent::TileAction { op, id, source_id }),
        }
    }

    /// Reports a frame that failed on the GPU, and fails the still image it
    /// was drawn for. A continuous map reports a run of failed frames once,
    /// and draws again after [`RETRY_DELAY`] unless a frame comes sooner.
    fn on_render_failure(&mut self, error: Error, still_image: Option<StillImageId>) {
        if self.mode == MapMode::Continuous {
            if std::mem::replace(&mut self.render_failing, true) {
                return;
            }
            self.repaint_at.get_or_insert(self.transform.clock_now() + RETRY_DELAY);
        } else if still_image.is_some_and(|still_image| Some(still_image) == self.still_image_id) {
            self.on_resource_error(error.clone());
        }
        self.emit(MapEvent::RenderError(error));
    }

    /// Fails the still image being rendered.
    fn on_resource_error(&mut self, error: Error) {
        if self.mode != MapMode::Continuous && self.still_image == StillImage::Pending {
            self.still_image = StillImage::Ended(Err(error));
        }
    }

    /// Handles the end of a frame. Only a `Full` frame completes a still
    /// image; one whose camera hadn't stood on the terrain's newest ground
    /// isn't `Full`. Only a `Full` frame of the map's last update leaves a
    /// continuous map idle: the map may have made an update since the
    /// renderer took the frame's, such as its answer to the new ground or to
    /// a tile that the frame itself took in, and that update's frame is still
    /// to come.
    fn on_render_frame_finished(
        &mut self,
        mode: crate::RenderMode,
        needs_repaint: bool,
        placement_changed: bool,
        still_image: Option<StillImageId>,
        update_id: UpdateId,
        stats: Arc<RenderingStats>,
    ) {
        let fully_loaded = mode == crate::RenderMode::Full;
        if std::mem::replace(&mut self.renderer_fully_loaded, fully_loaded) != fully_loaded {
            self.changed();
        }

        if self.mode == MapMode::Continuous {
            self.emit(MapEvent::RenderFrameFinished(RenderFrameStatus {
                mode,
                needs_repaint: needs_repaint || self.repaint_at.is_some(),
                placement_changed,
                rendering_stats: stats,
            }));

            // A host on a frame clock has each frame sample the running
            // animations (`sample_frame`), so a frame's report adds no update
            // for them, which would only repeat the frame's camera.
            let animating = self.transform.in_transition();
            if needs_repaint || (animating && self.transform.frame_time().is_none()) {
                self.on_update();
            } else if !animating
                && self.renderer_fully_loaded
                && self.repaint_at.is_none()
                && update_id == self.update_id
            {
                self.idled = true;
                self.emit(MapEvent::Idle);
            }
        } else if self.renderer_fully_loaded
            && still_image.is_some_and(|still_image| Some(still_image) == self.still_image_id)
            && self.still_image == StillImage::Pending
        {
            self.still_image = StillImage::Ended(Ok(()));
        }
    }

    /// Records a change to the map's state.
    fn changed(&mut self) {
        self.generation += 1;
    }

    /// Counts a change to state that the map's owner keeps for the map, such
    /// as which of its events a runtime reports, in the map's
    /// [`generation`](Self::generation).
    pub fn record_change(&mut self) {
        self.changed();
    }

    /// Publishes an update of the map's state for the renderer.
    fn on_update(&mut self) {
        // Each update request comes from a change, so the generation grows
        // even in still mode, where no update goes out.
        self.changed();

        // Don't load/render anything in still mode until explicitly requested.
        if self.mode != MapMode::Continuous && self.still_image != StillImage::Pending {
            // The camera stands on the ground all the same.
            self.follow_terrain();
            return;
        }

        // Still modes have no clock: they show every transition as ended.
        let time_point =
            (self.mode == MapMode::Continuous).then(|| self.transform.frame_time().unwrap_or_else(Instant::now));
        // An update once the time the map changes next came shows the map at
        // that time, though the host's last frame came before it.
        let time_point = match (time_point, self.repaint_at.take()) {
            (Some(time), Some(at)) if self.transform.clock_now() >= at => Some(time.max(at)),
            (time_point, _) => time_point,
        };

        // The frame's commands keep their eye above the newest ground.
        let ground = self.terrain_ground();
        self.transform.set_terrain(ground);
        self.transform.update_transitions(time_point);
        let projection = self.projection_at(self.transform.view().zoom());
        self.transform.set_projection(projection);
        self.follow_terrain();

        self.update_id = self.update_id.next();
        let params = UpdateParameters {
            style_loaded: self.style_loaded(),
            mode: self.mode,
            pixel_ratio: self.pixel_ratio(),
            time_point,
            view: self.transform.state().view().clone(),
            min_zoom: self.transform.state().min_zoom(),
            max_zoom: self.transform.state().limits().max_zoom,
            camera_moving: self.transform.is_camera_moving(),
            style: Arc::clone(&self.style),
            font_faces: self.font_faces.clone(),
            sprite_loaded: self.loader.sprites_loaded(),
            feature_states: self.feature_state.shared(),
            file_source: self.file_source.clone(),
            prefetch_zoom_delta: self.tile.prefetch_zoom_delta,
            still_image: self.pending_still_image(),
            update_id: self.update_id,
            cross_source_collisions: self.cross_source_collisions,
            fade_duration: self.fade_duration,
            fades: self.idled,
            terrain: self.terrain,
            elevation: self.elevation.clone(),
            tile_lod_zoom_tolerance: self.tile.lod_zoom_tolerance,
            tile_lod_zoom_shift: self.tile.lod_zoom_shift,
            // Crossing to or from plain Mercator re-lays a source's tiles out.
            subdivision_granularity: if self.transform.state().view().is_globe() {
                self.style.projection().subdivision_granularity()
            } else {
                SubdivisionGranularitySetting::none()
            },
            host_expression_epochs: Arc::clone(&self.host_expression_epochs),
        };

        self.updates.publish(Arc::new(params));
        self.forward_camera_events();
    }

    pub fn jump_to(&mut self, camera: &CameraOptions) {
        self.camera_mutated = true;
        // The style's projection decides how the camera is constrained, so it
        // has to be in place first—without discarding pitch or bearing at the
        // old zoom before `transform.jump_to` places the destination.
        let zoom = camera.zoom.unwrap_or_else(|| self.transform.view().zoom());
        let projection = self.projection_at(zoom);
        self.transform.set_projection_for_jump(projection);
        // So does the terrain, which applies only on Mercator.
        let ground = self.terrain_ground();
        self.transform.set_terrain(ground);
        self.transform.jump_to(camera);
        self.transform.clamp_orientation_now(true);
        self.on_update();
    }

    /// What the map draws in at the zoom: resolves the style's projection
    /// against its registry, falling back to Mercator for unregistered names
    /// (and for spherical projections in tile mode).
    fn projection_at(&self, zoom: f64) -> ViewProjection {
        resolve_style_projection(
            &self.style.projection().evaluate(zoom),
            self.style.registry(),
            self.mode == MapMode::Tile,
        )
    }

    /// Gives the transform the style's current projection, which constrains
    /// the target of an animation it starts, and what it draws in. The style
    /// reports each change to its projection, and the map calls this then. A
    /// name that the registry lacks draws Mercator, with a warning.
    fn share_projection_with_transform(&mut self) {
        if let Some(name) = self.style.projection().plain_name()
            && name != "globe"
            && self.style.registry().projection(name).is_none()
        {
            tracing::warn!(target: log_target::GENERAL, name, "The style's projection isn't registered: the map draws in Mercator");
        }
        let style_projection = Arc::clone(self.style.projection());
        let registry = Arc::clone(self.style.registry());
        let tile_mode = self.mode == MapMode::Tile;
        self.transform.set_projection_for_zoom(Some(Rc::new(move |zoom: f64| {
            resolve_style_projection(&style_projection.evaluate(zoom), &registry, tile_mode)
        })));
        let before = self.transform.view().world().clone();
        let projection = self.projection_at(self.transform.view().zoom());
        if *projection.world() != before {
            self.elevation = None;
        }
        self.transform.set_projection(projection);
    }

    // MARK: - Still images

    /// Starts a still image request on a [`MapMode::Static`] or
    /// [`MapMode::Tile`] map: the map's renderer draws frames until one has
    /// everything loaded, and [`take_still_image`](Self::take_still_image)
    /// then reports it.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) for
    /// a continuous map, while a command group is open, or while another still
    /// image is on its way, and with the style's error when it failed to load.
    pub fn request_still_image(&mut self) -> Result<(), Error> {
        if self.command_group_depth() > 0 {
            return Err(Error::invalid_state("a still image can't render while a command group is open"));
        }
        if self.mode != MapMode::Static && self.mode != MapMode::Tile {
            return Err(Error::invalid_state("Map is not in static or tile image render modes"));
        }
        if self.still_image == StillImage::Pending {
            return Err(Error::invalid_state("Map is currently rendering an image"));
        }
        if let Some(error) = self.loader.last_error() {
            return Err(error.clone());
        }
        self.still_image = StillImage::Pending;
        self.still_image_id = Some(StillImageId::after(self.still_image_id));
        self.ground_moves = 0;
        self.on_update();
        Ok(())
    }

    /// How the still image that [`request_still_image`](Self::request_still_image)
    /// asked for ended, once it has: `Ok` once a complete frame rendered, or
    /// why the image failed. The map handles its renderer's reports in
    /// [`process_events`](Self::process_events), so call that first.
    pub fn take_still_image(&mut self) -> Option<Result<(), Error>> {
        match std::mem::replace(&mut self.still_image, StillImage::None) {
            StillImage::Ended(result) => Some(result),
            other => {
                self.still_image = other;
                None
            }
        }
    }

    /// The latest published update for the renderer, if any.
    #[doc(hidden)]
    #[must_use]
    pub fn latest_update(&self) -> Option<crate::Update> {
        self.updates.latest()
    }

    /// The map's mode (`Continuous`, `Static`, or `Tile`).
    #[must_use]
    pub(crate) fn mode(&self) -> MapMode {
        self.mode
    }

    /// The map's pixel ratio (single-precision view for renderer and sprite boundaries).
    #[must_use]
    pub(crate) fn pixel_ratio(&self) -> f32 {
        self.scale_factor as f32
    }

    /// The map's scale factor (device pixels per logical pixel).
    #[must_use]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    /// Whether a camera transition is currently running.
    #[must_use]
    pub(crate) fn is_animating(&self) -> bool {
        self.transform.in_transition()
    }

    /// Whether a still image request is currently waiting for a complete frame.
    #[must_use]
    pub(crate) fn still_image_pending(&self) -> bool {
        self.still_image == StillImage::Pending
    }

    /// The still image request that waits for a frame, which the updates
    /// that ask for it carry, or `None` once it ended.
    #[must_use]
    pub fn pending_still_image(&self) -> Option<StillImageId> {
        self.still_image_id.filter(|_| self.still_image == StillImage::Pending)
    }

    /// Triggers a repaint.
    pub fn trigger_repaint(&mut self) {
        self.on_update();
    }

    /// Triggers a repaint on a [`MapMode::Continuous`] map even when nothing
    /// changed.
    pub fn request_repaint(&mut self) -> Result<(), Error> {
        if self.mode != MapMode::Continuous {
            return Err(Error::invalid_state("map is not in continuous mode"));
        }
        self.trigger_repaint();
        Ok(())
    }

    /// When the map changes next on its own, though its last frame asked for
    /// no other: the owner calls [`trigger_repaint`](Self::trigger_repaint)
    /// then, by the frame clock. `None` once an update went out since.
    #[must_use]
    pub fn repaint_at(&self) -> Option<Instant> {
        self.repaint_at
    }

    // MARK: - Feature state

    /// Merges `state` into the feature selected by `selector`: its keys
    /// replace the same keys of the feature's state, and the other keys stay.
    ///
    /// The map keeps the state until it is removed or a style loads, which
    /// removes the state of every source, and sends it to the renderer with
    /// its updates. Publishes an update when the state changes. Returns
    /// whether it changed.
    pub fn set_feature_state(&mut self, selector: &FeatureStateSelector, state: FeatureState) -> Result<bool, Error> {
        let key = selector.key(true)?;
        let feature_id = key.feature_id.as_deref().unwrap_or_default();
        let changed = self.feature_state.set(&key.source_id, &key.source_layer_id, feature_id, state);
        if changed {
            self.on_update();
        }
        Ok(changed)
    }

    /// Reads the feature state of the feature selected by `selector`, empty
    /// when it has none.
    pub fn feature_state(&self, selector: &FeatureStateSelector) -> Result<FeatureState, Error> {
        let key = selector.key(true)?;
        let feature_id = key.feature_id.as_deref().unwrap_or_default();
        Ok(self.feature_state.get(&key.source_id, &key.source_layer_id, feature_id))
    }

    /// Removes feature state matching `selector`. Publishes an update when
    /// the state changes. Returns whether it changed.
    pub fn remove_feature_state(&mut self, selector: &FeatureStateSelector) -> Result<bool, Error> {
        let key = selector.key(false)?;
        let changed = self.feature_state.remove(
            &key.source_id,
            &key.source_layer_id,
            key.feature_id.as_deref(),
            key.state_key.as_deref(),
        );
        if changed {
            self.on_update();
        }
        Ok(changed)
    }

    /// Removes the state of every feature of the source `source_id`, as when
    /// the source leaves the style. Publishes an update when the state
    /// changes. Returns whether it changed.
    pub fn remove_source_feature_state(&mut self, source_id: &str) -> bool {
        let changed = self.feature_state.remove_source(source_id);
        if changed {
            self.on_update();
        }
        changed
    }

    // MARK: - Style

    /// The map's style.
    #[must_use]
    pub fn style(&self) -> &Arc<Style> {
        &self.style
    }

    /// Edits the style: `edit` changes the next version of it, and the map
    /// publishes that version for the renderer if anything changed. A
    /// version that `edit` left as it was stays the same `Arc`, so it
    /// publishes nothing. Returns what `edit` returns, and keeps what it
    /// changed before it failed.
    ///
    /// Each source that the edit changed, rather than added or removed,
    /// reports [`MapEvent::SourceChanged`].
    pub fn edit_style<R, E>(&mut self, edit: impl FnOnce(&mut Style) -> Result<R, E>) -> Result<R, E> {
        let before = Arc::clone(&self.style);
        let result = edit(Arc::make_mut(&mut self.style));
        let changed_sources = changed_sources(&before, &self.style);
        if self.react_to_change(before) {
            // A revalidated document no longer replaces the edited style.
            self.loader.edited();
        }
        for source_id in changed_sources {
            self.emit(MapEvent::SourceChanged { source_id });
        }
        result
    }

    /// As [`edit_style`](Self::edit_style), but fails with
    /// [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) ("style is not
    /// loaded") until a style document parsed, and from the start of each
    /// [`load_style_url`](Self::load_style_url) until its document parses:
    /// the parse replaces the whole style, so an edit made before it would
    /// be lost.
    pub fn edit_loaded_style<R>(&mut self, edit: impl FnOnce(&mut Style) -> Result<R, Error>) -> Result<R, Error> {
        if !self.loader.document_loaded() {
            return Err(Error::invalid_state("style is not loaded"));
        }
        self.edit_style(edit)
    }

    /// Whether a style document parsed, and no
    /// [`load_style_url`](Self::load_style_url) began since.
    #[must_use]
    pub fn style_document_loaded(&self) -> bool {
        self.loader.document_loaded()
    }

    /// Makes an edit that the map itself causes, such as a sprite's images,
    /// which doesn't count as an edit of the loaded document.
    pub(crate) fn apply_loaded(&mut self, edit: Edit) -> Result<(), Error> {
        let before = Arc::clone(&self.style);
        let result = Arc::make_mut(&mut self.style).apply(edit);
        self.react_to_change(before);
        result
    }

    /// As [`apply_loaded`](Self::apply_loaded), for an edit that can't fail.
    /// Returns whether it changed the style.
    fn apply_loaded_changes(&mut self, edit: Edit) -> bool {
        let before = Arc::clone(&self.style);
        let _ = Arc::make_mut(&mut self.style).apply(edit);
        self.react_to_change(before)
    }

    /// Reacts to the change from `before` to the current version: keeps
    /// `before` when nothing changed, and otherwise starts the loads of new
    /// sources, and of sources described in the world square that a new
    /// projection changes, shares a new projection with the transform and
    /// publishes an update. Returns whether anything changed.
    fn react_to_change(&mut self, before: Arc<Style>) -> bool {
        if before.is_same_version(&self.style) {
            self.style = before;
            return false;
        }
        let new_projection = !Arc::ptr_eq(before.projection(), self.style.projection());
        if new_projection || !Arc::ptr_eq(before.sources(), self.style.sources()) {
            self.watch_sources();
        }
        if new_projection {
            self.share_projection_with_transform();
        }
        self.on_update();
        true
    }

    // MARK: - Sources

    /// Adds `source` to the style, last, and starts loading its description.
    /// Fails with [`ErrorKind::AlreadyExists`](mln_style::error::ErrorKind) if the
    /// style has a source with its id, and with `InvalidArgument` if the
    /// dynamic type isn't registered here or a layer can't draw this kind.
    pub fn add_source(&mut self, source: Source) -> Result<(), Error> {
        if let Some(data) = mln_style::source::dynamic::DynamicSourceData::recover(&source)
            && !self
                .registry()
                .source_type(source.info().name)
                .is_some_and(|ty| std::ptr::addr_eq(ty.style(), data.dynamic_type()))
        {
            return Err(Error::invalid_argument("source type is not registered on this map"));
        }
        self.edit_style(|style| style.apply(Edit::AddSource(source)))
    }

    /// Adds the [source](https://maplibre.org/maplibre-style-spec/sources/)
    /// that `json` describes, with the ID `id`.
    ///
    /// Fails with [`ErrorKind::InvalidState`](mln_style::error::ErrorKind) while the
    /// style isn't loaded, with `AlreadyExists` if the style has a source
    /// named `id`, and with `InvalidArgument` if `json` isn't a valid source
    /// or a layer that names `id` can't draw it.
    pub fn add_source_json(&mut self, id: &str, json: &str) -> Result<(), Error> {
        if !self.loader.document_loaded() {
            return Err(Error::invalid_state("style is not loaded"));
        }
        if self.style.source(id).is_some() {
            return Err(Error::already_exists(format!("source \"{id}\" already exists")));
        }
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| Error::invalid_argument(format!("style source \"{id}\" is not valid JSON: {error}")))?;
        let mut error = mln_style::conversion::Error::default();
        let registry = Arc::clone(self.style.registry());
        let Some(source) = convert_source(&Convertible::from(&value), &mut error, id, &registry) else {
            return Err(Error::invalid_argument(format!("style source \"{id}\": {}", error.message)));
        };
        self.add_source(source)
    }

    /// Removes the source `id` from the style, clears its feature state, and
    /// gives the removed source back, unless a layer uses it, which logs a
    /// warning.
    pub fn remove_source(&mut self, id: &str) -> Option<Source> {
        if self.style.layers().any(|layer| layer.source_id() == id) {
            tracing::warn!(target: log_target::GENERAL, source_id = %id, "Source is in use, cannot remove");
            return None;
        }
        let source = self.style.source(id)?.clone();
        self.edit_style(|style| style.apply(Edit::RemoveSource(id.to_owned()))).ok()?;
        self.remove_source_feature_state(id);
        Some(source)
    }

    /// The style's source `id`.
    #[must_use]
    pub fn source(&self, id: &str) -> Option<&Source> {
        self.style.source(id)
    }

    /// The style's sources, in the order they were added.
    pub fn sources(&self) -> impl Iterator<Item = &Source> {
        self.style.sources().iter()
    }

    /// Parses and loads the style document `json` synchronously, replacing the
    /// style and cancelling any URL load. Returns the parse error if the
    /// document failed to parse (leaving the previous style in place and
    /// reporting [`MapEvent::LoadingFailed`]).
    pub fn set_style_json(&mut self, json: &str) -> Result<(), StyleLoadError> {
        let events = self.loader.load_json(self.style.registry(), json);
        let failure = events.iter().find_map(|event| match event {
            LoadEvent::Failed(error) => Some(error.clone()),
            _ => None,
        });
        self.handle_load_events(events);
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Loads the style document `json`, which replaces the style, and
    /// cancels a URL load. A document that doesn't parse leaves the style
    /// as it was and reports [`MapEvent::LoadingFailed`].
    pub fn load_style_json(&mut self, json: &str) {
        let _ = self.set_style_json(json);
    }

    /// Fetches and loads the map's style from `url`.
    pub fn set_style_url(&mut self, url: &str) {
        self.load_style_url(url);
    }

    /// Fetches the style document at `url`, which replaces the style when it
    /// arrives and parses. The style stays meanwhile, but isn't loaded.
    pub fn load_style_url(&mut self, url: &str) {
        let events = self.loader.load_url(url);
        self.handle_load_events(events);
    }

    /// Adds a style layer from JSON below `before_layer_id` or on top.
    pub fn add_style_layer_json(&mut self, json: &str, before_layer_id: Option<&str>) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.add_layer_json(json, before_layer_id))
    }

    /// Adds a typed style [`Layer`] below `before_layer_id` or on top.
    pub fn add_style_layer(&mut self, layer: Layer, before_layer_id: Option<&str>) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.add_layer(layer, before_layer_id))
    }

    /// Removes a layer from the loaded style.
    pub fn remove_style_layer(&mut self, layer_id: &str) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.apply(Edit::RemoveLayer(layer_id.to_owned())))
    }

    /// Sets a paint or layout property of a layer from JSON.
    pub fn set_style_layer_property(&mut self, layer_id: &str, name: &str, json: &str) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.set_layer_property_json(layer_id, name, json))
    }

    /// Adds a style source from JSON.
    pub fn add_style_source_json(&mut self, source_id: &str, json: &str) -> Result<(), Error> {
        self.add_source_json(source_id, json)
    }

    /// Removes a source from the loaded style and clears all feature state for
    /// that source.
    pub fn remove_style_source(&mut self, source_id: &str) -> Result<(), Error> {
        if !self.style_document_loaded() {
            return Err(Error::invalid_state("style is not loaded"));
        }
        if self.source(source_id).is_none() {
            return Err(Error::not_found(format!("source \"{source_id}\" does not exist")));
        }
        if let Some(layer) = self.style.layers().find(|layer| layer.source_id() == source_id) {
            return Err(Error::invalid_state(format!("source \"{source_id}\" is used by layer \"{}\"", layer.id())));
        }
        self.remove_source(source_id);
        Ok(())
    }

    /// Adds or replaces an image in the loaded style.
    pub fn set_style_image(&mut self, image: StyleImage) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.apply(Edit::AddImage(Arc::new(image))))
    }

    /// Removes an image from the loaded style.
    pub fn remove_style_image(&mut self, image_id: &str) -> Result<(), Error> {
        self.edit_loaded_style(|style| {
            if style.image(image_id).is_none() {
                return Err(Error::not_found(format!("style image \"{image_id}\" does not exist")));
            }
            style.apply(Edit::RemoveImage(image_id.to_owned()))
        })
    }

    /// Sets a root property of the loaded style from JSON.
    pub fn set_style_root_property(&mut self, name: &str, json: &str) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.set_root_property_json(name, json))
    }

    /// Reads a root property of the style as JSON, or `None` when unset.
    pub fn style_root_property(&self, name: &str) -> Result<Option<String>, Error> {
        self.style.root_property_json(name)
    }

    /// Sets a `global-state` property on the loaded style from JSON.
    pub fn set_global_state_property(&mut self, name: &str, json: &str) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.set_global_state_property_json(name, json))
    }

    /// The URL of the style document, or `None` for a style loaded from
    /// JSON or none at all.
    #[must_use]
    pub fn style_url(&self) -> Option<&str> {
        self.loader.url()
    }

    /// Sets the font faces that every font stack falls back to, for the
    /// style documents that load after this call. They shape the text that
    /// glyph PBFs can't shape, or all the text of a style without glyph
    /// PBFs, and draw the glyphs that come from local fonts (`LocalGlyphs`)
    /// before the device's fonts do.
    ///
    /// `json` is an array of font files, each an object with a `url` and an
    /// optional `unicode-range`, as in a font face of a style's `font-faces`.
    /// It fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) if
    /// `json` isn't such an array. Without a font-face shaper, the map ignores
    /// them, as it ignores a style's `font-faces`.
    pub fn set_fallback_font_faces(&mut self, json: &str) -> Result<(), Error> {
        let faces = mln_style::parse_fallback_font_faces(json)?;
        self.set_fallback_font_face_list(faces.iter().map(FontFace::from).collect());
        Ok(())
    }

    /// [`set_fallback_font_faces`](Self::set_fallback_font_faces) with faces
    /// an app has made, such as `FontFace::fallback(url, ranges).with_data(bytes)`
    /// for a font file it holds in memory, or `FontFace::system`, for the
    /// device's fonts that the renderer's `LocalGlyphs::chooser` chooses.
    pub fn set_fallback_font_face_list(&mut self, faces: FontFaces) {
        self.loader.set_fallback_font_faces(Some(Arc::new(faces)));
    }

    /// The last error of a sprite or a source of the style since its load
    /// began, which fails still images.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn last_style_error(&self) -> Option<&Error> {
        self.loader.last_error()
    }

    #[cfg(test)]
    pub(crate) fn style_loader(&self) -> &StyleLoader {
        &self.loader
    }

    /// Whether the style document parsed, and its sprites and sources
    /// loaded.
    pub(crate) fn style_loaded(&self) -> bool {
        self.loader.document_loaded() && self.loader.sprites_loaded() && self.loader.sources_loaded(&self.style)
    }

    // MARK: - Transitions

    /// The map's current camera state.
    #[must_use]
    pub fn camera(&self) -> Camera {
        self.snapshot().view.camera
    }

    /// Computes camera options that fit `area` in the map's view.
    pub fn camera_for(&self, area: &CameraFitArea, options: &CameraFitOptions) -> Result<CameraOptions, Error> {
        crate::camera::camera_for(self, area, options)
    }

    /// Moves the camera to fit `area` in the map's view.
    pub fn fit_camera(&mut self, area: &CameraFitArea, update: &CameraFitUpdate) -> Result<CameraCommandId, Error> {
        crate::camera::fit_camera_on(self, area, update)
    }

    /// Updates how the map orients and constrains its viewport.
    pub fn set_viewport_options(&mut self, options: &ViewportOptions) {
        crate::camera::set_viewport(self, options);
    }

    /// Updates how the map selects tiles to load.
    pub fn set_tile_options(&mut self, options: &TileOptions) {
        crate::camera::set_tile_options(self, options);
    }

    /// A standalone [`ViewConverter`] for the map's current camera and terrain
    /// ground.
    #[must_use]
    pub fn view_converter(&self) -> ViewConverter {
        ViewConverter::new(self)
    }

    pub fn cancel_transitions(&mut self) {
        self.transform.cancel_transitions();
        self.on_update();
        self.resolve_gesture_ends();
    }

    /// Cancels the commands whose
    /// [`AnimationOptions::transition_id`](crate::camera::AnimationOptions::transition_id)
    /// equals `transition_id`, and leaves the others running. Requests an
    /// update only when a command ended.
    pub fn cancel_transitions_with_id(&mut self, transition_id: u64) {
        let ended = self.transform.cancel_transitions_with_id(transition_id);
        if ended {
            self.on_update();
        }
        self.resolve_gesture_ends();
    }

    /// Moves the camera relative to where it is, as a gesture does
    /// (the C API's `mln_map_apply_camera_delta`): a pan, a zoom,
    /// turn and tilt around an anchor, a gesture phase, and the momentum a
    /// gesture's end continues with. See [`CameraDelta`]. Returns the
    /// command, whose end [`drain_command_ends`](Self::drain_command_ends)
    /// reports.
    pub fn apply_camera_delta(&mut self, delta: &CameraDelta) -> Result<CameraCommandId, CameraError> {
        let command = self.transform.apply_camera_delta(delta)?;
        self.camera_mutated = true;
        self.on_update();
        Ok(command)
    }

    /// Moves the camera to absolute values, by a jump, an ease or a flight,
    /// as a command or as part of a gesture (the C API's
    /// `mln_map_update_camera`). See [`CameraUpdate`]. Returns the command,
    /// whose end [`drain_command_ends`](Self::drain_command_ends) reports.
    pub fn update_camera(&mut self, update: &CameraUpdate) -> CameraCommandId {
        self.camera_mutated = true;
        let command = self.transform.update_camera(update);
        self.on_update();
        command
    }

    /// Ends the running camera commands as closed, as when the map closes,
    /// which [`drain_command_ends`](Self::drain_command_ends) reports. An
    /// owner that waits for the commands' ends calls it before it drops the
    /// map.
    pub fn close_camera(&mut self) {
        self.transform.close();
        self.forward_camera_events();
    }

    /// Sets how drags and zooms move the camera on the globe, as
    /// [`set_bounds`](Self::set_bounds) does.
    #[cfg(test)]
    pub(crate) fn set_globe_pan_mode(&mut self, mode: crate::camera::GlobePanMode) {
        let _ = self.set_bounds(&BoundOptions { globe_pan_mode: Some(mode), ..Default::default() });
    }

    /// Samples the camera's animations at the host's frame time, from now on,
    /// and starts new ones from it: call it at the start of each frame with
    /// `Instant::now()`, before rendering. A stale frame time counts as
    /// unset, so commands made while the host isn't drawing start now. If an
    /// animation runs, the map updates for this frame at once. `None` goes
    /// back to sampling at `Instant::now()` whenever the map updates. A
    /// [held](FrameClock::hold) frame clock keeps its time. Still images
    /// ignore it.
    pub fn set_frame_time(&mut self, time: Option<Instant>) {
        self.transform.set_frame_time(time);
        self.sample_frame();
    }

    /// The clock that [`set_frame_time`](Self::set_frame_time) sets, for a
    /// host that sets it from the thread that draws, without updating the
    /// map. It then calls [`sample_frame`](Self::sample_frame) for each frame
    /// that an animation runs in.
    #[must_use]
    pub fn frame_clock(&self) -> FrameClock {
        self.transform.frame_clock()
    }

    /// Current monotonic timestamp in nanoseconds on the same epoch as
    /// plugin `FrameInfo::time_point_ns` and `mln_plugin_get_time_point_ns()`.
    ///
    /// Reads the active or held frame clock when set, falling back to
    /// `Instant::now()`.
    #[must_use]
    pub fn time_point_ns(&self) -> i64 {
        mln_style::time::instant_to_ns(self.transform.frame_time().unwrap_or_else(|| self.transform.clock_now()))
    }

    /// Updates the map for a frame at the frame clock's time, if an
    /// animation runs.
    pub fn sample_frame(&mut self) {
        if self.transform.in_transition() {
            self.on_update();
        }
    }

    // MARK: - Camera

    // query: the render-test runner's tile mode uses it.
    /// The bounds of the area the map shows from `camera`.
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a camera whose
    /// corners have no `LatLng`.
    ///
    /// Over terrain, the area is where the view meets the plane through the
    /// camera's center, as [`camera_for_lat_lngs`](Self::camera_for_lat_lngs)
    /// fits it. In a registered projection, where north needn't be up, they
    /// are the bounds of the locations at the view's corners and the middles
    /// of its edges; with a pole inside the view where the projection's
    /// meridians meet, they reach the pole and span every longitude.
    pub fn lat_lng_bounds_for_camera(&self, camera: &CameraOptions) -> Result<LatLngBounds, Error> {
        fit::lat_lng_bounds_for_transform(&self.fitting_transform(camera), false)
    }

    /// The camera that fits `bounds` in the view: on the flat map, the box
    /// sampled in the world square as
    /// [`WorldMapping::lng_lat_box_samples`](mln_style::crs::WorldMapping::lng_lat_box_samples)
    /// samples it, at the bearing, grown by how far its edges curve between
    /// samples, since the corners alone miss most of a box whose edges
    /// curve, as a polar cap's do in a polar projection; on the globe, its
    /// corners, as [`camera_for_lat_lngs`](Self::camera_for_lat_lngs) fits
    /// them.
    pub fn camera_for_lat_lng_bounds(
        &self,
        bounds: &LatLngBounds,
        options: &CameraFitOptions,
    ) -> Result<CameraOptions, Error> {
        self.camera_fitting(options, |transform, padding, max_zoom| {
            fit::camera_for_lat_lng_bounds(bounds, transform, padding, &options.margin, max_zoom)
        })
    }

    /// The padding that the camera's running changes head for, which a fit
    /// keeps unless it sets its own.
    #[must_use]
    pub fn end_padding(&self) -> EdgeInsets {
        self.transform.end_padding()
    }

    /// Whether a camera change that sets the center stops the running change
    /// of the padding, as an anchored change's center and padding go
    /// together.
    #[must_use]
    pub fn center_stops_padding(&self) -> bool {
        self.transform.center_stops_padding()
    }

    /// The camera that fits every point of `lat_lngs` inside the view inset
    /// by the fitted camera's padding and `options.margin`. The camera has
    /// every field that decides what it shows: center, zoom, padding,
    /// bearing and pitch. Fails with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a center that has no
    /// `LatLng` (insets that push it to infinity).
    ///
    /// On the flat map the points stand at sea level, and the center keeps
    /// its altitude. Over terrain, where the center will stand isn't known
    /// until the ground there draws, so the points fit as if they stood as
    /// high as the center: the camera shows them inside the insets at that
    /// height, whatever altitude it comes to. Points on higher ground can
    /// show past the insets, and those on lower ground inside them.
    pub fn camera_for_lat_lngs(&self, lat_lngs: &[LatLng], options: &CameraFitOptions) -> Result<CameraOptions, Error> {
        if lat_lngs.is_empty() {
            return Ok(CameraOptions::default());
        }
        self.camera_fitting(options, |transform, padding, max_zoom| {
            fit::camera_for_lat_lngs(lat_lngs, transform, padding, &options.margin, max_zoom)
        })
    }

    /// The camera with the center and zoom that `fit` fits on a copy of the
    /// map's transform at `options`' bearing and pitch, given the fitted
    /// camera's padding and the highest zoom the fit may choose, and with
    /// that padding, bearing and pitch clamped to the map's limits at the
    /// fitted zoom.
    fn camera_fitting(
        &self,
        options: &CameraFitOptions,
        fit: impl Fn(&Transform, &EdgeInsets, f64) -> Result<CameraOptions, Error>,
    ) -> Result<CameraOptions, Error> {
        let padding = options.padding.unwrap_or_else(|| self.end_padding());
        let state = self.transform.state();
        let limits = *state.limits();
        let desired_pitch = options
            .pitch
            .map_or_else(|| state.view().pitch(), mln_style::math::deg2rad)
            .clamp(limits.min_pitch, limits.max_pitch.max());
        let desired_angle = options.bearing.map_or_else(|| state.view().angle(), |b| mln_style::math::deg2rad(-b));

        let make_transform = |pitch_rad: f64, angle_rad: f64| {
            let mut copy = state.clone();
            if self.terrain_applies() {
                copy.set_center_altitude(0.0);
            }
            copy.set_pitch(pitch_rad);
            copy.set_angle(angle_rad);
            Transform::from_state(copy)
        };

        let max_zoom = options.max_zoom.unwrap_or(f64::INFINITY);
        let mut pitch = desired_pitch;
        let mut angle = desired_angle;
        let mut fitted = fit(&make_transform(pitch, angle), &padding, max_zoom)?;
        // Flattening a pitched fit or locking bearing can lower the fitted
        // zoom, which in turn can tighten the dynamic pitch/bearing ceiling;
        // iterate monotonically until the fitted pose satisfies limits at its
        // own zoom, falling back conservatively to universally legal
        // orientation and refitting if the curve hasn't converged.
        let mut converged = false;
        for _ in 0..6 {
            let fitted_zoom = fitted.zoom.unwrap_or_else(|| state.view().zoom());
            let fitted_lat = fitted.center.unwrap_or_else(|| state.view().center(WrapMode::Unwrapped)).latitude();
            let target_globe = self.projection_at(fitted_zoom).globe_transition() > 0.0;
            let next_pitch = pitch.clamp(limits.min_pitch, state.max_pitch_at(fitted_zoom, fitted_lat, target_globe));
            let next_angle = state.locked_angle_at(fitted_zoom, fitted_lat, target_globe).unwrap_or(angle);
            let changed = (next_pitch - pitch).abs() > 1e-6
                || mln_style::math::wrap(next_angle - angle, -std::f64::consts::PI, std::f64::consts::PI).abs() > 1e-6;
            pitch = next_pitch;
            angle = next_angle;
            if !changed {
                converged = true;
                break;
            }
            fitted = fit(&make_transform(pitch, angle), &padding, max_zoom)?;
        }
        if !converged {
            pitch = pitch.clamp(limits.min_pitch, limits.max_pitch.min().max(limits.min_pitch));
            if let Some(locked_deg) = limits.bearing.locked_bearing() {
                angle = mln_style::math::deg2rad(-locked_deg);
            }
            fitted = fit(&make_transform(pitch, angle), &padding, max_zoom)?;
        }

        Ok(CameraOptions {
            padding: Some(padding),
            bearing: Some(mln_style::math::rad2deg(-angle)),
            pitch: Some(mln_style::math::rad2deg(pitch)),
            ..fitted
        })
    }

    /// The camera that fits every point of `geometry` (x longitude, y
    /// latitude), as [`camera_for_lat_lngs`](Self::camera_for_lat_lngs) fits
    /// them. Fails as that does, and with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a point with no
    /// `LatLng` (an infinite or NaN coordinate, or a latitude beyond ±90°).
    pub fn camera_for_geometry(
        &self,
        geometry: &Geometry<f64>,
        options: &CameraFitOptions,
    ) -> Result<CameraOptions, Error> {
        let mut points = Vec::new();
        for_each_point(geometry, &mut |point| points.push(*point));
        let lat_lngs = points.iter().map(|point| LatLng::new(point.y, point.x)).collect::<Result<Vec<_>, _>>()?;
        self.camera_for_lat_lngs(&lat_lngs, options)
    }

    /// The bounds of the area the map shows from `camera`, with the edges
    /// unwrapped toward the center when the world wraps, so that the bounds
    /// can cross the antimeridian; in a non-wrapping registered projection, as
    /// [`lat_lng_bounds_for_camera`](Self::lat_lng_bounds_for_camera) gives
    /// them. Fails as that does.
    pub fn lat_lng_bounds_for_camera_unwrapped(&self, camera: &CameraOptions) -> Result<LatLngBounds, Error> {
        fit::lat_lng_bounds_for_transform(&self.fitting_transform(camera), true)
    }

    /// A copy of the map's transform moved by `camera`, without the map's
    /// terrain, to fit cameras and find what they show. Over terrain its
    /// center stands at sea level, whatever its altitude: a view is the same
    /// raised by any height but for where the ground meets it, so sea-level
    /// conversions then meet the plane through the center.
    fn fitting_transform(&self, camera: &CameraOptions) -> Transform {
        let mut transform = Transform::from_state(self.transform.state().clone());
        let center_altitude = if self.terrain_applies() { Some(0.0) } else { camera.center_altitude };
        let camera = CameraOptions { center_altitude, ..*camera };
        if camera != CameraOptions::default() {
            transform.jump_to(&camera);
        }
        transform
    }

    // MARK: - Bounds

    pub fn set_bounds(&mut self, options: &BoundOptions) -> Result<(), Error> {
        let limits = merged_limits(self.transform.state().limits(), options);
        let animated = options.animation.filter(|animation| animation.duration.is_some_and(|d| !d.is_zero()));
        // Defer camera placement for both immediate and animated updates so
        // `before` captures the true pre-change pose and spatial tightening
        // always publishes camera events and a renderer update via `jump_to`.
        self.transform.set_limits_deferred(&limits)?;
        let sets_any = options.bounds.is_some()
            || options.constrain_mode.is_some()
            || options.min_zoom.is_some()
            || options.max_zoom.is_some()
            || options.min_pitch.is_some()
            || options.max_pitch.is_some()
            || options.bearing.is_some()
            || options.globe_pan_mode.is_some()
            || options.elasticity.is_some();
        if sets_any {
            self.changed();
        }

        // Resolve the destination through `TransformState::clamp_to_limits` so
        // immediate and animated limit tightening share the exact same
        // positional, zoom, pitch, and bearing constraints as placement.
        let before = self.transform.state().view();
        let before_center = before.center(WrapMode::Unwrapped);
        let before_zoom = before.zoom();
        let before_pitch = before.pitch();
        let before_angle = before.angle();

        let mut clamped = self.transform.state().clone();
        clamped.clamp_to_limits();
        let clamped_projection = self.projection_at(clamped.view().zoom());
        let projection_changed = clamped_projection != self.transform.state().view().params().projection;
        if projection_changed {
            clamped = self.transform.state().clone();
            clamped.set_projection(clamped_projection);
            // Restore the original orientation before clamping at the
            // destination zoom so an intermediate clamp at the starting zoom
            // doesn't discard pitch/bearing that the destination permits.
            clamped.set_pitch(before_pitch);
            clamped.set_angle(before_angle);
            clamped.clamp_to_limits();
        }
        let target = clamped.view();
        let target_center = target.center(WrapMode::Unwrapped);
        let target_zoom = target.zoom();
        let target_pitch = target.pitch();
        let target_angle = target.angle();

        let mut camera_options = CameraOptions::default();
        let mut change_camera = false;
        if (target_center.latitude() - before_center.latitude()).abs() > 1e-9
            || (target_center.longitude() - before_center.longitude()).abs() > 1e-9
        {
            change_camera = true;
            camera_options.center = Some(target_center);
        }
        if (target_zoom - before_zoom).abs() > 1e-9 || camera_options.center.is_some() {
            change_camera = true;
            camera_options.zoom = Some(target_zoom);
        }
        if (target_pitch - before_pitch).abs() > 1e-9 {
            change_camera = true;
            camera_options.pitch = Some(mln_style::math::rad2deg(target_pitch));
        }
        if mln_style::math::wrap(target_angle - before_angle, -std::f64::consts::PI, std::f64::consts::PI).abs() > 1e-6
        {
            change_camera = true;
            camera_options.bearing = Some(-mln_style::math::rad2deg(target_angle));
        }

        if change_camera {
            if let Some(animation) = animated {
                self.camera_mutated = true;
                // Keep the live projection at the starting pose so globe-to-
                // Mercator transitions don't clamp the start zoom before the
                // settling ease begins; `on_update` advances the projection
                // smoothly along the ease.
                let ground = self.terrain_ground();
                self.transform.set_terrain(ground);
                self.transform.ease_to_limits(&camera_options, &animation);
                self.on_update();
            } else {
                if projection_changed {
                    camera_options.pitch.get_or_insert(mln_style::math::rad2deg(target_pitch));
                    camera_options.bearing.get_or_insert(-mln_style::math::rad2deg(target_angle));
                }
                self.jump_to(&camera_options);
            }
        }
        Ok(())
    }

    /// Fails, changing nothing, where [`set_bounds`](Self::set_bounds) with
    /// `bounds` would fail after
    /// [`set_viewport_options`](Self::set_viewport_options) with `viewport`:
    /// the viewport's north orientation decides the least zoom the view allows.
    pub fn check_bounds_with_viewport(&self, viewport: &ViewportOptions, bounds: &BoundOptions) -> Result<(), Error> {
        let mut state = self.transform.state().clone();
        if let Some(orientation) = viewport.north_orientation {
            state.set_north_orientation(orientation);
        }
        let limits = merged_limits(state.limits(), bounds);
        state.set_limits(limits)
    }

    // MARK: - Map options

    /// Sets how the map orients and projects its view, every setting at once.
    pub fn set_viewport(&mut self, viewport: &Viewport) {
        let state = self.transform.state();
        let (orientation, frustum_offset) = (state.view().north_orientation(), state.view().frustum_offset());
        if viewport.north_orientation != orientation {
            self.transform.set_north_orientation(viewport.north_orientation);
        }
        if viewport.frustum_offset != frustum_offset {
            self.transform.set_frustum_offset(&viewport.frustum_offset);
        }
        if viewport.center_clamped_to_ground != self.center_clamped_to_ground() {
            self.transform.set_center_clamped_to_ground(viewport.center_clamped_to_ground);
        }
        if viewport.camera_projection != self.transform.view().camera_projection() {
            self.transform.set_camera_projection(viewport.camera_projection);
        }
        self.on_update();
    }

    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for an empty size.
    pub fn set_size(&mut self, size: Size) -> Result<(), Error> {
        let scale_factor = self.scale_factor();
        self.resize(LogicalExtent::new(size, scale_factor))
    }

    pub(super) fn set_size_logical(&mut self, size: Size) -> Result<(), Error> {
        self.transform.resize(size)?;
        self.on_update();
        Ok(())
    }

    /// Sets the map's scale factor: device pixels per logical pixel. The
    /// renderer draws the next frame at the new ratio and lays the loaded
    /// tiles out again without loading them, and the style loads its sprites
    /// again where the ratio picks their other resolution. When a render
    /// target is attached, updates the renderer and target framebuffer size
    /// in lockstep.
    ///
    /// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a
    /// scale factor that isn't finite and positive.
    pub fn set_scale_factor(&mut self, scale_factor: f64) -> Result<(), Error> {
        let size = self.snapshot().view.extent.size;
        self.resize(LogicalExtent::new(size, scale_factor))
    }

    pub(super) fn set_scale_factor_logical(&mut self, scale_factor: f64) -> Result<(), Error> {
        let pixel_ratio = crate::map::validate_scale_factor(scale_factor)?;
        if scale_factor == self.scale_factor {
            return Ok(());
        }
        self.scale_factor = scale_factor;
        let events = self.loader.set_pixel_ratio(pixel_ratio);
        self.handle_load_events(events);
        self.on_update();
        Ok(())
    }

    // MARK: - Transitions

    /// Sets how the style's transitions run. The settings are the map's: a
    /// style that loads keeps them, and its edits don't change them.
    pub fn set_host_transition_settings(&mut self, settings: HostTransitionSettings) {
        self.apply_loaded_changes(Edit::SetHostTransitionSettings(settings));
    }

    // MARK: - Transform

    /// The camera, the viewport and the limits the camera moves within.
    #[must_use]
    pub fn transform_state(&self) -> &TransformState {
        self.transform.state()
    }

    // MARK: - Tile settings

    /// Sets how the map picks the tiles to load, every setting at once, in
    /// the units that its snapshot reports them. Publishes an update when
    /// they change.
    pub fn set_tile_settings(&mut self, tile: &TileSettings) {
        if self.tile != *tile {
            self.tile = *tile;
            self.on_update();
        }
    }

    // MARK: - Projection

    /// The screen point of `lat_lng`, in the copy of the world nearest the
    /// camera's center, standing on the ground the map draws: over terrain,
    /// at the height the renderer drew the ground at there ([`Self::ground`]),
    /// or at the center's altitude where it drew none; on the flat map, at
    /// sea level. A location that nearer ground hides still has the point
    /// where its ground draws.
    #[must_use]
    pub fn pixel_for_lat_lng(&self, lat_lng: &LatLng) -> ScreenCoordinate {
        crate::camera::view_converter::pixel_for_lat_lng(self.transform.view(), self.ground().as_deref(), lat_lng)
    }

    /// The location that `pixel` shows on the ground the map draws: over
    /// terrain, where its line of sight first meets the ground the renderer
    /// drew ([`Self::ground`]), or, where it meets none, as in the sky, the
    /// plane at the center's altitude; on the flat map, sea level.
    /// [`pixel_for_lat_lng`](Self::pixel_for_lat_lng) takes the location
    /// back to the pixel, but above the horizon of the plane, which the line
    /// of sight doesn't meet. Fails with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind) for a NaN or
    /// infinite pixel.
    pub fn lat_lng_for_pixel(&self, pixel: &ScreenCoordinate, wrap_mode: WrapMode) -> Result<LatLng, Error> {
        crate::camera::view_converter::lat_lng_for_pixel(
            self.transform.view(),
            self.ground().as_deref(),
            pixel,
            wrap_mode,
        )
    }

    /// Whether the globe hides a location from the camera; a Mercator map
    /// hides nothing.
    #[cfg(test)]
    pub(crate) fn is_location_occluded(&self, lat_lng: &LatLng) -> bool {
        self.transform.is_location_occluded(lat_lng)
    }

    /// [`lat_lng_for_pixel`](Self::lat_lng_for_pixel) of each pixel. Fails
    /// as that does for any of them.
    pub fn lat_lngs_for_pixels(
        &self,
        screen_coords: &[ScreenCoordinate],
        wrap_mode: WrapMode,
    ) -> Result<Vec<LatLng>, Error> {
        let ground = self.ground();
        let view = self.transform.view();
        screen_coords
            .iter()
            .map(|pixel| crate::camera::view_converter::lat_lng_for_pixel(view, ground.as_deref(), pixel, wrap_mode))
            .collect()
    }

    /// Places the camera by its position and orientation, and cancels the
    /// running camera commands. A NaN position, or a NaN or zero-length
    /// orientation, is ignored; the position's height is clamped to the zoom
    /// range.
    pub fn set_free_camera_options(&mut self, camera: &crate::camera::FreeCameraOptions) {
        self.transform.set_free_camera_options(camera);
        self.camera_mutated = true;
        self.on_update();
    }

    // MARK: - Terrain

    /// Sets whether the center stands on the terrain, at its height under
    /// the center ([`Viewport::center_clamped_to_ground`]), as
    /// [`set_viewport`](Self::set_viewport) does. Turning it on stands a
    /// camera at rest on the ground at once, without camera events; turning
    /// it off leaves the altitude where it is.
    pub fn set_center_clamped_to_ground(&mut self, clamped: bool) {
        if self.center_clamped_to_ground() != clamped {
            self.transform.set_center_clamped_to_ground(clamped);
            self.on_update();
        }
    }

    /// Whether the center stands on the terrain.
    #[must_use]
    pub(crate) fn center_clamped_to_ground(&self) -> bool {
        self.transform.view().center_clamped_to_ground()
    }

    /// Hands the transform the terrain the camera stands on
    /// ([`Self::terrain_ground`]), and moves the camera onto it
    /// ([`Transform::follow_terrain`]).
    ///
    /// The moves report no camera change. A still image stops following the
    /// terrain after [`MAX_GROUND_MOVES_PER_STILL`] of them, though it still
    /// goes back to the flat map, and its updates still carry the newest
    /// ground, so its frame draws.
    fn follow_terrain(&mut self) {
        let ground = self.terrain_ground();
        let grounded = ground.as_ref().is_some_and(|ground| ground.elevation.is_some());
        self.transform.set_terrain(ground);
        let still = self.mode != MapMode::Continuous && self.still_image == StillImage::Pending;
        if still && grounded && self.ground_moves >= MAX_GROUND_MOVES_PER_STILL {
            return;
        }
        if self.transform.follow_terrain() && still && grounded {
            self.ground_moves += 1;
            if self.ground_moves == MAX_GROUND_MOVES_PER_STILL {
                tracing::warn!(
                    target: log_target::RENDER,
                    "The camera didn't settle on the terrain: the still image shows it where it last moved"
                );
            }
        }
    }

    /// The terrain the camera stands on: the ground the renderer last drew,
    /// while the style has terrain outside tile mode, on every projection;
    /// else none, which turns the camera's rules over terrain off.
    fn terrain_ground(&mut self) -> Option<TerrainGround> {
        // The renderer tells of the ground only after it draws an update
        // without it, so the map, which owns the style, lets go first.
        if self.style.terrain().is_none() {
            self.elevation = None;
        }
        self.terrain_applies()
            .then(|| TerrainGround { elevation: self.elevation.clone(), clamped: self.center_clamped_to_ground() })
    }

    /// Whether the style's terrain applies: it has terrain, outside tile
    /// mode, on every projection.
    fn terrain_applies(&self) -> bool {
        self.style.terrain().is_some() && self.mode != MapMode::Tile
    }

    /// The ground of the style's terrain as the renderer last drew it, which
    /// the camera stands on and the map's conversions meet
    /// ([`pixel_for_lat_lng`](Self::pixel_for_lat_lng)). `None` while the
    /// map draws flat: without terrain, in tile mode, and until the renderer
    /// draws the terrain.
    #[must_use]
    pub fn ground(&self) -> Option<Arc<dyn Elevation>> {
        self.elevation.clone().filter(|_| self.terrain_applies())
    }

    /// Grows with each change to the map's state: each call that changes it,
    /// and each change that loading, rendering and animations make.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Counts the updates that the map has published for its renderer.
    /// An update that a command group holds back counts when it shows.
    #[must_use]
    pub fn update_generation(&self) -> u64 {
        self.updates.generation()
    }

    /// The generation of the update that shows the map's changes so far:
    /// [`update_generation`](Self::update_generation), or while a command
    /// group holds an update back, the one that the outermost group's end
    /// shows.
    #[must_use]
    pub fn pending_update_generation(&self) -> u64 {
        self.updates.pending_generation()
    }

    /// Copies the map's state.
    #[must_use]
    pub fn snapshot(&self) -> MapSnapshot {
        let transform = &self.transform;
        let state = transform.state();
        let free_camera = state.view().free_camera_options();
        MapSnapshot {
            generation: self.generation,
            update_generation: self.updates.generation(),
            fully_loaded: self.is_fully_loaded(),
            gesture_in_progress: transform.is_gesture_in_progress(),
            transition_in_progress: transform.in_transition(),
            tile: self.tile,
            bounds: CameraBounds {
                bounds: state.limits().bounds,
                constrain_mode: state.limits().constrain_mode,
                min_zoom: state.min_zoom(),
                max_zoom: state.limits().max_zoom,
                min_pitch: mln_style::math::rad2deg(state.limits().min_pitch),
                max_pitch: state.limits().max_pitch.to_degrees(),
                bearing: state.limits().bearing,
                globe_pan_mode: state.limits().globe_pan_mode,
                elasticity: state.limits().elasticity,
            },
            free_camera: FreeCamera {
                position: free_camera.position.unwrap_or_default(),
                orientation: free_camera.orientation.unwrap_or_default(),
            },
            view: state.view().map_view(self.scale_factor),
            globe_rendering: state.view().is_globe(),
            north_direction: state.view().north_direction(),
            host_transition: self.style.host_transition_settings(),
        }
    }

    fn is_fully_loaded(&self) -> bool {
        self.style_loaded() && self.renderer_fully_loaded
    }

    /// Logs the style's sources and their state.
    ///
    /// The dump is text for people to read, a fixed sequence of lines that the
    /// C API's hosts and tests read as records, so each line carries its
    /// values in its message rather than in fields.
    pub fn dump_debug_logs(&self) {
        let rule = "-".repeat(80);
        tracing::info!(target: log_target::GENERAL, "{rule}");
        tracing::info!(target: log_target::GENERAL, "styleURL: {}", self.loader.url().unwrap_or_default());
        for source in self.style.sources().iter() {
            tracing::info!(target: log_target::GENERAL, "Source::id: {}", source.id());
            tracing::info!(
                target: log_target::GENERAL,
                "Source::loaded: {}",
                i32::from(self.loader.source_loaded(source.id()))
            );
        }
        tracing::info!(target: log_target::GENERAL, "{rule}");
        if let Some(attached) = self.attached.as_ref() {
            attached.session.dump_debug_logs();
        }
    }
}

/// The settings that [`Map::apply_settings`] changes atomically. Each `None`,
/// and each member of the options that is `None`, keeps the map's current
/// setting.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MapSettings {
    pub viewport: ViewportOptions,
    pub tiles: TileOptions,
    pub bounds: BoundOptions,
    /// The curve that eases the style's property transitions.
    pub transition_easing: Option<mln_style::expression::CubicBezierInterpolator>,
    /// Whether symbols fade in and out as their placements change.
    pub placement_transitions: Option<bool>,
}

/// Summary of one layer in a map's style, returned by [`Map::layer_infos`].
#[derive(Clone, Debug, PartialEq)]
pub struct LayerInfo {
    pub id: String,
    /// The layer's [type](https://maplibre.org/maplibre-style-spec/layers/#type),
    /// such as `"fill"`.
    pub layer_type: &'static str,
    /// The source's ID, for a layer that takes one.
    pub source_id: Option<String>,
    /// The layer of a vector source that the layer draws.
    pub source_layer: Option<String>,
    pub min_zoom: Option<f64>,
    pub max_zoom: Option<f64>,
    pub visible: bool,
}

impl Map {
    /// Applies every setting populated in `settings` atomically. When bounds or
    /// settings affecting the lowest zoom (`viewport.north_orientation`) are
    /// set, validates them against the resulting viewport before mutating
    /// anything.
    pub fn apply_settings(&mut self, settings: &MapSettings) -> Result<(), Error> {
        let sets_viewport = settings.viewport != ViewportOptions::default();
        let sets_bounds = settings.bounds != BoundOptions::default();
        let sets_lowest_zoom = settings.viewport.north_orientation.is_some();
        if sets_bounds || sets_lowest_zoom {
            self.check_bounds_with_viewport(&settings.viewport, &settings.bounds)?;
        }
        if sets_viewport {
            self.set_viewport_options(&settings.viewport);
        }
        if sets_bounds {
            self.set_bounds(&settings.bounds)?;
        }
        if settings.tiles != TileOptions::default() {
            self.set_tile_options(&settings.tiles);
        }
        if settings.transition_easing.is_some() || settings.placement_transitions.is_some() {
            let current = self.style().host_transition_settings();
            self.set_host_transition_settings(HostTransitionSettings {
                easing: settings.transition_easing.or(current.easing),
                placement_transitions: settings.placement_transitions.unwrap_or(current.placement_transitions),
            });
        }
        Ok(())
    }

    /// Applies a gesture `delta` after filtering continuous axes through
    /// `detents` (`[zoom, bearing, pitch]`) against the map's live camera pose.
    pub fn apply_gesture_delta(
        &mut self,
        delta: &CameraDelta,
        detents: [Option<crate::gestures::Detent>; 3],
    ) -> Result<CameraCommandId, Error> {
        let camera = CameraOptions::from(self.camera());
        let filtered = crate::gestures::apply_detents(&camera, delta, detents);
        self.apply_camera_delta(&filtered).map_err(|error| Error::invalid_argument(error.to_string()))
    }

    /// The style's layers, from bottom to top.
    #[must_use]
    pub fn layer_infos(&self) -> Vec<LayerInfo> {
        self.style
            .layers()
            .map(|layer| LayerInfo {
                id: layer.id().to_owned(),
                layer_type: layer.info().name,
                source_id: Some(layer.source_id()).filter(|id| !id.is_empty()).map(str::to_owned),
                source_layer: Some(layer.source_layer()).filter(|id| !id.is_empty()).map(str::to_owned),
                min_zoom: Some(layer.min_zoom()).filter(|zoom| zoom.is_finite()),
                max_zoom: Some(layer.max_zoom()).filter(|zoom| zoom.is_finite()),
                visible: layer.visibility() != mln_style::types::VisibilityType::None,
            })
            .collect()
    }

    /// Moves a layer below `before_layer_id`, or above every layer when `None`.
    pub fn move_style_layer(&mut self, layer_id: &str, before_layer_id: Option<&str>) -> Result<(), Error> {
        self.edit_loaded_style(|style| style.move_layer(layer_id, before_layer_id))
    }

    /// Serializes source `source_id` as a style JSON object (including any
    /// attribution reported by its source type, such as loaded TileJSON), or
    /// `None` when the style has no such source.
    #[must_use]
    pub fn source_json(&self, source_id: &str) -> Option<String> {
        self.source(source_id).map(|source| serialize_source_json(&self.registry, source).to_string())
    }

    /// Serializes all style sources as a JSON object keyed by source ID in
    /// style order.
    #[must_use]
    pub fn sources_json(&self) -> String {
        let sources =
            self.sources().map(|source| (source.id().to_owned(), serialize_source_json(&self.registry, source)));
        serde_json::Value::Object(sources.collect()).to_string()
    }
}

fn serialize_source_json(registry: &Registry, source: &Source) -> serde_json::Value {
    let mut json = source.serialize();
    if let (Some(attribution), serde_json::Value::Object(members)) =
        (registry.source_attribution(source).filter(|attribution| !attribution.is_empty()), &mut json)
    {
        members.insert("attribution".to_owned(), attribution.into());
    }
    json
}

/// The ids of the sources that are in both `before` and `after`, as the same
/// instance, and changed from one to the other, in `after`'s order.
fn changed_sources(before: &Style, after: &Style) -> Vec<String> {
    let (old, new) = (before.sources(), after.sources());
    if Arc::ptr_eq(old, new) {
        return Vec::new();
    }
    new.iter()
        .filter(|source| {
            old.get(source.id()).is_some_and(|old| old.instance() == source.instance() && !Source::ptr_eq(old, source))
        })
        .map(|source| source.id().to_owned())
        .collect()
}

/// `current` with the limits that `options` sets.
fn merged_limits(current: &CameraLimits, options: &BoundOptions) -> CameraLimits {
    CameraLimits {
        bounds: options.bounds.or(current.bounds),
        constrain_mode: options.constrain_mode.unwrap_or(current.constrain_mode),
        min_zoom: options.min_zoom.unwrap_or(current.min_zoom),
        max_zoom: options.max_zoom.unwrap_or(current.max_zoom),
        min_pitch: options.min_pitch.map_or(current.min_pitch, mln_style::math::deg2rad),
        max_pitch: options.max_pitch.map_or(current.max_pitch, crate::camera::PitchLimit::to_radians),
        bearing: options.bearing.unwrap_or(current.bearing),
        globe_pan_mode: options.globe_pan_mode.unwrap_or(current.globe_pan_mode),
        elasticity: options.elasticity.unwrap_or(current.elasticity),
    }
}

/// Resolves an evaluated style `definition` against `registry`, falling back
/// to Mercator when a name isn't registered or when `tile_mode` asks for a
/// spherical projection.
fn resolve_style_projection(
    definition: &ProjectionDefinition,
    registry: &StyleRegistry,
    tile_mode: bool,
) -> ViewProjection {
    let lookup = |name: &str| registry.projection(name).cloned().unwrap_or_else(MapProjection::mercator);
    let from = lookup(definition.from.as_str());
    let to = lookup(definition.to.as_str());
    if tile_mode && (from.is_spherical() || to.is_spherical()) {
        return ViewProjection::mercator();
    }
    ViewProjection::between(from, to, definition.transition).unwrap_or_else(|_| ViewProjection::mercator())
}
