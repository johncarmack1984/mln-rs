// The orchestrator owns the render sources and the tile store their tiles
// are in, and turns what the store reports into the renderer's events.

mod draws;
mod query;
mod sprites;
mod style;

use std::sync::{Arc, Weak};
use std::time::Duration;

use mln_gfx::gpu::{Gpu, ShaderKey};
use mln_style::collections::VecSet;
use mln_style::diff::{StyleDiff, sources_by_id};
use mln_style::expression::GlobalStateMap;
use mln_style::hash::HashMap;
use mln_style::property::evaluation::ZoomHistory;
use mln_style::time::Instant;
use mln_style::{Source, Style};

pub(crate) use self::draws::{MapPasses, PassCutoffs, step_opaque_cutoff};
use crate::camera::View;
use crate::draw::context::Context;
use crate::draw::projection::TileProjections;
use crate::draw::resources::Resources;
use crate::draw::store::TextureKey;
use crate::exec::pool::{Pool, TaskGroup};
use crate::image::image_store::ImageStore;
use crate::layer::feature_transform::TransformPlanning;
use crate::layer::layer_drawing::ChangedBuckets;
use crate::layer::layer_type::ErasedEvaluatedLayer;
use crate::layer::render_layer::{FrameSourceTiles, RenderLayer, SceneGeometry};
use crate::placement::Placements;
use crate::render::events::{RendererEvent, Repaint};
use crate::render::frame::Frame;
use crate::render::globe::depth_pass::GlobeDepthPass;
use crate::render::paint_parameters::DrawFrameEpochs;
use crate::render::shadow::{GroundShadowPass, ShadowPass};
use crate::render::shared_targets::{Routing, SharedTargets};
use crate::render::terrain::{DrapeStacks, RenderTerrain, TerrainElevation};
use crate::render::tile::{FoundTile, TileContent};
use crate::render::update_parameters::{HostExpressionEpochs, StillImageId, UpdateParameters};
use crate::source::render_source::RenderSource;
use crate::text::GlyphCache;
use crate::text::glyph_store::GlyphStore;
use crate::text::local_fonts::LocalGlyphs;
use crate::tile_store::inbox::Waker;
use crate::tile_store::source_tiles::SourceTiles;
use crate::tile_store::store::{StoreEvent, TileStore};
use crate::worker::job::SourceKey;
use crate::worker::tile_workers::PoolWorkers;
use crate::worker::worker_codec::RemoteWorkers;
use crate::{Registry, log_target};

/// The jobs in flight per thread of the pool.
const JOBS_PER_THREAD: usize = 2;

/// The jobs in flight on a pool without threads, whose host runs them
/// between its own work.
const JOBS_WITHOUT_THREADS: usize = 8;

/// Snapshot of the previous frame's draw-wide inputs, used to advance
/// [`DrawFrameEpochs`] once per frame rather than per layer.
pub(super) struct DrawFrameState {
    pub(super) view: View,
    pub(super) pixel_ratio_bits: u32,
    pub(super) renderable_size: mln_gfx::Size,
    pub(super) camera_moving: bool,
    pub(super) terrain: bool,
    pub(super) composites_with_frame_depth: bool,
    pub(super) ground: Option<(Weak<TerrainElevation>, Option<TextureKey>)>,
    pub(super) shadow_epoch: u64,
}

pub(crate) struct RenderOrchestrator {
    registry: Arc<Registry>,
    /// What the orchestrator and its stores reported since the renderer
    /// last took them, oldest first.
    events: Vec<RendererEvent>,

    zoom_history: ZoomHistory,
    /// How long the last update cross-fades for.
    cross_fade_duration: Duration,
    /// The still image request the last update was for.
    still_image: Option<StillImageId>,
    view: View,

    /// The sources' tiles, with the glyph and image stores their layouts
    /// resolve through and the atlas they pack them into.
    tile_store: TileStore,
    sprites: sprites::Frames,
    /// The tiles the frame's layers draw, as their updates found them, each
    /// layer's in a range of its own.
    found_tiles: Vec<FoundTile>,

    /// The version of the style the last update drew, or `None` before
    /// the first and after `clear_data`: no layers, sources or images.
    style: Option<Arc<Style>>,
    /// The style's sources in id order, the order of the per-source pass.
    sources_by_id: Vec<Source>,

    /// Render sources aligned 1-to-1 with `sources_by_id`; `None` for a source
    /// whose type the registry lacks.
    render_sources: Vec<Option<RenderSource>>,
    /// The render layers, in the style's order: a layer's index is its
    /// place in the drawing order. A layer whose type has no render layer
    /// has none.
    layers: Vec<Box<dyn RenderLayer>>,
    /// Index mapping between `layers` and `style.layer_list()`. Both stay
    /// empty while `layers` is 1-to-1 with `style.layer_list()` (the normal
    /// case where every style layer has a render layer).
    render_to_style: Vec<usize>,
    style_to_render: Vec<Option<usize>>,
    render_light: crate::render::light::RenderLight,
    render_sky: Option<crate::render::sky::RenderSky>,

    /// The placements of the layers that place, such as symbols.
    placements: Placements,
    background_layer_as_color: bool,
    /// The center's longitude at the last update, which tells a wrap jump.
    longitude: f32,
    tile_cache_enabled: bool,
    initial_load_complete: bool,

    /// Visible evaluated layers per source, aligned with `sources_by_id`.
    filtered_layers_by_source: Vec<Vec<Arc<dyn ErasedEvaluatedLayer>>>,
    /// Whether `filtered_layers_by_source[source_idx]` must be rebuilt before
    /// updating that source.
    source_filtered_dirty: Vec<bool>,
    /// The indexes in `layers` of each source's layers, aligned with
    /// `sources_by_id`, in style order.
    layers_by_source: Vec<Vec<usize>>,
    /// The indexes in `layers` of layers without a source (`SourceKind::None`),
    /// in style order.
    no_source_layers: Vec<usize>,
    /// The source index in `sources_by_id` for each render layer in `layers`,
    /// or `None` when the layer has no source or its source isn't in the style.
    layer_source_index: Vec<Option<usize>>,
    /// The placement participant index for each render layer in `layers`, or
    /// `None` for layer types that do not participate in placement.
    layer_placement: Vec<Option<usize>>,
    /// Whether the cached layer/source/placement lookup tables must be rebuilt.
    layer_maps_dirty: bool,

    thread_pool: TaskGroup,
    /// Deferred drops (`drop_on_workers`), kept in a lane of their own so
    /// still images can drain them without waiting on unrelated tile or glyph
    /// work.
    drops: TaskGroup,

    global_state: Option<Arc<GlobalStateMap>>,
    last_camera: Option<mln_style::expression::CameraContext>,
    host_expression_epochs: Arc<HostExpressionEpochs>,

    globe_depth_pass: GlobeDepthPass,
    sky_pass: crate::render::sky_pass::SkyPass,
    shadow_pass: ShadowPass,
    ground_shadow_pass: GroundShadowPass,
    terrain: RenderTerrain,
    /// The frame's stacks of draped layers, whose surfaces the translucent
    /// pass draws among the layers; none without terrain.
    stacks: DrapeStacks,
    /// The registry's routes of the version of the style the last update
    /// drew.
    routing: Routing,
    /// The registry's feature transform attachments for the current style.
    transform_plan: TransformPlanning,
    /// The shared targets, and the frame's routes and reads of them.
    shared: SharedTargets,
    /// The storage of the last drawn frame's tile projections, which the
    /// next frame's transform takes.
    tile_projections: TileProjections,
    /// Frame-wide epochs and previous frame snapshot for retaining unchanged
    /// layer draws across frames.
    draw_epochs: DrawFrameEpochs,
    draw_frame_state: Option<DrawFrameState>,

    /// Last, so that they drop after the fields above: the render sources'
    /// tiles free their data on the thread pool (`drop_on_workers`).
    _wait_for_thread_pool: WaitOnDrop,
    _wait_for_drops: WaitOnDrop,
}

impl RenderOrchestrator {
    /// Keeps the storage of `frame`'s tile projections, which drew, for the
    /// next frame.
    pub(crate) fn recycle_tile_projections(&mut self, frame: Frame) {
        self.tile_projections = frame.transform.tile_projections.recycle();
    }

    /// Forces every layer to rebuild its draws on the next frame, e.g. after a
    /// failed frame submission.
    pub(crate) fn invalidate_layer_draws(&mut self) {
        self.draw_epochs.base = self.draw_epochs.base.wrapping_add(1);
        self.draw_frame_state = None;
    }

    /// Invalidates cached offscreen passes (shadow depth and static
    /// ground depth) after a failed render or submission.
    pub(crate) fn invalidate_cached_passes(&mut self) {
        self.shadow_pass.invalidate();
        self.terrain.invalidate_ground_depth();
    }

    /// An orchestrator whose background work runs in a group of its own on
    /// `pool`, which its drop waits for, and whose tiles and glyphs call
    /// `waker` for an update (see `Renderer::with_glyph_cache`).
    #[expect(clippy::too_many_arguments, reason = "the renderer supplies the device limit and the shared services")]
    pub(crate) fn new(
        background_layer_as_color: bool,
        max_texture_size: u32,
        local_glyphs: LocalGlyphs,
        glyph_cache: Arc<GlyphCache>,
        font_face_engine: Arc<dyn crate::text::font_face_engine::FontFaceEngine>,
        registry: Arc<Registry>,
        waker: Waker,
        pool: &Pool,
    ) -> Self {
        let thread_pool = TaskGroup::new(pool);
        let drops = TaskGroup::new(pool);
        let glyph_store =
            GlyphStore::new(local_glyphs, glyph_cache, thread_pool.clone(), font_face_engine, Arc::clone(&waker));
        let jobs = match pool.threads() {
            0 => JOBS_WITHOUT_THREADS,
            threads => JOBS_PER_THREAD.saturating_mul(threads),
        };
        let pool_workers = PoolWorkers::new(thread_pool.clone(), jobs);
        let tile_store = TileStore::new(
            Box::new(pool_workers),
            glyph_store,
            ImageStore::default(),
            max_texture_size,
            Arc::clone(&registry),
            drops.clone(),
            waker,
        );
        let placements = Placements::new(&registry);
        RenderOrchestrator {
            registry,
            events: Vec::new(),
            zoom_history: ZoomHistory::default(),
            cross_fade_duration: Duration::ZERO,
            still_image: None,
            view: View::default(),
            tile_store,
            sprites: sprites::Frames::default(),
            placements,
            found_tiles: Vec::new(),
            style: None,
            sources_by_id: Vec::new(),
            render_sources: Vec::new(),
            layers: Vec::new(),
            render_to_style: Vec::new(),
            style_to_render: Vec::new(),
            render_light: crate::render::light::RenderLight::new(Arc::default()),
            render_sky: None,
            background_layer_as_color,
            longitude: 0.0,
            tile_cache_enabled: true,
            initial_load_complete: false,
            filtered_layers_by_source: Vec::new(),
            source_filtered_dirty: Vec::new(),
            layers_by_source: Vec::new(),
            no_source_layers: Vec::new(),
            layer_source_index: Vec::new(),
            layer_placement: Vec::new(),
            layer_maps_dirty: true,
            tile_projections: TileProjections::default(),
            draw_epochs: DrawFrameEpochs::default(),
            draw_frame_state: None,
            _wait_for_thread_pool: WaitOnDrop(thread_pool.clone()),
            _wait_for_drops: WaitOnDrop(drops.clone()),
            thread_pool,
            drops,
            global_state: None,
            last_camera: None,
            host_expression_epochs: Arc::default(),
            globe_depth_pass: GlobeDepthPass::default(),
            sky_pass: crate::render::sky_pass::SkyPass::default(),
            shadow_pass: ShadowPass::default(),
            ground_shadow_pass: GroundShadowPass::default(),
            terrain: RenderTerrain::default(),
            stacks: DrapeStacks::default(),
            routing: Routing::default(),
            transform_plan: TransformPlanning::default(),
            shared: SharedTargets::default(),
        }
    }

    /// Runs the tiles' jobs in `workers` (by default on the thread
    /// pool). The jobs in flight elsewhere run again there.
    pub(crate) fn set_tile_workers(&mut self, workers: RemoteWorkers) {
        self.tile_store.set_workers(Box::new(workers));
    }

    /// What the orchestrator and its stores reported since the last call,
    /// oldest first.
    pub(crate) fn take_events(&mut self) -> Vec<RendererEvent> {
        std::mem::take(&mut self.events)
    }

    /// The first phase of a frame: brings the orchestrator to
    /// `update_parameters` and returns the frame for the encode, or `None`
    /// for a still image that hasn't loaded yet, which isn't drawn.
    ///
    /// It applies what changed in the style since the version the last
    /// update drew, evaluates the layers, updates the sources' tiles and
    /// their feature state, chooses the layers the frame draws and gives
    /// them their tiles, places the symbols and brings the symbol buckets
    /// to the placement. The encode then changes none of this: it changes
    /// only what draws it on the GPU, uploading the tiles' atlas and
    /// buckets and making the layers' draws.
    pub(crate) fn update(&mut self, update_parameters: &Arc<UpdateParameters>) -> Option<Frame> {
        let mut frame =
            Frame::new(&update_parameters.view, update_parameters.camera_moving, update_parameters.time_point);
        frame.background_color = update_parameters.clear_color;
        frame.transform.tile_projections = std::mem::take(&mut self.tile_projections);
        let camera_changed = self.last_camera.is_some_and(|prev| prev != update_parameters.view.camera_context());
        let mut clock = self.advance_clock(update_parameters);
        let style = &update_parameters.style;

        self.tile_store.glyphs().set_url(style.glyph_url());
        let faces_changed = self.tile_store.glyphs().set_font_faces(update_parameters.font_faces.clone());
        self.tile_store.set_file_source(update_parameters.file_source.clone());

        // What arrived for the tiles before the sources update, so that a
        // tile laid out since the last update renders in this one.
        let budget_ingest = clock.continuous
            && update_parameters.still_image.is_none()
            && (self.initial_load_complete || update_parameters.camera_moving || camera_changed);
        self.tile_store.begin_update_ingest(budget_ingest);
        self.receive_tiles();
        self.tile_store.mark_update_ingested();

        self.update_light_and_sky(style, &mut clock);
        frame.light = self.render_light.evaluated().clone();
        frame.sky = self.render_sky.as_ref().map(|render_sky| render_sky.evaluated().clone());

        // The previous sources may hold the last references to replaced
        // data, such as a GeoJSON source's index, which can take
        // milliseconds to free. The workers drop them once this update has
        // moved the render sources and their tiles to the new ones. Declared
        // before the diff, which holds previous sources too, so that it
        // drops after the diff. The previous version itself drops here, on
        // the render thread, with its layers and images.
        let previous_sources = self.style.as_ref().map(|previous| previous.sources());
        let sources_changed = previous_sources.is_none_or(|previous| !Arc::ptr_eq(previous, style.sources()));
        let _previous_sources = previous_sources
            .filter(|_| sources_changed)
            .map(|previous| DropOnWorkers::new(Arc::clone(previous), self.drops.clone()));
        let StyleDiff { layers: layer_changes, sources: source_diff, images: image_diff } =
            StyleDiff::between(self.style.as_deref(), style);
        let previous_sources_by_id =
            sources_changed.then(|| std::mem::replace(&mut self.sources_by_id, sources_by_id(style.sources())));
        let style_changed = self.style.as_ref().is_none_or(|previous| !Arc::ptr_eq(previous, style));
        if faces_changed || (style_changed && self.style.as_ref().is_none_or(|old| old.sprites() != style.sprites())) {
            self.tile_store.set_sprites(style.sprites());
        }
        self.style = Some(Arc::clone(style));
        let layers = Arc::clone(style.layer_list());

        self.apply_image_diff(&image_diff, update_parameters.sprite_loaded);
        if self.tile_store.atlas().set_frames(&update_parameters.image_frames) {
            self.terrain.redraw_drapes();
        }
        self.tile_store.images_mut().set_frames(&update_parameters.image_frames);
        // The drapes' keys don't tell what the style's images draw.
        if self.draw_epochs.images != self.tile_store.images().images_version() {
            self.terrain.redraw_drapes();
            self.draw_epochs.images = self.tile_store.images().images_version();
        }

        self.apply_layer_changes(&layer_changes, &layers, &clock);
        if style_changed && (style.registry().experimental_style() || !self.routing.is_empty()) {
            self.routing = Routing::of(style, |style_index| self.render_index_of(style_index));
            // The frame's draws route only while the routing has routes.
            if self.routing.is_empty() {
                for layer in &mut self.layers {
                    layer.set_route(None);
                }
            }
        }
        let feature_transforms = self.registry.feature_transforms();
        if !feature_transforms.is_empty() && style_changed {
            self.transform_plan = TransformPlanning::of(feature_transforms, style);
        }
        if self.layer_maps_dirty || sources_changed || layer_changes.order_changed || !layer_changes.is_empty() {
            self.rebuild_layer_maps();
        }
        let constants_mask_changed = self.evaluate_layers(&layer_changes, &mut clock);
        self.apply_source_diff(previous_sources_by_id, &source_diff, update_parameters);
        let mut image_source_changed = false;
        for (style_source, source) in self.sources_by_id.iter().zip(&mut self.render_sources) {
            if let Some(source) = source {
                image_source_changed |=
                    source.set_image_frame(update_parameters.image_source_frames.get(style_source.id()));
            }
        }
        if image_source_changed {
            self.terrain.redraw_drapes();
        }

        // A still image fails at the first resource error, and nothing
        // requests a failed resource again on its own: each new still image
        // retries them instead of waiting on them or rendering without them.
        let new_still = !clock.continuous
            && update_parameters.still_image.is_some()
            && update_parameters.still_image != self.still_image;
        self.tile_store.set_still_mode(!clock.continuous && update_parameters.still_image.is_some(), new_still);
        if new_still {
            self.still_image = update_parameters.still_image;
            // A tile laid out without the glyphs of a failed range lays out
            // again, which requests the range again.
            self.tile_store.retry_failed();
        }
        self.view = update_parameters.view.clone();

        // When the view's center crosses the antimeridian, shift wrap-keyed
        // state across the tile store, terrain drapes, placements, and layers
        // before sources update their covers so fade timers and cached draws
        // carry across the jump.
        let longitude = update_parameters.view.world_copy_longitude() as f32;
        let wrap_delta = ((longitude - self.longitude) / 360.0).round() as i16;
        self.longitude = longitude;
        if wrap_delta != 0 {
            self.tile_store.shift_rendered_wraps(wrap_delta);
            self.terrain.handle_wrap_jump();
            self.placements.handle_wrap_jump(wrap_delta);
            for layer in &mut self.layers {
                layer.handle_wrap_jump(wrap_delta);
            }
        }

        // The terrain's cover is made of its DEM's, which the DEM's origin
        // makes of its source as the style has it now.
        let style = &update_parameters.style;
        if let Some(terrain) = style.terrain()
            && let Some(style_source) = style.source(&terrain.source)
            && let Some(source_idx) = self.source_index_of(&terrain.source)
            && let Some(source) = self.render_sources.get_mut(source_idx).and_then(Option::as_mut)
        {
            source.update_origin(&mut self.tile_store, style_source, update_parameters);
        }
        let (store, sources_by_id, render_sources) = (&self.tile_store, &self.sources_by_id, &self.render_sources);
        let dem = |id: &str| store.source(render_source_in(sources_by_id, render_sources, id)?.tiles()?);
        frame.terrain = self.terrain.update(update_parameters, dem).is_some();
        let will_render = self.update_sources(
            update_parameters,
            &layers,
            &layer_changes,
            &constants_mask_changed,
            &clock,
            &mut frame,
        );
        if new_still {
            self.tile_store.retry_active_layer_resources();
        }
        let (store, sources_by_id, render_sources) = (&self.tile_store, &self.sources_by_id, &self.render_sources);
        let dem = |id: &str| store.source(render_source_in(sources_by_id, render_sources, id)?.tiles()?);
        let grounded = self.terrain.bind(dem, update_parameters, &mut self.events);

        #[cfg(feature = "bench")]
        crate::bench::observe_cover(&self.view, &self.tile_store);

        // A synchronous source's tile laid out by its answer isn't in this
        // update's render tiles yet: the next update has it.
        let answered = self.tile_store.drive();
        self.forward_store_events();
        if answered {
            self.events.push(RendererEvent::Invalidate);
        }

        let tile_store = &mut self.tile_store;
        let mut paint_resources_settled = true;
        let last_volume =
            self.layers.iter().zip(&will_render).rposition(|(layer, &visible)| {
                visible && layer.geometry() == SceneGeometry::Volume && !layer.is_routed()
            });
        for (index, (layer, will_render)) in self.layers.iter_mut().zip(will_render).enumerate() {
            let evaluated = &*layer.base().evaluated_properties;
            if will_render && evaluated.entry().draws_heights() {
                let range = self
                    .layer_source_index
                    .get(index)
                    .copied()
                    .flatten()
                    .and_then(|src| self.render_sources.get(src)?.as_ref())
                    .and_then(RenderSource::tiles)
                    .and_then(|key| tile_store.source(key))
                    .and_then(|tiles| tiles.height_range(evaluated));
                layer.set_height_range(range, last_volume.is_some_and(|last| index < last));
            }
            if layer.is_renderable() != will_render {
                layer.set_renderable(will_render);
            }
            paint_resources_settled &= layer.update_paint_resources(will_render, new_still, &mut |layer_type, refs| {
                tile_store.hold_resources(layer_type, refs)
            });
        }
        self.forward_store_events();

        // A frame whose camera would move on the terrain's current ground
        // isn't complete: the map answers the new ground with an update, and
        // a still image draws only the frame of an update that stands on it.
        frame.loaded = update_parameters.style_loaded
            && !answered
            && !self.tile_store.has_pending_replies()
            && grounded
            && paint_resources_settled
            && self.is_loaded();
        if frame.loaded && !self.tile_store.waiting_for_layer_images() {
            self.initial_load_complete = true;
        }
        if !clock.continuous && !frame.loaded {
            return None;
        }

        // The buckets whose vertex data the frame's feature state and symbol
        // placement change, which the draws that copied it copy again.
        let mut changed_buckets = ChangedBuckets::default();
        self.update_render_tiles(&mut frame, &mut changed_buckets);
        self.update_layer_tiles(update_parameters, &frame);

        frame.symbols_started = Instant::now();
        let placed = self.place(update_parameters, &mut frame);

        if frame.repaint != Repaint::Now && frame.loaded {
            // Ask the app to remove the unused images it added once the map
            // is fully loaded and there are no ongoing transitions.
            if self.tile_store.images().exceeds_cache_size_limit() {
                let used = self.tile_store.images_used();
                self.tile_store.images_mut().reduce_memory_use(&used);
                self.events.extend(self.tile_store.take_resource_events());
            }
        }

        // The buckets of the layers that place, and of those that draw
        // buckets other layers place, follow the placement.
        self.sprites.active.clear();
        self.placements.update(
            &frame.transform.view,
            update_parameters.mode,
            placed,
            &self.tile_store,
            &mut changed_buckets,
            &mut self.sprites.active,
        );
        if !changed_buckets.is_empty() {
            for layer in &mut self.layers {
                layer.mark_changed(&changed_buckets);
            }
            self.terrain.mark_changed(&changed_buckets);
        }

        Some(frame)
    }

    pub(crate) fn clear_data(&mut self) {
        // The next update finds every layer, source and image added. The
        // global state, light and sky stay, so the next update doesn't
        // transition them again.
        self.style = None;
        self.initial_load_complete = false;
        self.sources_by_id.clear();
        self.routing = Routing::default();
        self.transform_plan = TransformPlanning::default();

        self.render_sources.clear();
        self.tile_store.clear();
        self.sprites = sprites::Frames::default();
        self.leave_layers();

        self.placements.forget_buckets();

        self.tile_store.images_mut().clear();
        self.tile_store.glyphs().evict(&VecSet::new());
        self.shadow_pass.clear();
        self.ground_shadow_pass.clear();
        self.terrain.clear_data(&mut self.events);
    }

    /// Whether the initial style and viewport tiles have finished loading.
    pub(crate) fn initial_load_complete(&self) -> bool {
        self.initial_load_complete
    }

    /// Adds to `keys` the keys of the shaders the render layers are likely to
    /// draw with in frames on the globe if `globe`, over terrain if `terrain`,
    /// of those that haven't added them ([`RenderLayer::add_shaders`]).
    /// Currently renderable layers are queued first so the active view gets
    /// compiler priority; when `prewarm_deferred` is true (interactive
    /// continuous maps once initial load completes or the camera moves),
    /// remaining visible out-of-zoom and zoom-faded layers follow so zooming
    /// into their range does not stall on shader compilation.
    #[expect(clippy::too_many_arguments, reason = "per-frame shader environment flags")]
    pub(crate) fn add_shaders(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        globe: bool,
        terrain: bool,
        allow_shadows: bool,
        prewarm_deferred: bool,
        keys: &mut Vec<ShaderKey>,
    ) {
        let light = self.render_light.evaluated();
        let light_casts_shadows =
            allow_shadows && *light.shadow_intensity.uniform() > 0.0 && *light.intensity.uniform() > 0.0;
        let shadows = light_casts_shadows
            && (terrain || self.layers.iter().any(|layer| layer.is_renderable() && layer.casts_shadow()));
        let ground_lighting = *light.ground_lighting_mix.uniform() > 0.0;
        let env = crate::layer::render_layer::ShaderEnv { globe, terrain, shadows, ground_lighting };
        for layer in self.layers.iter_mut().filter(|layer| layer.is_renderable()) {
            layer.add_shaders(Resources::new(&mut *gpu, &mut *context), env, false, keys);
        }
        let frame_variant = if globe {
            mln_gfx::projection_variant::ProjectionVariant::Globe
        } else {
            mln_gfx::projection_variant::ProjectionVariant::Mercator
        };
        let uniforms = crate::draw::Uniforms::default();
        let push_terrain = |context: &Context, keys: &mut Vec<ShaderKey>, with_shadows: bool| {
            if terrain && (with_shadows || ground_lighting) {
                let mut key = context.shader_key(&crate::render::terrain::programs::TERRAIN, uniforms, frame_variant);
                if with_shadows {
                    key = key.with_define(
                        crate::render::terrain::programs::TERRAIN.define(crate::render::shadow::SHADOWS_DEFINE),
                    );
                }
                if ground_lighting {
                    key = key.with_define(
                        crate::render::terrain::programs::TERRAIN
                            .define(crate::render::terrain::programs::LIGHTING_DEFINE),
                    );
                }
                keys.push(key);
            }
        };
        if globe {
            keys.push(context.shader_key(
                &crate::shaders::programs::GLOBE_DEPTH,
                uniforms,
                mln_gfx::projection_variant::ProjectionVariant::Globe,
            ));
        }
        if shadows && !terrain {
            keys.push(context.shader_key(&crate::render::shadow::programs::GROUND_SHADOW, uniforms, frame_variant));
        }
        if self.render_sky.is_some() {
            keys.push(context.shader_key(
                &crate::shaders::programs::SKY,
                uniforms,
                mln_gfx::projection_variant::ProjectionVariant::Mercator,
            ));
            if globe {
                keys.push(context.shader_key(
                    &crate::shaders::programs::ATMOSPHERE,
                    uniforms,
                    mln_gfx::projection_variant::ProjectionVariant::Globe,
                ));
            }
        }
        push_terrain(context, keys, shadows);
        if prewarm_deferred {
            let deferred_shadows = shadows
                || (light_casts_shadows
                    && self.layers.iter().any(|layer| {
                        layer.base().style.base().visibility != mln_style::types::VisibilityType::None
                            && layer.casts_shadow()
                    }));
            let deferred_env = crate::layer::render_layer::ShaderEnv { shadows: deferred_shadows, ..env };
            let backdrop_layer = (self.background_layer_as_color && !globe && !terrain && self.render_sky.is_none())
                .then(|| self.render_index_of(0))
                .flatten()
                .filter(|&index| {
                    let layer = &self.layers[index];
                    layer.base().style.info().source == mln_style::layer::SourceKind::None
                        && !layer.is_renderable()
                        && layer.base().evaluation.solid.is_some()
                });
            for (index, layer) in self.layers.iter_mut().enumerate() {
                if layer.base().style.base().visibility == mln_style::types::VisibilityType::None
                    || backdrop_layer == Some(index)
                {
                    continue;
                }
                layer.add_shaders(Resources::new(&mut *gpu, &mut *context), deferred_env, true, keys);
            }
            if deferred_shadows && !shadows {
                if terrain {
                    push_terrain(context, keys, true);
                } else {
                    keys.push(context.shader_key(
                        &crate::render::shadow::programs::GROUND_SHADOW,
                        uniforms,
                        frame_variant,
                    ));
                }
            }
        }
    }

    /// Drops every render layer, and the shared targets.
    pub(crate) fn leave_layers(&mut self) {
        self.layers.clear();
        self.render_to_style.clear();
        self.style_to_render.clear();
        self.filtered_layers_by_source.clear();
        self.source_filtered_dirty.clear();
        self.layers_by_source.clear();
        self.no_source_layers.clear();
        self.layer_source_index.clear();
        self.layer_placement.clear();
        self.layer_maps_dirty = true;
        self.shared.lose();
    }

    /// Drops retained dynamic image frames and queued GPU copies on context loss.
    pub(crate) fn clear_gpu_frames(&mut self) {
        self.sprites = sprites::Frames::default();
        self.tile_store.atlas().clear_frames();
        self.tile_store.images_mut().clear_frames();
        for source in self.render_sources.iter_mut().flatten() {
            source.clear_gpu_frames();
        }
    }

    /// The index in `style.layer_list()` for `self.layers[render_index]`.
    #[inline]
    pub(super) fn style_index_of(&self, render_index: usize) -> usize {
        if self.style_to_render.is_empty() { render_index } else { self.render_to_style[render_index] }
    }

    /// The index in `self.layers` for `style.layer_list()[style_index]`, if it
    /// has a render layer.
    #[inline]
    pub(super) fn render_index_of(&self, style_index: usize) -> Option<usize> {
        if self.style_to_render.is_empty() {
            (style_index < self.layers.len()).then_some(style_index)
        } else {
            self.style_to_render.get(style_index).copied().flatten()
        }
    }

    /// Drops the attached tile workers without scheduling replacement work, for
    /// browser context loss / abandonment paths where teardown is non-blocking.
    #[cfg(target_family = "wasm")]
    pub(crate) fn release_tile_workers(&mut self) {
        self.tile_store.release_workers();
    }

    /// Takes in what arrived for the tiles, and starts the jobs that it
    /// makes ready.
    pub(crate) fn receive_tiles(&mut self) {
        self.tile_store.receive();
        self.tile_store.drive();
        self.forward_store_events();
    }

    /// Resets the per-frame tile ingestion budget after a frame finishes.
    pub(crate) fn reset_ingest_budget(&mut self) {
        self.tile_store.reset_ingest_budget();
    }

    /// Turns what the tile store and its image and glyph stores reported
    /// into the renderer's events.
    fn forward_store_events(&mut self) {
        self.events.extend(self.tile_store.take_resource_events());
        for event in self.tile_store.take_events() {
            match event {
                StoreEvent::Changed => self.events.push(RendererEvent::Invalidate),
                StoreEvent::Error { source, tile, error } => {
                    tracing::error!(
                        target: log_target::STYLE,
                        tile = %tile,
                        source_id = %source,
                        error = %error,
                        "Failed to load a tile"
                    );
                    self.events.push(RendererEvent::ResourceError(error));
                    // A failed tile is done loading, and its parents or
                    // children may stand in for it, as when it changes: a
                    // continuous map needs a frame to see that, or it never
                    // reports that it finished loading. The error goes
                    // first, so the still image it fails isn't rendered
                    // again.
                    self.events.push(RendererEvent::Invalidate);
                }
                StoreEvent::Action { op, tile, source } => {
                    self.events.push(RendererEvent::TileAction { op, id: tile, source_id: source });
                }
            }
        }
    }

    /// The index of source `id` in `self.sources_by_id` and `self.render_sources`.
    pub(super) fn source_index_of(&self, id: &str) -> Option<usize> {
        self.sources_by_id.binary_search_by(|style_source| style_source.id().cmp(id)).ok()
    }

    /// The render source for `id`, if it exists.
    pub(super) fn render_source(&self, id: &str) -> Option<&RenderSource> {
        render_source_in(&self.sources_by_id, &self.render_sources, id)
    }

    /// The tiles of source `id`, if it has any.
    fn source_tiles(&self, id: &str) -> Option<&SourceTiles> {
        self.tile_store.source(self.render_source(id)?.tiles()?)
    }

    fn source_tiles_mut(&mut self, id: &str) -> Option<&mut SourceTiles> {
        let key = self.render_source(id)?.tiles()?;
        Some(self.tile_store.source_mut(key)?.0)
    }

    /// The sky and atmosphere passes.
    pub(crate) fn sky_pass(&mut self) -> &mut crate::render::sky_pass::SkyPass {
        &mut self.sky_pass
    }

    /// The pass that draws the planet's depth.
    pub(crate) fn globe_depth(&mut self) -> &mut GlobeDepthPass {
        &mut self.globe_depth_pass
    }

    /// The terrain, whose drapes draw before the frame's pass.
    pub(crate) fn terrain(&mut self) -> &mut RenderTerrain {
        &mut self.terrain
    }

    #[cfg(test)]
    pub(crate) fn layer_evaluated(&self, id: &str) -> Option<&Arc<dyn ErasedEvaluatedLayer>> {
        self.layers.iter().find(|layer| layer.id() == id).map(|layer| &layer.base().evaluated_properties)
    }

    pub(crate) fn dump_debug_logs(&self) {
        for source in self.render_sources.iter().flatten() {
            source.dump_debug_logs();
        }
        self.tile_store.dump_debug_logs();
    }

    pub(crate) fn set_feature_state(
        &mut self,
        source_id: &str,
        source_layer_id: Option<&str>,
        feature_id: &str,
        state: &mln_style::feature::FeatureState,
    ) {
        if let Some(source) = self.source_tiles_mut(source_id) {
            source.info.feature_state.update_state(source_layer_id, feature_id, state);
        }
    }

    pub(crate) fn feature_state(
        &self,
        source_id: &str,
        source_layer_id: Option<&str>,
        feature_id: &str,
    ) -> mln_style::feature::FeatureState {
        match self.source_tiles(source_id) {
            Some(source) => source.info.feature_state.state(source_layer_id, feature_id),
            None => mln_style::feature::FeatureState::default(),
        }
    }

    pub(crate) fn remove_feature_state(
        &mut self,
        source_id: &str,
        source_layer_id: Option<&str>,
        feature_id: Option<&str>,
        state_key: Option<&str>,
    ) {
        if let Some(source) = self.source_tiles_mut(source_id) {
            source.info.feature_state.remove_state(source_layer_id, feature_id, state_key);
        }
    }

    pub(crate) fn collect_placed_symbol_data(&mut self, enable: bool) {
        self.placements.collect_placed_symbol_data(enable);
    }

    pub(crate) fn set_text_language(&mut self, language: Option<&str>) {
        if self.tile_store.glyphs().set_language(language)
            && self.tile_store.images().sprite_fonts().next().is_some()
            && let Some(style) = self.style.as_deref()
        {
            self.tile_store.set_sprites(style.sprites());
        }
    }

    fn clear_offscreen(&mut self) {
        for layer in &mut self.layers {
            layer.clear_offscreen();
        }
        self.placements.clear_offscreen();
        self.terrain.clear_offscreen();
    }

    pub(crate) fn set_tile_cache_enabled(&mut self, enable: bool) {
        self.tile_cache_enabled = enable;
        self.tile_store.set_cache_enabled(enable);
        if !enable {
            self.clear_offscreen();
        }
    }

    pub(crate) fn reduce_memory_use(&mut self) {
        self.filtered_layers_by_source = Vec::new();
        self.source_filtered_dirty = Vec::new();
        self.layers_by_source = Vec::new();
        self.no_source_layers = Vec::new();
        self.layer_source_index = Vec::new();
        self.layer_placement = Vec::new();
        self.layer_maps_dirty = true;
        self.clear_offscreen();
        self.tile_store.reduce_memory_use();
        let used = self.tile_store.images_used();
        self.tile_store.images_mut().reduce_memory_use(&used);
        self.prune_sprites();
        self.events.extend(self.tile_store.take_resource_events());
        self.events.push(RendererEvent::Invalidate);
    }

    pub(crate) fn tile_cache_enabled(&self) -> bool {
        self.tile_cache_enabled
    }

    /// Drops `value` on the renderer's workers instead of this thread. The
    /// orchestrator's drop waits for it.
    pub(crate) fn drop_on_workers<T: Send + 'static>(&self, value: T) {
        drop_on_workers(&self.drops, value);
    }

    /// Waits for every deferred drop queued on the renderer's workers to
    /// finish.
    pub(crate) fn wait_for_drops(&self) {
        self.drops.wait();
    }
}

/// What the render tiles of a source show, at their indexes, for the layers
/// of a phase of the frame, which go through their sources in runs.
#[derive(Default)]
struct SourceContents<'a> {
    source: Option<usize>,
    tiles: Option<&'a SourceTiles>,
    contents: Vec<Option<TileContent<'a>>>,
}

impl<'a> SourceContents<'a> {
    /// What the render tiles of `source`, a source slot and its render source,
    /// show, from `sources`, alongside the backing [`SourceTiles`]; none for no source.
    fn of_with_tiles(
        &mut self,
        source: Option<(usize, &'a RenderSource)>,
        sources: &'a HashMap<SourceKey, SourceTiles>,
    ) -> (&[Option<TileContent<'a>>], Option<&'a SourceTiles>) {
        let Some((index, source)) = source else {
            return (&[], None);
        };
        if self.source != Some(index) {
            self.source = Some(index);
            self.tiles = source.tiles().and_then(|key| sources.get(&key));
            self.contents.clear();
            source.tile_contents(sources, &mut self.contents);
        }
        (&self.contents, self.tiles)
    }

    /// What the render tiles of `source`, a source slot and its render source,
    /// show, from `sources`; none for no source.
    fn of(
        &mut self,
        source: Option<(usize, &'a RenderSource)>,
        sources: &'a HashMap<SourceKey, SourceTiles>,
    ) -> &[Option<TileContent<'a>>] {
        self.of_with_tiles(source, sources).0
    }
}

/// Looks up the render source for `id` in `sources_by_id` / `render_sources`.
fn render_source_in<'a>(
    sources_by_id: &[Source],
    render_sources: &'a [Option<RenderSource>],
    id: &str,
) -> Option<&'a RenderSource> {
    let index = sources_by_id.binary_search_by(|style_source| style_source.id().cmp(id)).ok()?;
    render_sources.get(index)?.as_ref()
}

/// What a layer with source slot `source_index` draws from `render_sources`:
/// the source's render tiles with what `contents` finds they show in
/// `tile_store`, among which it draws those of `found` its update found.
fn layer_source<'a, 'c>(
    source_index: Option<usize>,
    render_sources: &'a [Option<RenderSource>],
    tile_store: &'a TileStore,
    found: &'a [FoundTile],
    contents: &'c mut SourceContents<'a>,
) -> Option<FrameSourceTiles<'c>> {
    let index = source_index?;
    let source = render_sources.get(index)?.as_ref()?;
    let sources = tile_store.source_map();
    Some(FrameSourceTiles::new(
        source.render_tiles(),
        contents.of(Some((index, source)), sources),
        found,
        source.clip_occluders(sources),
    ))
}

/// Drops `value` on `thread_pool`, the orchestrator's workers, instead of
/// this thread. The orchestrator's drop waits for it.
pub(crate) fn drop_on_workers<T: Send + 'static>(thread_pool: &TaskGroup, value: T) {
    thread_pool.spawn(move || drop(value));
}

/// A value that [`RenderOrchestrator::drop_on_workers`] drops once this
/// drops.
struct DropOnWorkers<T: Send + 'static> {
    value: Option<T>,
    thread_pool: TaskGroup,
}

impl<T: Send + 'static> DropOnWorkers<T> {
    fn new(value: T, thread_pool: TaskGroup) -> Self {
        DropOnWorkers { value: Some(value), thread_pool }
    }
}

impl<T: Send + 'static> Drop for DropOnWorkers<T> {
    fn drop(&mut self) {
        if let Some(value) = self.value.take() {
            drop_on_workers(&self.thread_pool, value);
        }
    }
}

/// Waits for its thread pool's tasks when it drops.
struct WaitOnDrop(TaskGroup);

impl Drop for WaitOnDrop {
    fn drop(&mut self) {
        self.0.wait();
    }
}

impl Drop for RenderOrchestrator {
    fn drop(&mut self) {
        // The render sources and their tiles go before the wait, since
        // their data drops on the thread pool.
        self.render_sources.clear();
        self.tile_store.clear();
        self.sprites = sprites::Frames::default();
        self.thread_pool.wait();
        self.drops.wait();
    }
}
