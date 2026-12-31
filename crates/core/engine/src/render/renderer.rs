use std::sync::Arc;
use std::time::Duration;

use mln_gfx::gpu::{
    ColorAttachment, DepthStencilAttachment, Gpu, LoadOp, Scissor, ShaderKey, StoreOp, TargetFormats, TextureFormat,
    TextureId,
};
use mln_gfx::rendering_stats::{RenderingStats, TerrainStats};
use mln_gfx::shaders::bindings::PAINT_PARAMS_ID;
use mln_gfx::{FrameImage, Handoff, Rgba, Size};
use mln_style::error::Error;
use mln_style::time::Instant;

use crate::camera::FrameTransform;
use crate::draw::context::Context;
use crate::draw::draws::{DrawGroups, DrawOrder};
use crate::draw::resources::GpuTexture;
use crate::exec::event_queue::Waker;
use crate::exec::pool::Pool;
use crate::render::clip_masks::ClipMasks;
use crate::render::events::{RenderMode, RendererEvent, RendererEvents, Repaint};
use crate::render::frame::Frame;
use crate::render::frame_transform;
use crate::render::layer_composite::{CompositeFrame, FrameCopyFormats, LayerComposite};
use crate::render::orchestrator::{MapPasses, RenderOrchestrator};
use crate::render::paint_parameters::{OpenPass, PaintParameters};
use crate::render::pass::Pass;
use crate::render::shader_compiles::ShaderCompiles;
use crate::render::update_parameters::{StillImageId, UpdateId, UpdateParameters};
use crate::text::GlyphCache;
use crate::text::local_fonts::LocalGlyphs;
use crate::worker::worker_codec::RemoteWorkers;
use crate::{Registry, log_target};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderState {
    Never,
    Partial,
    Fully,
}

/// What the last frame that [`Renderer::render`] drew spent on
/// each of its steps, on the CPU, from its [update](Renderer::update) on.
/// They follow each other, and together take nearly all of `update` and
/// `render`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderTimings {
    /// The update up to symbol placement: the style's changes, the layers'
    /// values, the sources' tiles and the layers' choice of them.
    pub(crate) sources: Duration,
    /// The rest of the update: placing symbols across tiles and updating
    /// their buckets.
    pub(crate) symbols: Duration,
    /// Making the layers' draws from the tiles, with their uniforms.
    pub(crate) layers: Duration,
    /// Making the shaders when there are none, and uploading buffers and
    /// textures.
    pub(crate) upload: Duration,
    /// Encoding the render passes and submitting them.
    pub(crate) draw: Duration,
}

/// Draws a map's updates into the frames of one backend's [`Gpu`]: it keeps
/// the map's sources, tiles and layers between frames, and the GPU objects
/// they draw with.
///
/// The renderer holds no `Gpu`. Each call that makes, draws or frees its GPU
/// objects takes the one it was made for, which its host lends it, as it
/// does to the target that the renderer draws into. A frame runs in the
/// host, with one `Gpu` lent to all of it:
///
/// ```ignore
/// let frame = renderer.update(gpu, &update)?;
/// let image = target.begin_frame(gpu)?;
/// let drawn = renderer.render(gpu, &image, frame);
/// let handoff = target.end_frame(gpu);
/// renderer.finish_frame(gpu, drawn, handoff);
/// ```
///
/// [`tear_down`](Self::tear_down) frees the renderer's GPU objects. A
/// renderer dropped without it leaves them to the `Gpu`, which frees them
/// when it drops, and runs the work after the GPU that its layers queued as
/// lost ([`GpuEnd::Lost`](crate::draw::GpuEnd::Lost)).
pub struct Renderer {
    /// Where the shaders the layers are likely to draw with compile ahead.
    /// First, so that the compiles that haven't started stop before the
    /// rest of the renderer goes.
    compiles: ShaderCompiles,
    orchestrator: RenderOrchestrator,
    encoder: Encoder,
    /// Where the renderer reports its events, once the host gives it one.
    events: Option<RendererEvents>,
    /// Buffered events collected when event buffering is enabled without a
    /// [`RendererEvents`] queue, drained via [`take_events`](Self::take_events).
    pending_events: Option<Vec<RendererEvent>>,
}

/// A frame that [`Renderer::update`] brought the renderer's state to, for
/// [`Renderer::render`] to draw.
#[must_use = "an updated frame is drawn"]
pub struct UpdatedFrame {
    frame: Frame,
    parameters: Arc<UpdateParameters>,
    updated: Instant,
}

/// A frame that [`Renderer::render`] drew, for
/// [`Renderer::finish_frame`] once the target handed it off.
#[must_use = "a drawn frame is finished once its target handed it off"]
pub struct DrawnFrame {
    /// Why the frame failed on the GPU, if it did.
    error: Option<Error>,
    /// Whether the frame's pass ended cleanly, so the target can submit it.
    pass_ended: bool,
    mode: RenderMode,
    /// What the frame's transitions and placement ask for next.
    repaint: Repaint,
    placement_changed: bool,
    /// The still image request of a still image's frame, or `None`.
    still_image: Option<StillImageId>,
    /// The `update_id` of the update the frame drew.
    update_id: UpdateId,
    started: Instant,
    symbols_started: Instant,
    updated: Instant,
    layers_uploaded: Instant,
    start_rendering: Instant,
}

/// Multisampled color and optional depth/stencil attachments owned by the
/// renderer for the main pass when MSAA is active.
#[derive(Default)]
struct MsaaTarget {
    size: Size,
    color_format: Option<TextureFormat>,
    depth_format: Option<TextureFormat>,
    sample_count: u8,
    transient: bool,
    color: Option<GpuTexture>,
    depth_stencil: Option<GpuTexture>,
}

impl MsaaTarget {
    fn clear(&mut self) {
        self.color = None;
        self.depth_stencil = None;
        self.sample_count = 1;
        self.transient = false;
        self.color_format = None;
        self.depth_format = None;
    }

    /// Ensures MSAA attachments exist matching `(size, color_format, depth_format, sample_count, transient)`,
    /// returning `(msaa_color, msaa_depth_stencil)` when active. Returns `None` and clears held
    /// attachments if `sample_count <= 1` or allocation fails.
    #[expect(clippy::too_many_arguments, reason = "internal MSAA target allocator")]
    fn prepare(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        size: Size,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
        sample_count: u8,
        transient: bool,
    ) -> Option<(TextureId, Option<TextureId>)> {
        if sample_count <= 1 || size.is_empty() {
            self.clear();
            return None;
        }
        let matches = self.color.is_some()
            && self.size == size
            && self.color_format == Some(color_format)
            && self.depth_format == depth_format
            && self.sample_count == sample_count
            && self.transient == transient;
        if !matches {
            self.clear();
            let color = match context.device().multisampled_attachment(
                gpu,
                "main msaa color",
                size,
                color_format,
                sample_count,
                transient,
            ) {
                Ok(tex) => tex,
                Err(error) => {
                    tracing::warn!(
                        target: log_target::RENDER,
                        sample_count,
                        error = %error,
                        "Creating multisampled color target failed; falling back to single-sampled rendering"
                    );
                    return None;
                }
            };
            let depth_stencil = match depth_format {
                Some(fmt) => match context.device().multisampled_attachment(
                    gpu,
                    "main msaa depth and stencil",
                    size,
                    fmt,
                    sample_count,
                    transient,
                ) {
                    Ok(tex) => Some(tex),
                    Err(error) => {
                        tracing::warn!(
                            target: log_target::RENDER,
                            sample_count,
                            error = %error,
                            "Creating multisampled depth-stencil target failed; falling back to single-sampled rendering"
                        );
                        return None;
                    }
                },
                None => None,
            };
            self.size = size;
            self.color_format = Some(color_format);
            self.depth_format = depth_format;
            self.sample_count = sample_count;
            self.transient = transient;
            self.color = Some(color);
            self.depth_stencil = depth_stencil;
        }
        Some((self.color.as_ref()?.id(), self.depth_stencil.as_ref().map(GpuTexture::id)))
    }
}

/// What the renderer keeps for its frames' encodes: its GPU state, the
/// shaders, the passes' masks and composite, and what the last frame drew.
struct Encoder {
    /// What the renderer keeps over the backend's `Gpu`, which the
    /// tear-down destroys after what the other fields hold.
    context: Context,
    pixel_ratio: f32,
    /// Kept across frames; dropped in the tear-down.
    clip_masks: ClipMasks,
    /// What layers drawn as a whole draw into and composite with, between
    /// frames.
    layer_composite: LayerComposite,
    /// Multisampled attachments for the main pass when MSAA is active.
    msaa_target: MsaaTarget,
    /// The keys of the shaders the layers are likely to draw with, kept
    /// for their storage.
    likely_shaders: Vec<ShaderKey>,
    render_state: RenderState,
    /// Where the last frame drew the map.
    frame_transform: Option<FrameTransform>,
    timings: RenderTimings,
}

impl DrawnFrame {
    /// Why the frame failed on the GPU, if it did. Its image then lacks what
    /// failed, or holds nothing.
    #[must_use]
    pub fn error(&self) -> Option<&Error> {
        self.error.as_ref()
    }
}

impl Renderer {
    /// A renderer with a glyph cache of its own, as
    /// [`with_glyph_cache`](Self::with_glyph_cache) makes.
    #[cfg(test)]
    pub(crate) fn new(
        gpu: &dyn Gpu,
        pixel_ratio: f32,
        local_glyphs: LocalGlyphs,
        registry: Arc<Registry>,
        waker: Waker,
        pool: &Pool,
    ) -> Self {
        Self::with_glyph_cache(gpu, pixel_ratio, local_glyphs, Arc::default(), registry, waker, pool)
    }

    /// A renderer that uses `glyph_cache`, which draws the layer and
    /// source types of `registry`, runs its background work on `pool` and
    /// draws `local_glyphs`. Its chooser of the device's
    /// fonts runs there too, one choice at a time, never on the thread that
    /// calls the renderer.
    ///
    /// `waker` runs, on any thread, when something the renderer waits for
    /// arrives, such as a tile's data or a font engine that got ready: the
    /// host asks the renderer's map for an update for it, as by pushing
    /// [`RendererEvent::Invalidate`] to the queue the renderer reports to
    /// ([`set_event_queue`](Self::set_event_queue)). It must not call the
    /// renderer.
    ///
    /// The renderer draws with `gpu` and only with it: every later call
    /// that takes a `Gpu` takes this one.
    ///
    /// The map that the renderer draws must have a registry filled by the
    /// same calls as `registry`: a layer whose type `registry` lacks isn't
    /// drawn. Renderers given the same `GlyphCache` share the glyphs they
    /// parse from glyph PBFs.
    pub fn with_glyph_cache(
        gpu: &dyn Gpu,
        pixel_ratio: f32,
        local_glyphs: LocalGlyphs,
        glyph_cache: Arc<GlyphCache>,
        registry: Arc<Registry>,
        waker: Waker,
        pool: &Pool,
    ) -> Self {
        let engine = crate::text::font_face_engine::default_engine();
        Self::with_fonts(gpu, pixel_ratio, local_glyphs, glyph_cache, engine, registry, waker, pool)
    }

    /// A renderer that uses `glyph_cache`, loads the font files of a style's
    /// font faces with `font_face_engine` instead of
    /// `font_face_engine::default_engine()`.
    #[expect(clippy::too_many_arguments, reason = "each argument is a part of the renderer that its host picks")]
    pub fn with_fonts(
        gpu: &dyn Gpu,
        pixel_ratio: f32,
        local_glyphs: LocalGlyphs,
        glyph_cache: Arc<GlyphCache>,
        font_face_engine: Arc<dyn crate::text::font_face_engine::FontFaceEngine>,
        registry: Arc<Registry>,
        waker: Waker,
        pool: &Pool,
    ) -> Self {
        Renderer {
            compiles: ShaderCompiles::new(pool),
            orchestrator: RenderOrchestrator::new(
                true,
                gpu.caps().max_texture_size,
                local_glyphs,
                glyph_cache,
                font_face_engine,
                registry,
                waker,
                pool,
            ),
            encoder: Encoder {
                context: Context::new(*gpu.caps()),
                pixel_ratio,
                clip_masks: ClipMasks::default(),
                layer_composite: LayerComposite::default(),
                msaa_target: MsaaTarget::default(),
                likely_shaders: Vec::new(),
                render_state: RenderState::Never,
                frame_transform: None,
                timings: RenderTimings::default(),
            },
            events: None,
            pending_events: None,
        }
    }

    /// Draws at `pixel_ratio` device pixels per logical pixel from the next
    /// frame on, which should be the map's (`Map::set_pixel_ratio`). The
    /// shaders read the ratio from the frame's paint parameters, so the
    /// renderer keeps its shaders, pipelines and tiles. The host sizes the
    /// backend's framebuffer for the new ratio.
    pub fn set_pixel_ratio(&mut self, pixel_ratio: f32) {
        self.encoder.pixel_ratio = pixel_ratio;
    }

    /// Runs the tiles' jobs, and the raster tiles' workers, in
    /// `workers` (by default on the renderer's pool). Set it before the
    /// first render so that every tile uses it.
    pub fn set_tile_workers(&mut self, workers: RemoteWorkers) {
        self.orchestrator.set_tile_workers(workers);
    }

    /// Takes in what arrived for the tiles since the last frame (their data,
    /// their jobs' replies, glyphs) and starts the jobs it makes ready. Each
    /// frame does this first; a host that draws frames on a clock calls it
    /// as soon as the renderer asks for an update, so that the tiles' work
    /// doesn't wait for the next frame to start.
    pub fn receive_tiles(&mut self) {
        self.orchestrator.receive_tiles();
        report(&mut self.orchestrator, self.events.as_ref(), &mut self.pending_events);
    }

    /// Sets the queue the renderer pushes its events to: the map's, which
    /// the map's frontend passes on.
    pub fn set_event_queue(&mut self, events: Option<RendererEvents>) {
        if let Some(queue) = &events
            && let Some(pending) = &mut self.pending_events
        {
            for event in pending.drain(..) {
                queue.push(event);
            }
        }
        self.events = events;
    }

    /// Enables or disables internal event buffering when no [`RendererEvents`]
    /// queue is attached. Off by default so standalone renderers that never
    /// drain events do not retain reports.
    pub(crate) fn set_event_buffering(&mut self, enabled: bool) {
        self.pending_events = enabled.then(Vec::new);
    }

    /// Drains the events buffered while no [`RendererEvents`] queue is attached.
    pub(crate) fn take_events(&mut self) -> Vec<RendererEvent> {
        self.pending_events.as_mut().map_or_default(std::mem::take)
    }

    /// Brings the renderer's state to `update_parameters`: its style,
    /// sources, tiles, layers and placement. Returns the frame to draw,
    /// which the host [renders](Self::render) into a frame of its target,
    /// or `None` when there is nothing to draw: a still image that hasn't
    /// loaded yet. The work after the GPU that layers queued
    /// ([`AfterGpu`](crate::draw::AfterGpu)) runs once `gpu` finished.
    pub fn update(&mut self, gpu: &mut dyn Gpu, update_parameters: &Arc<UpdateParameters>) -> Option<UpdatedFrame> {
        let orchestrator = &mut self.orchestrator;
        // Defer out-of-zoom shader prewarming until after the first complete
        // frame has rendered so cold load is not stalled on inactive layers.
        let initial_load_was_complete = orchestrator.initial_load_complete();
        // Whether terrain draws depends on whether the backend has its shader.
        orchestrator.terrain().make_shader(gpu, &mut self.encoder.context, update_parameters);
        let frame = orchestrator.update(update_parameters);
        report(orchestrator, self.events.as_ref(), &mut self.pending_events);
        let encoder = &mut self.encoder;
        encoder.context.after_gpu().finish(gpu);
        // The cover that decides whether frames stand on terrain, which an
        // update of a still image that isn't drawn yet makes too.
        let terrain = orchestrator.terrain().cover().is_some();
        if gpu.prepares_shaders() {
            let prewarm_deferred = update_parameters.mode == crate::MapMode::Continuous
                && update_parameters.still_image.is_none()
                && (initial_load_was_complete || update_parameters.camera_moving);
            encoder.prepare_shaders(
                gpu,
                orchestrator,
                &self.compiles,
                update_parameters.view.is_globe(),
                terrain,
                update_parameters.mode != crate::MapMode::Tile,
                prewarm_deferred,
            );
        }
        let frame = frame?;
        Some(UpdatedFrame { frame, parameters: Arc::clone(update_parameters), updated: Instant::now() })
    }

    /// Encodes `frame`, which the last [`update`](Self::update) returned, into
    /// `image`, textures of `gpu` that the host's target began a frame with,
    /// without flushing `gpu`. Returns the frame, which the host ends on its
    /// target to submit and hand off, whether or not encoding failed
    /// ([`DrawnFrame::error`]), and then [finishes](Self::finish_frame).
    pub fn render(&mut self, gpu: &mut dyn Gpu, image: &FrameImage, frame: UpdatedFrame) -> DrawnFrame {
        self.encoder.encode(gpu, &mut self.orchestrator, self.events.as_ref(), &mut self.pending_events, image, frame)
    }

    /// Ends `frame`, which [`render`](Self::render) encoded, once the host's
    /// target submitted and handed it off as `handoff`: invalidates state that
    /// a failed submission dropped, destroys what the frame replaced, and
    /// reports the frame with its rendering stats, and with its error if
    /// encoding or handing off failed. For a still image, waits for deferred
    /// drops queued on the renderer's workers before reporting completion.
    pub fn finish_frame(&mut self, gpu: &mut dyn Gpu, frame: DrawnFrame, handoff: Result<Handoff, mln_gfx::Error>) {
        if frame.still_image.is_some() {
            self.orchestrator.wait_for_drops();
        }
        self.orchestrator.reset_ingest_budget();
        self.encoder.finish(
            gpu,
            &mut self.orchestrator,
            self.events.as_ref(),
            &mut self.pending_events,
            frame,
            handoff,
        );
    }

    /// The buffer of the paint parameters that the frames' draws read.
    #[cfg(test)]
    pub(crate) fn paint_params_buffer(&self) -> Option<mln_gfx::gpu::BufferId> {
        let buffers = self.encoder.context.global_uniform_buffers();
        buffers.get(PAINT_PARAMS_ID).map(crate::draw::buffer::Buffer::id)
    }

    /// The terrain of the frames it draws.
    #[cfg(test)]
    pub(crate) fn terrain(&mut self) -> &crate::render::terrain::RenderTerrain {
        self.orchestrator.terrain()
    }

    #[cfg(test)]
    pub(crate) fn layer_evaluated(&self, id: &str) -> Option<&Arc<dyn crate::layer::layer_type::ErasedEvaluatedLayer>> {
        self.orchestrator.layer_evaluated(id)
    }

    /// Drops `value` on the renderer's workers instead of this
    /// thread, for data that would take a frame long to free, such as the
    /// sources of an earlier update. The renderer's drop waits for it.
    pub fn drop_on_workers<T: Send + 'static>(&self, value: T) {
        self.orchestrator.drop_on_workers(value);
    }

    /// Where the last frame that [`render`](Self::render) drew put the map,
    /// or `None` before the first.
    #[must_use]
    pub fn frame_transform(&self) -> Option<FrameTransform> {
        self.encoder.frame_transform
    }

    /// The features drawn in `geometry`, a point or a polygon in screen
    /// coordinates. `Err` for a malformed tile.
    pub fn query_rendered_features(
        &mut self,
        geometry: &[crate::geo::ScreenCoordinate],
        options: &crate::query::RenderedQueryOptions,
    ) -> Result<Vec<crate::tile::feature::Feature>, Error> {
        let features = self.orchestrator.query_rendered_features(geometry, options);
        report(&mut self.orchestrator, self.events.as_ref(), &mut self.pending_events);
        features
    }

    pub fn query_rendered_features_at_point(
        &mut self,
        point: &crate::geo::ScreenCoordinate,
        options: &crate::query::RenderedQueryOptions,
    ) -> Result<Vec<crate::tile::feature::Feature>, Error> {
        self.query_rendered_features(&[*point], options)
    }

    pub fn query_rendered_features_in_box(
        &mut self,
        min: &crate::geo::ScreenCoordinate,
        max: &crate::geo::ScreenCoordinate,
        options: &crate::query::RenderedQueryOptions,
    ) -> Result<Vec<crate::tile::feature::Feature>, Error> {
        use crate::geo::ScreenCoordinate;
        self.query_rendered_features(
            &[*min, ScreenCoordinate::new(max.x, min.y), *max, ScreenCoordinate::new(min.x, max.y), *min],
            options,
        )
    }

    pub fn query_source_features(
        &mut self,
        source_id: &str,
        options: &crate::query::SourceQueryOptions,
    ) -> Result<Vec<crate::tile::feature::Feature>, Error> {
        let features = self.orchestrator.query_source_features(source_id, options);
        report(&mut self.orchestrator, self.events.as_ref(), &mut self.pending_events);
        features
    }

    /// Queries a feature extension: for a GeoJSON source with `cluster` on,
    /// the "supercluster" extension's "children", "leaves" or
    /// "expansion-zoom" of a cluster feature (one with a `cluster_id`
    /// property). Anything else is a null value. `Err` for a cluster ID the
    /// source doesn't have.
    pub fn query_feature_extensions(
        &self,
        source_id: &str,
        feature: &crate::tile::feature::Feature,
        extension: &str,
        extension_field: &str,
        args: Option<&mln_style::feature::PropertyMap>,
    ) -> Result<crate::query::FeatureExtensionValue, Error> {
        self.orchestrator.query_feature_extensions(source_id, feature, extension, extension_field, args)
    }

    /// The data of the symbols the last placement placed, when
    /// [`collect_placed_symbol_data`](Self::collect_placed_symbol_data)
    /// turned their collection on.
    #[must_use]
    pub fn placed_symbols_data(&self) -> Vec<crate::placement::PlacedSymbolData> {
        self.orchestrator.placed_symbols_data()
    }

    /// Logs every render source's tiles and the image manager's state.
    pub fn dump_debug_logs(&self) {
        self.orchestrator.dump_debug_logs();
    }

    /// Merges `state` into a feature's state.
    ///
    /// An update whose feature state for the source differs from the last
    /// update's replaces the source's state with the update's, undoing what
    /// this and [`remove_feature_state`](Self::remove_feature_state) did. A
    /// renderer that a map drives takes its state from the map's
    /// `set_feature_state`.
    pub fn set_feature_state(
        &mut self,
        source_id: &str,
        source_layer_id: Option<&str>,
        feature_id: &str,
        state: &mln_style::feature::FeatureState,
    ) {
        self.orchestrator.set_feature_state(source_id, source_layer_id, feature_id, state);
    }

    /// The state of a feature.
    #[must_use]
    pub fn feature_state(
        &self,
        source_id: &str,
        source_layer_id: Option<&str>,
        feature_id: &str,
    ) -> mln_style::feature::FeatureState {
        self.orchestrator.feature_state(source_id, source_layer_id, feature_id)
    }

    /// Removes a key of a feature's state, a feature's whole state, or a
    /// source layer's. An update replaces the source's state as it does for
    /// [`set_feature_state`](Self::set_feature_state).
    pub fn remove_feature_state(
        &mut self,
        source_id: &str,
        source_layer_id: Option<&str>,
        feature_id: Option<&str>,
        state_key: Option<&str>,
    ) {
        self.orchestrator.remove_feature_state(source_id, source_layer_id, feature_id, state_key);
    }

    pub fn collect_placed_symbol_data(&mut self, enable: bool) {
        self.orchestrator.collect_placed_symbol_data(enable);
    }

    pub fn set_tile_cache_enabled(&mut self, enable: bool) {
        self.orchestrator.set_tile_cache_enabled(enable);
    }

    /// Shapes the text it draws from font files (a style's font faces, the
    /// fallback faces and the device's fonts) in `language`, a BCP 47 tag
    /// such as "sr" or "zh-Hant": each font draws the forms it has for that
    /// language, such as Serbian Cyrillic's. `None`, the default, draws the
    /// fonts' default forms. Glyph PBFs' text doesn't change.
    ///
    /// Tiles laid out before the call keep their text's shapes until they
    /// lay out again, so set it before the first frame.
    pub fn set_text_language(&mut self, language: Option<&str>) {
        self.orchestrator.set_text_language(language);
    }

    /// Whether the renderer keeps tiles that left the view, to show them
    /// again without loading them.
    #[must_use]
    pub fn tile_cache_enabled(&self) -> bool {
        self.orchestrator.tile_cache_enabled()
    }

    /// Drops every layer, and runs the work after the GPU as lost
    /// ([`GpuEnd::Lost`](crate::draw::GpuEnd::Lost)). Call it only before
    /// the renderer goes, when its device or target went first: the
    /// renderer's other GPU objects stay those of the lost device.
    pub fn lose_context(&mut self) {
        self.compiles.cancel_queued();
        self.orchestrator.leave_layers();
        self.orchestrator.clear_gpu_frames();
        #[cfg(target_family = "wasm")]
        self.orchestrator.release_tile_workers();
        self.encoder.context.after_gpu().lose();
    }

    /// Lets go of what the orchestrator caches, destroys what it and the
    /// renderer released, and waits for `gpu`, so that its work finishes
    /// before the app goes to the background. The shaders and pipelines
    /// that failed to build are built again at their next use, which the
    /// memory freed may let succeed.
    pub fn reduce_memory_use(&mut self, gpu: &mut dyn Gpu) {
        self.orchestrator.reduce_memory_use();
        self.encoder.context.destroy_released(gpu);
        self.orchestrator.terrain().count(&mut self.encoder.context);
        self.encoder.context.forget_failed_builds();
        if let Err(error) = gpu.flush(mln_gfx::gpu::Wait::UntilDone) {
            tracing::error!(target: log_target::RENDER, error = %error, "Waiting for the GPU failed");
        }
        report(&mut self.orchestrator, self.events.as_ref(), &mut self.pending_events);
    }

    /// The rendering stats, which count the renderer's resources until it
    /// destroys them: a buffer or texture counts until the end of the frame
    /// that follows its release, or until
    /// [`reduce_memory_use`](Self::reduce_memory_use).
    #[must_use]
    pub fn rendering_stats(&self) -> RenderingStats {
        self.encoder.context.stats()
    }

    /// Lets go of the map's data: its sources, tiles and layers, which the
    /// next update loads again. The work after the GPU runs once `gpu`
    /// finished.
    pub fn clear_data(&mut self, gpu: &mut dyn Gpu) {
        self.orchestrator.clear_data();
        self.encoder.context.after_gpu().finish(gpu);
        report(&mut self.orchestrator, self.events.as_ref(), &mut self.pending_events);
    }

    /// Destroys the renderer's GPU objects on `gpu`, and runs the work after
    /// the GPU once `gpu` finished. Returns its rendering stats as it leaves
    /// them, with all its resources released.
    pub fn tear_down(self, gpu: &mut dyn Gpu) -> RenderingStats {
        let Renderer { compiles, mut orchestrator, mut encoder, .. } = self;
        drop(compiles);
        // The layers' GPU objects go to the context's queue, and their work
        // after the GPU to its queue.
        orchestrator.leave_layers();
        drop(orchestrator);
        encoder.clip_masks = ClipMasks::default();
        encoder.layer_composite = LayerComposite::default();
        encoder.msaa_target.clear();
        encoder.context.tear_down(gpu);
        encoder.context.after_gpu().finish(gpu);
        encoder.context.stats()
    }
}

impl Encoder {
    /// Starts compiling, on `compiles`, the shaders that the layers the
    /// update draws are likely to draw with in frames on the globe if
    /// `globe`, over terrain if `terrain`, which they add once they have
    /// values ([`RenderLayer::add_shaders`]), before their tiles arrive.
    ///
    /// [`RenderLayer::add_shaders`]: crate::layer::render_layer::RenderLayer::add_shaders
    #[expect(clippy::too_many_arguments, reason = "forwards frame shader environment to orchestrator")]
    fn prepare_shaders(
        &mut self,
        gpu: &mut dyn Gpu,
        orchestrator: &mut RenderOrchestrator,
        compiles: &ShaderCompiles,
        globe: bool,
        terrain: bool,
        allow_shadows: bool,
        prewarm_deferred: bool,
    ) {
        let Encoder { context, likely_shaders: keys, .. } = self;
        orchestrator.add_shaders(gpu, context, globe, terrain, allow_shadows, prewarm_deferred, keys);
        context.prepare_shaders(gpu, keys.drain(..), &mut |job| compiles.spawn(job));
    }

    /// The second phase of a frame: builds and refreshes the GPU objects of
    /// the layers' draws of `frame` on `gpu`, and encodes their passes into
    /// `image` for the target's `end_frame` to submit. It reads the style,
    /// the sources, the tiles each layer draws and the placement as the update
    /// left them, and changes only what draws them on the GPU: the atlases'
    /// textures, the tiles' buckets, which it uploads and binds to the
    /// atlases' textures, the layers' drawing and the renderer's GPU state.
    ///
    /// It uploads the atlases and the tiles' buckets; then the draw update
    /// makes the layers' draws of the frame, the draw upload uploads what
    /// they bind, and the draw section encodes the passes.
    fn encode(
        &mut self,
        gpu: &mut dyn Gpu,
        orchestrator: &mut RenderOrchestrator,
        events: Option<&RendererEvents>,
        pending: &mut Option<Vec<RendererEvent>>,
        image: &FrameImage,
        frame: UpdatedFrame,
    ) -> DrawnFrame {
        let UpdatedFrame { frame, parameters: update_parameters, updated } = frame;
        let start = Instant::now();
        {
            let stats = self.context.rendering_stats();
            stats.num_draw_calls = 0;
            stats.terrain = TerrainStats::default();
            stats.num_frames += 1;
        }

        if self.render_state == RenderState::Never {
            emit(events, pending, RendererEvent::RenderMapStarted);
        }
        emit(events, pending, RendererEvent::RenderFrameStarted);

        let state = &frame.transform.view;
        let renderable_size = image.size;
        let frustum_offset = state.frustum_offset();
        let pixel_ratio = f64::from(self.pixel_ratio);
        let scissor_rect = Scissor {
            x: (frustum_offset.left * pixel_ratio) as u32,
            y: (frustum_offset.top * pixel_ratio) as u32,
            width: renderable_size
                .width
                .saturating_sub(((frustum_offset.left + frustum_offset.right) * pixel_ratio) as u32),
            height: renderable_size
                .height
                .saturating_sub(((frustum_offset.top + frustum_offset.bottom) * pixel_ratio) as u32),
        };

        let requested_samples = gpu.caps().sample_counts.resolve(update_parameters.antialiasing_sample_count);
        let wants_msaa = requested_samples > 1 && !image.keeps_depth && image.targets.color.is_some();
        let composites_with_frame_depth = (wants_msaa && image.targets.depth_stencil.is_some())
            || (image.depth_stencil.is_some() && image.depth_attachable_to_any_color);
        let mut parameters = PaintParameters::new(
            &mut self.context,
            &mut self.clip_masks,
            &mut self.layer_composite,
            &frame,
            crate::render::paint_parameters::PaintTarget {
                pixel_ratio: self.pixel_ratio,
                renderable_size,
                scissor_rect,
                composites_with_frame_depth,
            },
        );

        // - UPLOAD --------------------------------------------------------
        // The tiles' atlas first, whose textures the tiles bind, then the
        // tiles' buckets.
        orchestrator.begin_sprites(parameters.context, frame.time_point);
        orchestrator.upload_atlas(gpu, parameters.context);
        let sources_ready =
            orchestrator.upload_sources(gpu, parameters.context, update_parameters.still_image.is_some());

        // - DRAW UPDATE ---------------------------------------------------
        // The layers' draws of the frame.
        let uploaded = Instant::now();
        let mut prepare_repaint = orchestrator.update_layer_draws(gpu, &update_parameters, &mut parameters, &frame);
        let layers_updated = Instant::now();

        // What the frame's update and draw update replaced goes before the
        // uploads make what replaces it.
        parameters.context.destroy_released(gpu);

        // - DRAW UPLOAD ---------------------------------------------------
        let (main_needs_backing, composite_needs_backing) = orchestrator
            .main_pass_msaa_backing(image.targets.depth_stencil.is_some(), parameters.context.caps().stencil_clear);
        let msaa_attachments = if wants_msaa {
            image.targets.color.and_then(|color_format| {
                self.msaa_target.prepare(
                    gpu,
                    parameters.context,
                    image.size,
                    color_format,
                    image.targets.depth_stencil,
                    requested_samples,
                    !main_needs_backing,
                )
            })
        } else {
            self.msaa_target.clear();
            None
        };
        let active_samples = if msaa_attachments.is_some() { requested_samples } else { 1 };
        let main_targets = TargetFormats {
            color: image.targets.color,
            depth_stencil: image.targets.depth_stencil,
            sample_count: active_samples,
        };
        let allow_frame_depth = msaa_attachments.is_some_and(|(_, depth)| depth.is_some())
            || (image.depth_stencil.is_some() && image.depth_attachable_to_any_color);
        // If MSAA allocation failed on a target whose own depth cannot attach
        // to offscreen color targets, rebuild layer draws without frame-depth
        // compositing before uploading draws.
        if allow_frame_depth != parameters.composites_with_frame_depth {
            parameters.composites_with_frame_depth = allow_frame_depth;
            prepare_repaint = prepare_repaint.merge(orchestrator.update_layer_draws(
                gpu,
                &update_parameters,
                &mut parameters,
                &frame,
            ));
            parameters.context.destroy_released(gpu);
        }
        let preserves_alpha = gpu.preserves_alpha(image.color);
        let mut copy_for_alpha = false;
        let draw_groups = DrawGroups::of(|visit| {
            orchestrator.visit_draw_groups(|group| {
                if !preserves_alpha && !copy_for_alpha {
                    copy_for_alpha = group.needs_frame_alpha(parameters.context);
                }
                visit(group);
            });
        });
        let cutoffs = orchestrator.pass_cutoffs();
        let clip_layer_depth =
            !frame.transform.view.is_globe() && !frame.transform.view.shows_horizon() && !frame.terrain;
        orchestrator.upload_draws(gpu, parameters.context, draw_groups.count, cutoffs, clip_layer_depth);
        let (proj_state, transform) = (parameters.view(), parameters.transform_params);
        parameters.clip_masks.update(gpu, parameters.context, proj_state.is_globe(), &draw_groups.clip_tiles, |tile| {
            crate::draw::projection::tile_projection_ubo_for_transform(
                tile,
                transform,
                crate::draw::projection::TileTransform::NONE,
            )
        });
        orchestrator.terrain().upload_drapes(gpu, &mut parameters);
        // A frame whose depth and stencil draw only with its target's color
        // draws with the layer composite's own where it draws into the
        // composite's texture, unless the host reads them after the frame:
        // its layers that blend in the shader then blend as `normal`.
        let frame_copy = match (image.targets.color, image.depth_stencil) {
            (Some(color), Some(_)) if !allow_frame_depth => {
                (!image.keeps_depth).then_some(FrameCopyFormats { color, depth_stencil: image.targets.depth_stencil })
            }
            (color, _) => color.map(|color| FrameCopyFormats { color, depth_stencil: None }),
        };
        if let Some(layer_composite) = parameters.layer_composite.as_deref_mut() {
            layer_composite.update(
                gpu,
                parameters.context,
                CompositeFrame {
                    size: image.size,
                    formats: frame_copy,
                    copy_for_alpha,
                    sample_count: active_samples,
                    transient_msaa: !composite_needs_backing,
                    allow_frame_depth,
                },
                &draw_groups.composited,
            );
            // The pipelines of the draws, whose vertex layouts the uploads made,
            // and of the layer composite, which made its texture, compile
            // together before the passes need them, on a backend that compiles
            // pipelines off the thread that draws.
            if gpu.prepares_pipelines() {
                let layers_test_depth = !frame.transform.view.is_globe() && !frame.terrain;
                let mut jobs = Vec::new();
                let passes = MapPasses {
                    targets: main_targets,
                    draw_groups_count: draw_groups.count,
                    depth_test_cutoff: cutoffs.depth_test,
                    layers_test_depth,
                };
                let context = &mut *parameters.context;
                let spawn = &mut |job| jobs.push(job);
                orchestrator.prepare_pipelines(gpu, context, layer_composite, parameters.clip_masks, passes, spawn);
                layer_composite.prepare_copy_pipeline(gpu, context, spawn);
                crate::render::shader_compiles::run_now(jobs);
            }
        }
        let global_paint_params_ubo = parameters.global_paint_params();
        parameters.context.write_global_uniform_buffer(gpu, PAINT_PARAMS_ID, &global_paint_params_ubo);
        // What the uploads replaced goes before the passes make what
        // replaces it, such as a draw's geometry.
        parameters.context.destroy_released(gpu);
        let layers_uploaded = Instant::now();

        // - DRAW ----------------------------------------------------------
        let continuous =
            update_parameters.mode == crate::MapMode::Continuous && update_parameters.still_image.is_none();
        let (sprite_repaint, sprites_changed) = orchestrator.draw_sprites(gpu, &mut parameters, frame.time_point);
        if continuous {
            prepare_repaint = prepare_repaint.merge(sprite_repaint);
        }
        // The 3D layers draw into depth from 0 to the passes' depth range
        // size, which the draw groups' count sets, and the layers that the
        // frame lends its commands draw with the projection that the frame's
        // result reports.
        let depth_layout = crate::render::paint_parameters::LayerDepthLayout::for_groups(
            draw_groups.count,
            parameters.needs_horizon_depth_span(),
        );
        let clip_depth = parameters.context.caps().clip_depth;
        let frame_transform =
            frame_transform::compute(&frame.transform, depth_layout.range_size, clip_depth, frame.terrain);
        parameters.lent_transform = Some(frame_transform);
        let ended = draw(
            orchestrator,
            gpu,
            &mut parameters,
            &frame,
            image,
            msaa_attachments,
            main_targets,
            draw_groups.count,
            cutoffs,
            depth_layout,
        );
        orchestrator.terrain().count(parameters.context);
        let start_rendering = Instant::now();
        if let Err(error) = &ended {
            parameters.context.fail(format!("Ending the frame's pass failed: {error}"));
        }
        let error = parameters.context.device().take_failure().map(Error::failed);
        drop(parameters);

        self.timings.layers = layers_updated - uploaded;
        self.timings.upload = (uploaded - start) + (layers_uploaded - layers_updated);
        self.frame_transform = Some(frame_transform);
        let repaint = frame.repaint.merge(orchestrator.terrain().drape_repaint()).merge(prepare_repaint);
        if sprites_changed {
            emit(events, pending, RendererEvent::Invalidate);
        }
        let mode = if frame.loaded && sources_ready && !sprites_changed && !orchestrator.waiting_for_sprites() {
            RenderMode::Full
        } else {
            RenderMode::Partial
        };
        let (placement_changed, started, symbols_started) =
            (frame.placement_changed, frame.started, frame.symbols_started);
        orchestrator.recycle_tile_projections(frame);
        DrawnFrame {
            mode,
            error,
            pass_ended: ended.is_ok(),
            repaint,
            placement_changed,
            still_image: update_parameters.still_image,
            update_id: update_parameters.update_id,
            started,
            symbols_started,
            updated,
            layers_uploaded,
            start_rendering,
        }
    }

    /// The end of a frame that [`encode`](Self::encode) encoded, once its
    /// target submitted and handed it off as `handoff`: invalidates state if
    /// submission or drawing failed, destroys what the uploads and the passes
    /// replaced, and reports the frame with the rendering stats.
    fn finish(
        &mut self,
        gpu: &mut dyn Gpu,
        orchestrator: &mut RenderOrchestrator,
        events: Option<&RendererEvents>,
        pending: &mut Option<Vec<RendererEvent>>,
        frame: DrawnFrame,
        handoff: Result<Handoff, mln_gfx::Error>,
    ) {
        let DrawnFrame {
            error,
            pass_ended,
            mode,
            repaint,
            placement_changed,
            still_image,
            update_id,
            started,
            symbols_started,
            updated,
            layers_uploaded,
            start_rendering,
        } = frame;
        let read_back = matches!(handoff, Ok(Handoff::ReadBack));
        let submitted_ok = pass_ended && handoff.is_ok();
        let error = error.or_else(|| handoff.err().map(|error| Error::failed(error.message)));
        let submitted = Instant::now();
        let context = &mut self.context;
        if !submitted_ok {
            // The writes a failed submission dropped, of dynamic vertices too,
            // which the next updates write only where they change.
            context.write_dynamic_vertices_again();
        }
        // A target that a frame that failed to submit drew may hold nothing.
        context.end_targets(submitted_ok);
        // A drape or retained layer draw of a frame that failed may lack what
        // failed: redraw every drape and rebuild layer draws in the next frame.
        if error.is_some() {
            orchestrator.terrain().redraw_drapes();
            orchestrator.invalidate_layer_draws();
        }
        if !submitted_ok || error.is_some() {
            orchestrator.invalidate_sprites();
            orchestrator.invalidate_cached_passes();
        }
        {
            let stats = context.rendering_stats();
            // The frame read back counts as a framebuffer, as an offscreen
            // texture does.
            stats.num_frame_buffers = i32::from(read_back);
            stats.rendering_time = (submitted - start_rendering).as_secs_f64();
        }
        // What the uploads and the passes replaced.
        context.destroy_released(gpu);
        {
            let stats = context.rendering_stats();
            stats.encoding_time = started.elapsed().as_secs_f64() - stats.rendering_time;
        }
        let stats = Arc::new(context.stats());

        self.timings.sources = symbols_started - started;
        self.timings.symbols = updated - symbols_started;
        self.timings.draw = submitted - layers_uploaded;

        emit(
            events,
            pending,
            RendererEvent::RenderFrameFinished {
                mode,
                repaint,
                placement_changed,
                still_image,
                update_id,
                stats,
                error: error.map(Box::new),
            },
        );

        if mode == RenderMode::Partial {
            self.render_state = RenderState::Partial;
        } else if self.render_state != RenderState::Fully {
            self.render_state = RenderState::Fully;
            emit(events, pending, RendererEvent::RenderMapFinished);
        }
    }
}

/// The draw section of a frame's encode: encodes the passes of `frame` into
/// `image` through `gpu`, which holds the frame's work until it is
/// submitted, each pass drawing the `num_draw_groups` draw groups at depths
/// below `depth_range_size`.
#[expect(
    clippy::too_many_arguments,
    reason = "frame draw entry point receives orchestrator, gpu, parameters, frame, image, group count, cutoffs, and depth layout"
)]
fn draw(
    orchestrator: &mut RenderOrchestrator,
    gpu: &mut dyn Gpu,
    parameters: &mut PaintParameters<'_>,
    frame: &Frame,
    image: &FrameImage,
    msaa_attachments: Option<(TextureId, Option<TextureId>)>,
    main_targets: TargetFormats,
    num_draw_groups: usize,
    cutoffs: crate::render::orchestrator::PassCutoffs,
    depth_layout: crate::render::paint_parameters::LayerDepthLayout,
) -> Result<(), mln_gfx::gpu::GpuError> {
    // The ground's depth, which the layers that stand on terrain hide
    // behind, in a pass of its own.
    orchestrator.terrain().render_ground(gpu, parameters);

    // The layers' targets and the shared targets, which the passes sample,
    // and what the layers do with the frame's commands before its passes;
    // then the terrain's drapes, each after its layers' targets.
    orchestrator.before_passes(gpu, parameters);
    orchestrator.terrain().render_drapes(gpu, parameters);
    orchestrator.render_shadows(gpu, parameters);

    // The frame's pass, cleared to the backdrop, which shows where there are
    // no tiles. Its depth and stencil go once the frame is done, unless the
    // host reads them.
    let [r, g, b, a] = frame.background_color.to_premultiplied();
    let color = Rgba::new(r, g, b, a);
    let store = if image.keeps_depth { StoreOp::Store } else { StoreOp::Discard };
    let layer_composite = parameters.layer_composite.as_deref();
    let frame_texture = layer_composite.and_then(LayerComposite::frame_texture);
    let frame_depth_stencil = layer_composite.and_then(LayerComposite::frame_depth_stencil);
    let resolve_dest = frame_texture.unwrap_or(image.color);
    let (pass_color, pass_depth_stencil, pass_targets) = match msaa_attachments {
        Some((msaa_color, msaa_depth)) => (
            ColorAttachment::resolved(msaa_color, LoadOp::Clear(color), resolve_dest),
            msaa_depth.map(|texture| DepthStencilAttachment::cleared(texture, StoreOp::Discard)),
            main_targets,
        ),
        None => (
            ColorAttachment::stored(resolve_dest, LoadOp::Clear(color)),
            (frame_depth_stencil.or(image.depth_stencil))
                .map(|texture| DepthStencilAttachment::cleared(texture, store)),
            image.targets,
        ),
    };
    let pass = OpenPass {
        label: "main buffer",
        color: Some(pass_color),
        depth_stencil: pass_depth_stencil,
        size: image.size,
        targets: pass_targets,
    };
    let mut state =
        crate::render::paint_parameters::PassState::new(Pass::Opaque, depth_layout, parameters.frame_scissor);
    state.depth_test_cutoff = cutoffs.depth_test;
    state.opaque_pass_cutoff = cutoffs.opaque_pass;
    orchestrator.account_main_pass_groups(parameters, pass.targets.depth_stencil.is_some(), &mut state);
    parameters.with_pass(gpu, pass, state, |gpu, parameters| {
        // The sky.
        orchestrator.sky_pass().render_sky(gpu, parameters, num_draw_groups as u32 + 1);

        // The opaque pass: front to back with the depth buffer, except on the
        // globe, where 2D layers carry no depth and are painted bottom to top.
        parameters.pass_state.pass = Pass::Opaque;
        if frame.transform.view.is_globe() {
            parameters.pass_state.current_layer = (num_draw_groups as u32).wrapping_sub(1);
            orchestrator.render_draw_groups(gpu, parameters, DrawOrder::BottomUp);
        } else {
            parameters.pass_state.current_layer = 0;
            orchestrator.render_draw_groups(gpu, parameters, DrawOrder::TopDown);
        }

        // The translucent pass. The planet goes into the depth buffer first, so
        // 3D geometry behind the horizon stays hidden. Over terrain, each stack
        // of draped layers draws its surface where its first layer draws, and
        // the surface's depth goes first where a 3D layer draws before that.
        parameters.pass_state.pass = Pass::Translucent;
        orchestrator.globe_depth().render(gpu, parameters);
        orchestrator.terrain().render_depth(gpu, parameters);
        parameters.pass_state.current_layer = (num_draw_groups as u32).wrapping_sub(1);
        orchestrator.render_draw_groups(gpu, parameters, DrawOrder::BottomUp);

        // The atmosphere.
        orchestrator.sky_pass().render_atmosphere(gpu, parameters, num_draw_groups as u32 + 1);

        // The frame, where it drew into the layer composite's texture, copied
        // into the target.
        let present = OpenPass {
            label: "main buffer",
            color: Some(ColorAttachment::stored(image.color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 0.0)))),
            depth_stencil: None,
            size: image.size,
            targets: TargetFormats::single(image.targets.color, None),
        };
        if let Err(error) = parameters.present_frame(gpu, present) {
            parameters.context.fail(format!("Copying the frame into its target failed: {error}"));
        }
    })
}

/// Pushes what `orchestrator` reported since the last call to `events`, the
/// renderer's event queue, or buffers it in `pending` when enabled.
fn report(
    orchestrator: &mut RenderOrchestrator,
    events: Option<&RendererEvents>,
    pending: &mut Option<Vec<RendererEvent>>,
) {
    for event in orchestrator.take_events() {
        emit(events, pending, event);
    }
}

/// Pushes `event` to `events`, the renderer's event queue, or appends it to
/// `pending` when buffering is enabled without a queue.
fn emit(events: Option<&RendererEvents>, pending: &mut Option<Vec<RendererEvent>>, event: RendererEvent) {
    if let Some(events) = events {
        events.push(event);
    } else if let Some(pending) = pending {
        pending.push(event);
    }
}
