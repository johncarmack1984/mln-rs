use std::num::NonZeroU64;
use std::sync::Arc;

use mln_style::Style;
use mln_style::collections::VecMap;
use mln_style::color::Color;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::time::Instant;

use crate::camera::{Elevation, View};
use crate::map::{MapMode, TerrainOptions};
use crate::text::glyph::FontFaces;

/// Monotonic invalidation counters for host-dependent expression functions
/// (`Dependency::HOST`), tracked globally (`all`) and per function name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostExpressionEpochs {
    pub all: u64,
    pub by_name: VecMap<String, u64>,
}

/// Identifies a still image request among its map's, which number them
/// from 1 in the order they're made: each new one retries the resources
/// that failed to load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StillImageId(NonZeroU64);

impl StillImageId {
    #[must_use]
    pub const fn new(id: NonZeroU64) -> Self {
        StillImageId(id)
    }

    #[must_use]
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }

    /// The request after `last`, or the first.
    pub(crate) fn after(last: Option<Self>) -> Self {
        last.map_or(StillImageId(NonZeroU64::MIN), |last| StillImageId(last.0.saturating_add(1)))
    }
}

/// Identifies an update among its map's, which number them from 1 in the
/// order they're made. The default is the 0 before the first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct UpdateId(u64);

impl UpdateId {
    /// The update after this one.
    pub(crate) fn next(self) -> Self {
        UpdateId(self.0 + 1)
    }
}

#[derive(Clone)]
pub struct UpdateParameters {
    pub style_loaded: bool,
    pub mode: MapMode,
    pub pixel_ratio: f32,
    /// The frame's time; `None` in still modes, which have no clock and show
    /// every transition and fade as ended.
    pub time_point: Option<Instant>,
    /// The view the frame shows.
    pub view: View,
    /// The map's zoom range, which the sources load tiles within.
    pub min_zoom: f64,
    pub max_zoom: f64,
    /// Whether a gesture or an animation moves the camera, which the frame
    /// draws for speed rather than crispness.
    pub camera_moving: bool,

    /// The version of the style to draw. A renderer compares it with the
    /// version it drew last ([`mln_style::diff::StyleDiff`]).
    pub style: Arc<Style>,
    /// Latest published content of the dynamic images in this style.
    pub image_frames: Arc<crate::image::ImageFrames>,
    /// Latest published frames of dynamic image sources in this style.
    pub image_source_frames: Arc<crate::image::ImageFrames>,
    /// The faces that the style's text draws with: the style's own
    /// `font-faces`, then the app's fallback faces
    /// (`style_font_faces`).
    pub font_faces: Option<Arc<FontFaces>>,
    pub sprite_loaded: bool,
    /// The map's feature state. Each render source takes its own, in place
    /// of what it held.
    pub feature_states: Arc<crate::source::source_state::FeatureStatesBySource>,

    pub file_source: Option<Arc<dyn crate::storage::FileSource>>,
    pub prefetch_zoom_delta: u8,

    /// The still image request that the update renders for, or `None`.
    pub still_image: Option<StillImageId>,
    /// Identifies the update among its map's. A frame's report names the
    /// update it drew ([`RendererEvent::RenderFrameFinished`]).
    ///
    /// [`RendererEvent::RenderFrameFinished`]: crate::RendererEvent::RenderFrameFinished
    pub update_id: UpdateId,
    pub cross_source_collisions: bool,
    /// The map's [`fade_duration`](crate::map::MapOptions::fade_duration).
    pub fade_duration: Option<std::time::Duration>,
    /// Whether symbols and patterns fade: once the map went idle, so what
    /// it shows first doesn't fade in.
    pub fades: bool,
    /// How the map draws its terrain.
    pub terrain: TerrainOptions,
    /// The terrain's ground that `view` stands on: the snapshot of it that
    /// the renderer last reported ([`RendererEvent::TerrainElevation`]) and
    /// the map applied, or `None`. A frame is complete only when this is the
    /// renderer's current snapshot, the same `Arc`, or both are `None`. A
    /// still image draws no other.
    ///
    /// [`RendererEvent::TerrainElevation`]: crate::RendererEvent::TerrainElevation
    pub elevation: Option<Arc<dyn Elevation>>,

    pub tile_lod_zoom_tolerance: f64,
    pub tile_lod_zoom_shift: f64,

    /// How finely tiles are subdivided: the style projection's granularity
    /// while `view` shows any of the sphere, none while it draws plain
    /// Mercator.
    pub subdivision_granularity: SubdivisionGranularitySetting,
    /// Invalidation epochs for `Dependency::HOST` expression functions.
    pub host_expression_epochs: Arc<HostExpressionEpochs>,
    /// The color the main render pass clears to before drawing sky and layers.
    pub clear_color: Color,
    /// Requested MSAA sample count for the main render pass (`1` disables MSAA).
    pub antialiasing_sample_count: u32,
}

// The map and a renderer on another thread share an update.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<UpdateParameters>();
};
