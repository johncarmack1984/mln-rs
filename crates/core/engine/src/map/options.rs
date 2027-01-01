use std::sync::Arc;
use std::time::Duration;

use mln_style::error::Error;
use mln_style::size::Size;

use crate::camera::{ConstrainMode, NorthOrientation};
pub use crate::map_mode::MapMode;
use crate::text::glyph::FontFaces;

/// Fallback font faces configured on [`MapOptions`]: either JSON/wire input
/// parsed when the map is created, or already-parsed font faces.
#[derive(Clone, Debug)]
pub enum FallbackFontFaces {
    Json(mln_wire::json::JsonInput),
    Parsed(Arc<FontFaces>),
}

impl From<String> for FallbackFontFaces {
    fn from(json: String) -> Self {
        Self::Json(mln_wire::json::JsonInput::Text(json))
    }
}

impl From<&str> for FallbackFontFaces {
    fn from(json: &str) -> Self {
        Self::Json(mln_wire::json::JsonInput::Text(json.to_owned()))
    }
}

impl From<mln_wire::json::JsonInput> for FallbackFontFaces {
    fn from(input: mln_wire::json::JsonInput) -> Self {
        Self::Json(input)
    }
}

impl From<FontFaces> for FallbackFontFaces {
    fn from(faces: FontFaces) -> Self {
        Self::Parsed(Arc::new(faces))
    }
}

impl From<Arc<FontFaces>> for FallbackFontFaces {
    fn from(faces: Arc<FontFaces>) -> Self {
        Self::Parsed(faces)
    }
}

/// Validates a map or target scale factor (device pixels per logical pixel)
/// and returns its single-precision `f32` view for renderer and sprite
/// boundaries.
///
/// Fails with [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind)
/// unless `scale_factor` is finite, positive, and representable as a finite
/// positive `f32`.
pub fn validate_scale_factor(scale_factor: f64) -> Result<f32, Error> {
    let pixel_ratio = scale_factor as f32;
    if !scale_factor.is_finite() || scale_factor <= 0.0 || !pixel_ratio.is_finite() || pixel_ratio <= 0.0 {
        return Err(Error::invalid_argument(format!(
            "scale factor {} isn't finite and positive",
            mln_wire::json::DisplayF64(scale_factor)
        )));
    }
    Ok(pixel_ratio)
}

/// What a map does with a style image once no layer uses it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnusedStyleImagePolicy {
    /// Remove it from the style, unless the image sets `keep_unused`. A
    /// layer that uses it again reports it missing with
    /// [`MapEvent::StyleImageMissing`](crate::map::MapEvent::StyleImageMissing).
    #[default]
    Remove,
    /// Keep it in the style.
    Keep,
}

/// How a map renders and lays itself out.
#[derive(Clone, Debug)]
pub struct MapOptions {
    /// Continuous by default, so the map renders as data arrives from the
    /// network and reacts immediately to state changes.
    pub map_mode: MapMode,
    /// Overrides the platform players for video sources.
    pub video_players: Option<Arc<dyn crate::video::VideoPlayers>>,
    /// Limits how far the map can move off the world. `HeightOnly` by
    /// default.
    pub constrain_mode: ConstrainMode,
    /// Which way north points on the screen. Upwards by default.
    pub north_orientation: NorthOrientation,
    /// Whether the symbols of layers that set no collision groups
    /// (`org.maplibre.mlnrs:symbol-collision-groups`) collide across sources.
    /// On by default.
    pub cross_source_collisions: bool,
    /// The size of the map and its renderer backend.
    pub size: Size,
    /// Device pixels per logical pixel (`1.0` by default). Must be finite,
    /// positive, and representable as a finite positive `f32`.
    pub scale_factor: f64,
    /// How long a continuous map's symbols fade in and out as placement
    /// changes what shows, and its patterns cross-fade as the zoom crosses
    /// an integer: placement runs again
    /// once a fade has had this long, sooner while the map zooms out. By
    /// default, the style's transition duration, with placement waiting at
    /// least the default transition's 300 ms. Either way, nothing fades
    /// until the map first goes idle, so what it shows first doesn't fade
    /// in.
    pub fade_duration: Option<Duration>,
    /// What the map does with a style image once no layer uses it. By
    /// default, it removes the image.
    pub unused_style_image_policy: UnusedStyleImagePolicy,
    /// Whether the center stands on the terrain, as
    /// [`Viewport::center_clamped_to_ground`] describes. On by default.
    ///
    /// [`Viewport::center_clamped_to_ground`]: crate::camera::Viewport::center_clamped_to_ground
    pub center_clamped_to_ground: bool,
    /// How the map draws its terrain, for the map's lifetime.
    pub terrain: TerrainOptions,
    /// Fallback font faces for scripts/glyphs the style's fonts do not cover
    /// (as JSON/wire input or pre-parsed [`FontFaces`]). When set, suppresses
    /// automatic system font shaping fallback.
    pub fallback_font_faces: Option<FallbackFontFaces>,
    /// Whether the map falls back to the platform's system fonts for scripts
    /// and glyphs the style's fonts do not cover. On by default.
    pub system_fonts: bool,
    /// Whether CJK ideographs, kana, and hangul are rasterized locally before
    /// fetching glyph PBFs. On by default.
    pub local_ideographs: bool,
    /// Whether attached renderers keep tiles in memory after they leave the
    /// view. On by default.
    pub tile_cache_enabled: bool,
    /// The language of the map's text, a BCP 47 tag such as `"sr"` or
    /// `"zh-Hant"`: `None`, the default, draws each font's default forms.
    pub text_language: Option<String>,
    /// Samples per pixel for multisample anti-aliasing (MSAA) on the map's
    /// main render pass (`1` by default, disabling multisampling).
    ///
    /// Values `0` and `1` disable multisampling. Values above `1` select the
    /// highest sample count the device and backend support that does not exceed
    /// the requested count, falling back to `1` when none is supported (note
    /// that WebGPU supports only `1` and `4`, so `4` is the portable value to
    /// request).
    pub antialiasing_sample_count: u32,
}

impl Default for MapOptions {
    fn default() -> Self {
        MapOptions {
            map_mode: MapMode::Continuous,
            video_players: None,
            constrain_mode: ConstrainMode::HeightOnly,
            north_orientation: NorthOrientation::Upwards,
            cross_source_collisions: true,
            size: Size::new(64, 64),
            scale_factor: 1.0,
            fade_duration: None,
            unused_style_image_policy: UnusedStyleImagePolicy::Remove,
            center_clamped_to_ground: true,
            terrain: TerrainOptions::default(),
            fallback_font_faces: None,
            system_fonts: true,
            local_ideographs: true,
            tile_cache_enabled: true,
            text_language: None,
            antialiasing_sample_count: 1,
        }
    }
}

/// How far the skirts that hang from the edges of terrain tiles reach down.
/// Skirts hide the cracks where the edges of neighboring tiles don't meet,
/// and show through where the layers draped over the terrain are
/// translucent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TerrainSkirtLength {
    /// A fifth of a tile's width at the map's zoom, in meters at the
    /// equator, or in a registered projection in its meters per world unit.
    #[default]
    Auto,
    /// No skirts.
    None,
}

/// How a map draws its terrain, for the map's lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TerrainOptions {
    /// How far the skirts of terrain tiles reach down. `Auto` by default.
    pub skirt_length: TerrainSkirtLength,
    /// The most bytes of GPU memory the textures that the terrain drapes
    /// its layers onto hold, with their mips and the depth and stencil they
    /// draw with. Past it, the drapes of the tiles farthest from the view's
    /// center take fewer texels, and look blurrier; no tile loses its
    /// drape. `None`, the default, sets no limit: the drapes hold what the
    /// view's tiles need.
    pub drape_memory_limit: Option<u64>,
}

impl Default for TerrainOptions {
    fn default() -> Self {
        TerrainOptions { skirt_length: TerrainSkirtLength::Auto, drape_memory_limit: None }
    }
}
