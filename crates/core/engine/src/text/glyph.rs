use std::borrow::Cow;
use std::collections::BTreeMap;
use std::num::{NonZeroU16, NonZeroU32};
use std::sync::Arc;

use mln_style::bitmap::{AlphaImage, PremultipliedImage};
use mln_style::collections::VecMap;
use mln_style::size::Size;
use parking_lot::Mutex;
use smallvec::SmallVec;

use crate::text::atlas::RectU16;
use crate::text::font_face_engine::FontFaceLoadOptions;
use crate::text::font_stack::FontStack;
use crate::text::tagged_string::{FontStackHash, SectionOptions, glyph_stack_hash};

/// Where a glyph comes from: glyph PBFs, or a font file that shapes text,
/// numbered at runtime.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, mln_wire::Wire)]
pub enum GlyphFont {
    #[default]
    FontPBF,
    Face(NonZeroU16),
}

impl GlyphFont {
    /// Text whose fonts the device chooses per character
    /// ([`FontFace::system`]): the glyph store has the renderer's
    /// [`FontChooser`](crate::text::local_fonts::FontChooser) choose a face for
    /// each piece, and its glyphs take those faces' fonts. No glyph has this
    /// font, and no face its number. A constant rather than a variant, so
    /// that a font stays a `u16`.
    pub const SYSTEM: GlyphFont = GlyphFont::Face(NonZeroU16::MAX);

    /// The font file numbered `id`.
    #[must_use]
    pub const fn face(id: NonZeroU16) -> Self {
        GlyphFont::Face(id)
    }

    /// The font's number as stored in a glyph ID's upper half: 0 for
    /// `FontPBF`.
    #[must_use]
    pub const fn id(self) -> u16 {
        match self {
            GlyphFont::FontPBF => 0,
            GlyphFont::Face(id) => id.get(),
        }
    }
}

/// The glyphs in a glyph PBF range, and the ranges of a font stack: all of
/// them, and those that aren't entirely ideographs, which are drawn locally.
#[cfg(any(test, has_cache_database))]
pub(crate) const GLYPHS_PER_GLYPH_RANGE: u32 = 256;
#[cfg(any(test, has_cache_database))]
pub(crate) const GLYPH_RANGES_PER_FONT_STACK: u32 = 256;
#[cfg(any(test, has_cache_database))]
pub(crate) const NON_IDEOGRAPH_GLYPH_RANGES_PER_FONT_STACK: u32 = 97;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GlyphRange {
    pub first: u16,
    pub second: u16,
    pub font: GlyphFont,
}

impl GlyphRange {
    /// The range `first..=second` of `font`.
    #[must_use]
    pub fn new(first: u16, second: u16, font: GlyphFont) -> Self {
        GlyphRange { first, second, font }
    }
}

impl PartialOrd for GlyphRange {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GlyphRange {
    /// Orders by first, then second, then type.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.first, self.second, self.font).cmp(&(other.first, other.second, other.font))
    }
}

/// A glyph: `code` (a BMP character in glyph PBFs, or a font's glyph index)
/// and `type`. Glyphs order by `hash`, the two as one `u32`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, mln_wire::Wire)]
pub struct GlyphID {
    pub code: u16,
    pub(crate) font: GlyphFont,
}

impl GlyphID {
    /// The glyph PBF glyph with `code`, a BMP code point.
    #[must_use]
    pub const fn new(code: u16) -> Self {
        GlyphID { code, font: GlyphFont::FontPBF }
    }

    /// The glyph PBF glyph of `c`. Glyph PBFs only cover the BMP, so a
    /// character beyond it has none.
    #[must_use]
    pub fn from_char(c: char) -> Option<Self> {
        pbf_code(c).map(GlyphID::from)
    }

    /// The character that a glyph PBF glyph stands for; `None` for a
    /// surrogate code.
    #[must_use]
    pub(crate) fn char(self) -> Option<char> {
        char::from_u32(u32::from(self.code))
    }

    #[must_use]
    pub fn with_type(index: u16, font: GlyphFont) -> Self {
        GlyphID { code: index, font }
    }

    /// The type in the high 16 bits and the code in the low ones.
    #[must_use]
    pub(crate) fn hash(self) -> u32 {
        (u32::from(self.font.id()) << 16) | u32::from(self.code)
    }
}

impl PartialOrd for GlyphID {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GlyphID {
    /// Compares `hash`.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.hash().cmp(&other.hash())
    }
}

impl From<u16> for GlyphID {
    fn from(code: u16) -> Self {
        GlyphID::new(code)
    }
}

/// The code of `c`'s glyph in glyph PBFs, which only cover the BMP.
#[must_use]
pub(crate) fn pbf_code(c: char) -> Option<u16> {
    u16::try_from(u32::from(c)).ok()
}

pub(crate) type GlyphIDs = BTreeMap<GlyphID, u8>;

/// The 256-glyph range that contains `glyph`. Only works for the BMP.
#[must_use]
pub fn glyph_range(glyph: GlyphID) -> GlyphRange {
    let start = glyph.code & 0xff00;
    GlyphRange::new(start, start | 0xff, glyph.font)
}

/// Default target rasterization scale multiplier for color glyphs (`2x` =
/// `48 px/em`) when no label-specific size is known.
pub const DEFAULT_COLOR_SCALE: u8 = 2;

/// Power-of-2 color glyph scale buckets relative to `ONE_EM` (`24 px/em`):
/// `1x` (24), `2x` (48), `4x` (96), `8x` (192). Because each value is a
/// distinct power of two (`0b0001..=0b1000`), a single `u8` bitmask represents
/// any subset of requested scales with zero heap allocation.
pub const COLOR_SCALE_BUCKETS: [u8; 4] = [1, 2, 4, 8];

/// Quantizes a target physical em size (in screen pixels:
/// `text_size * section_scale * pixel_ratio`) into a power-of-2 scale
/// multiplier (`1, 2, 4, 8`) relative to `ONE_EM` (`24 px`).
#[must_use]
pub fn color_scale_bucket(physical_em_px: f32) -> u8 {
    raster_scale_bucket(physical_em_px / 24.0)
}

pub(crate) fn raster_scale_bucket(ratio: f32) -> u8 {
    if ratio <= 1.0 {
        1
    } else if ratio <= 2.0 {
        2
    } else if ratio <= 4.0 {
        4
    } else {
        8
    }
}

/// Scale buckets in a request, defaulting to 48 px/em for an unspecified scale.
pub(crate) fn color_scales(mask: u8) -> impl Iterator<Item = u8> {
    let mask = if mask == 0 { DEFAULT_COLOR_SCALE } else { mask };
    COLOR_SCALE_BUCKETS.into_iter().filter(move |scale| mask & scale != 0)
}

/// An SDF or a stack of color planes. Leaving zero unused keeps
/// `Option<GlyphPosition>` the same size as `GlyphPosition` in the atlas.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, mln_wire::Wire)]
pub struct GlyphPaint(NonZeroU32);

impl GlyphPaint {
    /// A signed distance field in the alpha atlas.
    pub const SDF: Self = Self(NonZeroU32::MAX);
    /// A 32 px/em outline field with a six-unit margin including atlas
    /// padding. Plane stacks use at most 30 bits.
    pub const OUTLINE: Self = Self(NonZeroU32::new(1 << 30).unwrap());
    /// A single RGBA bitmap with its own colors.
    pub const FIXED: Self = Self(NonZeroU32::MIN);

    /// Two-bit plane tags packed bottom-to-top in [`planes`](Self::planes).
    pub(crate) const PLANE_FIXED: u32 = 1;
    pub(crate) const PLANE_MASK: u32 = 2;
    pub(crate) const PLANE_GRADIENT: u32 = 3;

    /// Transparent separator rows between stacked planes in a color glyph strip.
    pub(crate) const PLANE_GAP: u32 = 2;

    /// Total logical margin (in 24 px/em units) around an [`OUTLINE`](Self::OUTLINE)
    /// glyph once the atlas adds its 1-texel border.
    pub(crate) const OUTLINE_MARGIN: f32 = 6.0;

    // Plane codes occupy bits 0..29. A palette mask can be visible even
    // with transparent text, just like a plane of fixed color.
    const PALETTE: u32 = 1 << 31;

    #[cfg(feature = "font-face-shaper")]
    pub(crate) fn with_palette(planes: u32) -> Self {
        Self::from_planes(planes | Self::PALETTE)
    }

    pub(crate) fn wire(self) -> u32 {
        if self == Self::SDF { 0 } else { self.0.get() }
    }

    pub(crate) fn from_planes(planes: u32) -> Self {
        NonZeroU32::new(planes).map_or(Self::SDF, Self)
    }

    /// Whether the glyph draws from the RGBA atlas.
    #[must_use]
    pub fn is_color(self) -> bool {
        self.planes() != 0
    }

    /// Number of equally sized planes in the padded atlas rectangle.
    #[must_use]
    pub fn plane_count(self) -> u16 {
        (self.planes().max(1).ilog2() / 2 + 1) as u16
    }

    /// Whether any plane can draw even with a transparent text color,
    /// including a color supplied by a palette paint property.
    #[must_use]
    pub fn has_fixed_color(self) -> bool {
        self.is_color() && self.0.get() & (Self::PALETTE | 0x1555_5555) != 0
    }

    /// Zero for an SDF. Color glyphs have two bits per RGBA atlas plane,
    /// bottom paint first. 1 is fixed color, 2 is paint coverage,
    /// 3 adds the next plane's paint weights to a gradient's fixed
    /// contribution before compositing.
    #[must_use]
    pub const fn planes(self) -> u32 {
        if self.0.get() & Self::OUTLINE.0.get() != 0 { 0 } else { self.0.get() & !Self::PALETTE }
    }
}

#[derive(Clone, Copy, PartialEq, Debug, mln_wire::Wire)]
pub struct GlyphMetrics {
    pub width: u32,
    pub height: u32,
    pub left: f32,
    pub top: f32,
    pub advance: u32,
    /// Horizontal and vertical ratios of bitmap texels to logical 24 px/em
    /// glyph units (`[1.0; 2]` for standard 24 px SDF glyphs, `[4.0 / 3.0; 2]`
    /// for 32 px local outlines, `[s, s]` for demand-scaled `COLR` glyphs, or
    /// `[ppem_x / 24.0, ppem_y / 24.0]` for bitmap color strikes).
    pub texture_scale: [f32; 2],
    pub paint: GlyphPaint,
}

impl Default for GlyphMetrics {
    fn default() -> Self {
        GlyphMetrics {
            width: 0,
            height: 0,
            left: 0.0,
            top: 0.0,
            advance: 0,
            texture_scale: [1.0, 1.0],
            paint: GlyphPaint::SDF,
        }
    }
}

impl GlyphMetrics {
    /// Positive `[x, y]` texture scale factors, defaulting each axis to `1.0`
    /// if unset or invalid.
    #[must_use]
    pub fn texture_scale(&self) -> [f32; 2] {
        let [sx, sy] = self.texture_scale;
        [if sx.is_finite() && sx > 0.0 { sx } else { 1.0 }, if sy.is_finite() && sy > 0.0 { sy } else { 1.0 }]
    }

    /// Logical padding (in 24 px/em units) stored inside the glyph's bitmap on
    /// each side, excluding the 1-texel border added when packing into an atlas.
    #[must_use]
    pub(crate) fn bitmap_padding(&self) -> [f32; 2] {
        if self.paint == GlyphPaint::OUTLINE {
            let [sx, sy] = self.texture_scale();
            [GlyphPaint::OUTLINE_MARGIN - 1.0 / sx, GlyphPaint::OUTLINE_MARGIN - 1.0 / sy]
        } else if !self.paint.is_color() {
            [f32::from(Glyph::BORDER_SIZE); 2]
        } else {
            [0.0, 0.0]
        }
    }
}

pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

pub(crate) fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// A glyph's pixel data: a single-channel coverage or SDF bitmap, or a
/// premultiplied RGBA color bitmap.
#[derive(Clone, PartialEq, Debug, mln_wire::Wire)]
pub enum GlyphBitmap {
    /// Coverage or a signed distance field. Outline fields have a wider
    /// border than the three pixels in supplied PBFs.
    Alpha(AlphaImage),
    /// Premultiplied RGBA pixels of a color glyph (`COLRv0`/`COLRv1`).
    Color(PremultipliedImage),
}

impl Default for GlyphBitmap {
    fn default() -> Self {
        GlyphBitmap::Alpha(AlphaImage::default())
    }
}

impl GlyphBitmap {
    #[must_use]
    pub fn valid(&self) -> bool {
        match self {
            GlyphBitmap::Alpha(image) => image.valid(),
            GlyphBitmap::Color(image) => image.valid(),
        }
    }

    #[must_use]
    pub fn size(&self) -> Size {
        match self {
            GlyphBitmap::Alpha(image) => image.size,
            GlyphBitmap::Color(image) => image.size,
        }
    }

    #[must_use]
    pub fn data(&self) -> &[u8] {
        match self {
            GlyphBitmap::Alpha(image) => &image.data,
            GlyphBitmap::Color(image) => &image.data,
        }
    }

    #[must_use]
    pub fn is_color(&self) -> bool {
        matches!(self, GlyphBitmap::Color(_))
    }

    #[must_use]
    pub fn as_alpha(&self) -> Option<&AlphaImage> {
        match self {
            GlyphBitmap::Alpha(image) => Some(image),
            GlyphBitmap::Color(_) => None,
        }
    }

    #[must_use]
    pub fn as_color(&self) -> Option<&PremultipliedImage> {
        match self {
            GlyphBitmap::Alpha(_) => None,
            GlyphBitmap::Color(image) => Some(image),
        }
    }
}

/// A glyph's bitmap and metrics.
#[derive(Clone, PartialEq, Debug, Default, mln_wire::Wire)]
pub struct Glyph {
    pub id: GlyphID,
    /// Coverage, signed distances or premultiplied RGBA color planes.
    pub bitmap: GlyphBitmap,
    pub metrics: GlyphMetrics,
}

impl Glyph {
    /// Largest width or height of a monochrome glyph in pixels, excluding the
    /// SDF border.
    pub(crate) const MAX_DIMENSION: u32 = 255;

    /// Largest width or height of a color glyph bitmap in pixels.
    #[cfg(feature = "font-face-shaper")]
    pub(crate) const MAX_COLOR_DIMENSION: u32 = 512;

    /// The SDF border around each glyph bitmap. We're using this value
    /// throughout the Mapbox GL ecosystem. If this is different, the glyphs
    /// also need to be reencoded.
    pub(crate) const BORDER_SIZE: u8 = 3;

    /// Returns the glyph's single-plane bitmap, flattening any multi-plane
    /// `COLR` strip into premultiplied sRGBA with the default opaque-black
    /// OpenType foreground color baked in.
    ///
    /// Returns `None` if the bitmap is empty, invalid, or malformed.
    #[must_use]
    pub(crate) fn flatten_bitmap(&self) -> Option<FlatGlyphBitmap<'_>> {
        if self.bitmap.size().is_empty() || !self.bitmap.valid() {
            return None;
        }
        let paint = self.metrics.paint;
        match &self.bitmap {
            GlyphBitmap::Alpha(image) if !paint.is_color() => Some(FlatGlyphBitmap::Sdf(image)),
            GlyphBitmap::Color(image) if paint == GlyphPaint::FIXED => {
                Some(FlatGlyphBitmap::Color(Cow::Borrowed(image)))
            }
            GlyphBitmap::Color(image) if paint.is_color() => {
                Some(FlatGlyphBitmap::Color(Cow::Owned(flatten_color_planes(image, paint)?)))
            }
            _ => None,
        }
    }
}

/// A glyph's decoded single-plane bitmap: either an alpha signed distance
/// field or a premultiplied sRGBA image with any multi-plane strip flattened.
pub(crate) enum FlatGlyphBitmap<'a> {
    Sdf(&'a AlphaImage),
    Color(Cow<'a, PremultipliedImage>),
}

impl FlatGlyphBitmap<'_> {
    #[must_use]
    pub(crate) fn size(&self) -> Size {
        match self {
            Self::Sdf(image) => image.size,
            Self::Color(image) => image.size,
        }
    }

    #[must_use]
    pub(crate) fn is_sdf(&self) -> bool {
        matches!(self, Self::Sdf(_))
    }
}

fn flatten_color_planes(image: &PremultipliedImage, paint: GlyphPaint) -> Option<PremultipliedImage> {
    let gap = GlyphPaint::PLANE_GAP;
    let plane_count = u32::from(paint.plane_count());
    let total_with_gap = image.size.height.checked_add(gap)?;
    if !total_with_gap.is_multiple_of(plane_count) {
        return None;
    }
    let rows = total_with_gap / plane_count;
    let height = rows.checked_sub(gap)?;
    if height == 0 {
        return None;
    }
    let stride = (image.size.width as usize).checked_mul(4)?;
    let step = (rows as usize).checked_mul(stride)?;
    let mut pixels = vec![0u8; stride.checked_mul(height as usize)?];
    for (i, dst) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *dst = compose_planes(&image.data[i * 4..], step, paint.planes())?;
    }
    Some(PremultipliedImage::from_vec(Size::new(image.size.width, height), pixels))
}

/// Composites a vertical stack of `COLR` planes bottom-to-top in linear light.
/// Foreground masks contribute only their coverage because the default OpenType
/// foreground color is opaque black. Mixed gradients combine their fixed and
/// foreground halves before source-over.
fn compose_planes(data: &[u8], step: usize, mut planes: u32) -> Option<[u8; 4]> {
    let mut color = [0.0f32; 3];
    let mut alpha = 0.0f32;
    let mut gradient = ([0.0f32; 3], 0.0f32);
    let mut offset = 0usize;
    while planes != 0 {
        let pixel = data.get(offset..offset + 4)?;
        let mut a = f32::from(pixel[3]) / 255.0;
        let kind = planes & 3;
        let rgb = match kind {
            GlyphPaint::PLANE_FIXED | GlyphPaint::PLANE_GRADIENT if a > 0.0 => {
                std::array::from_fn(|i| srgb_to_linear((f32::from(pixel[i]) / 255.0 / a).clamp(0.0, 1.0)) * a)
            }
            GlyphPaint::PLANE_FIXED | GlyphPaint::PLANE_GRADIENT | GlyphPaint::PLANE_MASK => [0.0; 3],
            _ => return None,
        };
        if kind == GlyphPaint::PLANE_GRADIENT {
            gradient = (rgb, a);
        } else {
            a = (a + gradient.1).min(1.0);
            color = std::array::from_fn(|i| rgb[i] + gradient.0[i] + color[i] * (1.0 - a));
            alpha = a + alpha * (1.0 - a);
            gradient = ([0.0; 3], 0.0);
        }
        planes >>= 2;
        offset = offset.checked_add(step)?;
    }
    let a = to_u8(alpha);
    if a == 0 {
        return Some([0; 4]);
    }
    let [r, g, b] = color.map(|c| to_u8(linear_to_srgb(c / alpha) * alpha).min(a));
    Some([r, g, b, a])
}

/// A font stack's glyphs. A tile can have thousands, which a batch adds in id
/// order, so that they append.
pub(crate) type Glyphs = VecMap<GlyphID, Option<Arc<Glyph>>>;
pub type GlyphMap = VecMap<FontStackHash, Glyphs>;

pub(crate) type ColorGlyphs = VecMap<(GlyphID, u8), Arc<Glyph>>;
pub type ColorGlyphMap = VecMap<FontStackHash, ColorGlyphs>;

/// The metrics carried through layout. The atlas rectangle already gives
/// the dimensions, and the texture scale is validated once at packing.
#[derive(Clone, Copy, PartialEq, Debug, mln_wire::Wire)]
pub struct GlyphLayout {
    pub left: f32,
    pub top: f32,
    pub advance: u32,
    pub texture_scale: [f32; 2],
    pub paint: GlyphPaint,
}

impl From<GlyphMetrics> for GlyphLayout {
    fn from(metrics: GlyphMetrics) -> Self {
        Self {
            left: metrics.left,
            top: metrics.top,
            advance: metrics.advance,
            texture_scale: metrics.texture_scale(),
            paint: metrics.paint,
        }
    }
}

impl Default for GlyphLayout {
    fn default() -> Self {
        GlyphMetrics::default().into()
    }
}

/// What a [`PositionedGlyph`] draws.
#[derive(Clone, Debug, PartialEq)]
pub enum PositionedContent {
    Glyph(GlyphID),
    /// An inline image, by its ID.
    Image(Box<str>),
}

/// A glyph or an inline image of a shaped label, placed relative to the
/// label's anchor, in pixels at a font size of `ONE_EM`.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionedGlyph {
    pub content: PositionedContent,
    pub x: f32,
    pub y: f32,
    /// Whether the glyph stands upright in a vertical line rather than
    /// turning with it.
    pub vertical: bool,
    pub scale: f32,
    /// Where the glyph or image is in its atlas.
    pub rect: RectU16,
    pub metrics: GlyphLayout,
    /// The index of the glyph's section in its `TaggedString`.
    pub section_index: usize,
    /// Placement group along a curved line: glyphs on the same line that
    /// share a `group` share one curve anchor and rotation angle so combining
    /// marks stay attached to their bases and joined cursive letters stay
    /// connected.
    pub group: u32,
}

/// A line of a shaped label, referencing a slice of [`Shaping::glyphs`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PositionedLine {
    /// Start index in [`Shaping::glyphs`].
    pub start: u32,
    /// Number of glyphs on this line.
    pub len: u32,
    /// How far the line's content reaches below a line of `ONE_EM` glyphs:
    /// its largest section's growth beyond one em, or an inline image's.
    pub line_offset: f32,
}

/// A box around a label's anchor: its edges' offsets from the anchor, with y
/// down.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bounds {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl Bounds {
    #[must_use]
    pub fn width(&self) -> f32 {
        self.right - self.left
    }

    #[must_use]
    pub fn height(&self) -> f32 {
        self.bottom - self.top
    }
}

/// What text needs from the image atlas. Each variant needs everything
/// the preceding ones do, so the maximum covers a whole group of labels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, mln_wire::Wire)]
pub enum TextImages {
    #[default]
    None,
    /// Inline images use the image atlas alongside the glyph atlas.
    Inline,
    /// Inline distance fields and color glyphs need linear filtering even at a constant text size.
    Foreground,
    /// A glyph with its own colors can draw even with transparent text-color.
    FixedColor,
}

/// A label's text, broken into lines and placed glyph by glyph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shaping {
    /// Positioned glyphs of every line, stored contiguously in line order.
    pub glyphs: Vec<PositionedGlyph>,
    pub lines: SmallVec<[PositionedLine; 4]>,
    /// The box the text takes, moved by the layout's offset.
    pub bounds: Bounds,
    /// Whether a glyph stands upright, as in vertical text.
    pub verticalizable: bool,
    pub images: TextImages,
}

impl Shaping {
    /// The y of a label's first line before alignment moves it, which suits
    /// glyph PBFs' metrics. It belongs in the font's metadata.
    pub const Y_OFFSET: f32 = -17.0;

    /// Whether no line has a glyph.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }

    /// Empties the shaping while keeping its glyph buffer capacity for reuse.
    pub fn clear(&mut self) {
        self.glyphs.clear();
        self.lines.clear();
        self.bounds = Bounds::default();
        self.verticalizable = false;
        self.images = TextImages::None;
    }

    /// The positioned glyphs belonging to `line`.
    #[must_use]
    pub fn line_glyphs(&self, line: &PositionedLine) -> &[PositionedGlyph] {
        let start = line.start as usize;
        let end = start.saturating_add(line.len as usize);
        self.glyphs.get(start..end).unwrap_or(&[])
    }
}

pub(crate) use mln_style::font_face::FontFaceRange;
pub use mln_style::font_face::FontPalette;

/// The bytes of a font file that an app already holds, such as a
/// memory-mapped file, shared without a copy, and which of its faces to use.
/// A font face's file can be TrueType or OpenType, a collection of them, WOFF
/// or WOFF2.
#[derive(Clone)]
pub struct FontData {
    bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    face_index: u32,
    /// Explicit variation coordinates for this font instance,
    /// applied instead of clamping a CSS weight onto `wght` when they set
    /// `wght`.
    #[cfg(feature = "font-face-shaper")]
    variations: Vec<crate::text::weight::Variation>,
    /// The CoreText font that draws the glyph outlines, for a system font
    /// whose outlines are in a format the map doesn't read.
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    core_text_outlines: Option<crate::text::system_fonts::apple::Font>,
}

impl FontData {
    /// The file's first face.
    pub(crate) fn new(bytes: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        FontData {
            bytes,
            face_index: 0,
            #[cfg(feature = "font-face-shaper")]
            variations: Vec::new(),
            #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
            core_text_outlines: None,
        }
    }

    /// The font with explicit variation coordinates.
    #[cfg(feature = "font-face-shaper")]
    #[must_use]
    pub(crate) fn with_variations(self, variations: Vec<crate::text::weight::Variation>) -> Self {
        FontData { variations, ..self }
    }

    /// The explicit variation coordinates, if any.
    #[cfg(feature = "font-face-shaper")]
    pub(crate) fn variations(&self) -> &[crate::text::weight::Variation] {
        &self.variations
    }

    /// The font, with its glyph outlines drawn by CoreText's `font` rather
    /// than read from its bytes.
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    #[must_use]
    pub(crate) fn with_core_text_outlines(self, font: crate::text::system_fonts::apple::Font) -> Self {
        FontData { core_text_outlines: Some(font), ..self }
    }

    /// The CoreText font that draws the glyph outlines, if not the bytes.
    #[cfg(all(target_vendor = "apple", feature = "system-fonts"))]
    pub(crate) fn core_text_outlines(&self) -> Option<&crate::text::system_fonts::apple::Font> {
        self.core_text_outlines.as_ref()
    }

    /// Face `index` of a collection, rather than its first.
    #[must_use]
    pub fn with_face_index(self, index: u32) -> Self {
        FontData { face_index: index, ..self }
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        (*self.bytes).as_ref()
    }

    /// Which face of a collection to use: 0 for a file of one face.
    #[must_use]
    pub fn face_index(&self) -> u32 {
        self.face_index
    }

    /// The same bytes, for readers that take any shared bytes.
    #[must_use]
    #[cfg(feature = "font-face-shaper")]
    pub(crate) fn shared(&self) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        Arc::clone(&self.bytes)
    }
}

impl Default for FontData {
    fn default() -> Self {
        FontData::from(Vec::new())
    }
}

impl From<Vec<u8>> for FontData {
    fn from(bytes: Vec<u8>) -> Self {
        FontData::new(Arc::new(bytes))
    }
}

impl From<Arc<Vec<u8>>> for FontData {
    fn from(bytes: Arc<Vec<u8>>) -> Self {
        FontData::new(bytes)
    }
}

impl std::fmt::Debug for FontData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Not the bytes: they may load on first access.
        f.debug_struct("FontData").field("face_index", &self.face_index).finish_non_exhaustive()
    }
}

/// Equal when both share the same bytes and use the same face and variations.
impl PartialEq for FontData {
    fn eq(&self, other: &Self) -> bool {
        #[cfg(feature = "font-face-shaper")]
        let variations_eq = self.variations == other.variations;
        #[cfg(not(feature = "font-face-shaper"))]
        let variations_eq = true;
        Arc::ptr_eq(&self.bytes, &other.bytes) && self.face_index == other.face_index && variations_eq
    }
}

/// A font file that draws a font's characters in `ranges`, from a style's
/// `font-faces` or an app's fallback faces. A face without a name is a
/// fallback, which every font stack uses after the faces that name one of
/// its fonts: in a style with glyph PBFs, for the text they can't shape; or
/// one of the device's fonts ([`FontFace::device`]), which has no ranges.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub struct FontFace {
    /// The type of the face's glyphs.
    pub font: GlyphFont,
    /// The `text-font` name it draws, or "" for a fallback.
    pub name: String,
    pub(crate) url: String,
    /// The code points it draws, first and last.
    pub ranges: Vec<FontFaceRange>,
    /// The font file itself, which the map then uses instead of fetching
    /// `url`. Left out of the faces that workers get, which don't read
    /// font files.
    #[wire(skip)]
    pub(crate) data: Option<FontData>,
    /// Only the shaper opens the file. Tile workers use the resulting glyph type.
    #[wire(skip)]
    pub(crate) options: FontFaceLoadOptions,
}

impl FontFace {
    /// Uses the font file at `url` for the characters in `ranges`.
    /// Only applies to labels whose `text-font` includes `name`.
    #[must_use]
    pub fn new(name: &str, url: &str, ranges: Vec<FontFaceRange>) -> Self {
        Self::with_options(name, url, ranges, FontFaceLoadOptions::default())
    }

    /// Like [`new`](Self::new), but works as a fallback for any `text-font`.
    #[must_use]
    pub fn fallback(url: &str, ranges: Vec<FontFaceRange>) -> Self {
        FontFace::new("", url, ranges)
    }

    fn with_options(name: &str, url: &str, ranges: Vec<FontFaceRange>, options: FontFaceLoadOptions) -> Self {
        let font = face_type_with_options(url, name, &ranges, &options, 0);
        Self { font, name: name.to_owned(), url: url.to_owned(), ranges, data: None, options }
    }

    /// Selects the OpenType `CPAL` palette used to render color glyphs.
    #[must_use]
    pub fn with_palette(mut self, palette: FontPalette) -> Self {
        self.options.palette = palette;
        self.refresh_font_type();
        self
    }

    /// Applies per-index `CPAL` color overrides on top of the selected palette.
    /// The reserved foreground index 65535 is ignored.
    #[must_use]
    pub fn with_palette_overrides(mut self, overrides: Vec<(u16, mln_style::color::Color)>) -> Self {
        self.options.palette_overrides = mln_style::font_face::palette_overrides(overrides);
        self.refresh_font_type();
        self
    }

    fn refresh_font_type(&mut self) {
        if self.font != GlyphFont::FontPBF && self.font != GlyphFont::SYSTEM {
            self.font = face_type_with_options(
                &self.url,
                &self.name,
                &self.ranges,
                &self.options,
                self.data.as_ref().map_or(0, FontData::face_index),
            );
        }
    }

    /// The device's fonts, as a fallback face: in a style with glyph PBFs,
    /// for the text in `ranges` that PBFs can't shape; in a style without, for
    /// all the text the style's own faces don't draw. For each character, the
    /// glyph store has the renderer's
    /// [`FontChooser`](crate::text::local_fonts::FontChooser) choose the face
    /// that draws it.
    #[must_use]
    pub fn system(ranges: Vec<FontFaceRange>) -> Self {
        Self {
            font: GlyphFont::SYSTEM,
            name: String::new(),
            url: String::new(),
            ranges,
            data: None,
            options: FontFaceLoadOptions::default(),
        }
    }

    /// One of the device's fonts, which a
    /// [`FontChooser`](crate::text::local_fonts::FontChooser) chose, at the
    /// OpenType `weight` and `italic` style its label's font name asks for. It
    /// has no name and no ranges, holds its font file, and `url` only names it
    /// (`file:///path#index`, or `font://PostScriptName` for a CoreText
    /// font). The same url, weight and style get the same type for the life of
    /// the process.
    #[must_use]
    pub fn device(url: &str, weight: u16, italic: bool, data: FontData) -> Self {
        let options = FontFaceLoadOptions { weight, italic, ..Default::default() };
        Self::with_options("", url, Vec::new(), options).with_data(data)
    }

    /// Uses `data` as the font file instead of downloading it.
    ///
    /// The URL is still used to tell fonts apart, so give each font its own.
    #[must_use]
    pub fn with_data(mut self, data: FontData) -> Self {
        let changed = self.data.as_ref().map_or(0, FontData::face_index) != data.face_index();
        self.data = Some(data);
        if changed {
            self.refresh_font_type();
        }
        self
    }
}

/// A style's face, or an app's fallback face without a name, with its glyph
/// type.
impl From<&mln_style::font_face::FontFace> for FontFace {
    fn from(face: &mln_style::font_face::FontFace) -> Self {
        let options = FontFaceLoadOptions {
            palette: face.palette,
            palette_overrides: face.palette_overrides.clone(),
            features: face.features.clone(),
            variations: face.variations.clone(),
            ..Default::default()
        };
        Self::with_options(&face.name, &face.url, face.ranges.clone(), options)
    }
}

impl mln_style::font_face::FontCoverage for FontFace {
    fn covers(&self, c: char) -> bool {
        mln_style::font_face::ranges_cover(&self.ranges, c)
    }
}

pub type FontFaces = Vec<FontFace>;

/// Whether `a` and `b` are equal faces: the same list, or one that has the
/// same faces, as a style that loads again makes.
#[must_use]
pub(crate) fn same_font_faces(a: Option<&Arc<FontFaces>>, b: Option<&Arc<FontFaces>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
        (None, None) => true,
        _ => false,
    }
}

/// The faces that a map draws a style's text with: the style's own
/// `font-faces`, then `fallback`, the app's. `None` when the style has no
/// `font-faces` and the app no fallback faces.
#[must_use]
pub(crate) fn style_font_faces(
    style: Option<&mln_style::font_face::FontFaces>,
    fallback: Option<&FontFaces>,
) -> Option<Arc<FontFaces>> {
    let fallback = fallback.filter(|faces| !faces.is_empty());
    if style.is_none() && fallback.is_none() {
        return None;
    }
    let style = style.into_iter().flatten().map(FontFace::from);
    Some(Arc::new(style.chain(fallback.into_iter().flatten().cloned()).collect()))
}

/// How a font face shapes a text: along a horizontal line, in the
/// direction its characters run, or upright down a vertical line, with the
/// font's vertical forms.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, mln_wire::Wire)]
pub enum TextOrientation {
    #[default]
    Horizontal,
    /// A horizontal run whose direction was resolved before splitting by face.
    Run {
        rtl: bool,
    },
    Upright,
}

impl TextOrientation {
    pub(crate) fn direction(self) -> Option<crate::text::ShapeDirection> {
        match self {
            Self::Horizontal => None,
            Self::Run { rtl } => Some(crate::text::ShapeDirection::horizontal(rtl)),
            Self::Upright => Some(crate::text::ShapeDirection::TopToBottom),
        }
    }
}

/// CPAL indices represented by the RGB coverage channels. The reserved
/// foreground index marks an unused channel, including a section-only
/// override absent from this section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, mln_wire::Wire)]
pub struct PaletteIndices(pub [u16; 3]);

impl Default for PaletteIndices {
    fn default() -> Self {
        Self([u16::MAX; 3])
    }
}

impl PaletteIndices {
    pub(crate) fn stack(self, stack: FontStackHash) -> FontStackHash {
        use std::hash::{DefaultHasher, Hash, Hasher};
        if self == Self::default() {
            return stack;
        }
        let mut h = DefaultHasher::new();
        (stack, self).hash(&mut h);
        h.finish()
    }
}

/// Runs with the same face, orientation and language override shape together.
/// Without an override they use the map's language.
pub type ShapeKey = (GlyphFont, TextOrientation, Option<Arc<str>>);

/// Shaping depends on the text, never its paint. A shaped run normally
/// needs just one set of color scales, even across many features.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub enum RasterDemand {
    One((PaletteIndices, u8)),
    Several(Vec<(PaletteIndices, u8)>),
}

impl From<u8> for RasterDemand {
    fn from(scales: u8) -> Self {
        Self::One((PaletteIndices::default(), scales))
    }
}

impl RasterDemand {
    fn add(&mut self, palette: PaletteIndices, scale: u8) {
        match self {
            Self::One((p, scales)) if *p == palette => *scales |= scale,
            Self::One(first) => *self = Self::Several(vec![*first, (palette, scale)]),
            Self::Several(requests) => {
                if let Some((_, scales)) = requests.iter_mut().find(|(p, _)| *p == palette) {
                    *scales |= scale;
                } else {
                    requests.push((palette, scale));
                }
            }
        }
    }

    pub(crate) fn requests(&self) -> &[(PaletteIndices, u8)] {
        match self {
            Self::One(first) => std::slice::from_ref(first),
            Self::Several(requests) => requests,
        }
    }
}

pub(crate) type ShapeRequests = VecMap<FontStack, VecMap<ShapeKey, BTreeMap<Vec<char>, RasterDemand>>>;

/// The shaped texts that `ShapeRequests` resolve to.
pub type ShapeResults = VecMap<FontStack, VecMap<ShapeKey, BTreeMap<Vec<char>, Arc<crate::text::ShapedText>>>>;

/// Individual glyphs requested for one font stack and language override.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub struct GlyphRequest {
    pub palette: PaletteIndices,
    pub fonts: FontStack,
    pub language: Option<Arc<str>>,
    pub ids: GlyphIDs,
}

/// Glyphs and texts requested by a layout, each with a bitmask of the
/// scale buckets at which a color glyph is needed.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct GlyphDependencies {
    pub glyphs: VecMap<FontStackHash, GlyphRequest>,
    pub shapes: ShapeRequests,
}

impl GlyphDependencies {
    /// Request one shaping of the text and all the color rasters its uses need.
    pub fn record_shape(
        &mut self,
        stack: FontStack,
        key: ShapeKey,
        text: Vec<char>,
        palette: PaletteIndices,
        scale: u8,
    ) {
        self.shapes
            .entry(stack)
            .or_default()
            .entry(key)
            .or_default()
            .entry(text)
            .and_modify(|demand| demand.add(palette, scale))
            .or_insert(RasterDemand::One((palette, scale)));
    }

    /// Request a section's glyphs and give the section the same atlas key.
    /// Only individual glyphs need language in their key. Shaping already
    /// selects distinct glyph IDs for localized forms.
    pub fn record_section_glyphs(
        &mut self,
        section: &mut SectionOptions,
        language: Option<&Arc<str>>,
        gids: impl IntoIterator<Item = GlyphID>,
    ) {
        let (language, scale) = if section.font == GlyphFont::FontPBF {
            if let Some(language) = language {
                section.font_stack_hash = section.palette.stack(glyph_stack_hash(&section.font_stack, Some(language)));
            }
            (language, section.color_scale)
        } else {
            (None, 0)
        };
        self.record_glyphs(section.font_stack_hash, &section.font_stack, language, section.palette, scale, gids);
    }

    /// Request individual glyphs in the map's default language.
    pub fn record_pbf_glyphs(&mut self, font_stack: &[String], scale: u8, gids: impl IntoIterator<Item = GlyphID>) {
        self.record_glyphs(
            glyph_stack_hash(font_stack, None),
            font_stack,
            None,
            PaletteIndices::default(),
            scale,
            gids,
        );
    }

    fn record_glyphs(
        &mut self,
        key: FontStackHash,
        font_stack: &[String],
        language: Option<&Arc<str>>,
        palette: PaletteIndices,
        scale: u8,
        gids: impl IntoIterator<Item = GlyphID>,
    ) {
        let request = self.glyphs.get_or_insert_with(&key, || GlyphRequest {
            palette,
            fonts: font_stack.to_vec(),
            language: language.cloned(),
            ids: GlyphIDs::new(),
        });
        for gid in gids {
            *request.ids.entry(gid).or_default() |= scale;
        }
    }
}

/// Where a glyph is in an atlas, and its metrics. A glyph without a bitmap
/// (a space, say) has an empty `rect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct GlyphPosition {
    pub rect: RectU16,
    pub metrics: GlyphLayout,
}

/// The monochrome glyphs of a layout's font stacks: `None` for one that no
/// font has, or whose range failed to load.
pub type MonochromeGlyphPositions = VecMap<FontStackHash, BTreeMap<GlyphID, Option<GlyphPosition>>>;

/// The RGBA color glyphs of a layout's font stacks, keyed by `(GlyphID, scale)`
/// so the same glyph can appear at different display sizes within a single
/// tile. `None` records a scale variant that could not be packed into the
/// atlas.
pub type ColorGlyphPositions = VecMap<FontStackHash, BTreeMap<(GlyphID, u8), Option<GlyphPosition>>>;

/// All atlas glyph positions for a layout: monochrome SDF glyphs on the alpha
/// atlas page and RGBA color glyphs on the RGBA image page.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct GlyphPositions {
    pub glyphs: MonochromeGlyphPositions,
    pub color: ColorGlyphPositions,
}

impl GlyphPositions {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty() && self.color.is_empty()
    }

    pub fn clear(&mut self) {
        self.glyphs.clear();
        self.color.clear();
    }

    pub(crate) fn for_stack(&self, stack: FontStackHash) -> StackGlyphs<'_> {
        StackGlyphs { glyphs: self.glyphs.get(&stack), color: self.color.get(&stack) }
    }
}

/// A section's font stack, resolved once for all its characters.
#[derive(Clone, Copy, Default)]
pub(crate) struct StackGlyphs<'a> {
    glyphs: Option<&'a BTreeMap<GlyphID, Option<GlyphPosition>>>,
    color: Option<&'a BTreeMap<(GlyphID, u8), Option<GlyphPosition>>>,
}

impl<'a> StackGlyphs<'a> {
    /// A monochrome entry answers every scale. An explicit `None` also
    /// answers the request: the glyph was missing or did not fit.
    pub(crate) fn has_glyph(self, glyph: GlyphID, scales: u8) -> bool {
        self.glyphs.is_some_and(|map| map.contains_key(&glyph))
            || self.color.is_some_and(|map| color_scales(scales).all(|scale| map.contains_key(&(glyph, scale))))
    }

    pub(crate) fn lookup(self, glyph: GlyphID, scale: u8) -> Option<&'a GlyphPosition> {
        if let Some(pos) = self.color.and_then(|map| map.get(&(glyph, scale))) {
            return pos.as_ref();
        }
        self.glyphs?.get(&glyph)?.as_ref()
    }
}

/// Everything that distinguishes one face's cached glyphs from another's.
struct FaceKey {
    url: String,
    face_index: u32,
    // Names select a face. Named aliases can share its shaper and atlas bins,
    // but a fallback can occupy a different position in the same stack.
    fallback: bool,
    ranges: Vec<FontFaceRange>,
    options: FontFaceLoadOptions,
}

/// The glyph types handed out, a few for each style: by what they were for,
/// and the last one.
struct FaceTypes {
    last: u16,
    types: Vec<(FaceKey, NonZeroU16)>,
}

static FACE_TYPES: Mutex<FaceTypes> = Mutex::new(FaceTypes { last: 0, types: Vec::new() });

#[cfg(test)]
pub(crate) fn face_type(url: &str, font: &str, ranges: &[FontFaceRange]) -> GlyphFont {
    face_type_with_options(url, font, ranges, &FontFaceLoadOptions::default(), 0)
}

fn face_type_with_options(
    url: &str,
    font: &str,
    ranges: &[FontFaceRange],
    options: &FontFaceLoadOptions,
    face_index: u32,
) -> GlyphFont {
    let fallback = font.is_empty();
    let mut types = FACE_TYPES.lock();
    let found = types.types.iter().find(|(key, _)| {
        key.url == url
            && key.face_index == face_index
            && key.fallback == fallback
            && key.ranges == ranges
            && &key.options == options
    });
    if let Some(&(_, id)) = found {
        return GlyphFont::Face(id);
    }
    // Neither 0 (`FontPBF`) nor `u16::MAX` (`SYSTEM`).
    types.last = if types.last >= u16::MAX - 1 { 1 } else { types.last + 1 };
    let id = NonZeroU16::new(types.last).unwrap_or(NonZeroU16::MIN);
    let key = FaceKey { url: url.to_owned(), face_index, fallback, ranges: ranges.to_vec(), options: options.clone() };
    types.types.push((key, id));
    GlyphFont::Face(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_share_only_equivalent_font_instances() {
        let url = "app://collection.ttc";
        let first = FontFace::new("Heading", url, vec![]);
        let alias = FontFace::new("Label", url, vec![]);
        assert_eq!(first.font, alias.font);
        assert_ne!(first.name, alias.name);
        assert_ne!(first.font, FontFace::fallback(url, vec![]).font);
        assert_ne!(first.font, FontFace::new("Label", url, vec![(0, 127)]).font);
        assert_ne!(first.font, alias.clone().with_palette(FontPalette::Light).font);
        let other = alias.with_data(FontData::default().with_face_index(1));
        assert_ne!(first.font, other.font);
        assert_eq!(first.font, other.with_data(FontData::default()).font);
    }

    #[test]
    fn changing_axes_on_the_same_face_selects_different_cached_glyphs() {
        let mut face =
            mln_style::font_face::FontFace { name: "Pin".into(), url: "pin.ttf".into(), ..Default::default() };
        let outline = FontFace::from(&face).font;
        face.variations.push(mln_style::font_face::FontVariation::new(*b"FILL", 1.0).unwrap());
        assert_ne!(outline, FontFace::from(&face).font);
    }

    #[test]
    fn device_face_palette_keeps_weight_and_italic_identity() {
        let face = |weight, italic| FontFace::device("font://variable", weight, italic, FontData::default());
        let regular = face(400, false).with_palette(FontPalette::Light);
        assert_ne!(regular.font, face(700, false).with_palette(FontPalette::Light).font);
        assert_ne!(regular.font, face(400, true).with_palette(FontPalette::Light).font);
        assert_eq!(regular.with_palette(FontPalette::default()).font, face(400, false).font);
    }

    #[test]
    fn glyph_id_order_is_the_union_hash() {
        let a = GlyphID::with_type(0xFFFF, GlyphFont::FontPBF);
        let b = GlyphID::with_type(0, GlyphFont::face(NonZeroU16::MIN));
        assert!(a < b);
        assert_eq!(b.hash(), 0x10000);
        assert_eq!(GlyphID::from_char('\u{FFFF}'), Some(GlyphID::new(0xFFFF)));
        assert_eq!(GlyphID::from_char('\u{1F600}'), None);
    }

    #[test]
    fn glyph_range_is_the_256_glyphs_around_a_glyph() {
        let r = glyph_range(GlyphID::new(0x41));
        assert_eq!((r.first, r.second), (0, 255));
        let r = glyph_range(GlyphID::new(0xFFFF));
        assert_eq!((r.first, r.second), (65280, 65535));
    }

    // Layouts compare and hash glyph IDs by the million.
    #[test]
    fn a_glyph_id_is_two_u16s() {
        assert_eq!(size_of::<GlyphFont>(), 2);
        assert_eq!(size_of::<GlyphID>(), 4);
    }

    /// The offline download's estimate of a font stack's ranges counts those
    /// that local fonts don't draw entirely.
    #[test]
    fn non_ideograph_ranges_are_the_ranges_local_fonts_dont_draw() {
        let local = (0..GLYPH_RANGES_PER_FONT_STACK)
            .filter(|i| mln_style::i18n::glyph_range_is_entirely_locally_generated((i * GLYPHS_PER_GLYPH_RANGE) as u16))
            .count() as u32;
        assert_eq!(GLYPH_RANGES_PER_FONT_STACK - local, NON_IDEOGRAPH_GLYPH_RANGES_PER_FONT_STACK);
    }

    #[test]
    fn face_types_are_stable_per_key() {
        let fs = "Noto Sans Regular";
        let a = face_type("local://a.ttf", fs, &[(0x1780, 0x17FF)]);
        let b = face_type("local://a.ttf", fs, &[(0x1780, 0x17FF)]);
        let c = face_type("local://b.ttf", fs, &[(0x1780, 0x17FF)]);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, GlyphFont::FontPBF);
    }

    #[test]
    fn style_faces_come_before_fallback_faces() {
        let style_face = mln_style::font_face::FontFace {
            name: "Noto Sans Regular".to_owned(),
            url: "local://a.ttf".to_owned(),
            ranges: vec![(0x1000, 0x109F)],
            ..Default::default()
        };
        let fallback = vec![FontFace::system(vec![(0x0900, 0x097F)])];

        assert_eq!(style_font_faces(None, None), None);
        assert_eq!(style_font_faces(None, Some(&Vec::new())), None);
        assert_eq!(style_font_faces(Some(&Vec::new()), None), Some(Arc::new(Vec::new())));

        let faces = style_font_faces(Some(&vec![style_face.clone()]), Some(&fallback)).unwrap();
        assert_eq!(faces.len(), 2);
        assert_eq!(faces[0].name, style_face.name);
        assert_eq!(faces[0].font, face_type(&style_face.url, &style_face.name, &style_face.ranges));
        assert_eq!(faces[1], fallback[0]);
    }

    #[test]
    fn color_scale_buckets_and_bitmask_iteration() {
        assert_eq!(color_scale_bucket(12.0), 1);
        assert_eq!(color_scale_bucket(24.0), 1);
        assert_eq!(color_scale_bucket(25.0), 2);
        assert_eq!(color_scale_bucket(48.0), 2);
        assert_eq!(color_scale_bucket(49.0), 4);
        assert_eq!(color_scale_bucket(96.0), 4);
        assert_eq!(color_scale_bucket(97.0), 8);
        assert_eq!(color_scale_bucket(400.0), 8);

        assert_eq!(color_scales(0).collect::<Vec<_>>(), [DEFAULT_COLOR_SCALE]);
        assert_eq!(color_scales(1 | 4 | 8).collect::<Vec<_>>(), [1, 4, 8]);
    }

    #[test]
    fn bitmap_padding_matches_each_paint_kind() {
        let outline = GlyphMetrics { paint: GlyphPaint::OUTLINE, texture_scale: [4.0 / 3.0; 2], ..Default::default() };
        assert_eq!(outline.bitmap_padding(), [5.25, 5.25]);

        let sdf = GlyphMetrics { paint: GlyphPaint::SDF, ..Default::default() };
        assert_eq!(sdf.bitmap_padding(), [3.0, 3.0]);

        let color = GlyphMetrics { paint: GlyphPaint::FIXED, texture_scale: [2.0; 2], ..Default::default() };
        assert_eq!(color.bitmap_padding(), [0.0, 0.0]);
    }

    #[test]
    fn flatten_bitmap_composites_multi_plane_strips_and_rejects_malformed_input() {
        // Plane 0: opaque blue fixed color; Plane 1: 50% foreground (black) mask;
        // separated by PLANE_GAP (2) transparent rows.
        let mut strip = vec![0u8; 4 * (1 + GlyphPaint::PLANE_GAP as usize + 1)];
        strip[0..4].copy_from_slice(&[0, 0, 255, 255]);
        let second_plane = (1 + GlyphPaint::PLANE_GAP as usize) * 4;
        strip[second_plane..second_plane + 4].copy_from_slice(&[0, 0, 0, 128]);
        let paint = GlyphPaint::from_planes(GlyphPaint::PLANE_FIXED | (GlyphPaint::PLANE_MASK << 2));
        let glyph = Glyph {
            bitmap: GlyphBitmap::Color(PremultipliedImage::from_vec(Size::new(1, 4), strip)),
            metrics: GlyphMetrics { paint, ..Default::default() },
            ..Default::default()
        };
        let Some(FlatGlyphBitmap::Color(flat)) = glyph.flatten_bitmap() else {
            panic!("expected flattened color bitmap");
        };
        assert_eq!(flat.size, Size::new(1, 1));
        assert_eq!(flat.data[3], 255);
        assert!(flat.data[0] == 0 && flat.data[1] == 0);
        // 50% black over linear blue (1.0) -> 0.5 linear -> ~187 sRGB.
        assert!((185..=190).contains(&flat.data[2]), "got {}", flat.data[2]);

        // Mixed gradient (plane 0 = blue fixed half, plane 1 = foreground half).
        let mut grad_strip = vec![0u8; 4 * (1 + GlyphPaint::PLANE_GAP as usize + 1)];
        grad_strip[0..4].copy_from_slice(&[0, 0, 127, 127]);
        grad_strip[second_plane..second_plane + 4].copy_from_slice(&[0, 0, 0, 128]);
        let grad_paint = GlyphPaint::from_planes(GlyphPaint::PLANE_GRADIENT | (GlyphPaint::PLANE_MASK << 2));
        let grad_glyph = Glyph {
            bitmap: GlyphBitmap::Color(PremultipliedImage::from_vec(Size::new(1, 4), grad_strip)),
            metrics: GlyphMetrics { paint: grad_paint, ..Default::default() },
            ..Default::default()
        };
        let Some(FlatGlyphBitmap::Color(grad_flat)) = grad_glyph.flatten_bitmap() else {
            panic!("expected flattened gradient bitmap");
        };
        assert_eq!(grad_flat.size, Size::new(1, 1));
        assert_eq!(grad_flat.data[3], 255);
        assert!((185..=190).contains(&grad_flat.data[2]), "got {}", grad_flat.data[2]);

        // Strip height not divisible by plane_count must return None rather than misaligning.
        let malformed = Glyph {
            bitmap: GlyphBitmap::Color(PremultipliedImage::from_vec(Size::new(1, 3), vec![0; 12])),
            metrics: GlyphMetrics { paint, ..Default::default() },
            ..Default::default()
        };
        assert!(malformed.flatten_bitmap().is_none());

        // Mismatched Alpha bitmap with color paint must return None.
        let mismatched = Glyph {
            bitmap: GlyphBitmap::Alpha(AlphaImage::new(Size::new(2, 2))),
            metrics: GlyphMetrics { paint: GlyphPaint::FIXED, ..Default::default() },
            ..Default::default()
        };
        assert!(mismatched.flatten_bitmap().is_none());
    }
}
