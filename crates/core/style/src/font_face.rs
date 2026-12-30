//! The font faces of a style's `font-faces`, as the style describes them.
//! A map's text engine turns them into faces it can draw with.

use crate::color::Color;

/// CPAL entries have one decimal spelling. The reserved foreground uses `text-color`.
pub(crate) fn palette_index(key: &str) -> Result<u16, crate::conversion::Error> {
    if !key.starts_with('+')
        && (key == "0" || !key.starts_with('0'))
        && let Ok(index @ 0..=65534) = key.parse::<u16>()
    {
        return Ok(index);
    }
    Err(crate::conversion::Error::new(format!(
        "invalid CPAL index '{key}' (expected 0 through 65534, foreground uses text-color)"
    )))
}

/// The first and last code points of a range that a font face draws.
pub type FontFaceRange = (u32, u32);

pub(crate) fn valid_font_tag(tag: [u8; 4]) -> bool {
    tag.iter().all(|b| (b' '..=b'~').contains(b))
}

/// A finite value on an OpenType variation axis, such as `wght` or `FILL`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FontVariation {
    pub tag: [u8; 4],
    value: f32,
}

// Construction and wire decoding both exclude NaN.
impl Eq for FontVariation {}

impl FontVariation {
    #[must_use]
    pub fn new(tag: [u8; 4], value: f32) -> Option<Self> {
        (value.is_finite() && valid_font_tag(tag)).then_some(Self { tag, value })
    }

    #[must_use]
    pub fn value(self) -> f32 {
        self.value
    }
}

impl mln_wire::Wire for FontVariation {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        self.tag.write(w);
        self.value.write(w);
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        Self::new(<[u8; 4]>::read(r)?, f32::read(r)?).or_else(|| r.fail("invalid font variation"))
    }
}

/// Which OpenType `CPAL` palette a font face draws color glyphs with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, mln_wire::Wire)]
pub enum FontPalette {
    /// Explicit 0-based `CPAL` palette index (default: `0`).
    Index(u16),
    /// First `CPAL` v1 palette marked usable on light backgrounds, else `0`.
    Light,
    /// First `CPAL` v1 palette marked usable on dark backgrounds, else `0`.
    Dark,
}

impl Default for FontPalette {
    fn default() -> Self {
        FontPalette::Index(0)
    }
}

/// Sort overrides by palette index, keeping the last color for each index.
/// The foreground index belongs to the style's text color.
#[must_use]
pub fn palette_overrides(colors: Vec<(u16, Color)>) -> Vec<(u16, [u8; 4])> {
    let mut overrides: Vec<_> = colors
        .into_iter()
        .rev()
        .filter(|(index, _)| *index != u16::MAX)
        .map(|(index, color)| (index, color_to_srgba8(color)))
        .collect();
    overrides.sort_by_key(|&(index, _)| index);
    overrides.dedup_by_key(|entry| entry.0);
    overrides
}

/// Converts a straight extended-sRGB [`Color`] into unpremultiplied 8-bit
/// sRGBA `[r, g, b, a]`.
#[must_use]
fn color_to_srgba8(color: Color) -> [u8; 4] {
    let [r, g, b, a] = color.to_srgb();
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [to_u8(r), to_u8(g), to_u8(b), to_u8(a)]
}

/// A font file that draws a `text-font` name's characters in `ranges`, from
/// a style's `font-faces` or an app's fallback faces. A fallback face has no
/// name: every font stack uses it after the faces that name one of its fonts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FontFace {
    /// The `text-font` name it draws, or "" for a fallback.
    pub name: String,
    pub url: String,
    /// The code points it draws.
    pub ranges: Vec<FontFaceRange>,
    /// OpenType features for the whole face, sorted by tag.
    pub features: Vec<([u8; 4], u32)>,
    /// Explicit variation coordinates, sorted by axis tag.
    pub variations: Vec<FontVariation>,
    /// Which `CPAL` palette to select for color glyphs.
    pub palette: FontPalette,
    /// Per-index `CPAL` color overrides in unpremultiplied sRGBA `[r, g, b, a]`,
    /// sorted by palette entry index.
    pub palette_overrides: Vec<(u16, [u8; 4])>,
}

pub type FontFaces = Vec<FontFace>;

/// The characters that fonts draw, which `is-supported-script` accepts in
/// addition to the scripts that need no complex shaping.
pub trait FontCoverage {
    /// Whether a font draws `c`.
    fn covers(&self, c: char) -> bool;
}

impl FontCoverage for FontFace {
    fn covers(&self, c: char) -> bool {
        ranges_cover(&self.ranges, c)
    }
}

/// A list of faces covers what any of its faces does.
impl<F: FontCoverage> FontCoverage for Vec<F> {
    fn covers(&self, c: char) -> bool {
        self.iter().any(|face| face.covers(c))
    }
}

/// Whether one of `ranges` holds `c`.
#[must_use]
pub fn ranges_cover(ranges: &[FontFaceRange], c: char) -> bool {
    let c = u32::from(c);
    ranges.iter().any(|&(first, last)| first <= c && c <= last)
}
