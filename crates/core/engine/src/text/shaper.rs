// Text shapes with HarfRust on the face's font, with its own character map
// and advances, at 24 px in 26.6 fixed point, in the language it's given
// (the font's default forms without one), and:
// - the font's tables, including the AAT ones (morx, kerx, trak and the
//   rest) and `kern`: some system fonts, like Apple's Tibetan font Kailasa,
//   shape only through `morx`;
// - the glyph extents of the face's outlines, which a font without mark
//   positioning of its own stacks its marks around their bases with.
// Shaping and drawing use the same variable font instance.

#[cfg(feature = "font-face-shaper")]
use std::cell::Cell;
#[cfg(feature = "font-face-shaper")]
use std::ops::Range;
#[cfg(feature = "font-face-shaper")]
use std::sync::Arc;

#[cfg(feature = "font-face-shaper")]
use harfrust::{Buffer, Direction, Feature, Language, Script, ShapeOptions, ShapePlan, ShaperFont, Tag};
#[cfg(feature = "font-face-shaper")]
use parking_lot::Mutex;
#[cfg(feature = "font-face-shaper")]
use smallvec::SmallVec;
#[cfg(feature = "font-face-shaper")]
use unicode_segmentation::UnicodeSegmentation;

#[cfg(feature = "font-face-shaper")]
use crate::lru::Lru;
#[cfg(feature = "font-face-shaper")]
use crate::text::face::{Face, SDF_FONT_SIZE};
#[cfg(feature = "font-face-shaper")]
use crate::text::font_face_engine::FontFaceLoadOptions;
use crate::text::glyph::GlyphID;
#[cfg(feature = "font-face-shaper")]
use crate::text::glyph::{FontData, FontPalette, Glyph, GlyphFont, PaletteIndices};

/// Where a shaped glyph goes, in pixels at 24 px: its offset from the pen,
/// and how far it moves the pen. A glyph shaped top to bottom has no offset,
/// and its advance is down the line: the layout stands it upright in its em
/// box.
#[derive(Clone, Copy, PartialEq, Debug, Default, mln_wire::Wire)]
pub struct GlyphAdjust {
    pub x_offset: f32,
    pub y_offset: f32,
    pub advance: f32,
}

impl GlyphAdjust {
    #[must_use]
    pub fn new(x_offset: f32, y_offset: f32, advance: f32) -> Self {
        GlyphAdjust { x_offset, y_offset, advance }
    }
}

/// The direction a run of text shapes in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShapeDirection {
    LeftToRight,
    RightToLeft,
    /// Upright down a vertical line, with the font's vertical forms.
    TopToBottom,
}

impl ShapeDirection {
    /// The horizontal direction: right to left if `rtl`.
    #[must_use]
    pub fn horizontal(rtl: bool) -> Self {
        if rtl { ShapeDirection::RightToLeft } else { ShapeDirection::LeftToRight }
    }

    /// The direction as a number, for a boundary that passes numbers, such
    /// as the browser build's shaper module's: [`ShapeDirection::from_code`]
    /// reads it back.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            ShapeDirection::LeftToRight => 0,
            ShapeDirection::RightToLeft => 1,
            ShapeDirection::TopToBottom => 2,
        }
    }

    /// The direction [`ShapeDirection::code`] numbered `code`, if any.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(ShapeDirection::LeftToRight),
            1 => Some(ShapeDirection::RightToLeft),
            2 => Some(ShapeDirection::TopToBottom),
            _ => None,
        }
    }
}

/// Flags from HarfRust describing how a shaped glyph interacts with breaks.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, mln_wire::Wire)]
pub struct GlyphFlags(u8);

impl GlyphFlags {
    pub const NONE: Self = Self(0);
    /// Breaking before this glyph's cluster may change shaping on either side.
    pub const UNSAFE_TO_BREAK: Self = Self(1 << 0);

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & Self::UNSAFE_TO_BREAK.0)
    }

    #[must_use]
    pub const fn unsafe_to_break(self) -> bool {
        (self.0 & Self::UNSAFE_TO_BREAK.0) != 0
    }

    #[cfg(feature = "font-face-shaper")]
    #[must_use]
    fn from_harfrust(flags: harfrust::GlyphFlags) -> Self {
        if flags.is_unsafe_to_break() { Self::UNSAFE_TO_BREAK } else { Self::NONE }
    }
}

/// One shaped glyph, where it goes, which logical character cluster it came
/// from, and HarfRust's break/shaping flags.
#[derive(Clone, Copy, PartialEq, Debug, Default, mln_wire::Wire)]
pub struct ShapedGlyph {
    pub id: GlyphID,
    /// Index of the first logical `char` in the shaped run that produced
    /// this glyph's cluster (clamped to `u16::MAX`).
    pub cluster: u16,
    pub flags: GlyphFlags,
    pub adjust: GlyphAdjust,
}

const _: () = assert!(size_of::<ShapedGlyph>() == 20);

/// Shaped text: its glyphs in visual order, where each goes, and each glyph's
/// logical cluster and shaping flags.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct ShapedText {
    pub glyphs: Vec<ShapedGlyph>,
}

impl ShapedText {
    #[must_use]
    pub fn len(&self) -> usize {
        self.glyphs.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }

    /// Whether any shaped glyph is `.notdef` (glyph index 0).
    #[must_use]
    pub fn has_missing_glyph(&self) -> bool {
        self.glyphs.iter().any(|glyph| glyph.id.code == 0)
    }

    /// Shifts every glyph's logical cluster index by `offset`, saturating at
    /// `u16::MAX`.
    pub fn offset_clusters(&mut self, offset: usize) {
        if offset == 0 {
            return;
        }
        let offset = offset.min(usize::from(u16::MAX)) as u16;
        for glyph in &mut self.glyphs {
            glyph.cluster = glyph.cluster.saturating_add(offset);
        }
    }
}

#[cfg(feature = "font-face-shaper")]
thread_local! {
    /// Reusable HarfRust buffer so shaping avoids per-run allocations.
    static SHAPE_BUFFER: Cell<(Buffer, String)> = Cell::new((Buffer::new(), String::new()));
}

/// The script of `c`, as an ISO 15924 tag. Combining marks inherit the
/// script of their bases, regardless of their own script. Uses the Unicode
/// version of HarfRust's own tables.
#[cfg(feature = "font-face-shaper")]
#[must_use]
pub(crate) fn unicode_script(c: char) -> [u8; 4] {
    if is_nonspacing_mark(c) {
        return Script::INHERITED.tag().to_be_bytes();
    }
    harfrust::unicode::script(u32::from(c)).tag().to_be_bytes()
}

/// Unicode 18.0.0 `General_Category=Nonspacing_Mark` (`Mn`) ranges packed as
/// `(start << 8) | (len - 1)` so `mln_web_shaper` avoids linking the full
/// 40 KiB `unicode-properties` table for a single category check.
#[cfg(any(feature = "font-face-shaper", target_family = "wasm", test))]
const NONSPACING_MARKS: &[u32] = &[
    0x0003_006F,
    0x0004_8304,
    0x0005_912C,
    0x0005_BF00,
    0x0005_C101,
    0x0005_C401,
    0x0005_C702,
    0x0006_100A,
    0x0006_4B14,
    0x0006_7000,
    0x0006_D606,
    0x0006_DF05,
    0x0006_E701,
    0x0006_EA03,
    0x0007_1100,
    0x0007_301A,
    0x0007_A60A,
    0x0007_EB08,
    0x0007_FD00,
    0x0008_1603,
    0x0008_1B08,
    0x0008_2502,
    0x0008_2904,
    0x0008_5902,
    0x0008_9708,
    0x0008_CA17,
    0x0008_E31F,
    0x0009_3A00,
    0x0009_3C00,
    0x0009_4107,
    0x0009_4D00,
    0x0009_5106,
    0x0009_6201,
    0x0009_8100,
    0x0009_BC00,
    0x0009_C103,
    0x0009_CD00,
    0x0009_E201,
    0x0009_FE00,
    0x000A_0101,
    0x000A_3C00,
    0x000A_4101,
    0x000A_4701,
    0x000A_4B02,
    0x000A_5100,
    0x000A_7001,
    0x000A_7500,
    0x000A_8101,
    0x000A_BC00,
    0x000A_C104,
    0x000A_C701,
    0x000A_CD00,
    0x000A_E201,
    0x000A_FA05,
    0x000B_0100,
    0x000B_3C00,
    0x000B_3F00,
    0x000B_4103,
    0x000B_4D00,
    0x000B_5303,
    0x000B_6201,
    0x000B_8200,
    0x000B_C000,
    0x000B_CD00,
    0x000C_0000,
    0x000C_0400,
    0x000C_3C00,
    0x000C_3E02,
    0x000C_4602,
    0x000C_4A03,
    0x000C_5501,
    0x000C_6201,
    0x000C_8100,
    0x000C_BC00,
    0x000C_BF00,
    0x000C_C600,
    0x000C_CC01,
    0x000C_E201,
    0x000D_0001,
    0x000D_3B01,
    0x000D_4103,
    0x000D_4D00,
    0x000D_6201,
    0x000D_8100,
    0x000D_CA00,
    0x000D_D202,
    0x000D_D600,
    0x000E_3100,
    0x000E_3406,
    0x000E_4707,
    0x000E_B100,
    0x000E_B408,
    0x000E_C806,
    0x000F_1801,
    0x000F_3500,
    0x000F_3700,
    0x000F_3900,
    0x000F_710D,
    0x000F_8004,
    0x000F_8601,
    0x000F_8D0A,
    0x000F_9923,
    0x000F_C600,
    0x0010_2D03,
    0x0010_3205,
    0x0010_3901,
    0x0010_3D01,
    0x0010_5801,
    0x0010_5E02,
    0x0010_7103,
    0x0010_8200,
    0x0010_8501,
    0x0010_8D00,
    0x0010_9D00,
    0x0013_5D02,
    0x0017_1202,
    0x0017_3201,
    0x0017_5201,
    0x0017_7201,
    0x0017_B401,
    0x0017_B706,
    0x0017_C600,
    0x0017_C90A,
    0x0017_DD00,
    0x0018_0B02,
    0x0018_0F00,
    0x0018_8501,
    0x0018_A900,
    0x0019_2002,
    0x0019_2701,
    0x0019_3200,
    0x0019_3902,
    0x001A_1701,
    0x001A_1B00,
    0x001A_5600,
    0x001A_5806,
    0x001A_6000,
    0x001A_6200,
    0x001A_6507,
    0x001A_7309,
    0x001A_7F00,
    0x001A_B00D,
    0x001A_BF31,
    0x001B_0003,
    0x001B_3400,
    0x001B_3604,
    0x001B_3C00,
    0x001B_4200,
    0x001B_6B08,
    0x001B_8001,
    0x001B_A203,
    0x001B_A801,
    0x001B_AB02,
    0x001B_E600,
    0x001B_E801,
    0x001B_ED00,
    0x001B_EF02,
    0x001C_2C07,
    0x001C_3601,
    0x001C_D002,
    0x001C_D40C,
    0x001C_E206,
    0x001C_ED00,
    0x001C_F400,
    0x001C_F801,
    0x001D_C03F,
    0x0020_D00C,
    0x0020_E100,
    0x0020_E50B,
    0x002C_EF02,
    0x002D_7F00,
    0x002D_E01F,
    0x0030_2A03,
    0x0030_9901,
    0x00A6_6F00,
    0x00A6_7409,
    0x00A6_9E01,
    0x00A6_F001,
    0x00A8_0200,
    0x00A8_0600,
    0x00A8_0B00,
    0x00A8_2501,
    0x00A8_2C00,
    0x00A8_C401,
    0x00A8_E011,
    0x00A8_FF00,
    0x00A9_2607,
    0x00A9_470A,
    0x00A9_8002,
    0x00A9_B300,
    0x00A9_B603,
    0x00A9_BC01,
    0x00A9_E500,
    0x00AA_2905,
    0x00AA_3101,
    0x00AA_3501,
    0x00AA_4300,
    0x00AA_4C00,
    0x00AA_7C00,
    0x00AA_B000,
    0x00AA_B202,
    0x00AA_B701,
    0x00AA_BE01,
    0x00AA_C100,
    0x00AA_EC01,
    0x00AA_F600,
    0x00AB_E500,
    0x00AB_E800,
    0x00AB_ED00,
    0x00FB_1E00,
    0x00FE_000F,
    0x00FE_200F,
    0x0101_FD00,
    0x0102_E000,
    0x0103_7604,
    0x010A_0102,
    0x010A_0501,
    0x010A_0C03,
    0x010A_3802,
    0x010A_3F00,
    0x010A_E501,
    0x010D_2403,
    0x010D_6904,
    0x010E_AB01,
    0x010E_CB04,
    0x010E_F00F,
    0x010F_460A,
    0x010F_8203,
    0x0110_0100,
    0x0110_380E,
    0x0110_7000,
    0x0110_7301,
    0x0110_7F02,
    0x0110_B303,
    0x0110_B901,
    0x0110_C200,
    0x0111_0002,
    0x0111_2704,
    0x0111_2D07,
    0x0111_7300,
    0x0111_8001,
    0x0111_B608,
    0x0111_C903,
    0x0111_CF00,
    0x0112_2F02,
    0x0112_3400,
    0x0112_3601,
    0x0112_3E00,
    0x0112_4100,
    0x0112_DF00,
    0x0112_E307,
    0x0113_0001,
    0x0113_3B01,
    0x0113_4000,
    0x0113_6606,
    0x0113_7004,
    0x0113_BB05,
    0x0113_CE00,
    0x0113_D000,
    0x0113_D200,
    0x0113_E101,
    0x0114_3807,
    0x0114_4202,
    0x0114_4600,
    0x0114_5E00,
    0x0114_B305,
    0x0114_BA00,
    0x0114_BF01,
    0x0114_C201,
    0x0115_B203,
    0x0115_BC01,
    0x0115_BF01,
    0x0115_DC01,
    0x0116_3307,
    0x0116_3D00,
    0x0116_3F01,
    0x0116_AB00,
    0x0116_AD00,
    0x0116_B005,
    0x0116_B700,
    0x0117_1D00,
    0x0117_1F00,
    0x0117_2203,
    0x0117_2704,
    0x0118_2F08,
    0x0118_3901,
    0x0119_3B01,
    0x0119_3E00,
    0x0119_4300,
    0x0119_D403,
    0x0119_DA01,
    0x0119_E000,
    0x011A_0109,
    0x011A_3305,
    0x011A_3B03,
    0x011A_4700,
    0x011A_5105,
    0x011A_5902,
    0x011A_8A0C,
    0x011A_9801,
    0x011B_6000,
    0x011B_6202,
    0x011B_6600,
    0x011C_3006,
    0x011C_3805,
    0x011C_3F00,
    0x011C_9215,
    0x011C_AA06,
    0x011C_B201,
    0x011C_B501,
    0x011D_3105,
    0x011D_3A00,
    0x011D_3C01,
    0x011D_3F06,
    0x011D_4700,
    0x011D_9001,
    0x011D_9500,
    0x011D_9700,
    0x011D_F000,
    0x011E_F301,
    0x011F_0001,
    0x011F_3604,
    0x011F_4000,
    0x011F_4200,
    0x011F_5A00,
    0x0134_4000,
    0x0134_470E,
    0x0161_1E0B,
    0x0161_2D02,
    0x016A_F004,
    0x016B_3006,
    0x016F_4F00,
    0x016F_8F03,
    0x016F_E400,
    0x01BC_9D01,
    0x01CF_002D,
    0x01CF_3016,
    0x01D1_2701,
    0x01D1_6702,
    0x01D1_7B07,
    0x01D1_8506,
    0x01D1_AA03,
    0x01D2_4202,
    0x01D2_5B01,
    0x01DA_0036,
    0x01DA_3B31,
    0x01DA_7500,
    0x01DA_8400,
    0x01DA_9B04,
    0x01DA_A10E,
    0x01E0_0006,
    0x01E0_0810,
    0x01E0_1B06,
    0x01E0_2301,
    0x01E0_2604,
    0x01E0_8F00,
    0x01E1_3006,
    0x01E2_AE00,
    0x01E2_EC03,
    0x01E4_EC03,
    0x01E5_EE01,
    0x01E6_E300,
    0x01E6_E600,
    0x01E6_EE01,
    0x01E6_F500,
    0x01E8_D006,
    0x01E9_4406,
    0x0E01_00EF,
];

#[cfg(any(feature = "font-face-shaper", target_family = "wasm", test))]
pub(crate) fn is_nonspacing_mark(c: char) -> bool {
    let cp = u32::from(c);
    if cp < 0x0300 {
        return false;
    }
    NONSPACING_MARKS
        .binary_search_by(|&entry| {
            let lo = entry >> 8;
            let hi = lo + (entry & 0xFF);
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Shape plans by script tag, direction and language.
#[cfg(feature = "font-face-shaper")]
type ShapePlans = Lru<([u8; 4], ShapeDirection, Option<Language>), Arc<ShapePlan>>;

/// A font file that shapes text with HarfRust and draws its glyphs.
#[cfg(feature = "font-face-shaper")]
pub struct Shaper {
    font: GlyphFont,
    face: Face,
    features: Box<[Feature]>,
    /// Shape plans, cached per segment properties (script, direction and
    /// language).
    plans: Mutex<ShapePlans>,
}

#[cfg(feature = "font-face-shaper")]
impl Shaper {
    /// A shaper for the font in `data`, whose glyphs are of `font`. It
    /// keeps `data` instead of copying it.
    pub fn new(font: GlyphFont, data: impl Into<FontData>) -> Self {
        Shaper::at_weight(font, data, crate::text::weight::REGULAR_WEIGHT)
    }

    /// [`Shaper::new`], with a variable font at the OpenType `weight` within
    /// its `wght` axis rather than at regular weight.
    pub fn at_weight(font: GlyphFont, data: impl Into<FontData>, weight: f32) -> Self {
        Shaper::at_style(font, data, weight, false)
    }

    /// [`Shaper::new`], with a variable font at the OpenType `weight` within
    /// its `wght` axis and italic (`ital` or `slnt`) when `italic` is set.
    pub fn at_style(font: GlyphFont, data: impl Into<FontData>, weight: f32, italic: bool) -> Self {
        Shaper::with_palette(font, data, weight, italic, FontPalette::default(), &[])
    }

    /// Opens the same font instance for shaping and rasterization.
    #[must_use]
    pub fn with_options(font: GlyphFont, mut data: FontData, options: &FontFaceLoadOptions) -> Self {
        if !options.variations.is_empty() {
            data = data.with_variations(options.variations.clone());
        }
        let mut shaper = Self::with_palette(
            font,
            data,
            f32::from(options.weight),
            options.italic,
            options.palette,
            &options.palette_overrides,
        );
        shaper.features =
            options.features.iter().map(|&(tag, value)| Feature::new(Tag::new(&tag), value, ..)).collect();
        shaper
    }

    /// [`Shaper::at_style`] with an explicit OpenType `CPAL` `palette` and
    /// per-index sRGBA `palette_overrides`.
    pub fn with_palette(
        font: GlyphFont,
        data: impl Into<FontData>,
        weight: f32,
        italic: bool,
        palette: FontPalette,
        palette_overrides: &[(u16, [u8; 4])],
    ) -> Self {
        Shaper {
            font,
            face: Face::with_palette(data, weight, italic, palette, palette_overrides),
            features: Box::default(),
            // A data-driven language can produce a different plan for every label.
            plans: Mutex::new(Lru::with_capacity(256)),
        }
    }

    /// Whether the data is a font the shaper reads.
    #[must_use]
    pub fn valid(&self) -> bool {
        self.face.is_valid()
    }

    /// Whether `glyph` is a color glyph (`COLR`, `sbix`, or `CBDT`).
    #[must_use]
    pub fn is_color_glyph(&self, glyph: GlyphID) -> bool {
        self.face.is_color_glyph(glyph.code)
    }

    /// The glyph the font maps `c` to, unshaped: `None` unless it has one
    /// that the shaper draws, a glyph other than `.notdef` with an outline
    /// or color representation it reads.
    #[must_use]
    pub fn glyph_of(&self, c: char) -> Option<GlyphID> {
        Some(GlyphID::with_type(self.face.glyph_of(c)?, self.font))
    }

    /// A glyph ready for the atlas. Only color bitmaps depend on the
    /// requested scale. Outlines always produce a 32 px/em distance field.
    #[must_use]
    pub fn atlas_glyph(&self, glyph: GlyphID, color_scale: u8) -> Glyph {
        self.palette_glyph(glyph, color_scale, PaletteIndices::default())
    }

    /// Rasterize with coverage channels for the requested palette entries.
    #[must_use]
    pub fn palette_glyph(&self, glyph: GlyphID, color_scale: u8, palette: PaletteIndices) -> Glyph {
        crate::text::rasterize::atlas_glyph(&self.face, glyph, color_scale, palette)
    }

    fn plan(
        &self,
        font: &harfrust::Font,
        script: [u8; 4],
        direction: ShapeDirection,
        language: Option<&Language>,
    ) -> Arc<ShapePlan> {
        let mut plans = self.plans.lock();
        let key = (script, direction, language.cloned());
        if let Some(plan) = plans.get(&key) {
            return Arc::clone(plan);
        }
        let plan =
            Arc::new(ShapePlan::new(font, to_direction(direction), Some(to_script(script)), language, &self.features));
        plans.try_insert(key, Arc::clone(&plan), 1);
        plan
    }

    /// Appends the glyphs of `text`, one run of one direction in logical
    /// order, and where each goes. Glyphs come back in visual order, so a
    /// right-to-left run's glyphs come back reversed.
    ///
    /// `language`, a BCP 47 tag such as "sr" or "zh-Hant", picks the forms
    /// the font draws for that language, such as Serbian Cyrillic's or
    /// Traditional Chinese's. Without it, or for a language the font has no
    /// forms of its own for, the font draws its default forms.
    pub fn shape(&self, text: &[char], direction: ShapeDirection, language: Option<&str>, shaped: &mut ShapedText) {
        struct TextPart {
            range: Range<usize>,
            script: [u8; 4],
        }

        if text.is_empty() {
            return;
        }
        // An invalid font shapes nothing.
        let Some(font) = self.face.font() else {
            return;
        };

        let is_neutral = |script: &[u8; 4]| matches!(script, b"Zyyy" | b"Zinh" | b"Zzzz");
        // Keep punctuation, digits and marks with the preceding script, or
        // the first script for leading neutrals. A ligature can span them.
        let mut text_parts: SmallVec<[TextPart; 4]> = SmallVec::new();
        for (idx, &ch) in text.iter().enumerate() {
            let script = unicode_script(ch);
            match text_parts.last_mut() {
                Some(last) if last.script == script || is_neutral(&script) => last.range.end = idx + 1,
                Some(last) if is_neutral(&last.script) => {
                    last.script = script;
                    last.range.end = idx + 1;
                }
                _ => text_parts.push(TextPart { range: idx..idx + 1, script }),
            }
        }
        if direction == ShapeDirection::RightToLeft {
            if let [part] = text_parts.as_mut_slice()
                && is_neutral(&part.script)
            {
                part.script = *b"Arab";
            }
            // HarfRust returns each part in visual order. The last part is leftmost.
            text_parts.reverse();
        }

        let language = language.and_then(Language::new);
        let shaper_font = ShaperFont::new(font).with_scale(SDF_FONT_SIZE * 64);

        SHAPE_BUFFER.with(|cell| {
            let (mut buffer, mut scratch) = cell.take();
            for text_part in &text_parts {
                buffer.clear();
                buffer.set_direction(to_direction(direction));
                buffer.set_script(Some(to_script(text_part.script)));
                buffer.set_language(language.clone());
                // Assign each UAX #29 extended grapheme cluster its starting
                // logical index so combining marks, Indic conjuncts (GB9c),
                // and ZWJ sequences stay together through shaping. Skip UAX #29
                // when every character in the run is guaranteed standalone.
                let part = &text[text_part.range.clone()];
                if part.iter().all(|&c| is_standalone_grapheme(c)) {
                    for (offset, &c) in part.iter().enumerate() {
                        buffer.push(u32::from(c), (text_part.range.start + offset) as u32);
                    }
                } else {
                    scratch.clear();
                    scratch.extend(part.iter().copied());
                    let mut char_offset = text_part.range.start;
                    for grapheme in scratch.graphemes(true) {
                        let cluster = char_offset as u32;
                        for c in grapheme.chars() {
                            buffer.push(u32::from(c), cluster);
                            char_offset += 1;
                        }
                    }
                }

                let plan = self.plan(font, text_part.script, direction, language.as_ref());
                let options = ShapeOptions::new().plan(Some(&plan)).features(&self.features);
                // hb_shape cannot fail on a valid buffer; HarfRust only fails on
                // plan/buffer mismatches, which cannot happen here.
                if harfrust::shape(&shaper_font, &mut buffer, options).is_err() {
                    continue;
                }

                let glyph_info = buffer.glyph_infos();
                let glyph_pos = buffer.glyph_positions();
                shaped.glyphs.reserve(glyph_info.len());
                for (info, pos) in glyph_info.iter().zip(glyph_pos) {
                    let adjust = if direction == ShapeDirection::TopToBottom {
                        // HarfRust's offsets lead from the glyph's vertical
                        // origin, which the layout doesn't use, and its
                        // vertical advances point up.
                        GlyphAdjust {
                            x_offset: 0.0,
                            y_offset: 0.0,
                            advance: pos.y_advance.wrapping_neg() as f32 / 64.0,
                        }
                    } else {
                        GlyphAdjust {
                            x_offset: pos.x_offset as f32 / 64.0,
                            y_offset: pos.y_offset.wrapping_neg() as f32 / 64.0,
                            advance: pos.x_advance as f32 / 64.0,
                        }
                    };
                    shaped.glyphs.push(ShapedGlyph {
                        id: GlyphID::with_type(info.glyph_id as u16, self.font),
                        cluster: info.cluster.min(u32::from(u16::MAX)) as u16,
                        flags: GlyphFlags::from_harfrust(info.flags()),
                        adjust,
                    });
                }
            }
            cell.set((buffer, scratch));
        });
    }
}

/// Whether `c` has `Grapheme_Cluster_Break=Other`, `InCB=None`, and
/// `Extended_Pictographic=No` so a run made solely of such characters has one
/// UAX #29 grapheme cluster per `char`.
#[cfg(feature = "font-face-shaper")]
fn is_standalone_grapheme(c: char) -> bool {
    (c.is_ascii() && c != '\r')
        || matches!(c, '\u{3041}'..='\u{3096}' | '\u{30A0}'..='\u{30FF}' | '\u{4E00}'..='\u{9FFF}')
}

/// A direction as HarfRust's.
#[cfg(feature = "font-face-shaper")]
fn to_direction(direction: ShapeDirection) -> Direction {
    match direction {
        ShapeDirection::LeftToRight => Direction::LeftToRight,
        ShapeDirection::RightToLeft => Direction::RightToLeft,
        ShapeDirection::TopToBottom => Direction::TopToBottom,
    }
}

/// A script tag as a HarfRust script.
#[cfg(feature = "font-face-shaper")]
fn to_script(tag: [u8; 4]) -> Script {
    Script::from_iso15924_tag(Tag::new(&tag)).unwrap_or(Script::UNKNOWN)
}

#[cfg(test)]
#[cfg(feature = "font-face-shaper")]
mod tests {
    use super::*;

    #[test]
    fn script_segmentation_classifies_characters() {
        assert_eq!(&unicode_script('a'), b"Latn");
        assert_eq!(&unicode_script(' '), b"Zyyy");
        assert_eq!(&unicode_script('\u{0301}'), b"Zinh");
        assert_eq!(&unicode_script('\u{0941}'), b"Zinh"); // Devanagari vowel sign U (Mn)
        assert_eq!(&unicode_script('\u{0627}'), b"Arab");
        assert_eq!(&unicode_script('\u{4E2D}'), b"Hani");
        assert_eq!(&unicode_script('\u{AC00}'), b"Hang");
        assert_eq!(&unicode_script('\u{20000}'), b"Hani"); // CJK Extension B
        assert_eq!(&unicode_script('\u{1F600}'), b"Zyyy");
    }

    #[test]
    fn nonspacing_marks_table_matches_unicode_properties() {
        use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

        for c in '\0'..=char::MAX {
            assert_eq!(
                is_nonspacing_mark(c),
                c.general_category() == GeneralCategory::NonspacingMark,
                "mismatch at U+{:04X}",
                u32::from(c),
            );
        }
    }

    #[test]
    fn standalone_grapheme_fast_path_matches_uax29() {
        let mut pair = String::with_capacity(8);
        for c in ('\u{0}'..='\u{9FFF}').filter(|&c| is_standalone_grapheme(c)) {
            pair.clear();
            pair.push('a');
            pair.push(c);
            assert_eq!(pair.graphemes(true).count(), 2, "U+{:04X} merged with preceding char", u32::from(c));
            pair.clear();
            pair.push(c);
            pair.push('\n');
            assert_eq!(pair.graphemes(true).count(), 2, "U+{:04X} merged with following LF", u32::from(c));
        }
    }
}
