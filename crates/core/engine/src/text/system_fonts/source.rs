//! Where a system font's bytes come from, whether the map can draw a script
//! with it, and its bytes, mapped when the font is first chosen.

#![expect(unsafe_code, reason = "memory-mapping a font file is unsafe")]

use std::fmt::Write;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use mln_style::hash::HashMap;
use skrifa::raw::tables::cmap::Cmap;
use skrifa::raw::tables::fvar::Fvar;
use skrifa::raw::tables::name::Name;
use skrifa::raw::tables::os2::Os2;
use skrifa::raw::types::NameId;
use skrifa::raw::{FontData as RawData, FontRead};

use crate::log_target;
use crate::text::glyph::FontData;
use crate::text::system_fonts::sfnt::{self, Table};
use crate::text::weight::Variation;

/// A font that the platform found.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Source {
    /// Face `index` of the font file at `path`, with any variation coordinates
    /// the platform configured for it (`variations`) and the OpenType `weight`
    /// they stand for when they set `wght`.
    #[cfg_attr(all(target_vendor = "apple", not(test)), expect(dead_code, reason = "CoreText's fonts come as tables"))]
    File { path: PathBuf, index: u32, variations: Vec<Variation>, weight: Option<u16> },
    /// A font that CoreText holds.
    #[cfg(target_vendor = "apple")]
    CoreText(crate::text::system_fonts::apple::Font),
}

impl Source {
    /// Face `index` of the font file at `path`, without platform variation
    /// coordinates.
    #[cfg_attr(all(target_vendor = "apple", not(test)), expect(dead_code, reason = "CoreText's fonts come as tables"))]
    pub(crate) fn file(path: PathBuf, index: u32) -> Self {
        Source::File { path, index, variations: Vec::new(), weight: None }
    }

    /// `self` with `variations` from the platform's font configuration, at
    /// OpenType `weight` when `variations` fixes `wght`.
    #[cfg_attr(
        not(any(target_os = "android", test)),
        expect(dead_code, reason = "only Android supplies variation axes")
    )]
    pub(crate) fn with_variations(self, variations: Vec<Variation>, weight: u16) -> Self {
        match self {
            Source::File { path, index, .. } => {
                let weight = variations.iter().any(|variation| variation.tag == *b"wght").then_some(weight);
                Source::File { path, index, variations, weight }
            }
            #[cfg(target_vendor = "apple")]
            other => other,
        }
    }

    /// A url that names the font, unique to it.
    pub(crate) fn url(&self) -> String {
        match self {
            Source::File { path, index, variations, .. } => {
                let mut url = format!("file://{}", path.display());
                for (i, variation) in variations.iter().enumerate() {
                    let sep = if i == 0 { '?' } else { '&' };
                    let tag = skrifa::Tag::new(&variation.tag);
                    let _ = write!(url, "{sep}{tag}={}", variation.value());
                }
                if *index != 0 {
                    let _ = write!(url, "#{index}");
                }
                url
            }
            #[cfg(target_vendor = "apple")]
            Source::CoreText(font) => format!("font://{}", font.name()),
        }
    }

    /// The font's tables `tags`, those it has.
    fn tables(&self, tags: &[[u8; 4]]) -> Option<Vec<Table>> {
        match self {
            Source::File { path, index, .. } => sfnt::read_tables(path, *index, tags).ok(),
            #[cfg(target_vendor = "apple")]
            Source::CoreText(font) => Some(font.tables(tags)),
        }
    }

    /// The weight the map draws the font at when asked for `weight`, if it
    /// has a glyph for `probe`.
    pub(crate) fn drawn_weight(&self, probe: char, weight: u16) -> Option<u16> {
        if let Source::File { weight: Some(fixed), .. } = self {
            let tables = self.tables(&[*b"cmap"])?;
            let (_, data) = tables.first()?;
            Cmap::read(RawData::new(data)).ok()?.map_codepoint(probe)?;
            return Some(*fixed);
        }
        drawn_weight(&self.tables(&[*b"cmap", *b"OS/2", *b"fvar"])?, probe, weight)
    }

    /// The font's family name, from its `name` table.
    #[cfg_attr(
        not(any(target_os = "android", target_env = "ohos", all(test, not(target_vendor = "apple")))),
        expect(dead_code, reason = "the other matchers name the family")
    )]
    pub(crate) fn family_name(&self) -> Option<String> {
        family_name(&self.tables(&[*b"name"])?)
    }
}

/// The family name in `tables`' `name` table: the typographic family, where
/// the font has one, else the family.
pub(crate) fn family_name(tables: &[Table]) -> Option<String> {
    let name = read_name_table(tables)?;
    name_string(&name, NameId::TYPOGRAPHIC_FAMILY_NAME).or_else(|| name_string(&name, NameId::FAMILY_NAME))
}

/// Identifying names read from a font face's `name` table, used to match a
/// descriptor to its face inside a font collection.
///
/// Both the legacy family/subfamily pair (name IDs 1 and 2, which
/// `OpenHarmony`'s descriptor parser populates) and the typographic pair (name
/// IDs 16 and 17) are retained.
#[cfg(any(target_env = "ohos", test))]
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct FaceNames {
    pub(crate) postscript: Option<String>,
    pub(crate) full: Option<String>,
    pub(crate) legacy_family: Option<String>,
    pub(crate) legacy_subfamily: Option<String>,
    pub(crate) family: Option<String>,
    pub(crate) subfamily: Option<String>,
}

/// Reads the identifying names from `tables`' `name` table.
#[cfg(any(target_env = "ohos", test))]
pub(crate) fn face_names(tables: &[Table]) -> FaceNames {
    let Some(name) = read_name_table(tables) else {
        return FaceNames::default();
    };
    FaceNames {
        postscript: name_string(&name, NameId::POSTSCRIPT_NAME),
        full: name_string(&name, NameId::FULL_NAME),
        legacy_family: name_string(&name, NameId::FAMILY_NAME),
        legacy_subfamily: name_string(&name, NameId::SUBFAMILY_NAME),
        family: name_string(&name, NameId::TYPOGRAPHIC_FAMILY_NAME),
        subfamily: name_string(&name, NameId::TYPOGRAPHIC_SUBFAMILY_NAME),
    }
}

fn read_name_table(tables: &[Table]) -> Option<Name<'_>> {
    let data = tables.iter().find(|(tag, _)| tag == b"name").map(|(_, data)| RawData::new(data))?;
    Name::read(data).ok()
}

fn name_string(name: &Name<'_>, id: NameId) -> Option<String> {
    name.name_record()
        .iter()
        .filter(|record| record.name_id() == id)
        .find_map(|record| record.string(name.string_data()).ok())
        .map(|string| string.to_string())
}

/// The font files of the chosen fonts, each shared by the faces that use it.
#[derive(Default)]
pub(crate) struct Files {
    /// Each file mapped, or `None` where it couldn't be.
    files: HashMap<PathBuf, Option<Arc<Mmap>>>,
    /// The font file made of each CoreText font's tables.
    #[cfg(target_vendor = "apple")]
    fonts: HashMap<crate::text::system_fonts::apple::Font, Arc<Vec<u8>>>,
}

impl Files {
    /// The bytes of `source`'s font: its file, memory-mapped, or a file of a
    /// CoreText font's tables, with CoreText drawing the outlines that the
    /// map doesn't read. `None` for a file that can't be mapped, which logs
    /// a warning once.
    pub(crate) fn data(&mut self, source: &Source) -> Option<FontData> {
        match source {
            Source::File { path, index, variations, .. } => {
                let file = self.files.entry(path.clone()).or_insert_with(|| map(path).map(Arc::new)).clone()?;
                Some(FontData::new(file).with_face_index(*index).with_variations(variations.clone()))
            }
            #[cfg(target_vendor = "apple")]
            Source::CoreText(font) => {
                let file = self.fonts.entry(font.clone()).or_insert_with(|| Arc::new(font.file()));
                let data = FontData::from(Arc::clone(file));
                Some(if font.has_core_text_outlines() { data.with_core_text_outlines(font.clone()) } else { data })
            }
        }
    }
}

/// The weight the map draws a font with `tables` at when asked for
/// `weight`, if it has a glyph for `probe`.
///
/// A variable font draws at `weight` within the range of its `wght` axis, a
/// static font at its own.
pub(crate) fn drawn_weight(tables: &[Table], probe: char, weight: u16) -> Option<u16> {
    let table = |tag: &[u8; 4]| tables.iter().find(|(t, _)| t == tag).map(|(_, data)| RawData::new(data));
    let cmap = Cmap::read(table(b"cmap")?).ok()?;
    cmap.map_codepoint(probe)?;
    let wght = table(b"fvar").and_then(|data| Fvar::read(data).ok()).and_then(|fvar| {
        let axes = fvar.axes().ok()?;
        let axis = axes.iter().find(|axis| axis.axis_tag() == skrifa::Tag::new(b"wght"))?;
        let min = axis.min_value().to_f64() as f32;
        let max = axis.max_value().to_f64() as f32;
        crate::text::weight::within_axis(f32::from(weight), min, max).map(|w| w.round() as u16)
    });
    Some(
        wght.or_else(|| table(b"OS/2").and_then(|data| Os2::read(data).ok()).map(|os2| os2.us_weight_class()))
            .unwrap_or(400),
    )
}

/// The file at `path`, memory-mapped. A map reads only the pages it draws
/// from: a CJK font is tens of megabytes, and a map's labels use a few
/// thousand of its glyphs.
fn map(path: &Path) -> Option<Mmap> {
    let file = File::open(path)
        .inspect_err(|error| tracing::warn!(target: log_target::GLYPH, path = %path.display(), error = %error, "Couldn't open a font file"))
        .ok()?;
    // SAFETY: the mapping is read-only, and system font files aren't changed
    // in place: an update replaces a font by renaming a new file over it,
    // which leaves the mapped file as it was.
    unsafe { Mmap::map(&file) }
        .inspect_err(|error| tracing::warn!(target: log_target::GLYPH, path = %path.display(), error = %error, "Couldn't map a font file"))
        .ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{FaceNames, Source, drawn_weight, face_names, family_name};
    use crate::text::system_fonts::sfnt::{self, Table};
    use crate::text::weight::Variation;

    fn os2(weight: u16) -> Table {
        let mut table = vec![0; 78];
        table[4..6].copy_from_slice(&weight.to_be_bytes());
        (*b"OS/2", table)
    }

    /// An `fvar` with a `wght` axis from `min` to `max`.
    fn fvar(min: u16, max: u16) -> Table {
        let mut table = Vec::new();
        // version 1.0, axesArrayOffset 16, reserved, axisCount 1, axisSize
        // 20, instanceCount 0, instanceSize 8.
        for word in [1u16, 0, 16, 2, 1, 20, 0, 8] {
            table.extend_from_slice(&word.to_be_bytes());
        }
        table.extend_from_slice(b"wght");
        for value in [min, min, max] {
            table.extend_from_slice(&(u32::from(value) << 16).to_be_bytes());
        }
        table.extend_from_slice(&[0; 4]);
        (*b"fvar", table)
    }

    /// A format 4 `cmap` mapping each sorted BMP code point in `chars`.
    fn cmap_for(chars: &[u16]) -> Table {
        let mut table = Vec::new();
        for word in [0u16, 1, 3, 1, 0, 12] {
            table.extend_from_slice(&word.to_be_bytes());
        }
        let seg_count = u16::try_from(chars.len() + 1).unwrap();
        let seg_count_x2 = seg_count * 2;
        for word in [4u16, 16 + 8 * seg_count, 0, seg_count_x2, 2, 0, seg_count_x2 - 2] {
            table.extend_from_slice(&word.to_be_bytes());
        }
        for &c in chars {
            table.extend_from_slice(&c.to_be_bytes());
        }
        table.extend_from_slice(&0xFFFFu16.to_be_bytes());
        table.extend_from_slice(&0u16.to_be_bytes());
        for &c in chars {
            table.extend_from_slice(&c.to_be_bytes());
        }
        table.extend_from_slice(&0xFFFFu16.to_be_bytes());
        for (index, &c) in chars.iter().enumerate() {
            let glyph = u16::try_from(index + 1).unwrap();
            table.extend_from_slice(&glyph.wrapping_sub(c).to_be_bytes());
        }
        table.extend_from_slice(&1u16.to_be_bytes());
        table.resize(table.len() + usize::from(seg_count) * 2, 0);
        (*b"cmap", table)
    }

    /// A format 4 `cmap` that maps U+0041 to glyph 1.
    fn cmap() -> Table {
        cmap_for(&[0x41])
    }

    /// Minimal sfnt mapping `chars` with `family` in name ID 1, an `OS/2`
    /// weight, and an optional `fvar` `wght` axis.
    #[cfg(not(target_vendor = "apple"))]
    pub(crate) fn synthetic_font(chars: &[u16], family: &str, weight: u16, variable: Option<(u16, u16)>) -> Vec<u8> {
        let mut tables = vec![cmap_for(chars), os2(weight), name(&[(1, family)])];
        if let Some((min, max)) = variable {
            tables.push(fvar(min, max));
        }
        sfnt::build(tables)
    }

    #[test]
    fn an_inverted_weight_axis_falls_back_to_the_fonts_weight() {
        assert_eq!(drawn_weight(&[cmap(), os2(300), fvar(900, 100)], 'A', 400), Some(300));
    }

    #[test]
    fn a_font_draws_what_it_maps_at_its_weight() {
        assert_eq!(drawn_weight(&[cmap(), os2(400)], 'A', 400), Some(400));
        assert_eq!(drawn_weight(&[cmap(), os2(100)], 'A', 900), Some(100));
        assert_eq!(drawn_weight(&[cmap()], 'A', 400), Some(400));
        assert_eq!(drawn_weight(&[cmap(), os2(400)], 'B', 400), None);
        assert_eq!(drawn_weight(&[os2(400)], 'A', 400), None);
    }

    #[test]
    fn a_variable_font_draws_at_the_weight_asked_for_within_its_range() {
        assert_eq!(drawn_weight(&[cmap(), os2(100), fvar(100, 900)], 'A', 400), Some(400));
        assert_eq!(drawn_weight(&[cmap(), os2(100), fvar(100, 900)], 'A', 700), Some(700));
        assert_eq!(drawn_weight(&[cmap(), os2(400), fvar(100, 900)], 'A', 50), Some(100));
        assert_eq!(drawn_weight(&[cmap(), os2(400), fvar(100, 200)], 'A', 400), Some(200));
        assert_eq!(drawn_weight(&[cmap(), os2(400), fvar(700, 900)], 'A', 400), Some(700));
    }

    /// A `name` table of Windows Unicode records of `names`, by name ID.
    fn name(names: &[(u16, &str)]) -> Table {
        let mut table = Vec::new();
        let header_len = 6 + 12 * names.len();
        for word in [0, names.len() as u16, header_len as u16] {
            table.extend_from_slice(&word.to_be_bytes());
        }
        let mut strings = Vec::new();
        for (id, text) in names {
            let text: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
            for word in [3, 1, 0x409, *id, text.len() as u16, strings.len() as u16] {
                table.extend_from_slice(&word.to_be_bytes());
            }
            strings.extend(text);
        }
        table.extend(strings);
        (*b"name", table)
    }

    #[test]
    fn a_fonts_family_is_its_typographic_family_else_its_family() {
        assert_eq!(family_name(&[name(&[(1, "Noto Serif"), (2, "Regular")])]).as_deref(), Some("Noto Serif"));
        let both = name(&[(1, "Noto Sans Display SemiBold"), (16, "Noto Sans Display")]);
        assert_eq!(family_name(&[both]).as_deref(), Some("Noto Sans Display"));
        assert_eq!(family_name(&[name(&[(2, "Regular")])]), None);
    }

    #[test]
    fn face_names_keep_legacy_and_typographic_pairs() {
        let table = name(&[
            (1, "Noto Sans CJK JP Bold"),
            (2, "Regular"),
            (4, "Noto Sans CJK JP Bold"),
            (6, "NotoSansCJKjp-Bold"),
            (16, "Noto Sans CJK JP"),
            (17, "Bold"),
        ]);
        assert_eq!(
            face_names(&[table]),
            FaceNames {
                postscript: Some("NotoSansCJKjp-Bold".to_owned()),
                full: Some("Noto Sans CJK JP Bold".to_owned()),
                legacy_family: Some("Noto Sans CJK JP Bold".to_owned()),
                legacy_subfamily: Some("Regular".to_owned()),
                family: Some("Noto Sans CJK JP".to_owned()),
                subfamily: Some("Bold".to_owned()),
            }
        );
    }

    #[test]
    fn a_source_with_platform_wght_draws_at_its_declared_weight() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("Khmer-VF.ttf");
        std::fs::write(&path, sfnt::build(vec![cmap(), os2(400), fvar(26, 190)])).unwrap();
        let regular = Source::file(path.clone(), 0).with_variations(
            vec![Variation::new(*b"wdth", 100.0).unwrap(), Variation::new(*b"wght", 90.0).unwrap()],
            400,
        );
        let bold = Source::file(path, 0).with_variations(
            vec![Variation::new(*b"wdth", 100.0).unwrap(), Variation::new(*b"wght", 151.0).unwrap()],
            700,
        );
        assert_eq!(regular.drawn_weight('A', 400), Some(400));
        assert_eq!(regular.drawn_weight('A', 700), Some(400));
        assert_eq!(regular.drawn_weight('B', 400), None);
        assert_eq!(bold.drawn_weight('A', 700), Some(700));
        assert_ne!(regular.url(), bold.url());
    }
}
