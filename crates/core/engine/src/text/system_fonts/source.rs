//! Where a system font's bytes come from, whether the map can draw a script
//! with it, and its bytes, mapped when the font is first chosen.

#![expect(unsafe_code, reason = "memory-mapping a font file is unsafe")]

use std::fmt::Write;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use mln_style::hash::HashMap;
use skrifa::raw::tables::name::Name;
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
    /// the platform configured for it (`variations`).
    #[cfg_attr(all(target_vendor = "apple", not(test)), expect(dead_code, reason = "CoreText's fonts come as tables"))]
    File { path: PathBuf, index: u32, variations: Vec<Variation> },
    /// A font that CoreText holds.
    #[cfg(target_vendor = "apple")]
    CoreText(crate::text::system_fonts::apple::Font),
}

impl Source {
    /// Face `index` of the font file at `path`, without platform variation
    /// coordinates.
    #[cfg_attr(all(target_vendor = "apple", not(test)), expect(dead_code, reason = "CoreText's fonts come as tables"))]
    pub(crate) fn file(path: PathBuf, index: u32) -> Self {
        Source::File { path, index, variations: Vec::new() }
    }

    /// `self` with `variations` from the platform's font configuration.
    #[cfg_attr(
        not(any(target_os = "android", test)),
        expect(dead_code, reason = "only Android supplies variation axes")
    )]
    pub(crate) fn with_variations(self, variations: Vec<Variation>) -> Self {
        match self {
            Source::File { path, index, .. } => Source::File { path, index, variations },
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
    use skrifa::raw::tables::fvar::Fvar;
    use skrifa::raw::tables::os2::Os2;
    use skrifa::raw::{FontData as RawData, FontRead};

    use super::{FaceNames, Files, Source, face_names, family_name};
    use crate::text::FontFile;
    use crate::text::system_fonts::sfnt::Table;
    use crate::text::weight::Variation;

    #[cfg(not(target_vendor = "apple"))]
    fn os2(weight: u16) -> Table {
        let mut table = vec![0; 78];
        table[4..6].copy_from_slice(&weight.to_be_bytes());
        (*b"OS/2", table)
    }

    /// An `fvar` with a `wght` axis from `min` to `max`.
    #[cfg(not(target_vendor = "apple"))]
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
    #[cfg(not(target_vendor = "apple"))]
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

    /// Minimal sfnt mapping `chars` with `family` in name ID 1, an `OS/2`
    /// weight, and an optional `fvar` `wght` axis.
    #[cfg(not(target_vendor = "apple"))]
    pub(crate) fn synthetic_font(chars: &[u16], family: &str, weight: u16, variable: Option<(u16, u16)>) -> Vec<u8> {
        let mut tables = vec![cmap_for(chars), os2(weight), name(&[(1, family)])];
        if let Some((min, max)) = variable {
            tables.push(fvar(min, max));
        }
        crate::text::system_fonts::sfnt::build(tables)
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

    /// Whether the map can draw `c` from `source`'s font.
    pub(crate) fn has_char(source: &Source, c: char) -> bool {
        Files::default().data(source).and_then(FontFile::new).is_some_and(|file| file.has_char(c))
    }

    /// The range of `source`'s `wght` axis, for a variable font whose weight
    /// the platform doesn't pin.
    pub(crate) fn weight_axis(source: &Source) -> Option<(f32, f32)> {
        let pinned = |variations: &[Variation]| variations.iter().any(|variation| variation.tag == *b"wght");
        if matches!(source, Source::File { variations, .. } if pinned(variations)) {
            return None;
        }
        let tables = source.tables(&[*b"fvar"])?;
        let (_, data) = tables.first()?;
        let fvar = Fvar::read(RawData::new(data)).ok()?;
        let axes = fvar.axes().ok()?;
        let axis = axes.iter().find(|axis| axis.axis_tag() == skrifa::Tag::new(b"wght"))?;
        Some((axis.min_value().to_f64() as f32, axis.max_value().to_f64() as f32))
    }

    /// The weight class in `source`'s `OS/2` table.
    pub(crate) fn weight_class(source: &Source) -> Option<u16> {
        let tables = source.tables(&[*b"OS/2"])?;
        let (_, data) = tables.first()?;
        Some(Os2::read(RawData::new(data)).ok()?.us_weight_class())
    }

    #[test]
    fn platform_variations_make_a_source_of_their_own() {
        let path = std::path::PathBuf::from("/fonts/Khmer-VF.ttf");
        let with_wght = |value| {
            let variations = vec![Variation::new(*b"wdth", 100.0).unwrap(), Variation::new(*b"wght", value).unwrap()];
            Source::file(path.clone(), 0).with_variations(variations)
        };
        let (regular, bold) = (with_wght(90.0), with_wght(151.0));
        assert_ne!(regular, bold);
        assert_ne!(regular.url(), bold.url());
    }
}
