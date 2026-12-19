//! The fonts for a character from CoreText: the font asked for by name, or the
//! system UI font, then the default cascade list of that font for the text's
//! languages (`CTFontCopyDefaultCascadeListForLanguages`), the fonts that
//! Apple's platforms draw text in when a font lacks a glyph. An iOS app can't
//! read the system's font files, so a font's bytes come from its tables,
//! through CoreText.
//!
//! Apple's Chinese system fonts keep their outlines only in Apple's `hvgl`
//! table, which the map doesn't read. CoreText draws those outlines
//! instead ([`Outlines`]), and a font's bytes leave them out.

#![expect(unsafe_code, reason = "CoreText is the FFI here")]

use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::ptr::NonNull;

use mln_style::hash::HashMap;
use objc2_core_foundation::{CFArray, CFNumber, CFRetained, CFString};
use objc2_core_graphics::{CGPath, CGPathElement, CGPathElementType};
use objc2_core_text::{CTFont, CTFontDescriptor, CTFontSymbolicTraits, CTFontTableOptions, CTFontUIFontType};
use skrifa::PathSink;

use crate::text::face::SDF_FONT_SIZE;
use crate::text::system_fonts::sfnt::{self, Table};
use crate::text::system_fonts::source::Source;
use crate::text::system_fonts::{Query, generic};

/// A CoreText font, named by its PostScript name, which identifies it.
#[derive(Clone)]
pub(crate) struct Font {
    name: String,
    font: CFRetained<CTFont>,
}

// SAFETY: CoreText's font objects can be used from several threads at once
// ("Core Text Programming Guide: Thread Safety").
unsafe impl Send for Font {}
// SAFETY: as for `Send`.
unsafe impl Sync for Font {}

impl PartialEq for Font {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl Eq for Font {}

impl Hash for Font {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name.hash(state);
    }
}

impl std::fmt::Debug for Font {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Font").field(&self.name).finish()
    }
}

impl Font {
    /// Its PostScript name.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Its tables `tags`, those it has.
    pub(crate) fn tables(&self, tags: &[[u8; 4]]) -> Vec<Table> {
        tags.iter().filter_map(|tag| Some((*tag, self.table(*tag)?))).collect()
    }

    fn table(&self, tag: [u8; 4]) -> Option<Vec<u8>> {
        // SAFETY: a valid font and tag.
        let data = unsafe { self.font.table(u32::from_be_bytes(tag), CTFontTableOptions::NoOptions) }?;
        Some(data.to_vec())
    }

    /// A font file of its tables, but for the outlines that CoreText
    /// draws, which are tens of megabytes.
    pub(crate) fn file(&self) -> Vec<u8> {
        sfnt::build(
            table_tags(&self.font)
                .into_iter()
                .filter(|tag| !CORE_TEXT_OUTLINES.contains(tag))
                .filter_map(|tag| Some((tag, self.table(tag)?)))
                .collect(),
        )
    }

    /// Whether CoreText draws its outlines: it has `hvgl` outlines and
    /// none that the map reads.
    pub(crate) fn has_core_text_outlines(&self) -> bool {
        let tags = table_tags(&self.font);
        tags.contains(b"hvgl") && !tags.iter().any(|tag| READ_OUTLINES.contains(tag))
    }
}

/// The outline tables that the map reads.
const READ_OUTLINES: [[u8; 4]; 3] = [*b"glyf", *b"CFF ", *b"CFF2"];

/// The tables of the outlines that CoreText draws for the map: Apple's
/// `hvgl` and the part map `hvpm` that goes with it.
const CORE_TEXT_OUTLINES: [[u8; 4]; 2] = [*b"hvgl", *b"hvpm"];

/// A font's glyph outlines from CoreText, at `SDF_FONT_SIZE`, in pixels
/// with y up.
#[derive(Clone)]
pub(crate) struct Outlines {
    font: CFRetained<CTFont>,
    glyph_count: usize,
}

// SAFETY: as for `Font`.
unsafe impl Send for Outlines {}
// SAFETY: as for `Font`.
unsafe impl Sync for Outlines {}

impl Outlines {
    /// `font`'s outlines, at `weight` on its `wght` axis, or at its own
    /// weight for `None`.
    pub(crate) fn new(font: &Font, weight: Option<f32>) -> Self {
        // SAFETY: a valid font and descriptor, and a null matrix.
        let font = unsafe {
            let mut descriptor = font.font.font_descriptor();
            if let Some(weight) = weight {
                let axis = CFNumber::new_i32(i32::from_be_bytes(*b"wght"));
                descriptor = descriptor.copy_with_variation(&axis, f64::from(weight));
            }
            CTFont::with_font_descriptor(&descriptor, f64::from(SDF_FONT_SIZE), std::ptr::null())
        };
        // SAFETY: a valid font.
        let glyph_count = usize::try_from(unsafe { font.glyph_count() }).unwrap_or(0);
        Outlines { font, glyph_count }
    }

    /// Whether the font has `glyph`.
    pub(crate) fn has_glyph(&self, glyph: u16) -> bool {
        usize::from(glyph) < self.glyph_count
    }

    /// Draws `glyph`'s outline into `sink`; `false` when the font lacks
    /// the glyph. A glyph without an outline, such as a space, draws
    /// nothing.
    pub(crate) fn draw(&self, glyph: u16, mut sink: &mut dyn PathSink) -> bool {
        if !self.has_glyph(glyph) {
            return false;
        }
        // SAFETY: a valid font and a null matrix.
        if let Some(path) = unsafe { self.font.path_for_glyph(glyph, std::ptr::null()) } {
            // SAFETY: `add_element` reads `info` as the sink, which outlives
            // the call.
            unsafe { CGPath::apply(Some(&path), (&raw mut sink).cast(), Some(add_element)) };
        }
        true
    }
}

/// Adds a path's element to the `&mut dyn PathSink` that `info` points to.
unsafe extern "C-unwind" fn add_element(info: *mut c_void, element: NonNull<CGPathElement>) {
    let _ = crate::exec::panic::catch(|| {
        // SAFETY: `Outlines::draw` passes its sink as `info`, and CoreGraphics
        // passes a valid element.
        let (sink, element) = unsafe { (&mut *info.cast::<&mut dyn PathSink>(), element.as_ref()) };
        // SAFETY: an element has as many points as its type takes.
        let point = |i: usize| unsafe {
            let point = *element.points.as_ptr().add(i);
            (point.x as f32, point.y as f32)
        };
        match element.r#type {
            CGPathElementType::MoveToPoint => {
                let (x, y) = point(0);
                sink.move_to(x, y);
            }
            CGPathElementType::AddLineToPoint => {
                let (x, y) = point(0);
                sink.line_to(x, y);
            }
            CGPathElementType::AddQuadCurveToPoint => {
                let ((cx, cy), (x, y)) = (point(0), point(1));
                sink.quad_to(cx, cy, x, y);
            }
            CGPathElementType::AddCurveToPoint => {
                let ((cx0, cy0), (cx1, cy1), (x, y)) = (point(0), point(1), point(2));
                sink.curve_to(cx0, cy0, cx1, cy1, x, y);
            }
            CGPathElementType::CloseSubpath => sink.close(),
            _ => {}
        }
    });
}

/// The tags of `font`'s tables.
fn table_tags(font: &CTFont) -> Vec<[u8; 4]> {
    // SAFETY: a valid font.
    let Some(tags) = (unsafe { font.available_tables(CTFontTableOptions::NoOptions) }) else {
        return Vec::new();
    };
    (0..tags.count())
        .map(|i| {
            // SAFETY: the array holds `CTFontTableTag`s as its values, not
            // objects, and `i` is within it.
            (unsafe { tags.value_at_index(i) } as usize as u32).to_be_bytes()
        })
        .collect()
}

/// Whether `font` has outlines that the map draws: `glyf`, `CFF ` or
/// `CFF2`, which it reads, or `hvgl`, which CoreText draws for it.
fn has_outlines(font: &CTFont) -> bool {
    table_tags(font).iter().any(|tag| READ_OUTLINES.contains(tag) || tag == b"hvgl")
}

/// CoreText's font matcher. It keeps each cascade list it makes, which
/// takes milliseconds, since a map asks for one for every character that
/// the fonts it has found lack.
#[derive(Default)]
pub(crate) struct CoreText {
    /// The fonts of the cascade list of a font, by its PostScript name, for
    /// languages and symbolic traits, with their family names.
    cascades: HashMap<(String, Vec<String>, u32), Cascade>,
}

/// The fonts of a cascade list, with their family names.
type Cascade = Vec<(String, Font)>;

impl CoreText {
    /// The fonts that may draw `query`'s character, best first: the font of
    /// its name or family, or the system UI font, then those of its cascade
    /// list that have the character, at its weight and style where they have
    /// them.
    pub(crate) fn candidates(&mut self, query: &Query<'_>) -> Vec<(String, Source)> {
        let mut units = [0; 2];
        let length = query.probe.encode_utf16(&mut units).len();
        let covers = |font: &CTFont| {
            let (mut probe, mut glyphs) = (units, [0; 2]);
            let probe = &mut probe[..length];
            // SAFETY: the probe and its glyphs are `probe.len()` long.
            unsafe {
                font.glyphs_for_characters(
                    NonNull::new_unchecked(probe.as_mut_ptr()),
                    NonNull::new_unchecked(glyphs.as_mut_ptr()),
                    probe.len() as isize,
                )
            }
        };
        let mut traits = CTFontSymbolicTraits::empty();
        if query.weight >= 600 {
            traits |= CTFontSymbolicTraits::TraitBold;
        }
        if query.italic {
            traits |= CTFontSymbolicTraits::TraitItalic;
        }
        let source = |font: CFRetained<CTFont>| -> (String, Source) {
            // SAFETY: a valid font.
            let (family, name) = unsafe { (font.family_name().to_string(), font.post_script_name().to_string()) };
            (family, Source::CoreText(Font { name, font }))
        };

        // CoreText finds a font by its PostScript or full name, and falls back to
        // another for a name it lacks (sometimes the family's regular face,
        // e.g. "Helvetica Italic" returning regular "Helvetica").
        let by_name = |name: &str| {
            // SAFETY: a valid name and a null matrix.
            let font = unsafe { CTFont::with_name(&CFString::from_str(name), 0.0, std::ptr::null()) };
            // SAFETY: a valid font.
            let family = unsafe { font.family_name() }.to_string();
            query.family.is_some_and(|asked| asked.eq_ignore_ascii_case(&family)).then_some(font)
        };
        let exact_match = |font: &CTFont, name: &str| {
            // SAFETY: a valid font.
            let (full, ps) = unsafe { (font.full_name().to_string(), font.post_script_name().to_string()) };
            full.eq_ignore_ascii_case(name) || ps.eq_ignore_ascii_case(name)
        };
        // A font found by its family alone, a fallback from an unmatched full
        // name, or the system UI font takes the weight and style asked for
        // where its family has them.
        let named = if query.family.is_some_and(generic::is_generic) {
            None
        } else {
            query
                .name
                .and_then(|name| {
                    let font = by_name(name)?;
                    Some(if exact_match(&font, name) { font } else { styled(font, traits) })
                })
                .or_else(|| query.family.and_then(by_name).map(|font| styled(font, traits)))
        };
        let base = match named {
            Some(font) => font,
            // SAFETY: a valid font type and no language.
            None => match unsafe { CTFont::new_ui_font_for_language(CTFontUIFontType::System, 0.0, None) } {
                Some(font) => styled(font, traits),
                None => return Vec::new(),
            },
        };
        let mut candidates: Vec<(String, Source)> = Vec::new();
        if has_outlines(&base) && covers(&base) {
            candidates.push(source(base.clone()));
        }
        // SAFETY: a valid font.
        let key = (unsafe { base.post_script_name() }.to_string(), query.languages.to_vec(), traits.0);
        let cascade = self.cascades.entry(key).or_insert_with(|| cascade(&base, query.languages, traits));
        candidates.extend(
            cascade
                .iter()
                .filter(|(_, font)| covers(&font.font))
                .map(|(family, font)| (family.clone(), Source::CoreText(font.clone()))),
        );
        candidates
    }
}

/// `font` with `traits` where its family has them, else as much of `traits` as
/// its family has (preferring italic over bold), else `font`.
fn styled(font: CFRetained<CTFont>, traits: CTFontSymbolicTraits) -> CFRetained<CTFont> {
    if traits.is_empty() {
        return font;
    }
    // SAFETY: a valid font and null matrix; a copy with traits the font's
    // family lacks is `None`.
    let try_traits = |t: CTFontSymbolicTraits| unsafe { font.copy_with_symbolic_traits(0.0, std::ptr::null(), t, t) };
    if let Some(styled) = try_traits(traits) {
        return styled;
    }
    if traits == (CTFontSymbolicTraits::TraitBold | CTFontSymbolicTraits::TraitItalic) {
        if let Some(italic) = try_traits(CTFontSymbolicTraits::TraitItalic) {
            return italic;
        }
        if let Some(bold) = try_traits(CTFontSymbolicTraits::TraitBold) {
            return bold;
        }
    }
    font
}

/// The fonts of `base`'s default cascade list for `languages` that have
/// outlines the map draws, with `traits` where their families have them, and
/// their family names.
fn cascade(base: &CTFont, languages: &[String], traits: CTFontSymbolicTraits) -> Cascade {
    let languages: Vec<CFRetained<CFString>> = languages.iter().map(|tag| CFString::from_str(tag)).collect();
    let languages = CFArray::from_retained_objects(&languages);
    // SAFETY: the arguments are valid CoreText and CoreFoundation objects;
    // the cascade list holds font descriptors.
    unsafe {
        let Some(cascade) = base.default_cascade_list_for_languages(Some(languages.as_opaque())) else {
            return Vec::new();
        };
        let cascade: &CFArray<CTFontDescriptor> = cascade.cast_unchecked();
        cascade
            .iter()
            .map(|descriptor| styled(CTFont::with_font_descriptor(&descriptor, 0.0, std::ptr::null()), traits))
            .filter(|font| has_outlines(font))
            .map(|font| {
                let (family, name) = (font.family_name().to_string(), font.post_script_name().to_string());
                (family, Font { name, font })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use skrifa::MetadataProvider;

    use super::{CoreText, has_outlines};
    use crate::text::face::SDF_FONT_SIZE;
    use crate::text::glyph::GlyphFont;
    use crate::text::system_fonts::Query;
    use crate::text::system_fonts::scripts::SCRIPTS;
    use crate::text::system_fonts::source::{Files, Source};
    use crate::text::{FontFile, Shaper};

    fn query(probe: char, languages: &[String]) -> Query<'_> {
        Query { name: None, family: None, probe, languages, weight: 400, italic: false }
    }

    #[test]
    fn every_script_has_a_font_that_draws_it() {
        for script in SCRIPTS {
            let languages = [script.language.to_owned()];
            let found = CoreText::default().candidates(&query(script.probe, &languages));
            println!("{:04X}: {:?}", u32::from(script.probe), found.first());
            let (_, source) = found.first().unwrap_or_else(|| panic!("no font for {:04X}", u32::from(script.probe)));
            assert!(crate::text::system_fonts::source::tests::has_char(source, script.probe));
            let outlined =
                |(_, source): &(String, Source)| matches!(source, Source::CoreText(font) if has_outlines(&font.font));
            assert!(found.iter().all(outlined), "a font without outlines for {:04X}", u32::from(script.probe));
        }
    }

    /// The first font for an ideograph draws it, and it is a font for the
    /// language asked for: Chinese gets a Chinese font, not the Japanese
    /// one, though Apple's Chinese fonts keep their outlines in `hvgl`.
    #[test]
    fn ideographs_take_a_font_for_the_users_language() {
        let first_font = |language: &str| {
            let (_, source) = CoreText::default().candidates(&query('\u{4E2D}', &[language.to_owned()])).remove(0);
            let data = Files::default().data(&source).expect("the font's bytes");
            assert!(FontFile::new(data).is_some_and(|file| file.has_char('\u{4E2D}')), "{language}: {source:?}");
            println!("{language}: {source:?}");
            source
        };
        let japanese = first_font("ja-JP");
        for language in ["zh-Hans", "zh-Hant", "zh-HK"] {
            assert_ne!(first_font(language), japanese, "{language}");
        }
    }

    /// CoreText takes the user's languages whole: the first that writes
    /// ideographs chooses their font, after any that don't.
    #[test]
    fn ideographs_take_the_font_of_the_first_language_that_writes_them() {
        let first_font = |languages: &[&str]| {
            let languages: Vec<String> = languages.iter().map(|tag| (*tag).to_owned()).collect();
            CoreText::default().candidates(&query('\u{4E2D}', &languages)).remove(0).1
        };
        assert_eq!(first_font(&["en-US", "zh-Hant"]), first_font(&["zh-Hant"]));
        assert_eq!(first_font(&["fr", "ko-KR", "ja"]), first_font(&["ko-KR"]));
    }

    /// A font whose outlines CoreText draws draws its glyphs at the
    /// weight asked for, with the advances of its own metrics, and its
    /// bytes leave those outlines out.
    #[test]
    fn core_text_draws_the_outlines_the_map_does_not_read() {
        let (_, source) = CoreText::default().candidates(&query('\u{4E2D}', &["zh-Hans".to_owned()])).remove(0);
        let Source::CoreText(font) = &source else { panic!("a CoreText font") };
        assert!(font.has_core_text_outlines(), "{source:?}");
        let data = Files::default().data(&source).expect("the font's bytes");
        let parsed = skrifa::FontRef::from_index(data.as_bytes(), 0).expect("a font");
        assert!(parsed.table_data(skrifa::Tag::new(b"hvgl")).is_none());

        let ink = |weight: f32| {
            let shaper = Shaper::at_weight(GlyphFont::SYSTEM, data.clone(), weight);
            let id = shaper.glyph_of('\u{4E2D}').expect("a glyph for the ideograph");
            let glyph = shaper.rasterize_glyph(id);
            let location = parsed.axes().location([("wght", weight)]);
            let size = skrifa::instance::Size::new(SDF_FONT_SIZE as f32);
            let advance = parsed.glyph_metrics(size, &location).advance_width(skrifa::GlyphId::new(id.code.into()));
            assert_eq!(Some(glyph.metrics.advance as f32), advance.map(f32::round), "at {weight}");
            glyph.bitmap.data.iter().map(|&coverage| u32::from(coverage)).sum::<u32>()
        };
        let (regular, semibold) = (ink(400.0), ink(600.0));
        assert!(0 < regular && regular < semibold, "{regular} {semibold}");
    }

    #[test]
    fn a_font_asked_for_by_name_comes_first() {
        let found = CoreText::default().candidates(&Query {
            name: Some("Helvetica Bold"),
            family: Some("Helvetica"),
            ..query('a', &[])
        });
        println!("{:?}", found.first());
        assert_eq!(found.first().map(|(family, _)| family.as_str()), Some("Helvetica"));
    }

    #[test]
    fn fallback_uses_the_styled_system_ui_font_first() {
        use objc2_core_text::CTFontSymbolicTraits;

        let mut core_text = CoreText::default();
        let mut first = |query: Query<'_>| {
            let found = core_text.candidates(&query);
            println!("{:?} -> {:?}", (query.name, query.family, query.weight, query.italic), found.first());
            let (_, source) = found.first().expect("a candidate");
            assert!(crate::text::system_fonts::source::tests::has_char(source, query.probe));
            let Source::CoreText(font) = source else {
                panic!("a CoreText font");
            };
            // SAFETY: a valid font.
            (font.name().to_owned(), unsafe { font.font.symbolic_traits() })
        };
        let (regular_name, regular_traits) = first(query('a', &[]));
        let (italic_name, italic_traits) = first(Query { italic: true, ..query('a', &[]) });
        let (bold_italic_name, bold_italic_traits) = first(Query { weight: 700, italic: true, ..query('a', &[]) });
        let (unknown_italic_name, unknown_italic_traits) = first(Query {
            name: Some("No Such Font Italic"),
            family: Some("No Such Font"),
            italic: true,
            ..query('a', &[])
        });
        let (_, helvetica_italic_traits) =
            first(Query { name: Some("Helvetica Italic"), family: Some("Helvetica"), italic: true, ..query('a', &[]) });
        let (cjk_bold_italic_name, cjk_bold_italic_traits) =
            first(Query { weight: 700, italic: true, ..query('\u{4E2D}', &["ja-JP".to_owned()]) });

        assert!(!regular_traits.contains(CTFontSymbolicTraits::TraitItalic), "{regular_name}");
        assert!(italic_traits.contains(CTFontSymbolicTraits::TraitItalic), "{italic_name}");
        assert_ne!(italic_name, regular_name);
        assert!(
            bold_italic_traits.contains(CTFontSymbolicTraits::TraitBold | CTFontSymbolicTraits::TraitItalic),
            "{bold_italic_name}"
        );
        assert_eq!(unknown_italic_name, italic_name);
        assert!(unknown_italic_traits.contains(CTFontSymbolicTraits::TraitItalic));
        assert!(helvetica_italic_traits.contains(CTFontSymbolicTraits::TraitItalic));
        // A CJK cascade font that has Bold but no Italic keeps Bold rather than
        // falling back to Regular.
        assert!(cjk_bold_italic_traits.contains(CTFontSymbolicTraits::TraitBold), "{cjk_bold_italic_name}");
    }

    #[test]
    fn a_font_file_from_tables_reads_back() {
        let (_, Source::CoreText(font)) =
            CoreText::default().candidates(&query('\u{4E2D}', &["ja-JP".to_owned()])).remove(0)
        else {
            panic!("a CoreText font");
        };
        let file = font.file();
        let parsed = skrifa::FontRef::new(&file).expect("a font");
        assert!(parsed.charmap().map('\u{4E2D}').is_some());
    }
}
