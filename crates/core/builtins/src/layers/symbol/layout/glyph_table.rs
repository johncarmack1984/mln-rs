use std::range::RangeInclusive;
use std::sync::Arc;

use mln_engine::text::glyph::{FontFace, FontFaces, GlyphFont};
use mln_style::i18n;

/// A run of code points that one font face draws.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GlyphTypeSpan {
    range: RangeInclusive<u32>,
    font: GlyphFont,
    /// Whether a fallback face draws it, only where PBFs can't.
    fallback: bool,
}

/// A candidate font face in stack priority order, with its declared Unicode
/// ranges.
#[derive(Debug)]
struct CandidateFace {
    font: GlyphFont,
    fallback: bool,
    ranges: Vec<(u32, u32)>,
}

impl CandidateFace {
    fn covers(&self, c: char) -> bool {
        if self.font == GlyphFont::SYSTEM {
            return true;
        }
        let cp = u32::from(c);
        self.ranges.iter().any(|&(first, last)| cp >= first && cp <= last)
    }

    fn covers_cluster(&self, cluster: &[char], glyph_pbfs: bool) -> bool {
        if self.fallback && glyph_pbfs && cluster.iter().all(|&c| i18n::char_in_supported_script(c)) {
            return false;
        }
        cluster.iter().all(|&c| i18n::is_variation_selector(c) || self.covers(c))
    }
}

/// Which font draws each character of one font stack's text, as the style
/// spec resolves fonts. The faces that name one of the stack's fonts win, in
/// the stack's order; then glyph PBFs, if the style has them. The fallback
/// faces, which have no name, come before the PBFs only for the text they
/// can't shape (`i18n::char_in_supported_script`); in a style without PBFs,
/// they and then the device's fonts draw the rest, if the faces include
/// them ([`FontFace::system`](mln_engine::text::glyph::FontFace::system)), except
/// the characters that line breaking and vertical writing place on their
/// own, such as spaces and CJK (`i18n::breaks_or_stands_upright`). Else the
/// rest takes its glyphs one at a time, from PBFs or local fonts
/// (`glyph_store.rs`). Marks and joiners stay with the font of the
/// character before them when that font covers them; otherwise `assign`
/// tries a fallback face that covers the whole cluster together.
///
/// The spans are sorted and disjoint, so a lookup is a binary search.
#[derive(Debug, Default)]
pub(super) struct GlyphTypeTable {
    spans: Vec<GlyphTypeSpan>,
    /// Candidate faces in stack priority order for cluster-level fallback.
    candidates: Vec<CandidateFace>,
    /// Whether the style has glyph PBFs.
    glyph_pbfs: bool,
    /// What draws the characters that no face does.
    rest: GlyphFont,
}

impl GlyphTypeTable {
    fn new(stack: &[String], faces: &FontFaces, glyph_pbfs: bool) -> Self {
        let named =
            stack.iter().flat_map(|name| faces.iter().filter(move |face| !name.is_empty() && face.name == *name));
        let fallbacks = faces.iter().filter(|face| face.name.is_empty());
        let candidates: Vec<&FontFace> = named.chain(fallbacks).collect();
        // The ranges as far as a code point reaches.
        let ranges = || {
            candidates.iter().flat_map(|face| &face.ranges).filter_map(|&(first, last)| {
                let last = last.min(u32::from(char::MAX));
                (first <= last).then_some((first, last))
            })
        };
        // Which face draws a code point stays the same between consecutive
        // bounds.
        let mut bounds: Vec<u32> = ranges().flat_map(|(first, last)| [first, last + 1]).collect();
        bounds.sort_unstable();
        bounds.dedup();
        let mut spans: Vec<GlyphTypeSpan> = Vec::new();
        for pair in bounds.windows(2) {
            let (first, last) = (pair[0], pair[1] - 1);
            let Some(face) = candidates.iter().find(|face| face.ranges.iter().any(|r| first >= r.0 && first <= r.1))
            else {
                continue;
            };
            let fallback = face.name.is_empty();
            match spans.last_mut() {
                Some(span) if span.font == face.font && span.range.last + 1 == first => {
                    span.range = (span.range.start..=last).into();
                }
                _ => spans.push(GlyphTypeSpan { range: (first..=last).into(), font: face.font, fallback }),
            }
        }
        let system = faces.iter().any(|face| face.font == GlyphFont::SYSTEM);
        let rest = if system && !glyph_pbfs { GlyphFont::SYSTEM } else { GlyphFont::FontPBF };
        let candidates = candidates
            .into_iter()
            .map(|face| CandidateFace { font: face.font, fallback: face.name.is_empty(), ranges: face.ranges.clone() })
            .collect();
        GlyphTypeTable { spans, candidates, glyph_pbfs, rest }
    }

    /// The glyph type of `c`, after a character of type `previous`.
    pub(super) fn get(&self, c: char, previous: GlyphFont) -> GlyphFont {
        if i18n::is_variation_selector(c) || (previous != GlyphFont::FontPBF && i18n::extends_previous(c)) {
            return previous;
        }
        let font = if self.spans.is_empty() {
            self.rest
        } else {
            let code_point = u32::from(c);
            let index = self.spans.partition_point(|span| span.range.last < code_point);
            match self.spans.get(index) {
                Some(span)
                    if span.range.start <= code_point
                        && !(span.fallback && self.glyph_pbfs && i18n::char_in_supported_script(c)) =>
                {
                    span.font
                }
                _ => self.rest,
            }
        };
        if font == GlyphFont::SYSTEM && i18n::breaks_or_stands_upright(c) { GlyphFont::FontPBF } else { font }
    }

    /// Assigns each character of `chars` its glyph font, demoting PBF-safe
    /// system-font characters when `upright` vertical layout needs them one at
    /// a time, and promoting any `FontPBF` word containing a combining mark
    /// that resolved to a shaped font (when that font covers the base) so the
    /// mark shapes with its base and word instead of splitting off.
    pub(super) fn assign(&self, chars: &[char], upright: bool, types: &mut Vec<GlyphFont>) {
        let mut previous = GlyphFont::FontPBF;
        types.clear();
        types.extend(chars.iter().map(|&ch| {
            let font = match self.get(ch, previous) {
                GlyphFont::SYSTEM if upright && i18n::char_in_supported_script(ch) => GlyphFont::FontPBF,
                font => font,
            };
            previous = font;
            font
        }));
        // When a cluster's base resolved to a font face whose declared
        // `unicode-range` lacks one of its combining marks, try a fallback
        // face that covers the whole base+mark cluster together.
        if self.candidates.len() > 1 {
            let mut start = 0;
            while start < chars.len() {
                let mut end = start + 1;
                while end < chars.len()
                    && chars[end] >= '\u{0300}'
                    && (i18n::extends_previous(chars[end]) || i18n::is_variation_selector(chars[end]))
                {
                    end += 1;
                }
                if end - start > 1 {
                    let cluster = &chars[start..end];
                    let base_font = types[start];
                    if base_font != GlyphFont::FontPBF
                        && base_font != GlyphFont::SYSTEM
                        && cluster[1..].iter().any(|&c| i18n::is_mark(c) && !self.covers(base_font, c))
                        && let Some(fallback) = self.fallback_for_cluster(cluster)
                    {
                        types[start..end].fill(fallback);
                    }
                }
                start = end;
            }
        }
        for i in 1..chars.len() {
            let target = types[i];
            if target != GlyphFont::FontPBF
                && i18n::is_mark(chars[i])
                && types[i - 1] == GlyphFont::FontPBF
                && !i18n::is_breaking_whitespace(chars[i - 1])
                && chars[i - 1] != '\u{200B}'
                && self.covers(target, chars[i - 1])
            {
                let mut j = i - 1;
                types[j] = target;
                if is_word_char(chars[j]) {
                    while j > 0
                        && types[j - 1] == GlyphFont::FontPBF
                        && is_word_char(chars[j - 1])
                        && self.covers(target, chars[j - 1])
                    {
                        j -= 1;
                        types[j] = target;
                    }
                    let mut k = i + 1;
                    while k < chars.len()
                        && ((types[k] == GlyphFont::FontPBF && is_word_char(chars[k]) && self.covers(target, chars[k]))
                            || (types[k] == target
                                && (i18n::extends_previous(chars[k]) || i18n::is_variation_selector(chars[k]))))
                    {
                        types[k] = target;
                        k += 1;
                    }
                }
            }
        }
    }

    /// Whether `font` covers `c`: always true for `GlyphFont::SYSTEM` (which
    /// chooses a device font per cluster), else whether any candidate entry of
    /// `font` contains `c`.
    fn covers(&self, font: GlyphFont, c: char) -> bool {
        if font == GlyphFont::SYSTEM {
            return true;
        }
        self.candidates.iter().any(|face| face.font == font && face.covers(c))
    }

    /// The first candidate face in stack order whose declared `unicode-range`
    /// covers every base and combining mark in `cluster`.
    fn fallback_for_cluster(&self, cluster: &[char]) -> Option<GlyphFont> {
        self.candidates.iter().find(|face| face.covers_cluster(cluster, self.glyph_pbfs)).map(|face| face.font)
    }
}

/// Whether `c` is a non-CJK word letter, digit, or joiner that belongs to a
/// shaped word without introducing a UAX #14 line-break opportunity.
fn is_word_char(c: char) -> bool {
    (c.is_alphanumeric() || matches!(c, '\u{200C}' | '\u{200D}')) && !i18n::breaks_or_stands_upright(c)
}

/// The glyph type tables of the font stacks that one layout's text uses, a
/// few at most, so it searches them in order.
pub(super) struct GlyphTypeTables {
    faces: Option<Arc<FontFaces>>,
    glyph_pbfs: bool,
    tables: Vec<(Vec<String>, GlyphTypeTable)>,
}

impl GlyphTypeTables {
    pub(super) fn new(faces: Option<Arc<FontFaces>>, glyph_pbfs: bool) -> Self {
        GlyphTypeTables { faces: faces.filter(|faces| !faces.is_empty()), glyph_pbfs, tables: Vec::new() }
    }

    /// Whether no font faces are configured, so every character resolves to
    /// [`GlyphFont::FontPBF`].
    pub(super) fn is_all_pbf(&self) -> bool {
        self.faces.is_none()
    }

    pub(super) fn get(&mut self, stack: &[String]) -> &GlyphTypeTable {
        let Some(faces) = &self.faces else {
            static EMPTY: GlyphTypeTable = GlyphTypeTable {
                spans: Vec::new(),
                candidates: Vec::new(),
                glyph_pbfs: true,
                rest: GlyphFont::FontPBF,
            };
            return &EMPTY;
        };
        let glyph_pbfs = self.glyph_pbfs;
        let index = self.tables.iter().position(|(known, _)| known.as_slice() == stack).unwrap_or_else(|| {
            self.tables.push((stack.to_vec(), GlyphTypeTable::new(stack, faces, glyph_pbfs)));
            self.tables.len() - 1
        });
        &self.tables[index].1
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use mln_engine::text::glyph::{FontFace, FontFaces, GlyphFont};
    use mln_style::i18n::char_in_supported_script;

    use super::GlyphTypeTable;

    /// The faces' rule, read off them for each character.
    fn scan(c: char, stack: &[String], faces: &FontFaces, glyph_pbfs: bool, previous: GlyphFont) -> GlyphFont {
        if mln_style::i18n::is_variation_selector(c)
            || (previous != GlyphFont::FontPBF && mln_style::i18n::extends_previous(c))
        {
            return previous;
        }
        let covers = |face: &FontFace| face.ranges.iter().any(|&(first, last)| (first..=last).contains(&u32::from(c)));
        let named =
            stack.iter().flat_map(|name| faces.iter().filter(move |face| !name.is_empty() && face.name == *name));
        // PBFs draw the text they can, before a fallback face.
        let fallbacks =
            faces.iter().filter(|face| face.name.is_empty() && !(glyph_pbfs && char_in_supported_script(c)));
        let system = !glyph_pbfs && faces.iter().any(|face| face.font == GlyphFont::SYSTEM);
        let rest = if system { GlyphFont::SYSTEM } else { GlyphFont::FontPBF };
        let font = named.chain(fallbacks).find(|face| covers(face)).map_or(rest, |face| face.font);
        if font == GlyphFont::SYSTEM && mln_style::i18n::breaks_or_stands_upright(c) {
            GlyphFont::FontPBF
        } else {
            font
        }
    }

    fn face(name: &str, font: u16, ranges: &[(u32, u32)]) -> FontFace {
        let mut face = FontFace::new(name, "font.ttf", ranges.to_vec());
        face.font = GlyphFont::face(NonZeroU16::new(font).unwrap());
        face
    }

    #[test]
    fn glyph_type_table_matches_the_faces_for_every_character() {
        let mut faces: FontFaces = vec![
            face("", 1, &[(0x3000, 0x30FF), (0x4E00, 0x9FFF)]),
            face("Noto Sans", 2, &[(0x0600, 0x06FF), (0x4E00, 0x4FFF)]),
            face("Open Sans", 3, &[(0x0000, 0x007F), (0x0500, 0x0650)]),
            face("Noto Sans", 4, &[(0x0700, 0x07FF), (0xFE00, 0xFE00)]),
            face("", 5, &[(0x0640, 0x0800), (0xF000, 0x1_0FFFF)]),
            face("", 6, &[(0x0900, 0x0800), (0x1_0000, 0x1_0FFF)]),
            face("", 1, &[(0x3100, 0x31FF)]),
            face("Noto Sans", 8, &[(0x1_F600, 0x1_F64F), (0x2_0000, 0x2_A6DF)]),
            face("Open Sans", 9, &[(0x1_F000, 0xFFFF_FFFF)]),
        ];
        let stacks: [&[&str]; 5] =
            [&[], &["Open Sans"], &["Noto Sans", "Open Sans"], &["Open Sans", "Noto Sans"], &["Missing", ""]];
        let check = |faces: &FontFaces| {
            for (stack, glyph_pbfs) in stacks.iter().flat_map(|stack| [(stack, true), (stack, false)]) {
                let stack: Vec<String> = stack.iter().map(|name| (*name).to_owned()).collect();
                let table = GlyphTypeTable::new(&stack, faces, glyph_pbfs);
                // The BMP, and around the bounds beyond it.
                let beyond = [0x1_0000, 0x1_0FFF, 0x1_F000, 0x1_F600, 0x1_F64F, 0x2_0000, 0x2_A6DF, 0x10_FFFF]
                    .into_iter()
                    .flat_map(|bound: u32| bound.saturating_sub(1)..=bound + 1);
                for c in (0..=0xFFFF).chain(beyond).filter_map(char::from_u32) {
                    for previous in [GlyphFont::FontPBF, GlyphFont::face(NonZeroU16::new(7).unwrap())] {
                        let expected = scan(c, &stack, faces, glyph_pbfs, previous);
                        assert_eq!(table.get(c, previous), expected, "{c:?} in {stack:?}, PBFs {glyph_pbfs}");
                    }
                }
            }
        };
        check(&faces);
        faces.push(FontFace::system(vec![(0x0900, 0x097F), (0x1780, 0x17FF)]));
        check(&faces);
    }

    #[test]
    fn fallback_faces_draw_only_what_pbfs_cannot() {
        let faces: FontFaces = vec![face("", 1, &[(0x0000, 0xFFFF)])];
        let table = GlyphTypeTable::new(&["Open Sans".to_owned()], &faces, true);
        let devanagari = GlyphFont::face(NonZeroU16::new(1).unwrap());
        assert_eq!(table.get('a', GlyphFont::FontPBF), GlyphFont::FontPBF);
        assert_eq!(table.get('\u{4E2D}', GlyphFont::FontPBF), GlyphFont::FontPBF);
        assert_eq!(table.get('\u{0915}', GlyphFont::FontPBF), devanagari);
    }

    #[test]
    fn the_devices_fonts_draw_what_pbfs_cannot_or_all_without_pbfs() {
        let faces: FontFaces = vec![FontFace::system(vec![(0x0900, 0x097F)])];
        let stack = ["Open Sans".to_owned()];
        let with_pbfs = GlyphTypeTable::new(&stack, &faces, true);
        assert_eq!(with_pbfs.get('a', GlyphFont::FontPBF), GlyphFont::FontPBF);
        assert_eq!(with_pbfs.get('\u{0915}', GlyphFont::FontPBF), GlyphFont::SYSTEM);
        // A script the device has no font for stays with the PBFs.
        assert_eq!(with_pbfs.get('\u{1780}', GlyphFont::FontPBF), GlyphFont::FontPBF);
        let without_pbfs = GlyphTypeTable::new(&stack, &faces, false);
        assert_eq!(without_pbfs.get('a', GlyphFont::FontPBF), GlyphFont::SYSTEM);
        assert_eq!(without_pbfs.get('\u{0915}', GlyphFont::FontPBF), GlyphFont::SYSTEM);
        assert_eq!(without_pbfs.get('\u{1780}', GlyphFont::FontPBF), GlyphFont::SYSTEM);
        assert_eq!(without_pbfs.get('\u{0627}', GlyphFont::FontPBF), GlyphFont::SYSTEM);
        // Line breaking and vertical writing place these on their own.
        assert_eq!(without_pbfs.get(' ', GlyphFont::SYSTEM), GlyphFont::FontPBF);
        assert_eq!(without_pbfs.get('\n', GlyphFont::SYSTEM), GlyphFont::FontPBF);
        assert_eq!(without_pbfs.get('-', GlyphFont::SYSTEM), GlyphFont::FontPBF);
        assert_eq!(without_pbfs.get('\u{4E2D}', GlyphFont::SYSTEM), GlyphFont::FontPBF);
        assert_eq!(without_pbfs.get('\u{AC00}', GlyphFont::SYSTEM), GlyphFont::FontPBF);
        // A joiner stays with the shaped text before it.
        assert_eq!(with_pbfs.get('\u{200D}', GlyphFont::SYSTEM), GlyphFont::SYSTEM);
        assert_eq!(with_pbfs.get('\u{200D}', GlyphFont::FontPBF), GlyphFont::FontPBF);
    }

    #[test]
    fn variation_selectors_stay_with_their_base() {
        let faces: FontFaces = vec![face("Noto Sans", 2, &[(0x4E00, 0x9FFF)])];
        let table = GlyphTypeTable::new(&["Noto Sans".to_owned()], &faces, true);
        let han = GlyphFont::face(NonZeroU16::new(2).unwrap());
        assert_eq!(table.get('\u{FE00}', han), han);
        assert_eq!(table.get('\u{FE0F}', han), han);
        assert_eq!(table.get('\u{E0100}', han), han);
    }

    #[test]
    fn glyph_type_table_is_empty_without_a_face_for_the_stack() {
        let faces: FontFaces = vec![face("Noto Sans", 2, &[(0x0600, 0x06FF)])];
        let table = GlyphTypeTable::new(&["Open Sans".to_owned()], &faces, true);
        assert_eq!(table.spans, Vec::new());
        assert_eq!(table.get('\u{0620}', GlyphFont::FontPBF), GlyphFont::FontPBF);
    }

    #[test]
    fn combining_marks_promote_their_pbf_word_to_system_shaping() {
        let faces: FontFaces = vec![FontFace::system(vec![(0, u32::from(char::MAX))])];
        let table = GlyphTypeTable::new(&["Open Sans".to_owned()], &faces, true);
        let assign = |s: &str| {
            let chars: Vec<char> = s.chars().collect();
            let mut out = Vec::new();
            table.assign(&chars, false, &mut out);
            out
        };

        // Precomposed Hangul and upright CJK stay on PBFs.
        assert!(assign("東京한").iter().all(|&f| f == GlyphFont::FontPBF));

        // Thai, Lao, conjoining Hangul Jamo, and supplementary characters go to system shaping.
        assert!(assign("ถนนจักรวรรดิ").iter().all(|&f| f == GlyphFont::SYSTEM));
        assert!(assign("ວຽງຈັນ").iter().all(|&f| f == GlyphFont::SYSTEM));
        assert!(assign("\u{1112}\u{1161}\u{11AB}").iter().all(|&f| f == GlyphFont::SYSTEM));
        assert_eq!(assign("\u{20000}").as_slice(), &[GlyphFont::SYSTEM]);

        // Multiple separately marked clusters or joiners in one word stay in one shaped run.
        assert!(assign("عَرَبي").iter().all(|&f| f == GlyphFont::SYSTEM));
        assert!(assign("ب\u{200D}ب\u{0650}").iter().all(|&f| f == GlyphFont::SYSTEM));

        // A Thai cluster's mark does not promote adjacent Latin text to system shaping.
        assert_eq!(
            assign("สถานีBTS").as_slice(),
            &[
                GlyphFont::SYSTEM,
                GlyphFont::SYSTEM,
                GlyphFont::SYSTEM,
                GlyphFont::SYSTEM,
                GlyphFont::SYSTEM,
                GlyphFont::FontPBF,
                GlyphFont::FontPBF,
                GlyphFont::FontPBF,
            ]
        );

        // Stacked combining marks on a Latin base promote only their word, stopping at mandatory line breaks.
        let types = assign("Hi Cafe\u{0308}\u{0301}s\u{2028}bar");
        let expected = [
            GlyphFont::FontPBF,
            GlyphFont::FontPBF,
            GlyphFont::FontPBF, // "Hi "
            GlyphFont::SYSTEM,
            GlyphFont::SYSTEM,
            GlyphFont::SYSTEM,
            GlyphFont::SYSTEM,
            GlyphFont::SYSTEM,
            GlyphFont::SYSTEM,
            GlyphFont::SYSTEM, // "Cafe\u{0308}\u{0301}s"
            GlyphFont::FontPBF,
            GlyphFont::FontPBF,
            GlyphFont::FontPBF,
            GlyphFont::FontPBF, // "\u{2028}bar"
        ];
        assert_eq!(types.as_slice(), &expected);

        // A mandatory separator, Unicode space, or punctuation (e.g. em dash) is not absorbed into the shaped run.
        assert_eq!(assign("\u{2028}\u{0301}").as_slice(), &[GlyphFont::FontPBF, GlyphFont::SYSTEM]);
        for sep in ['\u{2009}', '\u{2014}'] {
            assert_eq!(
                assign(&format!("Foo{sep}Cafe\u{0301}")).as_slice(),
                &[
                    GlyphFont::FontPBF,
                    GlyphFont::FontPBF,
                    GlyphFont::FontPBF,
                    GlyphFont::FontPBF,
                    GlyphFont::SYSTEM,
                    GlyphFont::SYSTEM,
                    GlyphFont::SYSTEM,
                    GlyphFont::SYSTEM,
                    GlyphFont::SYSTEM,
                ]
            );
        }

        // A combining mark on a CJK character attaches only to its base character.
        assert_eq!(
            assign("東京か\u{3099}a").as_slice(),
            &[GlyphFont::FontPBF, GlyphFont::FontPBF, GlyphFont::SYSTEM, GlyphFont::SYSTEM, GlyphFont::FontPBF]
        );

        // An explicit unnamed fallback face also promotes the word when it covers the base.
        let fallback = GlyphFont::face(NonZeroU16::new(1).unwrap());
        let fallback_faces: FontFaces = vec![face("", 1, &[(0x0000, 0xFFFF)])];
        let fallback_table = GlyphTypeTable::new(&["Open Sans".to_owned()], &fallback_faces, true);
        let chars: Vec<char> = "Cafe\u{0301}".chars().collect();
        let mut out = Vec::new();
        fallback_table.assign(&chars, false, &mut out);
        assert!(out.iter().all(|&f| f == fallback));
    }

    #[test]
    fn combining_mark_outside_primary_unicode_range_falls_back_with_its_base() {
        let primary = GlyphFont::face(NonZeroU16::new(1).unwrap());
        let fallback = GlyphFont::face(NonZeroU16::new(2).unwrap());
        let faces: FontFaces = vec![
            face("Limited", 1, &[(0x0048, 0x0049)]), // 'H', 'I' only
            face("Full", 2, &[(0x0000, 0xFFFF)]),
        ];
        let table = GlyphTypeTable::new(&["Limited".to_owned(), "Full".to_owned()], &faces, false);
        let chars: Vec<char> = "HI\u{0301}H".chars().collect();
        // 'H' stays on Limited, while 'I' + combining acute move together to Full.
        let mut out = Vec::new();
        table.assign(&chars, false, &mut out);
        assert_eq!(out.as_slice(), &[primary, fallback, fallback, primary]);
    }
}
