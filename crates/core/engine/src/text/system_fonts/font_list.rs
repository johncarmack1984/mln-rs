//! The fonts for a character from a font configuration that lists the
//! system's font families, as Android's (`fonts.xml`, before API level 29)
//! and `OpenHarmony`'s do: the system's fonts of the family asked for, by
//! their family names, then the fonts that the configuration puts first for
//! the character.
//!
//! A lookup asks for a family with a name, such as `serif`, by that name or
//! an alias of it, and gets the first named family for any other. The
//! families without a name draw the characters that this family lacks: in
//! the order listed, but for those for the character's script and then those
//! of the text's languages, which come first. A font of theirs may stand in
//! for one named family alone, as Noto Serif CJK does for `serif` on
//! Android.

use std::path::PathBuf;

use mln_style::hash::HashMap;
use skrifa::GlyphId;
use skrifa::raw::tables::cmap::{Cmap, CmapIterLimits};
use skrifa::raw::{FontData as RawData, FontRead};

use crate::text::shaper::unicode_script;
use crate::text::system_fonts::languages::{self, Subtags};
use crate::text::system_fonts::source::Source;
use crate::text::system_fonts::{Query, sfnt};

/// How many of the configuration's fonts for a character follow the fonts of
/// the family asked for, so that a lookup reads them all.
const MAX_PICKED_FONTS: usize = 4;

/// How many of a family's fonts a lookup by family gives, so that a lookup
/// reads the fonts picked for the character after them too.
const MAX_FAMILY_FONTS: usize = 8;

/// Fonts that draw the same scripts in the same design.
#[derive(Debug, PartialEq)]
pub(crate) struct Family {
    /// The name that asks for it, such as `serif`; without one, it draws
    /// what the family asked for lacks.
    pub(crate) name: Option<String>,
    /// The languages it is for, as BCP 47 tags: `ja`, `zh-Hant`, `und-Arab`.
    pub(crate) languages: Vec<String>,
    pub(crate) fonts: Vec<Font>,
}

impl Family {
    /// The family's font closest to `weight` and `italic`, of those that
    /// stand in for the family named `primary` if it has any, else of those
    /// that stand in for every family. Of two as close, the first.
    fn font(&self, primary: Option<&str>, weight: u16, italic: bool) -> Option<&Font> {
        let stands_in = |font: &Font| font.fallback_for.as_deref().is_some_and(|name| Some(name) == primary);
        let has_stand_in = self.fonts.iter().any(stands_in);
        self.fonts
            .iter()
            .filter(|font| if has_stand_in { stands_in(font) } else { font.fallback_for.is_none() })
            .min_by_key(|font| (font.italic != italic, font.weight.abs_diff(weight)))
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct Font {
    pub(crate) source: Source,
    pub(crate) weight: u16,
    pub(crate) italic: bool,
    /// The named family that it draws the family's scripts for, and no
    /// other.
    pub(crate) fallback_for: Option<String>,
}

/// Another name for a named family, at a weight of it if it has one:
/// `sans-serif-thin` is `sans-serif` at 100.
#[derive(Debug, PartialEq)]
pub(crate) struct Alias {
    pub(crate) name: String,
    pub(crate) to: String,
    pub(crate) weight: Option<u16>,
}

/// The system's fonts as its font configuration lists them.
pub(crate) struct FontList {
    pub(crate) families: Vec<Family>,
    pub(crate) aliases: Vec<Alias>,
    /// The scripts each family's languages most likely write, in `families`
    /// order.
    family_scripts: Vec<Vec<String>>,
    /// The system's fonts with their family names: those the platform
    /// listed, else those of the families, by the names in their files, read
    /// the first time a font is looked up by family.
    fonts: Option<Vec<SystemFont>>,
    /// The characters of each font face that a lookup has read: `None` for a
    /// face that can't be read.
    coverage: HashMap<(PathBuf, u32), Option<Coverage>>,
}

impl FontList {
    /// The `families` and `aliases` of a configuration, and the system's
    /// `fonts` where the platform lists them, which a lookup by family finds.
    /// Named families come first, the first of them for a name that names
    /// none.
    pub(crate) fn new(families: Vec<Family>, aliases: Vec<Alias>, fonts: Option<Vec<SystemFont>>) -> FontList {
        let family_scripts = families.iter().map(|family| scripts_of(&family.languages)).collect();
        FontList { families, aliases, family_scripts, fonts, coverage: HashMap::default() }
    }

    /// Reads the family names of the system's fonts, ahead of the first
    /// lookup by family.
    #[cfg(target_os = "android")]
    pub(crate) fn prepare(&mut self) {
        self.fonts();
    }

    /// Resolves `query.name` or `query.family` through the configuration's
    /// aliases, returning the target family name and effective weight.
    fn resolve<'a>(&'a self, query: &Query<'a>) -> (Option<&'a str>, u16) {
        let alias = |name: &str| self.aliases.iter().find(|alias| alias.name.eq_ignore_ascii_case(name));
        let matched = query.name.and_then(alias).or_else(|| query.family.and_then(alias));
        match matched {
            Some(alias) => (Some(alias.to.as_str()), alias.weight.unwrap_or(query.weight)),
            // A configuration without `system-ui` draws it in its default
            // family, the first it names, as Chrome on Android does.
            None if query.family == Some("system-ui")
                && !self.families.iter().any(|family| family.name.as_deref() == Some("system-ui")) =>
            {
                (self.families.iter().find_map(|family| family.name.as_deref()), query.weight)
            }
            None => (query.family, query.weight),
        }
    }

    /// The fonts that belong to `family`: system fonts with that SFNT family
    /// name plus fonts listed under a configured named family of that name,
    /// style-filtered and sorted by weight closeness together.
    fn family_candidates(&mut self, family: &str, weight: u16, italic: bool) -> Vec<(String, Source)> {
        self.fonts();
        let mut pool: Vec<(String, u16, bool, Source)> = self
            .fonts
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter(|font| font.family.eq_ignore_ascii_case(family))
            .map(|font| (font.family.clone(), font.weight, font.italic, font.source.clone()))
            .collect();
        for font in self
            .families
            .iter()
            .filter(|fam| fam.name.as_deref().is_some_and(|name| name.eq_ignore_ascii_case(family)))
            .flat_map(|fam| &fam.fonts)
            .filter(|font| font.fallback_for.is_none())
        {
            let name = font.source.family_name().unwrap_or_else(|| family.to_owned());
            pool.push((name, font.weight, font.italic, font.source.clone()));
        }
        best_of_family(pool, weight, italic)
    }

    /// The fonts that belong to `query`'s family (resolved through aliases),
    /// with the effective weight to draw at.
    pub(crate) fn named(&mut self, query: &Query<'_>) -> (Vec<(String, Source)>, u16) {
        let (target, weight) = self.resolve(query);
        let target = target.map(str::to_owned);
        let candidates = target.map_or_else(Vec::new, |family| self.family_candidates(&family, weight, query.italic));
        (candidates, weight)
    }

    /// The fonts that have `query`'s character, with their family names and
    /// effective weight: the system's fonts of its family first, then the fonts
    /// that the configuration puts first for the character.
    pub(crate) fn picked(&mut self, query: &Query<'_>) -> (Vec<(String, Source)>, u16) {
        let (target, weight) = self.resolve(query);
        let target = target.map(str::to_owned);
        let mut candidates =
            target.as_deref().map_or_else(Vec::new, |family| self.family_candidates(family, weight, query.italic));
        let named = candidates.len();
        for font in ordered(&self.families, &self.family_scripts, target.as_deref(), weight, query) {
            if candidates.len() == named + MAX_PICKED_FONTS {
                break;
            }
            if candidates.iter().any(|(_, known)| *known == font.source) {
                continue;
            }
            let Source::File { path, index, .. } = &font.source;
            let coverage =
                self.coverage.entry((path.clone(), *index)).or_insert_with(|| Coverage::read(&font.source)).as_ref();
            if coverage.is_some_and(|coverage| coverage.has(query.probe)) {
                candidates.push((font.source.family_name().unwrap_or_default(), font.source.clone()));
            }
        }
        (candidates, weight)
    }

    /// The system's fonts: those the platform listed, else those of the
    /// families with the family names in their files, read the first time.
    /// Identical sources are listed once; entries with distinct platform
    /// variation axes are each kept at their configured weight.
    fn fonts(&mut self) -> &[SystemFont] {
        self.fonts.get_or_insert_with(|| {
            let mut fonts: Vec<SystemFont> = Vec::new();
            let mut family_names: HashMap<(&std::path::Path, u32), Option<String>> = HashMap::default();
            for font in self.families.iter().flat_map(|family| &family.fonts) {
                if fonts.iter().any(|known| known.source == font.source) {
                    continue;
                }
                let Source::File { path, index, .. } = &font.source;
                let family =
                    family_names.entry((path.as_path(), *index)).or_insert_with(|| font.source.family_name()).clone();
                if let Some(family) = family {
                    fonts.push(SystemFont {
                        family,
                        weight: font.weight,
                        italic: font.italic,
                        source: font.source.clone(),
                    });
                }
            }
            fonts
        })
    }
}

/// A system font, with its family name.
#[derive(Debug)]
pub(crate) struct SystemFont {
    pub(crate) family: String,
    pub(crate) weight: u16,
    pub(crate) italic: bool,
    pub(crate) source: Source,
}

/// Selects up to `MAX_FAMILY_FONTS` unique faces from `pool`, preferring
/// `italic` and closest `weight`.
fn best_of_family(mut pool: Vec<(String, u16, bool, Source)>, weight: u16, italic: bool) -> Vec<(String, Source)> {
    if pool.iter().any(|(_, _, face_italic, _)| *face_italic == italic) {
        pool.retain(|(_, _, face_italic, _)| *face_italic == italic);
    }
    pool.sort_by_key(|(_, face_weight, _, _)| face_weight.abs_diff(weight));
    let mut candidates: Vec<(String, Source)> = Vec::new();
    for (family, _, _, source) in pool {
        if candidates.len() >= MAX_FAMILY_FONTS {
            break;
        }
        if !candidates.iter().any(|(_, known)| *known == source) {
            candidates.push((family, source));
        }
    }
    candidates
}

/// The fonts of `fonts` whose family is `family`, of `query`'s style if the
/// family has it, the weight closest to `query`'s first.
#[cfg_attr(not(any(target_os = "android", test)), expect(dead_code, reason = "Android's AFontMatcher uses it"))]
pub(crate) fn of_family(fonts: &[SystemFont], family: &str, query: &Query<'_>) -> Vec<(String, Source)> {
    let pool = fonts
        .iter()
        .filter(|font| font.family.eq_ignore_ascii_case(family))
        .map(|font| (font.family.clone(), font.weight, font.italic, font.source.clone()))
        .collect();
    best_of_family(pool, query.weight, query.italic)
}

/// The fonts of `families` that draw text for `query`, best first, whatever
/// characters they have: of the family asked for, then of the first named
/// family, then of the families without a name: those for the script of
/// `query`'s character first, whose fonts shape it, then those of the text's
/// languages.
fn ordered<'a>(
    families: &'a [Family],
    family_scripts: &[Vec<String>],
    family: Option<&str>,
    weight: u16,
    query: &Query<'_>,
) -> Vec<&'a Font> {
    let named =
        |name: &str| families.iter().position(|fam| fam.name.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(name)));
    let primary = family.and_then(named).unwrap_or(0);
    let primary_name = families.get(primary).and_then(|family| family.name.as_deref());

    let mut fallbacks: Vec<(usize, &Family)> = families
        .iter()
        .enumerate()
        .filter(|(index, family)| *index != primary && (*index == 0 || family.name.is_none()))
        .collect();
    // A family for the character's script draws it with that script's
    // shaping rules, which a font that merely maps it, such as a
    // pan-Unicode sans serif listed earlier, may lack. CJK families are
    // tagged by regional script (`Hans`, `Hant`, `Jpan`, `Kore`), not
    // `Hani`, so Han ideographs follow the text's languages rather than
    // letting a generic `und-Hani` family jump ahead.
    let probe_script = unicode_script(query.probe);
    let probe_script = std::str::from_utf8(&probe_script).unwrap_or_default();
    let match_probe = !probe_script.eq_ignore_ascii_case("Hani");
    // The families that write the scripts of the text's languages, as their
    // readers expect ideographs drawn, in the order of the languages.
    let scripts: Vec<&str> = languages::ideographic(query.languages).map(|(_, script)| script).collect();
    let preference = |(index, _): &(usize, &Family)| {
        let written_in = |script: &str| {
            family_scripts.get(*index).is_some_and(|own| own.iter().any(|code| code.eq_ignore_ascii_case(script)))
        };
        let for_probe = match_probe && written_in(probe_script);
        (!for_probe, scripts.iter().position(|script| written_in(script)).unwrap_or(scripts.len()))
    };
    // A stable sort: families that rank alike stay in the configuration's
    // order.
    fallbacks.sort_by_key(preference);
    families
        .get(primary)
        .into_iter()
        .chain(fallbacks.into_iter().map(|(_, family)| family))
        .filter_map(|family| family.font(primary_name, weight, query.italic))
        .collect()
}

/// The scripts that the BCP 47 `languages` most likely write: `zh-Hant`
/// writes `Hant`, `ja` writes `Jpan`.
fn scripts_of(languages: &[String]) -> Vec<String> {
    languages
        .iter()
        .filter_map(|tag| {
            let maximized = languages::maximized(tag)?;
            Some(Subtags::of(&maximized).script?.to_owned())
        })
        .collect()
}

/// The code points that a font has glyphs for, as ranges in order.
struct Coverage(Vec<(u32, u32)>);

impl Coverage {
    /// The code points of `source`'s font, from its `cmap` table, or `None`
    /// for a font without one that can be read.
    fn read(source: &Source) -> Option<Coverage> {
        let Source::File { path, index, .. } = source;
        let tables = sfnt::read_tables(path, *index, &[*b"cmap"]).ok()?;
        let (_, data) = tables.first()?;
        let cmap = Cmap::read(RawData::new(data)).ok()?;
        let (_, _, subtable) = cmap.best_subtable()?;
        // No more than Unicode's code points, whatever a malformed table
        // claims.
        let limits = CmapIterLimits { max_char: u32::from(char::MAX), glyph_count: u32::MAX };
        let mapped = subtable.iter_with_limits(limits).filter(|(_, glyph)| *glyph != GlyphId::NOTDEF);
        Some(Coverage::of(mapped.map(|(code_point, _)| code_point).collect()))
    }

    /// The ranges of `code_points`, in any order.
    fn of(mut code_points: Vec<u32>) -> Coverage {
        code_points.sort_unstable();
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for code_point in code_points {
            match ranges.last_mut() {
                Some((_, end)) if code_point <= end.saturating_add(1) => *end = code_point,
                _ => ranges.push((code_point, code_point)),
            }
        }
        Coverage(ranges)
    }

    fn has(&self, c: char) -> bool {
        let code_point = u32::from(c);
        let after = self.0.partition_point(|(start, _)| *start <= code_point);
        after.checked_sub(1).and_then(|index| self.0.get(index)).is_some_and(|(_, end)| code_point <= *end)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    use super::{Alias, Coverage, Family, Font, FontList, SystemFont, of_family, ordered, scripts_of};
    use crate::text::system_fonts::Query;
    use crate::text::system_fonts::source::Source;
    use crate::text::weight::Variation;

    fn writes(tag: &str, script: &str) -> bool {
        scripts_of(&[tag.to_owned()]).iter().any(|own| own.eq_ignore_ascii_case(script))
    }

    fn font(file: &str, index: u32, weight: u16, italic: bool) -> Font {
        let source = Source::file(PathBuf::from("/fonts").join(file), index);
        Font { source, weight, italic, fallback_for: None }
    }

    fn variable_font(file: &str, weight: u16, axes: &[([u8; 4], f32)]) -> Font {
        let variations = axes.iter().map(|&(tag, value)| Variation::new(tag, value).unwrap()).collect();
        let source = Source::file(PathBuf::from("/fonts").join(file), 0).with_variations(variations);
        Font { source, weight, italic: false, fallback_for: None }
    }

    fn family(name: Option<&str>, languages: &[&str], fonts: Vec<Font>) -> Family {
        let languages = languages.iter().map(|tag| (*tag).to_owned()).collect();
        Family { name: name.map(str::to_owned), languages, fonts }
    }

    /// A configuration's families: `sans-serif` with four styles, `serif`,
    /// a variable font listed at two weights, two languages for one family,
    /// and a font that stands in for `serif` alone.
    pub(crate) fn sample_families() -> Vec<Family> {
        let serif_cjk = Font { fallback_for: Some("serif".to_owned()), ..font("SerifCJK.ttc", 2, 400, false) };
        vec![
            family(
                Some("sans-serif"),
                &[],
                vec![
                    font("Sans-Regular.ttf", 0, 400, false),
                    font("Sans-Italic.ttf", 0, 400, true),
                    font("Sans-Black.ttf", 0, 900, false),
                    font("Sans-Bold.ttf", 0, 700, false),
                ],
            ),
            family(Some("serif"), &[], vec![font("Serif-Regular.ttf", 0, 400, false)]),
            family(
                None,
                &["und-Khmr"],
                vec![
                    variable_font("Khmer-VF.ttf", 400, &[(*b"wdth", 100.0), (*b"wght", 90.0)]),
                    variable_font("Khmer-VF.ttf", 700, &[(*b"wdth", 100.0), (*b"wght", 151.0)]),
                ],
            ),
            family(None, &["zh-Hans"], vec![font("CJK.ttc", 2, 400, false), serif_cjk]),
            family(None, &["zh-Hant", "zh-Bopo"], vec![font("CJK.ttc", 3, 400, false)]),
            family(None, &["ja"], vec![font("CJK.ttc", 0, 400, false)]),
        ]
    }

    pub(crate) fn sample_aliases() -> Vec<Alias> {
        vec![
            Alias { name: "sans-serif-black".to_owned(), to: "sans-serif".to_owned(), weight: Some(900) },
            Alias { name: "arial".to_owned(), to: "sans-serif".to_owned(), weight: None },
        ]
    }

    fn query<'a>(family: Option<&'a str>, languages: &'a [String], weight: u16, italic: bool) -> Query<'a> {
        Query { name: None, family, probe: 'a', languages, weight, italic }
    }

    fn file_of(source: &Source) -> (&PathBuf, u32) {
        let Source::File { path, index, .. } = source;
        (path, *index)
    }

    /// The files and faces of the sample's fonts for `query`, in order.
    fn order(query: &Query<'_>) -> Vec<String> {
        let list = FontList::new(sample_families(), sample_aliases(), None);
        let (target, weight) = list.resolve(query);
        ordered(&list.families, &list.family_scripts, target, weight, query)
            .into_iter()
            .map(|font| {
                let (path, index) = file_of(&font.source);
                let file = path.strip_prefix("/fonts").unwrap().display();
                if index == 0 { file.to_string() } else { format!("{file}#{index}") }
            })
            .collect()
    }

    #[test]
    fn a_lookup_tries_the_first_named_family_then_the_unnamed_families_in_order() {
        let expected = ["Sans-Regular.ttf", "Khmer-VF.ttf", "CJK.ttc#2", "CJK.ttc#3", "CJK.ttc"];
        assert_eq!(order(&query(None, &[], 400, false)), expected);
        assert_eq!(order(&query(Some("Open Sans"), &[], 400, false)), expected);
    }

    #[test]
    fn a_named_family_comes_first_with_the_fonts_that_stand_in_for_it() {
        let expected =
            ["Serif-Regular.ttf", "Sans-Regular.ttf", "Khmer-VF.ttf", "SerifCJK.ttc#2", "CJK.ttc#3", "CJK.ttc"];
        assert_eq!(order(&query(Some("Serif"), &[], 400, false)), expected);
    }

    #[test]
    fn a_family_gives_its_font_closest_to_the_style_and_weight() {
        let first = |query: &Query<'_>| order(query).swap_remove(0);
        assert_eq!(first(&query(None, &[], 700, false)), "Sans-Bold.ttf");
        assert_eq!(first(&query(None, &[], 700, true)), "Sans-Italic.ttf");
        // Of two fonts as close, the first listed.
        assert_eq!(first(&query(None, &[], 800, false)), "Sans-Black.ttf");
        assert_eq!(first(&query(Some("arial"), &[], 700, false)), "Sans-Bold.ttf");
        assert_eq!(first(&query(Some("sans-serif-black"), &[], 400, false)), "Sans-Black.ttf");
    }

    #[test]
    fn the_families_of_the_texts_languages_come_before_the_others() {
        let languages = ["en-US".to_owned(), "ja-JP".to_owned(), "zh-TW".to_owned()];
        let expected = ["Sans-Regular.ttf", "CJK.ttc", "CJK.ttc#3", "Khmer-VF.ttf", "CJK.ttc#2"];
        assert_eq!(order(&query(None, &languages, 400, false)), expected);
    }

    #[test]
    fn the_families_for_the_characters_script_come_first() {
        let families = vec![
            family(Some("sans-serif"), &[], vec![font("Sans.ttf", 0, 400, false)]),
            family(None, &[], vec![font("NotoSans.ttf", 0, 400, false)]),
            family(None, &["und-Arab"], vec![font("Arabic.ttf", 0, 400, false)]),
            family(None, &["und-Deva"], vec![font("Devanagari.ttf", 0, 400, false)]),
        ];
        let family_scripts: Vec<Vec<String>> = families.iter().map(|family| scripts_of(&family.languages)).collect();
        let files = |probe: char| -> Vec<String> {
            let query = Query { probe, ..query(None, &[], 400, false) };
            ordered(&families, &family_scripts, None, query.weight, &query)
                .into_iter()
                .map(|font| file_of(&font.source).0.file_name().unwrap().to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(files('\u{0915}'), ["Sans.ttf", "Devanagari.ttf", "NotoSans.ttf", "Arabic.ttf"]);
        assert_eq!(files('a'), ["Sans.ttf", "NotoSans.ttf", "Arabic.ttf", "Devanagari.ttf"]);
    }

    #[test]
    fn a_generic_hani_family_does_not_outrank_the_users_cjk_language() {
        let families = vec![
            family(Some("sans-serif"), &[], vec![font("Sans.ttf", 0, 400, false)]),
            family(None, &["und-Hani"], vec![font("GenericHani.ttf", 0, 400, false)]),
            family(None, &["ja"], vec![font("Japanese.ttf", 0, 400, false)]),
        ];
        let family_scripts: Vec<Vec<String>> = families.iter().map(|family| scripts_of(&family.languages)).collect();
        let languages = ["ja-JP".to_owned()];
        let query = Query { probe: '中', ..query(None, &languages, 400, false) };
        let files: Vec<String> = ordered(&families, &family_scripts, None, query.weight, &query)
            .into_iter()
            .map(|font| file_of(&font.source).0.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, ["Sans.ttf", "Japanese.ttf", "GenericHani.ttf"]);
    }

    #[test]
    fn a_family_writes_the_script_its_languages_most_likely_have() {
        assert!(writes("zh-Hant", "Hant"));
        assert!(writes("zh-Hans", "Hans"));
        assert!(writes("ja", "Jpan"));
        assert!(writes("ko", "Kore"));
        assert!(!writes("zh-Bopo", "Hant"));
        assert!(!writes("ja-Latn", "Jpan"));
    }

    #[test]
    fn a_family_lists_its_fonts_of_the_style_asked_for_the_closest_weight_first() {
        let font = |family: &str, weight, italic, path: &str| SystemFont {
            family: family.to_owned(),
            weight,
            italic,
            source: Source::file(PathBuf::from(path), 0),
        };
        let fonts = [
            font("Noto Serif", 400, false, "regular"),
            font("Noto Serif", 700, true, "bold italic"),
            font("Roboto", 700, false, "roboto"),
            font("Noto Serif", 700, false, "bold"),
        ];
        let paths = |fonts: &[SystemFont], query: &Query<'_>| -> Vec<PathBuf> {
            of_family(fonts, "noto serif", query).into_iter().map(|(_, source)| file_of(&source).0.clone()).collect()
        };
        let query = query(Some("noto serif"), &[], 700, false);
        assert_eq!(paths(&fonts, &query), ["bold", "regular"].map(PathBuf::from));
        // Of a family without the style, any.
        let query = Query { italic: true, weight: 400, ..query };
        assert_eq!(paths(&fonts[..1], &query), ["regular"].map(PathBuf::from));
    }

    #[test]
    fn a_font_has_the_code_points_it_maps() {
        let coverage = Coverage::of(vec![0x4E00, 0x62, 0x61, 0x63, 0x41, 0x62]);
        assert_eq!(coverage.0, [(0x41, 0x41), (0x61, 0x63), (0x4E00, 0x4E00)]);
        for c in ['A', 'a', 'b', 'c', '一'] {
            assert!(coverage.has(c), "{c}");
        }
        for c in [' ', 'B', 'd', '二'] {
            assert!(!coverage.has(c), "{c}");
        }
        assert!(!Coverage::of(Vec::new()).has('a'));
    }

    /// Checks a device's font list: the fonts it gives for a few scripts
    /// have their characters, and a family it gives for Latin is found by
    /// its name. It has one for Latin if `needed`.
    #[cfg(any(target_os = "android", target_env = "ohos"))]
    pub(crate) fn device_fonts_have_their_characters(list: &mut FontList, needed: bool) {
        let japanese = ["ja".to_owned()];
        for (c, languages) in [('a', &[][..]), ('ب', &[]), ('\u{0915}', &[]), ('\u{1780}', &[]), ('中', &japanese)] {
            let (found, _) = list.picked(&Query { probe: c, ..query(None, languages, 400, false) });
            println!("{c}: {found:?}");
            for (family, source) in &found {
                assert!(crate::text::system_fonts::source::tests::has_char(source, c), "{c} in {family}");
            }
        }
        let (latin, _) = list.picked(&query(None, &[], 400, false));
        let Some((family, _)) = latin.first() else {
            assert!(!needed, "the configuration has a font for Latin");
            return;
        };
        let (of_family, _) = list.picked(&Query { probe: ' ', ..query(Some(family), &[], 700, false) });
        println!("{family}: {of_family:?}");
        assert!(of_family.first().is_some_and(|(found, _)| found == family));
    }
}
