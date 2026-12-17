//! The fonts for a character from Android's font configuration,
//! `/system/etc/fonts.xml`, on the versions without the platform's matcher
//! (before API level 29): the system's fonts of the family asked for, by the
//! family names in their files, then the fonts that the configuration puts
//! first for the character.
//!
//! The configuration lists families of the font files in `/system/fonts`.
//! A lookup asks for one with a name, such as `serif`, by that name or an
//! alias of it, and gets `sans-serif`, the first, for any other. The
//! families without a name draw the characters that this family lacks: in
//! the order listed, but for the families of the text's languages, which
//! come first. A font of theirs may stand in for one named family alone, as
//! Noto Serif CJK does for `serif`.
//!
//! The configuration is a file that any process can read, so the fonts are
//! found outside an app too.

use std::path::Path;

use mln_style::hash::HashMap;
use skrifa::GlyphId;
use skrifa::raw::tables::cmap::{Cmap, CmapIterLimits};
use skrifa::raw::{FontData as RawData, FontRead};

use super::{SystemFont, of_family};
use crate::log_target;
use crate::text::system_fonts::source::Source;
use crate::text::system_fonts::{Query, languages, sfnt};

const CONFIGURATION: &str = "/system/etc/fonts.xml";

/// Where the configuration's font files are.
const FONT_DIRECTORY: &str = "/system/fonts";

/// How many of the configuration's fonts for a character follow the fonts of
/// the family asked for, so that a lookup reads them all.
const MAX_PICKED_FONTS: usize = 4;

/// Fonts that draw the same scripts in the same design.
struct Family {
    /// The name that asks for it, such as `serif`; without one, it draws
    /// what the family asked for lacks.
    name: Option<String>,
    /// The languages it is for, as BCP 47 tags: `ja`, `zh-Hant`, `und-Arab`.
    languages: Vec<String>,
    fonts: Vec<Font>,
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

struct Font {
    source: Source,
    weight: u16,
    italic: bool,
    /// The named family that it draws the family's scripts for, and no
    /// other.
    fallback_for: Option<String>,
}

/// Another name for a named family, at a weight of it if it has one:
/// `sans-serif-thin` is `sans-serif` at 100.
struct Alias {
    name: String,
    to: String,
    weight: Option<u16>,
}

/// The system's fonts as its font configuration lists them.
pub(crate) struct FontList {
    families: Vec<Family>,
    aliases: Vec<Alias>,
    /// The fonts with the family names in their files, read the first time
    /// a font is looked up by family.
    fonts: Option<Vec<SystemFont>>,
    /// The characters of each font that a lookup has read: `None` for a font
    /// that can't be read.
    coverage: HashMap<Source, Option<Coverage>>,
}

impl FontList {
    /// The device's font configuration, or `None` where it can't be read,
    /// which logs a warning.
    pub(crate) fn load() -> Option<FontList> {
        let text = std::fs::read_to_string(CONFIGURATION)
            .inspect_err(|error| {
                tracing::warn!(target: log_target::GLYPH, path = CONFIGURATION, error = %error, "Couldn't read the system's font configuration");
            })
            .ok()?;
        Self::parse(&text, Path::new(FONT_DIRECTORY))
            .inspect_err(|error| {
                tracing::warn!(target: log_target::GLYPH, path = CONFIGURATION, error = %error, "Couldn't parse the system's font configuration");
            })
            .ok()
    }

    /// The font configuration in `text`, whose font files are in
    /// `directory`.
    fn parse(text: &str, directory: &Path) -> Result<FontList, roxmltree::Error> {
        let document = roxmltree::Document::parse(text)?;
        let mut families = Vec::new();
        let mut aliases = Vec::new();
        for node in document.root_element().children() {
            match node.tag_name().name() {
                "family" => families.push(Family {
                    name: node.attribute("name").map(str::to_ascii_lowercase),
                    languages: node
                        .attribute("lang")
                        .unwrap_or_default()
                        .split([' ', ','])
                        .filter(|tag| !tag.is_empty())
                        .map(str::to_owned)
                        .collect(),
                    fonts: node.children().filter_map(|font| parse_font(font, directory)).collect(),
                }),
                "alias" => {
                    if let (Some(name), Some(to)) = (node.attribute("name"), node.attribute("to")) {
                        aliases.push(Alias {
                            name: name.to_ascii_lowercase(),
                            to: to.to_ascii_lowercase(),
                            weight: node.attribute("weight").and_then(|weight| weight.parse().ok()),
                        });
                    }
                }
                _ => {}
            }
        }
        Ok(FontList { families, aliases, fonts: None, coverage: HashMap::default() })
    }

    /// Reads the family names of the system's fonts, ahead of the first
    /// lookup by family.
    pub(crate) fn prepare(&mut self) {
        self.fonts();
    }

    /// The fonts that have `query`'s character, with their family names: the
    /// system's fonts of its family, the style and weight closest to those
    /// asked for first, then the fonts that the configuration puts first
    /// for the character.
    pub(crate) fn candidates(&mut self, query: &Query<'_>) -> Vec<(String, Source)> {
        let mut candidates = query.family.map_or_else(Vec::new, |family| of_family(self.fonts(), family, query));
        let named = candidates.len();
        for font in ordered(&self.families, &self.aliases, query) {
            if candidates.len() == named + MAX_PICKED_FONTS {
                break;
            }
            if candidates.iter().any(|(_, known)| *known == font.source) {
                continue;
            }
            let coverage =
                self.coverage.entry(font.source.clone()).or_insert_with(|| Coverage::read(&font.source)).as_ref();
            if coverage.is_some_and(|coverage| coverage.has(query.probe)) {
                candidates.push((font.source.family_name().unwrap_or_default(), font.source.clone()));
            }
        }
        candidates
    }

    /// The system's fonts, with the family names in their files, read the
    /// first time. A font that the configuration lists at several weights,
    /// as it does a variable font, is listed once.
    fn fonts(&mut self) -> &[SystemFont] {
        self.fonts.get_or_insert_with(|| {
            let mut fonts: Vec<SystemFont> = Vec::new();
            for font in self.families.iter().flat_map(|family| &family.fonts) {
                if fonts.iter().any(|known| known.source == font.source) {
                    continue;
                }
                if let Some(family) = font.source.family_name() {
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

/// The font of a `font` element, whose text names its file: `None` for any
/// other node, or a font without a file.
fn parse_font(node: roxmltree::Node<'_, '_>, directory: &Path) -> Option<Font> {
    if !node.has_tag_name("font") {
        return None;
    }
    // The file's name comes before the elements that set a variable font's
    // axes.
    let file: String = node.children().filter(roxmltree::Node::is_text).filter_map(|text| text.text()).collect();
    let file = file.trim();
    if file.is_empty() {
        return None;
    }
    let index = node.attribute("index").and_then(|index| index.parse().ok()).unwrap_or(0);
    Some(Font {
        source: Source::File { path: directory.join(file), index },
        weight: node.attribute("weight").and_then(|weight| weight.parse().ok()).unwrap_or(400),
        italic: node.attribute("style") == Some("italic"),
        fallback_for: node.attribute("fallbackFor").map(str::to_ascii_lowercase),
    })
}

/// The fonts of `families` that draw text for `query`, best first, whatever
/// characters they have: of the family asked for, then of `sans-serif`,
/// then of the families without a name, those of the text's languages
/// first.
fn ordered<'a>(families: &'a [Family], aliases: &[Alias], query: &Query<'_>) -> Vec<&'a Font> {
    let asked = query.family.map(str::to_ascii_lowercase);
    let alias = aliases.iter().find(|alias| Some(&alias.name) == asked.as_ref());
    let name = alias.map(|alias| &alias.to).or(asked.as_ref());
    let weight = alias.and_then(|alias| alias.weight).unwrap_or(query.weight);
    let named = |name: &String| families.iter().position(|family| family.name.as_ref() == Some(name));
    let primary = name.and_then(named).unwrap_or(0);
    let primary_name = families.get(primary).and_then(|family| family.name.as_deref());

    let mut fallbacks: Vec<&Family> = families
        .iter()
        .enumerate()
        .filter(|(index, family)| *index != primary && (*index == 0 || family.name.is_none()))
        .map(|(_, family)| family)
        .collect();
    let preference = |family: &&Family| {
        let written_by = |tag: &String| family.languages.iter().any(|language| written_alike(language, tag));
        query.languages.iter().position(written_by).unwrap_or(query.languages.len())
    };
    // A stable sort: families that the languages prefer alike stay in the
    // configuration's order.
    fallbacks.sort_by_key(preference);
    families
        .get(primary)
        .into_iter()
        .chain(fallbacks)
        .filter_map(|family| family.font(primary_name, weight, query.italic))
        .collect()
}

/// Whether the BCP 47 tags `a` and `b` name one language, in one script
/// where both tell theirs: `zh-Hant` and `zh-TW`, or `ja` and `ja-JP`, but
/// not `zh-Hant` and `zh-CN`.
fn written_alike(a: &str, b: &str) -> bool {
    let ((a_language, a_script), (b_language, b_script)) = (writing(a), writing(b));
    a_language == b_language && (a_script.is_none() || b_script.is_none() || a_script == b_script)
}

/// The language of a BCP 47 tag, and the script it is written in where the
/// tag names one, both lowercase. Chinese's languages count as Chinese,
/// whose fonts they share, and its script follows the region where the tag
/// names none: traditional in Taiwan, Hong Kong and Macau, else simplified.
fn writing(tag: &str) -> (String, Option<String>) {
    let tag = tag.replace('_', "-").to_ascii_lowercase();
    let mut subtags = tag.split('-');
    let language = subtags.next().unwrap_or_default();
    let rest: Vec<&str> = subtags.collect();
    let script = rest.iter().find(|subtag| subtag.len() == 4 && subtag.chars().all(|c| c.is_ascii_alphabetic()));
    let script = script.map(|script| (*script).to_owned());
    if !languages::is_chinese(language) {
        return (language.to_owned(), script);
    }
    let traditional = rest.iter().any(|subtag| matches!(*subtag, "tw" | "hk" | "mo"));
    ("zh".to_owned(), script.or_else(|| Some(if traditional { "hant" } else { "hans" }.to_owned())))
}

/// The code points that a font has glyphs for, as ranges in order.
struct Coverage(Vec<(u32, u32)>);

impl Coverage {
    /// The code points of `source`'s font, from its `cmap` table, or `None`
    /// for a font without one that can be read.
    fn read(source: &Source) -> Option<Coverage> {
        let Source::File { path, index } = source;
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
mod tests {
    use std::path::Path;

    use super::{Coverage, FontList, ordered, written_alike};
    use crate::text::system_fonts::Query;
    use crate::text::system_fonts::source::Source;

    /// A font configuration as Android 9 writes it, with a font file's name
    /// ahead of its axes, and two languages for one family.
    const CONFIGURATION: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<!-- A comment. -->
<familyset version="23">
    <family name="sans-serif">
        <font weight="400" style="normal">Sans-Regular.ttf</font>
        <font weight="400" style="italic">Sans-Italic.ttf</font>
        <font weight="900" style="normal">Sans-Black.ttf</font>
        <font weight="700" style="normal">Sans-Bold.ttf</font>
    </family>
    <alias name="sans-serif-black" to="sans-serif" weight="900" />
    <alias name="arial" to="sans-serif" />
    <family name="serif">
        <font weight="400" style="normal">Serif-Regular.ttf</font>
    </family>
    <family lang="und-Khmr" variant="elegant">
        <font weight="400" style="normal">Khmer-VF.ttf
            <axis tag="wdth" stylevalue="100.0" />
            <axis tag="wght" stylevalue="90.0" />
        </font>
        <font weight="700" style="normal">Khmer-VF.ttf
            <axis tag="wdth" stylevalue="100.0" />
            <axis tag="wght" stylevalue="151.0" />
        </font>
    </family>
    <family lang="zh-Hans">
        <font weight="400" style="normal" index="2">CJK.ttc</font>
        <font weight="400" style="normal" index="2" fallbackFor="serif">SerifCJK.ttc</font>
    </family>
    <family lang="zh-Hant zh-Bopo">
        <font weight="400" style="normal" index="3">CJK.ttc</font>
    </family>
    <family lang="ja">
        <font weight="400" style="normal" index="0">CJK.ttc</font>
    </family>
</familyset>"#;

    fn list() -> FontList {
        FontList::parse(CONFIGURATION, Path::new("/fonts")).unwrap()
    }

    fn query<'a>(family: Option<&'a str>, languages: &'a [String], weight: u16, italic: bool) -> Query<'a> {
        Query { name: None, family, probe: 'a', languages, weight, italic }
    }

    /// The files and faces of the fonts for `query`, in order.
    fn order(list: &FontList, query: &Query<'_>) -> Vec<String> {
        ordered(&list.families, &list.aliases, query)
            .into_iter()
            .map(|font| {
                let Source::File { path, index } = &font.source;
                let file = path.strip_prefix("/fonts").unwrap().display();
                if *index == 0 { file.to_string() } else { format!("{file}#{index}") }
            })
            .collect()
    }

    #[test]
    fn a_lookup_tries_sans_serif_then_the_unnamed_families_in_order() {
        let list = list();
        let expected = ["Sans-Regular.ttf", "Khmer-VF.ttf", "CJK.ttc#2", "CJK.ttc#3", "CJK.ttc"];
        assert_eq!(order(&list, &query(None, &[], 400, false)), expected);
        assert_eq!(order(&list, &query(Some("Open Sans"), &[], 400, false)), expected);
    }

    #[test]
    fn a_named_family_comes_first_with_the_fonts_that_stand_in_for_it() {
        let expected =
            ["Serif-Regular.ttf", "Sans-Regular.ttf", "Khmer-VF.ttf", "SerifCJK.ttc#2", "CJK.ttc#3", "CJK.ttc"];
        assert_eq!(order(&list(), &query(Some("Serif"), &[], 400, false)), expected);
    }

    #[test]
    fn a_family_gives_its_font_closest_to_the_style_and_weight() {
        let list = list();
        let first = |query: &Query<'_>| order(&list, query).swap_remove(0);
        assert_eq!(first(&query(None, &[], 700, false)), "Sans-Bold.ttf");
        assert_eq!(first(&query(None, &[], 700, true)), "Sans-Italic.ttf");
        // Of two fonts as close, the first listed.
        assert_eq!(first(&query(None, &[], 800, false)), "Sans-Black.ttf");
        assert_eq!(first(&query(Some("arial"), &[], 700, false)), "Sans-Bold.ttf");
        assert_eq!(first(&query(Some("sans-serif-black"), &[], 400, false)), "Sans-Black.ttf");
    }

    #[test]
    fn the_families_of_the_texts_languages_come_before_the_others() {
        let languages = ["ja-JP".to_owned(), "zh-TW".to_owned()];
        let expected = ["Sans-Regular.ttf", "CJK.ttc", "CJK.ttc#3", "Khmer-VF.ttf", "CJK.ttc#2"];
        assert_eq!(order(&list(), &query(None, &languages, 400, false)), expected);
    }

    #[test]
    fn chinese_matches_by_the_script_its_tag_or_region_tells() {
        assert!(written_alike("zh-Hant", "zh-TW"));
        assert!(written_alike("zh-Hant", "yue-Hant-HK"));
        assert!(written_alike("zh-Hans", "zh"));
        assert!(written_alike("zh-Hans", "zh_CN"));
        assert!(!written_alike("zh-Hans", "zh-HK"));
        assert!(!written_alike("zh-Hant", "zh-Hans-HK"));
        assert!(written_alike("ja", "ja-JP"));
        assert!(!written_alike("ja", "ko"));
        assert!(!written_alike("und-Arab", "ar"));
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

    /// The fonts of the device's own configuration, which the versions
    /// before API level 29 find their fonts in, and the later ones still
    /// have: each font found for a character has it, and the family of
    /// Latin's font is found by its name.
    #[test]
    fn the_devices_configuration_gives_fonts_that_have_the_character() {
        let needed = super::super::tests::api_level() < 29;
        let Some(mut list) = FontList::load() else {
            assert!(!needed, "Android has the configuration before API level 29");
            return;
        };
        let japanese = ["ja".to_owned()];
        for (c, languages) in [('a', &[][..]), ('ب', &[]), ('\u{0915}', &[]), ('\u{1780}', &[]), ('中', &japanese)] {
            let found = list.candidates(&Query { probe: c, ..query(None, languages, 400, false) });
            println!("{c}: {found:?}");
            for (family, source) in &found {
                assert!(source.drawn_weight(c, 400).is_some(), "{c} in {family}");
            }
        }
        let latin = list.candidates(&query(None, &[], 400, false));
        let Some((family, _)) = latin.first() else {
            assert!(!needed, "the configuration has a font for Latin");
            return;
        };
        let of_family = list.candidates(&Query { probe: ' ', ..query(Some(family), &[], 700, false) });
        println!("{family}: {of_family:?}");
        assert!(of_family.first().is_some_and(|(found, _)| found == family));
    }
}
