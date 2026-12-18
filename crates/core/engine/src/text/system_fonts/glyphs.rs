//! The system's font for each cluster of a label, a character and the marks
//! and joiners after it, which shapes it or draws its glyph.
//!
//! The font of a cluster, for a label in a font stack, is the first font the
//! stack names that the system has and that draws the whole cluster, else
//! the font the system picks for it at the weight and style of the stack's
//! first name, else the font of its first character alone. Each name is
//! looked up once, and a font the system picked for one character of a class
//! (`class`) serves the others of the class it has, so that a map's labels
//! look up a few fonts, not one for every character.

use std::sync::Arc;

use mln_style::hash::{HashMap, HashSet};
use mln_style::i18n;

use crate::text::FontFile;
use crate::text::font_name::{self, FontName};
use crate::text::font_stack::FontStack;
use crate::text::glyph::FontFace;
use crate::text::local_fonts::FontChooser;
use crate::text::system_fonts::source::{self, Source};
use crate::text::system_fonts::{Finder, Query, system};

/// The system's fonts as a [`FontChooser`] (see the module docs). Every
/// chooser shares the fonts the process has found.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemFonts;

impl FontChooser for SystemFonts {
    fn choose(&self, font_stack: &FontStack, cluster: &[char]) -> Option<FontFace> {
        let mut fonts = system().fonts.as_ref()?.lock();
        Some(font_for(&mut fonts, font_stack, cluster)?.face.clone())
    }
}

/// A font the system has, at the weight it was found for.
pub(crate) struct SystemFont {
    file: FontFile,
    face: FontFace,
}

impl SystemFont {
    fn draws(&self, cluster: &[char]) -> bool {
        cluster.iter().all(|&c| self.file.has_char(c))
    }
}

/// The platform's font matcher, and the fonts found with it so far.
pub(crate) struct Fonts {
    pub(crate) finder: Finder,
    files: source::Files,
    /// The font of each font name, if the system has it.
    named: HashMap<String, Option<Arc<SystemFont>>>,
    /// The fonts the system picked for each font stack and class of
    /// characters, in the order found.
    picked: HashMap<(FontStack, u32), Vec<Arc<SystemFont>>>,
    /// The clusters that no font draws whole, for each font stack.
    missing: HashSet<(FontStack, Vec<char>)>,
}

impl Fonts {
    /// No fonts found yet with `finder`.
    pub(crate) fn new(finder: Finder) -> Self {
        Fonts {
            finder,
            files: source::Files::default(),
            named: HashMap::default(),
            picked: HashMap::default(),
            missing: HashSet::default(),
        }
    }
}

/// The font that draws `cluster` for a label in `font_stack` (see the module
/// docs).
fn font_for(fonts: &mut Fonts, font_stack: &FontStack, cluster: &[char]) -> Option<Arc<SystemFont>> {
    let &c = cluster.first()?;
    let names = names(font_stack);
    let mut named = Vec::with_capacity(names.len());
    for (name, parsed) in &names {
        let font = fonts.named.entry((*name).to_owned()).or_insert_with(|| {
            let (_, weight) = resolved_name(&fonts.finder, name, parsed);
            let candidates = named_fonts(&mut fonts.finder, name, parsed);
            first_drawing(&mut fonts.files, candidates, &[' '], weight)
        });
        named.push(font.clone());
    }
    let key = (font_stack.clone(), class(c));
    let picked = fonts.picked.get(&key).map_or(&[][..], Vec::as_slice);
    if let Some(font) = first_with(&named, picked, |font| font.draws(cluster)) {
        return Some(Arc::clone(font));
    }
    let missing = (font_stack.clone(), cluster.to_vec());
    #[expect(clippy::set_contains_or_insert, reason = "a cluster is missing only once no font draws it")]
    if !fonts.missing.contains(&missing) {
        let first_name = names.first().map_or("", |(name, _)| *name);
        let first = names.first().map_or(FontName { family: "", weight: 400, italic: false }, |(_, parsed)| *parsed);
        let (_, weight) = resolved_name(&fonts.finder, first_name, &first);
        let languages: &[String] = if class(c) == u32::MAX { &system().preferred } else { &[] };
        let candidates = picked_fonts_for(&mut fonts.finder, first_name, &first, c, languages);
        if let Some(font) = first_drawing(&mut fonts.files, candidates, cluster, weight) {
            fonts.picked.entry(key).or_default().push(Arc::clone(&font));
            return Some(font);
        }
        fonts.missing.insert(missing);
    }
    // A mark that no font draws with its character goes with the
    // character's font, which draws what it can.
    if cluster.len() > 1 { font_for(fonts, font_stack, &[c]) } else { None }
}

/// The first font that has a character, as `has` says: of the stack's
/// `named` fonts in order, else of the fonts the system `picked`.
fn first_with<'a, F>(named: &'a [Option<F>], picked: &'a [F], has: impl Fn(&F) -> bool) -> Option<&'a F> {
    named.iter().flatten().chain(picked).find(|font| has(font))
}

/// The first of `candidates` that the map can draw `cluster` from, as a face
/// at `weight`.
fn first_drawing(
    files: &mut source::Files,
    candidates: Vec<(String, Source)>,
    cluster: &[char],
    weight: u16,
) -> Option<Arc<SystemFont>> {
    candidates.into_iter().find_map(|(_, source)| {
        let data = files.data(&source)?;
        let file = FontFile::new(data.clone())?;
        let face = FontFace::device(&source.url(), weight, data);
        let font = SystemFont { file, face };
        font.draws(cluster).then(|| Arc::new(font))
    })
}

/// The names of `font_stack` that name a font, with their parts.
fn names(font_stack: &FontStack) -> Vec<(&str, FontName<'_>)> {
    font_stack
        .iter()
        .filter(|name| !name.trim().is_empty())
        .map(|name| (name.as_str(), font_name::parse(name)))
        .collect()
}

/// The class of `c` whose fonts are found together: CJK ideographs, kana
/// and hangul (`i18n::allows_fixed_width_glyph_generation`), which a font
/// for the user's languages draws together; else the 256 code points
/// around it.
fn class(c: char) -> u32 {
    let ideograph = i18n::allows_fixed_width_glyph_generation(c);
    if ideograph { u32::MAX } else { u32::from(c) >> 8 }
}

/// Resolves `name` (or its parsed family) through the finder's alias table,
/// returning the target family name and effective weight.
fn resolved_name<'a>(finder: &'a Finder, name: &str, parsed: &'a FontName<'a>) -> (&'a str, u16) {
    if let Some((to, weight)) = finder.resolve_alias(name).or_else(|| finder.resolve_alias(parsed.family)) {
        return (to, weight.unwrap_or(parsed.weight));
    }
    (parsed.family, parsed.weight)
}

/// The fonts of the family that `name` names, if the system has it, the
/// weight closest to the name's first, with their family name.
pub(crate) fn named_fonts(finder: &mut Finder, name: &str, parsed: &FontName<'_>) -> Vec<(String, Source)> {
    let (target_family, weight) = {
        let (target, weight) = resolved_name(finder, name, parsed);
        (target.to_owned(), weight)
    };
    // Every font has a space, so the lookup finds the family whatever it
    // draws.
    let query = Query {
        name: Some(name),
        family: Some(&target_family),
        probe: ' ',
        languages: &[],
        weight,
        italic: parsed.italic,
    };
    let candidates = drawn(finder.named_candidates(&query), ' ', weight);
    nearest(candidates, weight)
}

/// The fonts the platform picks for `c` in the family, weight and style of
/// `first`, the font stack's first name, preserving the platform's family
/// priority while preferring faces closest to the requested weight within each
/// family.
#[cfg(test)]
pub(crate) fn picked_fonts(finder: &mut Finder, first: &FontName<'_>, c: char) -> Vec<(String, Source)> {
    let languages: &[String] = if class(c) == u32::MAX { &system().preferred } else { &[] };
    picked_fonts_for(finder, first.family, first, c, languages)
}

fn picked_fonts_for(
    finder: &mut Finder,
    name: &str,
    first: &FontName<'_>,
    c: char,
    languages: &[String],
) -> Vec<(String, Source)> {
    let (target_family, weight) = {
        let (target, weight) = resolved_name(finder, name, first);
        (target.to_owned(), weight)
    };
    let query = Query {
        name: None,
        family: Some(target_family.as_str()).filter(|family| !family.is_empty()),
        probe: c,
        languages,
        weight,
        italic: first.italic,
    };
    nearest_within_family(drawn(finder.candidates(&query), c, weight), weight)
}

/// How many of a lookup's candidates to read.
pub(crate) const MAX_CANDIDATES: usize = 16;

/// The first of `candidates` that have `c`, with the weight they draw at
/// when asked for `weight`.
fn drawn(candidates: Vec<(String, Source)>, c: char, weight: u16) -> Vec<(String, Source, u16)> {
    candidates
        .into_iter()
        .take(MAX_CANDIDATES)
        .filter_map(|(family, source)| {
            let drawn = source.drawn_weight(c, weight)?;
            Some((family, source, drawn))
        })
        .collect()
}

/// `candidates`, those that draw closest to `weight` first, otherwise in
/// order.
fn nearest(mut candidates: Vec<(String, Source, u16)>, weight: u16) -> Vec<(String, Source)> {
    candidates.sort_by_key(|(_, _, drawn)| drawn.abs_diff(weight));
    candidates.into_iter().map(|(family, source, _)| (family, source)).collect()
}

/// `candidates`, preserving the platform's family priority order while
/// preferring faces closest to `weight` within each family.
fn nearest_within_family(candidates: Vec<(String, Source, u16)>, weight: u16) -> Vec<(String, Source)> {
    let mut seen: Vec<(String, usize)> = Vec::new();
    let mut ranked: Vec<(usize, String, Source, u16)> = candidates
        .into_iter()
        .enumerate()
        .map(|(index, (family, source, drawn))| {
            let rank = if family.is_empty() {
                index
            } else if let Some(&(_, first)) = seen.iter().find(|(known, _)| known.eq_ignore_ascii_case(&family)) {
                first
            } else {
                seen.push((family.clone(), index));
                index
            };
            (rank, family, source, drawn)
        })
        .collect();
    ranked.sort_by_key(|(rank, _, _, drawn)| (*rank, drawn.abs_diff(weight)));
    ranked.into_iter().map(|(_, family, source, _)| (family, source)).collect()
}

#[cfg(test)]
mod tests {
    // Which fonts the system has depends on the machine, so the tests check
    // the fonts it finds, and pass with none; `--nocapture` lists them.

    use std::num::NonZeroU16;
    use std::path::PathBuf;

    use super::{SystemFonts, class, first_with, named_fonts, nearest_within_family, picked_fonts};
    #[cfg(not(target_vendor = "apple"))]
    use super::{picked_fonts_for, resolved_name};
    use crate::text::glyph::{Glyph, GlyphFont};
    use crate::text::local_fonts::FontChooser;
    #[cfg(not(target_vendor = "apple"))]
    use crate::text::system_fonts::font_list::{Alias, Family, Font, FontList, SystemFont};
    #[cfg(not(target_vendor = "apple"))]
    use crate::text::system_fonts::sfnt;
    use crate::text::system_fonts::source::Source;
    use crate::text::system_fonts::{Finder, system};
    use crate::text::{Shaper, font_name};

    fn stack(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    /// What `f` finds with the platform's font matcher: `None` without one.
    fn with_finder<R>(f: impl FnOnce(&mut Finder) -> R) -> Option<R> {
        Some(f(&mut system().fonts.as_ref()?.lock().finder))
    }

    /// The glyph that the face chosen for `c` in `font_stack` maps it to.
    fn chosen_glyph(font_stack: &[&str], c: char) -> Option<Glyph> {
        let face = SystemFonts.choose(&stack(font_stack), &[c])?;
        let data = face.data.expect("a device face holds its file");
        let shaper = Shaper::at_weight(GlyphFont::face(NonZeroU16::MIN), data, f32::from(face.weight));
        let id = shaper.glyph_of(c).unwrap_or_else(|| panic!("no glyph for {c} in {}", face.url));
        Some(shaper.rasterize_glyph(id))
    }

    #[test]
    fn a_picked_font_has_the_character() {
        for c in ['a', 'ä', 'Ж', 'α', 'א', 'ب', '中', 'あ', '한', 'ሀ'] {
            for name in ["", "Open Sans Regular", "Noto Sans Bold"] {
                let found = with_finder(|finder| picked_fonts(finder, &font_name::parse(name), c).into_iter().next());
                let found = found.flatten();
                println!("{c} for {name:?}: {found:?}");
                if let Some((_, source)) = found {
                    assert!(source.drawn_weight(c, 400).is_some(), "{c} for {name:?}");
                }
            }
        }
    }

    #[test]
    fn a_name_gets_its_family_if_the_system_has_it() {
        with_finder(|finder| {
            // The family the platform picks for 'a' is one the system has.
            let Some((family, _)) = picked_fonts(finder, &font_name::parse(""), 'a').into_iter().next() else {
                return;
            };
            let name = format!("{family} Bold");
            let found = named_fonts(finder, &name, &font_name::parse(&name));
            println!("{name}: {:?}", found.first());
            assert_ne!(found.len(), 0);
            assert!(found.iter().all(|(found, _)| found.eq_ignore_ascii_case(&family)));
            let missing = "No Such Font Regular";
            assert_eq!(named_fonts(finder, missing, &font_name::parse(missing)).len(), 0);
        });
    }

    // A font the system picked, or a later name's, draws only what the
    // stack's earlier fonts lack, whatever was drawn before.
    #[test]
    fn the_stacks_fonts_come_first_in_order() {
        let ascii = Some("ab");
        let broad = Some("abé");
        let picked = ["abéz"];
        let has = |c: char| move |font: &&str| font.contains(c);
        assert_eq!(first_with(&[ascii, broad], &picked, has('a')), Some(&"ab"));
        assert_eq!(first_with(&[ascii, broad], &picked, has('é')), Some(&"abé"));
        assert_eq!(first_with(&[None, broad], &picked, has('a')), Some(&"abé"));
        assert_eq!(first_with(&[ascii, broad], &picked, has('z')), Some(&"abéz"));
        assert_eq!(first_with(&[ascii, broad], &picked, has('q')), None);
    }

    #[test]
    fn a_chosen_face_draws_its_character() {
        for c in ['a', '中', '한'] {
            let glyph = chosen_glyph(&["Open Sans Regular"], c);
            println!("{c}: {:?}", glyph.as_ref().map(|glyph| glyph.metrics));
            if let Some(glyph) = glyph {
                assert!(glyph.metrics.advance > 0);
                assert!(glyph.bitmap.data.iter().any(|&alpha| alpha > 0));
            }
        }
    }

    // A variable font draws at each name's weight, a static family from its
    // file of that weight.
    #[test]
    fn a_bold_name_draws_bolder_where_the_system_has_a_bolder_font() {
        for c in ['a', 'Ж', 'α', 'א', 'ب'] {
            let picked = with_finder(|finder| picked_fonts(finder, &font_name::parse(""), c).into_iter().next());
            let Some((family, _)) = picked.flatten() else { continue };
            let ink = |name: &str| {
                let glyph = chosen_glyph(&[name], c)?;
                Some(glyph.bitmap.data.iter().map(|&alpha| u64::from(alpha)).sum::<u64>())
            };
            let drawn = |name: &str| {
                let found = with_finder(|finder| named_fonts(finder, name, &font_name::parse(name)).into_iter().next());
                let (_, source) = found.flatten()?;
                Some((source.drawn_weight(c, font_name::parse(name).weight)?, source))
            };
            let (regular, bold) = (format!("{family} Regular"), format!("{family} Bold"));
            let (Some((regular_weight, _)), Some((bold_weight, source))) = (drawn(&regular), drawn(&bold)) else {
                continue;
            };
            println!("{c}: {regular_weight} {:?}, {bold_weight} {:?} from {source:?}", ink(&regular), ink(&bold));
            if bold_weight > regular_weight {
                assert!(ink(&bold) > ink(&regular), "{c} in {family}");
            }
        }
    }

    /// Minimal sfnt mapping each sorted BMP code point in `chars`, with `name`
    /// ID 1 set to `family`, an `OS/2` weight, and an optional `fvar` `wght`
    /// axis.
    #[cfg(not(target_vendor = "apple"))]
    fn synthetic_font(chars: &[u16], family: &str, weight: u16, variable: Option<(u16, u16)>) -> Vec<u8> {
        let mut cmap = Vec::new();
        for word in [0u16, 1, 3, 1] {
            cmap.extend_from_slice(&word.to_be_bytes());
        }
        cmap.extend_from_slice(&12u32.to_be_bytes());
        let seg_count = u16::try_from(chars.len() + 1).unwrap();
        let seg_count_x2 = seg_count * 2;
        let subtable_len = 16 + 8 * seg_count;
        for word in [4u16, subtable_len, 0, seg_count_x2, 2, 0, seg_count_x2 - 2] {
            cmap.extend_from_slice(&word.to_be_bytes());
        }
        for &c in chars {
            cmap.extend_from_slice(&c.to_be_bytes());
        }
        cmap.extend_from_slice(&0xFFFFu16.to_be_bytes());
        cmap.extend_from_slice(&0u16.to_be_bytes());
        for &c in chars {
            cmap.extend_from_slice(&c.to_be_bytes());
        }
        cmap.extend_from_slice(&0xFFFFu16.to_be_bytes());
        for (index, &c) in chars.iter().enumerate() {
            let glyph = u16::try_from(index + 1).unwrap();
            cmap.extend_from_slice(&glyph.wrapping_sub(c).to_be_bytes());
        }
        cmap.extend_from_slice(&1u16.to_be_bytes());
        for _ in 0..seg_count {
            cmap.extend_from_slice(&0u16.to_be_bytes());
        }

        let mut os2 = vec![0; 78];
        os2[4..6].copy_from_slice(&weight.to_be_bytes());

        let mut strings = Vec::new();
        for unit in family.encode_utf16() {
            strings.extend_from_slice(&unit.to_be_bytes());
        }
        let mut name = Vec::new();
        for word in [0u16, 1, 18, 3, 1, 0x0409, 1, u16::try_from(strings.len()).unwrap(), 0] {
            name.extend_from_slice(&word.to_be_bytes());
        }
        name.extend_from_slice(&strings);

        let mut tables = vec![(*b"cmap", cmap), (*b"OS/2", os2), (*b"name", name)];
        if let Some((min, max)) = variable {
            let mut fvar = Vec::new();
            for word in [1u16, 0, 16, 2, 1, 20, 0, 8] {
                fvar.extend_from_slice(&word.to_be_bytes());
            }
            fvar.extend_from_slice(b"wght");
            for value in [min, weight, max] {
                fvar.extend_from_slice(&(u32::from(value) << 16).to_be_bytes());
            }
            fvar.extend_from_slice(&[0; 4]);
            tables.push((*b"fvar", fvar));
        }
        sfnt::build(tables)
    }

    fn source_file_name(source: &Source) -> String {
        match source {
            Source::File { path, .. } => path.file_name().unwrap().to_string_lossy().into_owned(),
            #[cfg(target_vendor = "apple")]
            Source::CoreText(_) => unreachable!("synthetic test fonts use Source::File"),
        }
    }

    #[test]
    fn nearest_within_family_preserves_family_priority_over_weight() {
        let candidate = |family: &str, file: &str, weight: u16| {
            (family.to_owned(), Source::File { path: PathBuf::from(file), index: 0 }, weight)
        };
        let grouped = nearest_within_family(
            vec![
                candidate("Noto Sans Devanagari", "Deva-Regular.ttf", 400),
                candidate("Noto Sans Devanagari", "Deva-Medium.ttf", 500),
                candidate("Noto Sans", "PanUnicode-Bold.ttf", 700),
            ],
            700,
        );
        let grouped_files: Vec<String> = grouped.iter().map(|(_, s)| source_file_name(s)).collect();
        assert_eq!(grouped_files, ["Deva-Medium.ttf", "Deva-Regular.ttf", "PanUnicode-Bold.ttf"]);
    }

    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn picked_fonts_preserve_font_list_priority_over_weight() {
        let dir = tempfile::tempdir().unwrap();
        let write = |file: &str, chars: &[u16], family: &str, weight: u16| -> Source {
            let path = dir.path().join(file);
            std::fs::write(&path, synthetic_font(chars, family, weight, None)).unwrap();
            Source::File { path, index: 0 }
        };
        let sans = write("Sans.ttf", &[0x20, u16::from(b'a')], "HarmonyOS Sans", 400);
        let pan_bold = write("PanUnicode-Bold.ttf", &[0x20, 0x0915, 0x4E2D], "Noto Sans", 700);
        let deva_regular = write("Deva-Regular.ttf", &[0x20, 0x0915], "Noto Sans Devanagari", 400);
        let deva_medium = write("Deva-Medium.ttf", &[0x20, 0x0915], "Noto Sans Devanagari", 500);
        let cjk_sc_bold = write("CJK-SC-Bold.ttf", &[0x20, 0x4E2D], "Noto Sans CJK SC", 700);
        let cjk_jp_regular = write("CJK-JP-Regular.ttf", &[0x20, 0x4E2D], "Noto Sans CJK JP", 400);

        let list = FontList::new(
            vec![
                Family {
                    name: Some("harmonyos sans".to_owned()),
                    languages: Vec::new(),
                    fonts: vec![Font { source: sans, weight: 400, italic: false, fallback_for: None }],
                },
                Family {
                    name: None,
                    languages: Vec::new(),
                    fonts: vec![Font { source: pan_bold, weight: 700, italic: false, fallback_for: None }],
                },
                Family {
                    name: None,
                    languages: vec!["und-Deva".to_owned()],
                    fonts: vec![
                        Font { source: deva_regular, weight: 400, italic: false, fallback_for: None },
                        Font { source: deva_medium, weight: 500, italic: false, fallback_for: None },
                    ],
                },
                Family {
                    name: None,
                    languages: vec!["zh-Hans".to_owned()],
                    fonts: vec![Font { source: cjk_sc_bold, weight: 700, italic: false, fallback_for: None }],
                },
                Family {
                    name: None,
                    languages: vec!["ja".to_owned()],
                    fonts: vec![Font { source: cjk_jp_regular, weight: 400, italic: false, fallback_for: None }],
                },
            ],
            Vec::new(),
            None,
        );
        let mut finder = Finder::from_font_list(list);
        let bold = font_name::parse("Open Sans Bold");

        // Script-matched Devanagari (weight 500) must still beat a closer-weight
        // pan-Unicode face (weight 700) when asking for bold.
        let deva = picked_fonts(&mut finder, &bold, '\u{0915}');
        let deva_files: Vec<String> = deva.iter().map(|(_, s)| source_file_name(s)).collect();
        assert_eq!(deva_files, ["Deva-Medium.ttf", "PanUnicode-Bold.ttf"]);

        // Preferred Japanese Han face (weight 400) must beat a closer-weight
        // Simplified Chinese face (weight 700) when asking for bold.
        let cjk = picked_fonts_for(&mut finder, "Open Sans Bold", &bold, '中', &["ja".to_owned()]);
        let cjk_files: Vec<String> = cjk.iter().map(|(_, s)| source_file_name(s)).collect();
        assert_eq!(cjk_files, ["CJK-JP-Regular.ttf", "PanUnicode-Bold.ttf", "CJK-SC-Bold.ttf"]);
    }

    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn aliases_resolve_in_named_fonts_and_keep_fixed_weight() {
        let dir = tempfile::tempdir().unwrap();
        let write = |file: &str, family: &str, weight: u16, variable: Option<(u16, u16)>| -> Source {
            let path = dir.path().join(file);
            std::fs::write(&path, synthetic_font(&[0x20, u16::from(b'a')], family, weight, variable)).unwrap();
            Source::File { path, index: 0 }
        };
        let serif_source = write("NotoSerif.ttf", "Noto Serif", 400, None);
        let serif_bold = write("NotoSerif-Bold.ttf", "Noto Serif", 700, None);
        let serif_italic = write("NotoSerif-Italic.ttf", "Noto Serif", 400, None);
        let sans_regular = write("Sans-Regular.ttf", "HarmonyOS Sans", 400, None);
        let sans_black = write("Sans-Black.ttf", "HarmonyOS Sans", 900, None);
        let sans_vf = write("Sans-VF.ttf", "Display Sans", 400, Some((100, 900)));
        let roboto_regular = write("Roboto-Regular.ttf", "Roboto", 400, None);
        let roboto_black = write("Roboto-Black.ttf", "Roboto", 900, None);

        let list = FontList::new(
            vec![
                Family {
                    name: Some("harmonyos sans".to_owned()),
                    languages: Vec::new(),
                    fonts: vec![
                        Font { source: sans_regular.clone(), weight: 400, italic: false, fallback_for: None },
                        Font { source: sans_black.clone(), weight: 900, italic: false, fallback_for: None },
                    ],
                },
                Family {
                    name: Some("noto serif".to_owned()),
                    languages: Vec::new(),
                    fonts: vec![
                        Font { source: serif_source.clone(), weight: 400, italic: false, fallback_for: None },
                        Font { source: serif_bold, weight: 700, italic: false, fallback_for: None },
                    ],
                },
                Family {
                    name: Some("display sans".to_owned()),
                    languages: Vec::new(),
                    fonts: vec![Font { source: sans_vf.clone(), weight: 400, italic: false, fallback_for: None }],
                },
                // Android 9-style generic family: config key `sans-serif` differs
                // from its faces' SFNT family name `Roboto`.
                Family {
                    name: Some("sans-serif".to_owned()),
                    languages: Vec::new(),
                    fonts: vec![
                        Font { source: roboto_regular.clone(), weight: 400, italic: false, fallback_for: None },
                        Font { source: roboto_black.clone(), weight: 900, italic: false, fallback_for: None },
                    ],
                },
            ],
            vec![
                Alias { name: "serif".to_owned(), to: "noto serif".to_owned(), weight: None },
                Alias { name: "harmonyos-sans-bold".to_owned(), to: "harmonyos sans".to_owned(), weight: Some(900) },
                Alias { name: "display-accent".to_owned(), to: "display sans".to_owned(), weight: Some(900) },
                Alias { name: "arial".to_owned(), to: "sans-serif".to_owned(), weight: None },
                Alias { name: "sans-serif-black".to_owned(), to: "sans-serif".to_owned(), weight: Some(900) },
            ],
            Some(vec![
                SystemFont { family: "HarmonyOS Sans".to_owned(), weight: 400, italic: false, source: sans_regular },
                SystemFont {
                    family: "HarmonyOS Sans".to_owned(),
                    weight: 900,
                    italic: false,
                    source: sans_black.clone(),
                },
                SystemFont { family: "Noto Serif".to_owned(), weight: 400, italic: false, source: serif_source },
                SystemFont { family: "Noto Serif".to_owned(), weight: 400, italic: true, source: serif_italic.clone() },
                SystemFont { family: "Display Sans".to_owned(), weight: 400, italic: false, source: sans_vf.clone() },
                SystemFont { family: "Roboto".to_owned(), weight: 400, italic: false, source: roboto_regular.clone() },
                SystemFont { family: "Roboto".to_owned(), weight: 900, italic: false, source: roboto_black.clone() },
            ]),
        );
        let mut finder = Finder::from_font_list(list);

        let serif = font_name::parse("serif");
        let found = named_fonts(&mut finder, "serif", &serif);
        assert_eq!(found.first().map(|(family, _)| family.as_str()), Some("Noto Serif"));

        // Style preference applies across both SFNT system fonts and configured
        // family faces before weight ranking: a bold italic request must pick
        // the SFNT italic face at 400 over a configured upright face at 700.
        let serif_bold_italic = font_name::parse("Noto Serif Bold Italic");
        let found = named_fonts(&mut finder, "Noto Serif Bold Italic", &serif_bold_italic);
        assert_eq!(found.first().map(|(_, s)| s), Some(&serif_italic));

        let bold_alias = font_name::parse("HarmonyOS-Sans-Bold");
        assert_eq!(resolved_name(&finder, "HarmonyOS-Sans-Bold", &bold_alias), ("harmonyos sans", 900));
        let found = named_fonts(&mut finder, "HarmonyOS-Sans-Bold", &bold_alias);
        assert_eq!(found.first().map(|(_, s)| s), Some(&sans_black));

        // An alias whose name has no weight word still passes its fixed weight
        // through to drawing for variable faces.
        let accent_alias = font_name::parse("display-accent");
        assert_eq!(accent_alias.weight, 400);
        let (target, weight) = resolved_name(&finder, "display-accent", &accent_alias);
        assert_eq!((target, weight), ("display sans", 900));
        let found = named_fonts(&mut finder, "display-accent", &accent_alias);
        assert_eq!(found.first().map(|(_, s)| s), Some(&sans_vf));
        assert_eq!(sans_vf.drawn_weight('a', weight), Some(900));

        // Android 9 aliases (`arial`, `sans-serif-black`) target the config key
        // `sans-serif` whose faces are named `Roboto`.
        let arial = font_name::parse("Arial");
        let found = named_fonts(&mut finder, "Arial", &arial);
        assert_eq!(found.first().map(|(_, s)| s), Some(&roboto_regular));

        let black = font_name::parse("sans-serif-black");
        assert_eq!(resolved_name(&finder, "sans-serif-black", &black), ("sans-serif", 900));
        let found = named_fonts(&mut finder, "sans-serif-black", &black);
        assert_eq!(found.first().map(|(_, s)| s), Some(&roboto_black));

        // Unknown names still miss so stacks advance to later families.
        let missing = font_name::parse("No Such Font");
        assert_eq!(named_fonts(&mut finder, "No Such Font", &missing).len(), 0);
    }

    #[test]
    fn cjk_characters_share_a_class() {
        assert_eq!(class('中'), class('あ'));
        assert_eq!(class('中'), class('한'));
        assert_eq!(class('a'), class('ä'));
        assert_ne!(class('a'), class('Ж'));
    }
}
