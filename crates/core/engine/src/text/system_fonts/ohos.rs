//! The fonts for a character from `OpenHarmony`'s font configuration, through
//! its native drawing library (`libnative_drawing.so`), loaded at run time:
//! the generic families, such as `HarmonyOS Sans`, with their aliases, and the
//! fallback families for the scripts and languages that they lack
//! (`OH_Drawing_GetSystemFontConfigInfo`, API 12), with the files of the
//! system's fonts (`OH_Drawing_GetFontDescriptorByFullName`, API 14). A
//! lookup orders them as a [`FontList`] does.
//!
//! Without those functions, or where the system won't load the library into
//! the process, as `HarmonyOS` won't into a shell's, it finds no fonts. The
//! loaded library stays resident for the life of the process.

#![expect(unsafe_code, reason = "OpenHarmony's native drawing API is the FFI here")]

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::Library;
use mln_style::hash::HashMap;

use crate::log_target;
use crate::text::system_fonts::font_list::{Alias, Family, Font, FontList, SystemFont};
use crate::text::system_fonts::sfnt;
use crate::text::system_fonts::source::{self, FaceNames, Source};

/// The system's fonts as its font configuration lists them, or `None`
/// where the native drawing library or its functions can't be loaded.
pub(crate) fn load() -> Option<FontList> {
    let drawing = NativeDrawing::get()?;
    let fonts = drawing.fonts();
    let configuration = drawing.configuration()?;
    Some(list(&configuration, fonts))
}

/// A generic family, which a lookup asks for by its name or an alias.
#[derive(Debug, Default)]
struct Generic {
    family: String,
    /// Its other names, each at a weight of the family, or at any for 0.
    aliases: Vec<(String, u16)>,
}

/// Fallback families for the scripts and languages that the generic
/// families lack.
#[derive(Debug, Default)]
struct FallbackGroup {
    /// The generic family that the group draws for, alone; `None` for every
    /// family.
    generic: Option<String>,
    /// Each family, with the BCP 47 tags of the languages it is for, comma
    /// separated, or none.
    families: Vec<(Option<String>, String)>,
}

/// The configuration's generic families and fallback groups, in order.
#[derive(Debug, Default)]
struct Configuration {
    generics: Vec<Generic>,
    fallbacks: Vec<FallbackGroup>,
}

/// The font list of `configuration`, whose families' fonts are those of
/// `fonts` with their names. Its generic families come first, the first of
/// them for a family that names none.
fn list(configuration: &Configuration, fonts: Vec<SystemFont>) -> FontList {
    let of_family = |family: &str, fallback_for: Option<&str>| -> Vec<Font> {
        fonts
            .iter()
            .filter(|font| font.family.eq_ignore_ascii_case(family))
            .map(|font| Font {
                source: font.source.clone(),
                weight: font.weight,
                italic: font.italic,
                fallback_for: fallback_for.map(str::to_ascii_lowercase),
            })
            .collect()
    };
    let mut families = Vec::new();
    let mut aliases = Vec::new();
    for generic in &configuration.generics {
        let name = generic.family.to_ascii_lowercase();
        for (alias, weight) in &generic.aliases {
            aliases.push(Alias {
                name: alias.to_ascii_lowercase(),
                to: name.clone(),
                weight: (*weight > 0).then_some(*weight),
            });
        }
        families.push(Family { name: Some(name), languages: Vec::new(), fonts: of_family(&generic.family, None) });
    }
    for group in &configuration.fallbacks {
        for (languages, family) in &group.families {
            families.push(Family {
                name: None,
                languages: languages
                    .iter()
                    .flat_map(|languages| languages.split(','))
                    .map(str::trim)
                    .filter(|tag| !tag.is_empty())
                    .map(str::to_owned)
                    .collect(),
                fonts: of_family(family, group.generic.as_deref()),
            });
        }
    }
    FontList::new(families, aliases, Some(fonts))
}

/// Descriptor names used to identify a face within a `.ttc`/`.otc` collection,
/// which `OH_Drawing_FontDescriptor` doesn't index directly.
struct FaceHint<'a> {
    postscript: Option<&'a str>,
    full: Option<&'a str>,
    family: &'a str,
    subfamily: Option<&'a str>,
}

/// Picks the face index in `faces` matching `hint`, from most specific
/// (PostScript name, full name, legacy or typographic family + subfamily) to
/// least (legacy or typographic family only).
fn match_face(faces: &[FaceNames], hint: &FaceHint<'_>) -> u32 {
    let eq = |field: &Option<String>, expected: &str| {
        field.as_deref().is_some_and(|name| name.eq_ignore_ascii_case(expected))
    };
    let find = |predicate: &dyn Fn(&FaceNames) -> bool| -> Option<u32> {
        let index = faces.iter().position(predicate)?;
        u32::try_from(index).ok()
    };
    if let Some(postscript) = hint.postscript
        && let Some(index) = find(&|face| eq(&face.postscript, postscript))
    {
        return index;
    }
    if let Some(full) = hint.full
        && let Some(index) = find(&|face| eq(&face.full, full))
    {
        return index;
    }
    if let Some(subfamily) = hint.subfamily
        && let Some(index) = find(&|face| {
            (eq(&face.legacy_family, hint.family) && eq(&face.legacy_subfamily, subfamily))
                || (eq(&face.family, hint.family) && eq(&face.subfamily, subfamily))
        })
    {
        return index;
    }
    find(&|face| eq(&face.legacy_family, hint.family) || eq(&face.family, hint.family)).unwrap_or(0)
}

/// The face of the font file at `path` matching `hint`: `0` for single-face
/// files, and for collections matched against the faces cached in
/// `collections` (each collection is read once).
fn face(path: &Path, hint: &FaceHint<'_>, collections: &mut HashMap<PathBuf, Vec<FaceNames>>) -> u32 {
    let is_collection = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("ttc") || extension.eq_ignore_ascii_case("otc"));
    if !is_collection {
        return 0;
    }
    let faces = collections.entry(path.to_path_buf()).or_insert_with(|| {
        sfnt::read_collection_tables(path, &[*b"name"])
            .map(|faces| faces.iter().map(|tables| source::face_names(tables)).collect())
            .unwrap_or_default()
    });
    match_face(faces, hint)
}

/// `OH_Drawing_SystemFontType`'s `ALL`: the system's fonts, the theme's and
/// those the user installed.
const ALL_FONTS: c_int = 1;

/// `OH_Drawing_FontConfigInfoErrorCode::SUCCESS_FONT_CONFIG_INFO`.
const SUCCESS_FONT_CONFIG_INFO: c_int = 0;

#[repr(C)]
struct ConfigInfo {
    font_dir_size: usize,
    generic_size: usize,
    fallback_group_size: usize,
    font_dirs: *mut *mut c_char,
    generics: *mut GenericInfo,
    fallback_groups: *mut FallbackGroupInfo,
}

#[repr(C)]
struct GenericInfo {
    family_name: *mut c_char,
    alias_size: usize,
    adjust_size: usize,
    aliases: *mut AliasInfo,
    adjusts: *mut c_void,
}

#[repr(C)]
struct AliasInfo {
    family_name: *mut c_char,
    weight: c_int,
}

#[repr(C)]
struct FallbackGroupInfo {
    group_name: *mut c_char,
    size: usize,
    infos: *mut FallbackInfo,
}

#[repr(C)]
struct FallbackInfo {
    language: *mut c_char,
    family_name: *mut c_char,
}

#[repr(C)]
struct Descriptor {
    path: *mut c_char,
    post_script_name: *mut c_char,
    full_name: *mut c_char,
    font_family: *mut c_char,
    font_subfamily: *mut c_char,
    weight: c_int,
    width: c_int,
    italic: c_int,
    mono_space: bool,
    symbolic: bool,
}

/// The functions of the native drawing library that this uses.
struct NativeDrawing {
    config_info: unsafe extern "C" fn(*mut c_int) -> *mut ConfigInfo,
    destroy_config_info: unsafe extern "C" fn(*mut ConfigInfo),
    full_names: unsafe extern "C" fn(c_int) -> *mut c_void,
    array_size: unsafe extern "C" fn(*mut c_void) -> usize,
    full_name_at: unsafe extern "C" fn(*mut c_void, usize) -> *const c_void,
    destroy_full_names: unsafe extern "C" fn(*mut c_void),
    descriptor: unsafe extern "C" fn(*const c_void, c_int) -> *mut Descriptor,
    destroy_descriptor: unsafe extern "C" fn(*mut Descriptor),
}

/// The text of a C string the library owns, or `None` for a null one.
///
/// # Safety
///
/// `string` is null or a NUL-terminated string that outlives the call.
unsafe fn text(string: *const c_char) -> Option<String> {
    // SAFETY: the caller's contract.
    (!string.is_null()).then(|| unsafe { CStr::from_ptr(string) }.to_string_lossy().into_owned())
}

/// The `len` elements at `items`, none for a null pointer.
///
/// # Safety
///
/// `items` is null or points to `len` elements that outlive the slice.
unsafe fn items<'a, T>(items: *const T, len: usize) -> &'a [T] {
    // SAFETY: the caller's contract.
    if items.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(items, len) } }
}

impl NativeDrawing {
    /// The process's loaded native drawing library, kept resident for the life
    /// of the process so `dlclose` never tears down `libnative_drawing.so`'s
    /// C++ state before exit.
    fn get() -> Option<&'static NativeDrawing> {
        static DRAWING: OnceLock<Option<NativeDrawing>> = OnceLock::new();
        DRAWING.get_or_init(NativeDrawing::load).as_ref()
    }

    /// The library's functions, or `None` before API 14 or where the
    /// library can't be loaded.
    fn load() -> Option<NativeDrawing> {
        // Store the opened library for the process lifetime before resolving
        // symbols, so even a partial lookup (such as on API 12–13) never calls
        // `dlclose` on `libnative_drawing.so`.
        static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
        let library = LIBRARY
            .get_or_init(|| {
                // SAFETY: the system's library, which apps load; its initializers
                // have no requirements of the process.
                unsafe { Library::new("libnative_drawing.so") }.ok()
            })
            .as_ref()?;
        macro_rules! symbol {
            ($name:literal) => {
                // SAFETY: the signature is that of the function in the SDK's
                // header, and `LIBRARY` keeps the DSO loaded for `'static`.
                *unsafe { library.get(concat!($name, "\0").as_bytes()) }.ok()?
            };
        }
        Some(NativeDrawing {
            config_info: symbol!("OH_Drawing_GetSystemFontConfigInfo"),
            destroy_config_info: symbol!("OH_Drawing_DestroySystemFontConfigInfo"),
            full_names: symbol!("OH_Drawing_GetSystemFontFullNamesByType"),
            array_size: symbol!("OH_Drawing_GetDrawingArraySize"),
            full_name_at: symbol!("OH_Drawing_GetSystemFontFullNameByIndex"),
            destroy_full_names: symbol!("OH_Drawing_DestroySystemFontFullNames"),
            descriptor: symbol!("OH_Drawing_GetFontDescriptorByFullName"),
            destroy_descriptor: symbol!("OH_Drawing_DestroyFontDescriptor"),
        })
    }

    /// The system's font configuration, or `None` where it can't be read.
    fn configuration(&self) -> Option<Configuration> {
        let mut error = 0;
        // SAFETY: an out-pointer to a local.
        let info = unsafe { (self.config_info)(&raw mut error) };
        if error != SUCCESS_FONT_CONFIG_INFO || info.is_null() {
            if !info.is_null() {
                // SAFETY: the configuration the library gave, destroyed once.
                unsafe { (self.destroy_config_info)(info) };
            }
            tracing::warn!(
                target: log_target::GLYPH,
                code = error,
                "Couldn't read OpenHarmony's system font configuration"
            );
            return None;
        }
        // SAFETY: the library's configuration, whose lists and strings live
        // until it is destroyed, once, after they are copied.
        let configuration = unsafe {
            let info = &*info;
            Configuration {
                generics: items(info.generics, info.generic_size)
                    .iter()
                    .map(|generic| Generic {
                        family: text(generic.family_name).unwrap_or_default(),
                        aliases: items(generic.aliases, generic.alias_size)
                            .iter()
                            .filter_map(|alias| {
                                let weight = u16::try_from(alias.weight).unwrap_or_default();
                                Some((text(alias.family_name)?, weight))
                            })
                            .collect(),
                    })
                    .collect(),
                fallbacks: items(info.fallback_groups, info.fallback_group_size)
                    .iter()
                    .map(|group| FallbackGroup {
                        generic: text(group.group_name).filter(|name| !name.is_empty()),
                        families: items(group.infos, group.size)
                            .iter()
                            .filter_map(|info| Some((text(info.language), text(info.family_name)?)))
                            .collect(),
                    })
                    .collect(),
            }
        };
        // SAFETY: the configuration the library gave, destroyed once.
        unsafe { (self.destroy_config_info)(info) };
        Some(configuration)
    }

    /// The system's fonts, with their files' faces.
    fn fonts(&self) -> Vec<SystemFont> {
        // SAFETY: a valid font type.
        let names = unsafe { (self.full_names)(ALL_FONTS) };
        if names.is_null() {
            return Vec::new();
        }
        let mut fonts = Vec::new();
        let mut collections: HashMap<PathBuf, Vec<FaceNames>> = HashMap::default();
        let non_empty = |value: Option<String>| value.filter(|text| !text.is_empty());
        // SAFETY: the library's array of names, which lives until it is
        // destroyed, once, after the descriptors are read; each descriptor
        // is copied and then destroyed once.
        unsafe {
            for index in 0..(self.array_size)(names) {
                let name = (self.full_name_at)(names, index);
                if name.is_null() {
                    continue;
                }
                let descriptor = (self.descriptor)(name, ALL_FONTS);
                if descriptor.is_null() {
                    continue;
                }
                let font = {
                    let descriptor = &*descriptor;
                    text(descriptor.path).zip(text(descriptor.font_family)).map(|(path, family)| {
                        let path = PathBuf::from(path);
                        let postscript = non_empty(text(descriptor.post_script_name));
                        let full = non_empty(text(descriptor.full_name));
                        let subfamily = non_empty(text(descriptor.font_subfamily));
                        let hint = FaceHint {
                            postscript: postscript.as_deref(),
                            full: full.as_deref(),
                            family: &family,
                            subfamily: subfamily.as_deref(),
                        };
                        let index = face(&path, &hint, &mut collections);
                        SystemFont {
                            family,
                            weight: u16::try_from(descriptor.weight).ok().filter(|&weight| weight > 0).unwrap_or(400),
                            italic: descriptor.italic != 0,
                            source: Source::File { path, index },
                        }
                    })
                };
                (self.destroy_descriptor)(descriptor);
                fonts.extend(font);
            }
            (self.destroy_full_names)(names);
        }
        fonts
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{Configuration, FaceHint, FallbackGroup, Generic, list, load, match_face};
    use crate::text::system_fonts::Query;
    use crate::text::system_fonts::font_list::SystemFont;
    use crate::text::system_fonts::font_list::tests::device_fonts_have_their_characters;
    use crate::text::system_fonts::source::{FaceNames, Source};

    fn font(family: &str, file: &str, index: u32, italic: bool) -> SystemFont {
        let source = Source::File { path: PathBuf::from("/fonts").join(file), index };
        SystemFont { family: family.to_owned(), weight: 400, italic, source }
    }

    /// A configuration as `OpenHarmony` gives it: a generic family with an
    /// alias for one of its weights, another named by a generic name, and
    /// fallback families for every family, one for two scripts and two from
    /// one collection, and a group for one family alone.
    fn configuration() -> Configuration {
        let fallback = |languages: Option<&str>, family: &str| (languages.map(str::to_owned), family.to_owned());
        Configuration {
            generics: vec![
                Generic {
                    family: "HarmonyOS Sans".to_owned(),
                    aliases: vec![("HarmonyOS-Sans".to_owned(), 0), ("HarmonyOS-Sans-Bold".to_owned(), 900)],
                },
                Generic { family: "Noto Serif".to_owned(), aliases: vec![("serif".to_owned(), 0)] },
            ],
            fallbacks: vec![
                FallbackGroup {
                    generic: None,
                    families: vec![
                        fallback(None, "Noto Sans"),
                        fallback(Some("und-Geor,und-Geok"), "Noto Sans Georgian"),
                        fallback(Some("zh-Hans"), "HarmonyOS Sans SC"),
                        fallback(Some("ja"), "Noto Sans CJK JP"),
                        fallback(Some("ko"), "Noto Sans CJK KR"),
                    ],
                },
                FallbackGroup { generic: Some("Noto Serif".to_owned()), families: vec![fallback(None, "Serif Extra")] },
            ],
        }
    }

    fn fonts() -> Vec<SystemFont> {
        vec![
            font("HarmonyOS Sans", "Sans.ttf", 0, false),
            font("HarmonyOS Sans", "Sans-Italic.ttf", 0, true),
            font("Noto Serif", "Serif.ttf", 0, false),
            font("Noto Sans", "NotoSans.ttf", 0, false),
            font("Noto Sans Georgian", "Georgian.ttf", 0, false),
            font("HarmonyOS Sans SC", "SC.ttf", 0, false),
            font("Noto Sans CJK KR", "CJK.ttc", 1, false),
            font("Noto Sans CJK JP", "CJK.ttc", 0, false),
            font("Serif Extra", "SerifExtra.ttf", 0, false),
            font("Installed", "Installed.ttf", 0, false),
        ]
    }

    #[test]
    fn generic_families_are_named_and_fallback_families_are_for_their_languages() {
        let list = list(&configuration(), fonts());
        let names: Vec<Option<&str>> = list.families.iter().map(|family| family.name.as_deref()).collect();
        assert_eq!(names, [Some("harmonyos sans"), Some("noto serif"), None, None, None, None, None, None]);
        let languages: Vec<&[String]> = list.families.iter().map(|family| family.languages.as_slice()).collect();
        assert_eq!(languages[3], ["und-Geor", "und-Geok"]);
        assert_eq!(languages[5], ["ja"]);
        // A generic family has its styles, and a family from a collection
        // its face.
        assert_eq!(list.families[0].fonts.len(), 2);
        let Source::File { index, .. } = &list.families[6].fonts[0].source;
        assert_eq!(*index, 1);
        // A group for one family stands in for it alone.
        assert_eq!(list.families[7].fonts[0].fallback_for.as_deref(), Some("noto serif"));
        let aliases: Vec<(&str, &str, Option<u16>)> =
            list.aliases.iter().map(|alias| (alias.name.as_str(), alias.to.as_str(), alias.weight)).collect();
        assert_eq!(
            aliases,
            [
                ("harmonyos-sans", "harmonyos sans", None),
                ("harmonyos-sans-bold", "harmonyos sans", Some(900)),
                ("serif", "noto serif", None),
            ]
        );
    }

    #[test]
    fn a_font_the_configuration_doesnt_list_is_found_by_its_family() {
        let mut list = list(&configuration(), fonts());
        let query =
            Query { name: None, family: Some("installed"), probe: 'a', languages: &[], weight: 400, italic: false };
        // Its file can't be read, so only the lookup by family finds it.
        let (found, _) = list.picked(&query);
        assert_eq!(found.first().map(|(family, _)| family.as_str()), Some("Installed"));
    }

    #[test]
    fn collection_faces_disambiguate_weights_within_one_family() {
        let face_names = |ps: &str, full: &str, legacy_fam: &str, legacy_sub: &str, fam: &str, sub: &str| FaceNames {
            postscript: Some(ps.to_owned()),
            full: Some(full.to_owned()),
            legacy_family: Some(legacy_fam.to_owned()),
            legacy_subfamily: Some(legacy_sub.to_owned()),
            family: Some(fam.to_owned()),
            subfamily: Some(sub.to_owned()),
        };
        let faces = [
            face_names(
                "NotoSansCJKjp-Regular",
                "Noto Sans CJK JP Regular",
                "Noto Sans CJK JP",
                "Regular",
                "Noto Sans CJK JP",
                "Regular",
            ),
            face_names(
                "NotoSansCJKjp-Bold",
                "Noto Sans CJK JP Bold",
                "Noto Sans CJK JP Bold",
                "Regular",
                "Noto Sans CJK JP",
                "Bold",
            ),
            face_names(
                "NotoSansCJKkr-Regular",
                "Noto Sans CJK KR Regular",
                "Noto Sans CJK KR",
                "Regular",
                "Noto Sans CJK KR",
                "Regular",
            ),
        ];
        assert_eq!(
            match_face(
                &faces,
                &FaceHint {
                    postscript: Some("NotoSansCJKjp-Bold"),
                    full: None,
                    family: "Noto Sans CJK JP",
                    subfamily: None,
                },
            ),
            1
        );
        assert_eq!(
            match_face(
                &faces,
                &FaceHint {
                    postscript: None,
                    full: Some("Noto Sans CJK JP Bold"),
                    family: "Noto Sans CJK JP",
                    subfamily: None,
                },
            ),
            1
        );
        // Legacy IDs 1+2 (what OpenHarmony's descriptor parser populates)
        // match even when typographic IDs 16+17 differ.
        assert_eq!(
            match_face(
                &faces,
                &FaceHint { postscript: None, full: None, family: "Noto Sans CJK JP Bold", subfamily: Some("Regular") },
            ),
            1
        );
        assert_eq!(
            match_face(
                &faces,
                &FaceHint { postscript: None, full: None, family: "Noto Sans CJK JP", subfamily: Some("Bold") },
            ),
            1
        );
        assert_eq!(
            match_face(&faces, &FaceHint { postscript: None, full: None, family: "Noto Sans CJK KR", subfamily: None }),
            2
        );
    }

    /// The device's configuration, where the process may load the native
    /// drawing library: an `OpenHarmony` emulator's shell may, `HarmonyOS`'s may
    /// not.
    #[test]
    fn the_devices_configuration_gives_fonts_that_have_the_character() {
        match load() {
            Some(mut list) => device_fonts_have_their_characters(&mut list, true),
            None => println!("the process can't load the native drawing library"),
        }
    }
}
