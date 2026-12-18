//! The fonts for a character from Android's font API (API level 29): the
//! system's fonts of the family asked for, by the family names in their
//! files (`ASystemFontIterator`), then the font that the platform would draw
//! the text in (`AFontMatcher`). The matcher knows only the families that the
//! system's font configuration names, such as `serif`, and falls back to
//! `sans-serif` for any other. The functions are looked up at run time: on
//! the older versions, which lack them, the fonts come from the font
//! configuration itself ([`fonts_xml`]). And the app's languages, from Java,
//! through [`init`], and the scripts they write, from the system's ICU.
//!
//! The matcher draws on the system font collection that an app process
//! inherits; in a process that isn't an app, such as a test binary run from
//! `adb shell`, it has none and crashes. So it is used only once [`init`]
//! ran, which every app that uses the library calls.

#![expect(unsafe_code, reason = "the NDK's font API and JNI are the FFI here")]

use std::ffi::{CStr, CString, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::OnceLock;

use jni::errors::Error as JniError;
use jni::objects::{JObject, JString, JValue};
use jni::{Env, EnvUnowned, Outcome, jni_sig, jni_str};
use libloading::Library;
use mln_style::hash::HashMap;
use parking_lot::Mutex;

use crate::text::system_fonts::font_list::{SystemFont, of_family};
use crate::text::system_fonts::source::Source;
use crate::text::system_fonts::{Finder, Query};
use crate::text::weight::Variation;

mod fonts_xml;

/// The app's languages, most preferred first, once [`init`] ran: empty
/// when it couldn't read them.
static LANGUAGES: OnceLock<Vec<String>> = OnceLock::new();

/// Reads the app's languages (`LocaleList.getDefault()`), which the system
/// fonts are looked up for: native code can read only the device's first
/// language. Call it before the fonts are found, from a thread attached to
/// the app's Java VM; a later call changes nothing. Leaves no Java exception
/// pending.
///
/// # Safety
///
/// `jni_env` is the calling thread's `JNIEnv*`.
pub unsafe fn init(jni_env: *mut c_void) {
    // SAFETY: the caller's contract; the local references that JNI makes
    // here go with the caller's frame.
    let mut env = unsafe { EnvUnowned::from_raw(jni_env.cast()) };
    let outcome = env
        .with_env(|env| -> Result<String, jni::errors::Error> {
            let read = (|| {
                let list = env
                    .call_static_method(
                        jni_str!("android/os/LocaleList"),
                        jni_str!("getDefault"),
                        jni_sig!("()Landroid/os/LocaleList;"),
                        &[],
                    )?
                    .l()?;
                let tags =
                    env.call_method(&list, jni_str!("toLanguageTags"), jni_sig!("()Ljava/lang/String;"), &[])?.l()?;
                env.cast_local::<JString<'_>>(tags)?.try_to_string(env)
            })();
            if env.exception_check() {
                env.exception_clear();
            }
            read
        })
        .into_outcome();
    let languages = match outcome {
        Outcome::Ok(tags) => tags.split(',').filter(|tag| !tag.is_empty()).map(str::to_owned).collect(),
        Outcome::Err(_) | Outcome::Panic(_) => Vec::new(),
    };
    let _ = LANGUAGES.set(languages);
}

/// The app's languages, once [`init`] read them.
pub(crate) fn languages() -> Option<Vec<String>> {
    LANGUAGES.get().filter(|languages| !languages.is_empty()).cloned()
}

/// A language tag with its likely subtags, from the system's ICU
/// (`ULocale.addLikelySubtags`), through the app's Java VM: `None` without
/// one, or for a tag that names no locale. Each tag's is read once.
pub(crate) fn maximized(tag: &str) -> Option<String> {
    static MAXIMIZED: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
    let cache = MAXIMIZED.get_or_init(Mutex::default);
    if let Some(maximized) = cache.lock().get(tag) {
        return maximized.clone();
    }
    let vm = mln_style::android::java_vm()?;
    let maximized = vm.attach_current_thread(|env| read_maximized(env, tag)).ok().flatten();
    cache.lock().insert(tag.to_owned(), maximized.clone());
    maximized
}

fn read_maximized(env: &mut Env<'_>, tag: &str) -> Result<Option<String>, JniError> {
    fn string(env: &mut Env<'_>, object: JObject<'_>) -> Result<String, JniError> {
        env.cast_local::<JString<'_>>(object)?.try_to_string(env)
    }
    let tag = env.new_string(tag)?;
    let locale = env
        .call_static_method(
            jni_str!("android/icu/util/ULocale"),
            jni_str!("forLanguageTag"),
            jni_sig!("(Ljava/lang/String;)Landroid/icu/util/ULocale;"),
            &[JValue::from(&tag)],
        )?
        .l()?;
    // A malformed tag reads as the root locale, whose likely subtags are
    // English's.
    let base = env.call_method(&locale, jni_str!("getBaseName"), jni_sig!("()Ljava/lang/String;"), &[])?.l()?;
    if string(env, base)?.is_empty() {
        return Ok(None);
    }
    let likely = env
        .call_static_method(
            jni_str!("android/icu/util/ULocale"),
            jni_str!("addLikelySubtags"),
            jni_sig!("(Landroid/icu/util/ULocale;)Landroid/icu/util/ULocale;"),
            &[JValue::from(&locale)],
        )?
        .l()?;
    let maximized = env.call_method(&likely, jni_str!("toLanguageTag"), jni_sig!("()Ljava/lang/String;"), &[])?.l()?;
    string(env, maximized).map(Some)
}

/// The functions of the NDK's `font_matcher.h`, `font.h` and
/// `system_fonts.h` that this uses, and the system's fonts.
pub(crate) struct FontMatcher {
    create: unsafe extern "C" fn() -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    set_locales: unsafe extern "C" fn(*mut c_void, *const c_char),
    set_style: unsafe extern "C" fn(*mut c_void, u16, bool),
    matches: unsafe extern "C" fn(*const c_void, *const c_char, *const u16, u32, *mut u32) -> *mut c_void,
    close: unsafe extern "C" fn(*mut c_void),
    file_path: unsafe extern "C" fn(*const c_void) -> *const c_char,
    collection_index: unsafe extern "C" fn(*const c_void) -> usize,
    font_weight: unsafe extern "C" fn(*const c_void) -> u16,
    font_is_italic: unsafe extern "C" fn(*const c_void) -> bool,
    axis_count: unsafe extern "C" fn(*const c_void) -> usize,
    axis_tag: unsafe extern "C" fn(*const c_void, u32) -> u32,
    axis_value: unsafe extern "C" fn(*const c_void, u32) -> f32,
    iterator_open: unsafe extern "C" fn() -> *mut c_void,
    iterator_next: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    iterator_close: unsafe extern "C" fn(*mut c_void),
    /// The system's fonts, listed the first time a font is looked up by
    /// family.
    fonts: OnceLock<Vec<SystemFont>>,
    // Last, so that the functions above stay loaded while they are used.
    _library: Library,
}

/// The device's way to find fonts: the platform's font matcher from API
/// level 29, once [`init`] ran, and the font configuration on the versions
/// before. `None` from API level 29 until [`init`] ran, or where the
/// configuration can't be read.
pub(crate) fn finder() -> Option<Finder> {
    match FontMatcher::load() {
        Some(matcher) => LANGUAGES.get().map(|_| Finder::Android(matcher)),
        None => fonts_xml::load().map(Finder::FontList),
    }
}

impl FontMatcher {
    /// The matcher's functions, or `None` before API level 29.
    fn load() -> Option<FontMatcher> {
        // SAFETY: every app has libandroid loaded already.
        let library = unsafe { Library::new("libandroid.so") }.ok()?;
        macro_rules! symbol {
            ($name:literal) => {
                // SAFETY: the signature is that of the function in the NDK's
                // header.
                *unsafe { library.get(concat!($name, "\0").as_bytes()) }.ok()?
            };
        }
        Some(FontMatcher {
            create: symbol!("AFontMatcher_create"),
            destroy: symbol!("AFontMatcher_destroy"),
            set_locales: symbol!("AFontMatcher_setLocales"),
            set_style: symbol!("AFontMatcher_setStyle"),
            matches: symbol!("AFontMatcher_match"),
            close: symbol!("AFont_close"),
            file_path: symbol!("AFont_getFontFilePath"),
            collection_index: symbol!("AFont_getCollectionIndex"),
            font_weight: symbol!("AFont_getWeight"),
            font_is_italic: symbol!("AFont_isItalic"),
            axis_count: symbol!("AFont_getAxisCount"),
            axis_tag: symbol!("AFont_getAxisTag"),
            axis_value: symbol!("AFont_getAxisValue"),
            iterator_open: symbol!("ASystemFontIterator_open"),
            iterator_next: symbol!("ASystemFontIterator_next"),
            iterator_close: symbol!("ASystemFontIterator_close"),
            fonts: OnceLock::new(),
            _library: library,
        })
    }

    /// Lists the system's fonts, ahead of the first lookup by family.
    pub(crate) fn prepare(&self) {
        self.fonts();
    }

    /// The fonts that may draw `query`'s character, with their family names:
    /// the system's fonts of its family, the style and weight closest to
    /// those asked for first, then the font that Android draws the character
    /// in. They may lack it: the matcher returns a font even when none has
    /// it.
    pub(crate) fn candidates(&self, query: &Query<'_>) -> Vec<(String, Source)> {
        let mut candidates = query.family.map_or_else(Vec::new, |family| of_family(self.fonts(), family, query));
        candidates.extend(self.matched(query));
        candidates
    }

    /// The system's fonts, listed the first time.
    fn fonts(&self) -> &[SystemFont] {
        self.fonts.get_or_init(|| {
            let mut fonts = Vec::new();
            // SAFETY: the iterator and each font are checked for null, used
            // while they live and released once; a font's path belongs to
            // it, and is copied before it is closed.
            unsafe {
                let iterator = (self.iterator_open)();
                if iterator.is_null() {
                    return fonts;
                }
                loop {
                    let font = (self.iterator_next)(iterator);
                    if font.is_null() {
                        break;
                    }
                    let weight = (self.font_weight)(font);
                    let (source, italic) = (self.source(font, weight), (self.font_is_italic)(font));
                    (self.close)(font);
                    if let Some(family) = source.family_name() {
                        fonts.push(SystemFont { family, weight, italic, source });
                    }
                }
                (self.iterator_close)(iterator);
            }
            fonts
        })
    }

    /// The font file, face, and variation coordinates of `font`, an `AFont`
    /// with declared OpenType `weight`.
    ///
    /// # Safety
    ///
    /// `font` is a live `AFont`.
    unsafe fn source(&self, font: *const c_void, weight: u16) -> Source {
        // SAFETY: the caller's contract; the path belongs to the font, and
        // is copied.
        let path =
            unsafe { PathBuf::from(std::ffi::OsStr::from_bytes(CStr::from_ptr((self.file_path)(font)).to_bytes())) };
        // SAFETY: as above.
        let index = unsafe { (self.collection_index)(font) } as u32;
        // SAFETY: as above; each axis index is below `AFont_getAxisCount`.
        let count = u32::try_from(unsafe { (self.axis_count)(font) }).unwrap_or(u32::MAX);
        let variations: Vec<Variation> = (0..count)
            .filter_map(|axis| {
                let tag = unsafe { (self.axis_tag)(font, axis) }.to_be_bytes();
                let value = unsafe { (self.axis_value)(font, axis) };
                Variation::new(tag, value)
            })
            .collect();
        Source::file(path, index).with_variations(variations, weight)
    }

    /// The font that Android draws `query`'s character in, with its family
    /// name.
    fn matched(&self, query: &Query<'_>) -> Option<(String, Source)> {
        let mut probe = [0; 2];
        let probe = query.probe.encode_utf16(&mut probe);
        let locales = CString::new(query.languages.join(",")).ok()?;
        let family = CString::new(query.family.unwrap_or("sans-serif")).ok()?;
        // SAFETY: the matcher and the font are checked for null, used while
        // they live and released once; the path belongs to the font, and is
        // copied before the font is closed.
        unsafe {
            let matcher = (self.create)();
            if matcher.is_null() {
                return None;
            }
            if !query.languages.is_empty() {
                (self.set_locales)(matcher, locales.as_ptr());
            }
            (self.set_style)(matcher, query.weight, query.italic);
            let font =
                (self.matches)(matcher, family.as_ptr(), probe.as_ptr(), probe.len() as u32, std::ptr::null_mut());
            (self.destroy)(matcher);
            if font.is_null() {
                return None;
            }
            let weight = (self.font_weight)(font);
            let source = self.source(font, weight);
            (self.close)(font);
            Some((source.family_name().unwrap_or_default(), source))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FontMatcher, finder};

    /// The device's API level, from `ro.build.version.sdk`.
    pub(super) fn api_level() -> u32 {
        let output = std::process::Command::new("getprop").arg("ro.build.version.sdk").output().unwrap();
        String::from_utf8_lossy(&output.stdout).trim().parse().unwrap()
    }

    #[test]
    fn the_matcher_is_there_from_api_29() {
        assert_eq!(FontMatcher::load().is_some(), api_level() >= 29);
    }

    /// A test binary is no app, whose system font collection the matcher
    /// needs, so it finds system fonts only where they come from the font
    /// configuration.
    #[test]
    fn outside_an_app_the_matcher_is_left_out() {
        assert_eq!(finder().is_some(), api_level() < 29);
    }

    #[test]
    fn system_fonts_carry_their_variation_axes() {
        let Some(matcher) = FontMatcher::load() else {
            return;
        };
        let fonts = matcher.fonts();
        assert!(!fonts.is_empty());
        let khmer: Vec<_> = fonts
            .iter()
            .filter(|font| {
                let super::Source::File { path, .. } = &font.source;
                path.file_name().is_some_and(|name| name == "NotoSansKhmer-VF.ttf")
            })
            .collect();
        if let (Some(regular), Some(bold)) =
            (khmer.iter().find(|font| font.weight == 400), khmer.iter().find(|font| font.weight == 700))
        {
            assert_eq!(regular.source.drawn_weight('\u{1780}', 400), Some(400));
            assert_eq!(bold.source.drawn_weight('\u{1780}', 700), Some(700));
            assert_ne!(regular.source, bold.source);
            let mut files = crate::text::system_fonts::source::Files::default();
            let mut ink = |font: &super::SystemFont| -> u64 {
                let data = files.data(&font.source).unwrap();
                let shaper =
                    crate::text::Shaper::at_weight(crate::text::glyph::GlyphFont::SYSTEM, data, f32::from(font.weight));
                let glyph = shaper.rasterize_glyph(shaper.glyph_of('\u{1780}').unwrap());
                glyph.bitmap.data.iter().map(|&alpha| u64::from(alpha)).sum()
            };
            let (regular_ink, bold_ink) = (ink(regular), ink(bold));
            println!(
                "Khmer regular ({}) ink={regular_ink}, bold ({}) ink={bold_ink}",
                regular.source.url(),
                bold.source.url(),
            );
            assert!(bold_ink > regular_ink, "bold ({bold_ink}) should be heavier than regular ({regular_ink})");
        }
    }
}
