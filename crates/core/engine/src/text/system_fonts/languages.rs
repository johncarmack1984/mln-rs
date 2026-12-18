//! The user's languages, and the scripts they write.

/// The user's preferred languages, most preferred first, as BCP 47 tags.
pub(crate) fn preferred() -> Vec<String> {
    // Android's native code can read only the first of the device's
    // languages; Java has the app's.
    #[cfg(target_os = "android")]
    if let Some(languages) = crate::text::system_fonts::android::languages() {
        return languages;
    }
    sys_locale::get_locales().collect()
}

/// `tag` with the script and region that its language most likely has, by
/// CLDR's likely subtags as the platform has them: `zh-TW` is `zh-Hant-TW`,
/// `yue` is `yue-Hant-HK` and `ja` is `ja-Jpan-JP`. Android's come from its
/// ICU (`android.icu`), and none without the app's Java VM; elsewhere they
/// come from the CLDR data that ICU4X compiles in. A language the data
/// doesn't know keeps the subtags its tag has. `None` for a malformed tag.
#[cfg(not(target_vendor = "apple"))]
pub(crate) fn maximized(tag: &str) -> Option<String> {
    let tag = tag.replace('_', "-");
    #[cfg(target_os = "android")]
    return crate::text::system_fonts::android::maximized(&tag);
    #[cfg(not(target_os = "android"))]
    {
        let mut locale = icu_locale::Locale::try_from_str(&tag).ok()?;
        // Canonical first, so that an alias, such as `cmn` for Mandarin,
        // takes its language's subtags.
        icu_locale::LocaleCanonicalizer::new_common().canonicalize(&mut locale);
        icu_locale::LocaleExpander::new_extended().maximize(&mut locale.id);
        Some(locale.id.to_string())
    }
}

/// The subtags of a BCP 47 tag that tell how it is written: its language,
/// and its script and region where it names them, as the tag spells them.
#[cfg(not(target_vendor = "apple"))]
pub(crate) struct Subtags<'a> {
    #[cfg_attr(
        all(not(test), any(windows, target_os = "android", target_env = "ohos")),
        expect(dead_code, reason = "only fontconfig reads it")
    )]
    pub(crate) language: &'a str,
    pub(crate) script: Option<&'a str>,
    #[cfg_attr(
        all(not(test), any(windows, target_os = "android", target_env = "ohos")),
        expect(dead_code, reason = "only fontconfig reads it")
    )]
    pub(crate) region: Option<&'a str>,
}

#[cfg(not(target_vendor = "apple"))]
impl<'a> Subtags<'a> {
    pub(crate) fn of(tag: &'a str) -> Self {
        let mut subtags = tag.split(['-', '_']);
        let language = subtags.next().unwrap_or_default();
        let mut rest = subtags.take_while(|subtag| subtag.len() > 1).peekable();
        let is_script = |subtag: &&str| subtag.len() == 4 && subtag.chars().all(|c| c.is_ascii_alphabetic());
        let script = rest.next_if(is_script);
        let is_region = |subtag: &&str| {
            (subtag.len() == 2 && subtag.chars().all(|c| c.is_ascii_alphabetic()))
                || (subtag.len() == 3 && subtag.chars().all(|c| c.is_ascii_digit()))
        };
        let region = rest.next_if(is_region);
        Subtags { language, script, region }
    }
}

/// The scripts that write CJK ideographs, each in its own forms: Han in
/// general, Chinese in its simplified or traditional characters (with
/// Bopomofo), and Japanese and Korean, which mix it with their own.
#[cfg(not(target_vendor = "apple"))]
const IDEOGRAPHIC: [&str; 6] = ["Hani", "Hanb", "Hans", "Hant", "Jpan", "Kore"];

/// The tags of `languages` that write CJK ideographs, in order, with the
/// script they most likely write them in (`Hant`, `Jpan`). Chinese,
/// Japanese and Korean share many code points but draw them differently,
/// and the script tells which forms a reader expects.
#[cfg(not(target_vendor = "apple"))]
pub(crate) fn ideographic(languages: &[String]) -> impl Iterator<Item = (&str, &'static str)> {
    languages.iter().filter_map(|tag| {
        let maximized = maximized(tag)?;
        let script = Subtags::of(&maximized).script?;
        let script = IDEOGRAPHIC.iter().find(|ideographic| ideographic.eq_ignore_ascii_case(script))?;
        Some((tag.as_str(), *script))
    })
}

/// The one of `languages` that a matcher that takes one language looks a
/// font up for: the first that writes CJK ideographs, which chooses their
/// forms, else the first.
#[cfg(any(windows, all(unix, not(any(target_vendor = "apple", target_os = "android", target_env = "ohos")))))]
pub(crate) fn for_lookup(languages: &[String]) -> Option<&str> {
    ideographic(languages).next().map(|(tag, _)| tag).or_else(|| languages.first().map(String::as_str))
}

#[cfg(test)]
#[cfg(not(target_vendor = "apple"))]
mod tests {
    use super::{Subtags, ideographic, maximized};

    fn ideographic_of(languages: &[&str]) -> Vec<(String, &'static str)> {
        let languages: Vec<String> = languages.iter().map(|tag| (*tag).to_owned()).collect();
        ideographic(&languages).map(|(tag, script)| (tag.to_owned(), script)).collect()
    }

    fn script(tag: &str) -> Option<String> {
        Some(Subtags::of(&maximized(tag)?).script?.to_owned())
    }

    #[test]
    fn ideographs_take_the_users_cjk_languages_in_order() {
        let expected = [("ja-JP".to_owned(), "Jpan"), ("zh-Hant".to_owned(), "Hant")];
        assert_eq!(ideographic_of(&["en-US", "ja-JP", "zh-Hant"]), expected);
        assert_eq!(ideographic_of(&["en-US", "de"]), []);
    }

    #[test]
    #[cfg(any(windows, all(unix, not(any(target_vendor = "apple", target_os = "android", target_env = "ohos")))))]
    fn a_lookup_takes_the_first_language_that_writes_ideographs() {
        use super::for_lookup;

        let languages = |tags: &[&str]| tags.iter().map(|tag| (*tag).to_owned()).collect::<Vec<_>>();
        assert_eq!(for_lookup(&languages(&["en-US", "ko-KR", "ja"])), Some("ko-KR"));
        assert_eq!(for_lookup(&languages(&["hi", "de"])), Some("hi"));
        assert_eq!(for_lookup(&[]), None);
    }

    #[test]
    fn chinese_writes_the_script_its_tag_or_region_tells() {
        assert_eq!(script("zh").as_deref(), Some("Hans"));
        assert_eq!(script("zh_CN").as_deref(), Some("Hans"));
        assert_eq!(script("zh-SG").as_deref(), Some("Hans"));
        assert_eq!(script("zh_TW").as_deref(), Some("Hant"));
        assert_eq!(script("zh-HK").as_deref(), Some("Hant"));
        assert_eq!(script("zh-Hans-HK").as_deref(), Some("Hans"));
        assert_eq!(script("yue-HK").as_deref(), Some("Hant"));
        assert_eq!(script("ko").as_deref(), Some("Kore"));
    }

    #[test]
    fn a_language_the_data_doesnt_know_has_no_script() {
        assert_eq!(script("xx"), None);
        assert_eq!(maximized("not a tag"), None);
    }

    #[test]
    fn subtags_are_read_in_their_places() {
        let subtags = Subtags::of("zh-Hant-TW-u-co-stroke");
        assert_eq!((subtags.language, subtags.script, subtags.region), ("zh", Some("Hant"), Some("TW")));
        let subtags = Subtags::of("es-419");
        assert_eq!((subtags.language, subtags.script, subtags.region), ("es", None, Some("419")));
        let subtags = Subtags::of("en-x-abcd");
        assert_eq!((subtags.language, subtags.script, subtags.region), ("en", None, None));
    }
}
