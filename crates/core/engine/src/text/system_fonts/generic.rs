//! CSS's generic font family names, which a `text-font` name may use as a
//! browser's `font-family` does: `serif`, `sans-serif`, `monospace`,
//! `cursive`, `fantasy` and `system-ui`.
//!
//! Each name draws in the font that the platform's main browser draws it in.
//! fontconfig, Android's font matcher and `OpenHarmony`'s font configuration
//! know the names themselves, as Firefox on Linux, Chrome on Android and
//! `ArkWeb` use them. CoreText and DirectWrite don't, so the names map to the
//! families that Safari and Edge use by default.

use crate::text::system_fonts::Query;

/// The generic names.
const NAMES: [&str; 6] = ["serif", "sans-serif", "monospace", "cursive", "fantasy", "system-ui"];

/// Whether `family` is a generic name.
pub(crate) fn is_generic(family: &str) -> bool {
    NAMES.contains(&family)
}

/// `query`, with a generic name that the platform's font matcher doesn't
/// know swapped for its browser's family, which it looks up by family alone.
pub(crate) fn resolved<'a>(query: &Query<'a>) -> Query<'a> {
    match query.family.and_then(family) {
        Some(family) => Query { name: None, family: Some(family), ..*query },
        None => *query,
    }
}

/// The family that the platform's browser draws the generic name `family`
/// in, where the platform's font matcher doesn't know the name: `None` for
/// any other name, and where the matcher knows the names. On Apple's
/// platforms, `system-ui` stays as it is for CoreText, which draws it in the
/// system UI font.
pub(crate) fn family(family: &str) -> Option<&'static str> {
    // Safari's defaults (WebKit's `UnifiedWebPreferences.yaml`). iOS has no
    // Times, and WebKit draws its alternate, Times New Roman.
    #[cfg(target_vendor = "apple")]
    return match family {
        #[cfg(target_os = "macos")]
        "serif" => Some("Times"),
        #[cfg(not(target_os = "macos"))]
        "serif" => Some("Times New Roman"),
        "sans-serif" => Some("Helvetica"),
        "monospace" => Some("Courier"),
        #[cfg(target_os = "macos")]
        "cursive" => Some("Apple Chancery"),
        #[cfg(not(target_os = "macos"))]
        "cursive" => Some("Snell Roundhand"),
        "fantasy" => Some("Papyrus"),
        _ => None,
    };
    // Edge's defaults, which Chrome and Firefox share.
    #[cfg(windows)]
    return match family {
        "serif" => Some("Times New Roman"),
        "sans-serif" => Some("Arial"),
        "monospace" => Some("Consolas"),
        "cursive" => Some("Comic Sans MS"),
        "fantasy" => Some("Impact"),
        "system-ui" => Some("Segoe UI"),
        _ => None,
    };
    #[cfg(not(any(target_vendor = "apple", windows)))]
    {
        let _ = family;
        None
    }
}
