//! Android's font configuration, `/system/etc/fonts.xml`, which lists the
//! system's font families on the versions without the platform's matcher
//! (before API level 29), as a [`FontList`]. The configuration is a file
//! that any process can read, so the fonts are found outside an app too.

use std::path::Path;

use crate::log_target;
use crate::text::system_fonts::font_list::{Alias, Family, Font, FontList};
use crate::text::system_fonts::source::Source;
use crate::text::weight::Variation;

const CONFIGURATION: &str = "/system/etc/fonts.xml";

/// Where the configuration's font files are.
const FONT_DIRECTORY: &str = "/system/fonts";

/// The device's font configuration, or `None` where it can't be read,
/// which logs a warning.
pub(crate) fn load() -> Option<FontList> {
    let text = std::fs::read_to_string(CONFIGURATION)
        .inspect_err(|error| {
            tracing::warn!(target: log_target::GLYPH, path = CONFIGURATION, error = %error, "Couldn't read the system's font configuration");
        })
        .ok()?;
    parse(&text, Path::new(FONT_DIRECTORY))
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
    Ok(FontList::new(families, aliases, None))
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
    let weight = node.attribute("weight").and_then(|weight| weight.parse().ok()).unwrap_or(400);
    let variations: Vec<Variation> = node.children().filter_map(parse_axis).collect();
    Some(Font {
        source: Source::file(directory.join(file), index).with_variations(variations, weight),
        weight,
        italic: node.attribute("style") == Some("italic"),
        fallback_for: node.attribute("fallbackFor").map(str::to_ascii_lowercase),
    })
}

/// An `<axis tag="..." stylevalue="..." />` element of a variable `<font>`.
fn parse_axis(node: roxmltree::Node<'_, '_>) -> Option<Variation> {
    if !node.has_tag_name("axis") {
        return None;
    }
    let tag: [u8; 4] = node.attribute("tag")?.as_bytes().try_into().ok()?;
    let value: f32 = node.attribute("stylevalue")?.trim().parse().ok()?;
    Variation::new(tag, value)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{load, parse};
    use crate::text::system_fonts::font_list::tests::{
        device_fonts_have_their_characters, sample_aliases, sample_families,
    };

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

    #[test]
    fn a_configuration_lists_its_families_and_aliases() {
        let list = parse(CONFIGURATION, Path::new("/fonts")).unwrap();
        assert_eq!(list.families, sample_families());
        assert_eq!(list.aliases, sample_aliases());
    }

    #[test]
    fn the_devices_configuration_gives_fonts_that_have_the_character() {
        let needed = super::super::tests::api_level() < 29;
        match load() {
            Some(mut list) => device_fonts_have_their_characters(&mut list, needed),
            None => assert!(!needed, "Android has the configuration before API level 29"),
        }
    }
}
