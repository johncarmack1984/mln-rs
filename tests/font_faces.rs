//! The fallback font faces of a map's options, which shape text that the
//! style has no glyphs for, and the language they shape it in.

use std::sync::Arc;

use mln_rs::MapOptions;
use mln_rs::mln_engine::storage::Response;

use crate::support::{StillMap, StillOptions, not_found, serve};

/// A font of Khmer, with the glyphs of "ខ្មែរ".
const KHMER_FONT: &[u8] = include_bytes!("../crates/core/engine/tests/fixtures/khmer.ttf");

/// A font with "б" and the form it draws for Serbian.
const SERBIAN_FORMS: &[u8] = include_bytes!("../crates/core/engine/tests/fixtures/serbian-forms.ttf");

/// A map whose one fallback font face is a Khmer font loads it and draws a
/// Khmer label with it, in a style without glyph PBFs, on a map that draws
/// nothing from the system's fonts.
#[test]
fn a_maps_fallback_font_face_shapes_its_text() {
    let mut map = StillMap::new(StillOptions {
        map: MapOptions {
            fallback_font_faces: Some(r#"[{"url": "fonts/khmer.ttf", "unicode-range": ["U+1780-17FF"]}]"#.to_owned()),
            system_fonts: false,
            local_ideographs: false,
            ..MapOptions::default()
        },
        ..StillOptions::default()
    });
    let requests = serve(&map.context, |resource| match resource.url.as_str() {
        "fonts/khmer.ttf" => Response::ok(Arc::new(KHMER_FONT.to_vec())),
        _ => not_found(),
    });
    map.load_json(
        r#"{
        "version": 8,
        "sources": {"point": {"type": "geojson", "data": {"type": "Point", "coordinates": [0, 0]}}},
        "layers": [{"id": "label", "type": "symbol", "source": "point",
                    "layout": {"text-field": "ខ្មែរ", "text-font": ["Any Font"], "text-size": 48}}]
    }"#,
    );
    let image = map.render();
    assert!(requests.all().iter().any(|(_, url)| url == "fonts/khmer.ttf"), "the map loads its fallback font face");
    let text = image.data.as_chunks::<4>().0.iter().filter(|pixel| pixel[3] > 200).count();
    assert!(text > 0, "the label draws");
}

/// A map draws its text in the forms its fonts have for the map's text
/// language.
#[test]
fn a_map_draws_its_text_languages_forms() {
    let render = |text_language: Option<&str>| {
        let mut map = StillMap::new(StillOptions {
            map: MapOptions {
                fallback_font_faces: Some(r#"[{"url": "fonts/serbian.ttf"}]"#.to_owned()),
                system_fonts: false,
                local_ideographs: false,
                text_language: text_language.map(str::to_owned),
                ..MapOptions::default()
            },
            ..StillOptions::default()
        });
        let _requests = serve(&map.context, |resource| match resource.url.as_str() {
            "fonts/serbian.ttf" => Response::ok(Arc::new(SERBIAN_FORMS.to_vec())),
            _ => not_found(),
        });
        map.load_json(
            r#"{
            "version": 8,
            "sources": {"point": {"type": "geojson", "data": {"type": "Point", "coordinates": [0, 0]}}},
            "layers": [{"id": "label", "type": "symbol", "source": "point",
                        "layout": {"text-field": "б", "text-font": ["Any Font"], "text-size": 48}}]
        }"#,
        );
        map.render().data
    };
    let [default, russian, serbian] = [None, Some("ru"), Some("sr")].map(render);
    assert!(default.as_chunks::<4>().0.iter().any(|pixel| pixel[3] > 200), "the label draws");
    assert_eq!(russian, default, "Russian draws the font's default form");
    assert_ne!(serbian, default, "Serbian draws its own form");
}
