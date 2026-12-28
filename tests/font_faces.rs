//! The fallback font faces of a map's options, which shape text that the
//! style has no glyphs for, and the language they shape it in.

use std::sync::Arc;

use mln_rs::MapOptions;
use mln_rs::mln_engine::storage::{Kind, Response};
use mln_rs::mln_engine::text::glyph::FontFace;

use crate::support::{StillMap, StillOptions, not_found, serve};

/// A font of Khmer, with the glyphs of "ខ្មែរ".
const KHMER_FONT: &[u8] = include_bytes!("../crates/core/engine/tests/fixtures/khmer.ttf");

/// A style without glyph PBFs that draws "ខ្មែរ".
const KHMER_LABEL: &str = r#"{
    "version": 8,
    "sources": {"point": {"type": "geojson", "data": {"type": "Point", "coordinates": [0, 0]}}},
    "layers": [{"id": "label", "type": "symbol", "source": "point",
                "layout": {"text-field": "ខ្មែរ", "text-font": ["Any Font"], "text-size": 48}}]
}"#;

/// A font with "б" and the form it draws for Serbian.
const SERBIAN_FORMS: &[u8] = include_bytes!("../crates/core/engine/tests/fixtures/serbian-forms.ttf");

/// F takes its foreground color from the layer.
const COLR_MVG: &[u8] = include_bytes!("../crates/core/engine/tests/fixtures/colr-mvg.ttf");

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
    map.load_json(KHMER_LABEL);
    let image = map.render();
    assert!(requests.all().iter().any(|(_, url)| url == "fonts/khmer.ttf"), "the map loads its fallback font face");
    let text = image.data.as_chunks::<4>().0.iter().filter(|pixel| pixel[3] > 200).count();
    assert!(text > 0, "the label draws");
}

/// A map draws text with an in-memory font, without requesting its URL.
#[test]
fn a_fallback_font_face_in_memory_shapes_a_maps_text() {
    let mut map = StillMap::new(StillOptions {
        map: MapOptions { system_fonts: false, local_ideographs: false, ..MapOptions::default() },
        ..StillOptions::default()
    });
    let requests = serve(&map.context, |_| not_found());
    let khmer = FontFace::fallback("khmer", vec![(0x1780, 0x17FF)]).with_data(KHMER_FONT.to_vec().into());
    map.map.set_fallback_font_face_list(vec![khmer]);
    map.load_json(KHMER_LABEL);
    let image = map.render();
    assert_eq!(requests.all(), []);
    assert!(image.data.as_chunks::<4>().0.iter().any(|pixel| pixel[3] > 200), "the label draws");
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
        let _requests = serve(&map.context, move |resource| match resource.url.as_str() {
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

#[test]
fn a_feature_state_change_while_the_font_loads_reaches_the_first_label() {
    use mln_rs::mln_engine::map::{MapEvent, MapMode};
    use mln_rs::{DemandMode, ResourceRequest};
    use mln_style::feature::{FeatureState, Identifier, Value};
    use parking_lot::Mutex;

    let mut map = StillMap::new(StillOptions {
        mode: MapMode::Continuous,
        pixel_ratio: 1.0,
        map: MapOptions { system_fonts: false, local_ideographs: false, ..MapOptions::default() },
        ..StillOptions::default()
    });
    let held: Arc<Mutex<Vec<ResourceRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let held_provider = Arc::clone(&held);
    let wake = map.waker();
    map.context.set_resource_provider(move |request: ResourceRequest| {
        if request.resource().url == "fonts/colr.ttf" {
            held_provider.lock().push(request);
            wake();
        } else {
            let _ = request.respond(not_found());
        }
    });

    map.load_json(
        r#"{
            "version": 8,
            "font-faces": {"Colr": "fonts/colr.ttf"},
            "sources": {"pts": {"type": "geojson", "data": {
                "type": "Feature", "id": 1, "properties": {},
                "geometry": {"type": "Point", "coordinates": [0, 0]}
            }}},
            "layers": [{
                "id": "label", "type": "symbol", "source": "pts",
                "layout": {"text-field": "F", "text-font": ["Colr"], "text-size": 64},
                "paint": {"text-color": ["case", ["boolean", ["feature-state", "hover"], false], "lime", "red"]}
            }]
        }"#,
    );

    // Pump frames until the first layout discovers the glyph dependency and
    // requests the font file (so the tile is in `Waiting` with no shown bucket).
    loop {
        let _ = map.frame_with(DemandMode::Force);
        if !held.lock().is_empty() {
            break;
        }
        map.wait_wake();
    }

    // Mutate feature state while the tile has no shown bucket and is waiting on
    // the font response, then release the font response and settle.
    let selector = mln_engine::FeatureStateSelector::feature("pts", Identifier::Uint(1));
    let mut hover = FeatureState::new();
    hover.insert("hover".to_owned(), Value::Bool(true));
    map.map.set_feature_state(&selector, hover).expect("set_feature_state");
    let _ = map.frame_with(DemandMode::Force);

    let pending: Vec<_> = held.lock().drain(..).collect();
    for request in pending {
        let _ = request.respond(Response::ok(Arc::new(COLR_MVG.to_vec())));
    }
    map.settle_forced();

    assert!(!map.events.iter().any(|event| matches!(event, MapEvent::LoadingFailed(_))));
    assert_eq!(crate::support::center_pixel(&map.image()), [0, 255, 0, 255]);
}

#[test]
fn individual_fallback_glyphs_use_each_labels_language() {
    let mut builder = mln_engine::RegistryBuilder::new();
    mln_builtins::register_builtins(&mut builder).unwrap();
    builder.enable_experimental_style();
    let mut map = StillMap::new(StillOptions {
        registry: Some(builder.build()),
        map: MapOptions {
            system_fonts: false,
            local_ideographs: false,
            text_language: Some("sr".to_owned()),
            ..MapOptions::default()
        },
        ..StillOptions::default()
    });
    let requests = serve(&map.context, |_| Response::no_content());
    let face = FontFace::fallback("serbian", vec![(0x400, 0x4FF)]).with_data(SERBIAN_FORMS.to_vec().into());
    map.map.set_fallback_font_face_list(vec![face]);
    map.load_json(
        r#"{
        "version": 8,
        "glyphs": "local://{fontstack}/{range}.pbf",
        "sources": {"points": {"type": "geojson", "data": {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"lang": "ru"}, "geometry": {"type": "Point", "coordinates": [-45, 0]}},
            {"type": "Feature", "properties": {"lang": ""}, "geometry": {"type": "Point", "coordinates": [45, 0]}}
        ]}}},
        "layers": [{"id": "label", "type": "symbol", "source": "points", "layout": {
            "text-field": "б", "text-font": ["Any Font"], "text-size": 96,
            "org.maplibre.mlnrs:text-language": ["get", "lang"]
        }}]
    }"#,
    );
    let image = map.render();
    assert_eq!(requests.count(Kind::Glyphs), 1);
    let rows = image.data.as_chunks::<{ 256 * 4 }>().0;
    let halves = rows.iter().map(|row| row.split_at(128 * 4));
    let draws = |half: &[u8]| half.as_chunks::<4>().0.iter().any(|pixel| pixel[3] > 200);
    assert!(halves.clone().any(|(left, _)| draws(left)));
    assert!(halves.clone().any(|(_, right)| draws(right)));
    assert!(halves.into_iter().any(|(left, right)| left != right));
}
