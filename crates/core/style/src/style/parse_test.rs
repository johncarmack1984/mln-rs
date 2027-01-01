use std::path::PathBuf;

use super::*;
use crate::feature::Value;
use crate::property::table::Kind;

fn fixtures_dir() -> PathBuf {
    std::path::Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("testdata/style_parser")
}

/// The name of every `<name>.info.json` in the fixture directory.
fn fixture_names() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(fixtures_dir())
        .unwrap()
        .filter_map(|entry| {
            let name = entry.unwrap().file_name().into_string().unwrap();
            name.strip_suffix(".info.json").map(str::to_owned)
        })
        .collect();
    names.sort();
    names
}

/// Parses the fixture `name` and checks the warnings (or parse error) it
/// produces against its `.info.json`. Returns the failure, if any.
fn parse_style_fixture(name: &str) -> Result<(), String> {
    let base = fixtures_dir().join(name);

    let info_doc: mln_wire::json::Value =
        mln_wire::json::parse_str(&std::fs::read_to_string(base.with_extension("info.json")).unwrap()).unwrap();
    let style_json = std::fs::read_to_string(base.with_extension("style.json")).unwrap();

    let mut parser = Parser::new(&StyleRegistry::with_builtins());
    let mut observed: Vec<(String, bool)> = match parser.parse(&style_json) {
        Ok(()) => parser.warnings.into_iter().map(|warning| (warning, false)).collect(),
        Err(error) => vec![(format!("Failed to parse style: {error}"), false)],
    };

    for (property_name, value) in info_doc.as_object().unwrap() {
        if let Some(js_log) = value.get("log") {
            for js_entry in js_log.as_array().unwrap() {
                let js_entry = js_entry.as_array().unwrap();
                let count = js_entry[0].as_u64().unwrap() as usize;
                let msg = js_entry[3].as_str().unwrap();
                let mut matched = 0;
                for (warning, checked) in &mut observed {
                    if warning == msg {
                        *checked = true;
                        matched += 1;
                    }
                }
                if count != matched {
                    return Err(format!(
                        "{name}/{property_name}: Message: {msg}: expected {count}, got {matched} (observed: {observed:?})"
                    ));
                }
            }
        }
        let unchecked: Vec<_> = observed.iter().filter(|(_, checked)| !checked).map(|(m, _)| m).collect();
        if !unchecked.is_empty() {
            return Err(format!("Unchecked Warnings ({name}/{property_name}): {unchecked:?}"));
        }
    }
    Ok(())
}

/// Each fixture logs the warnings and errors its `.info.json` lists, and no
/// others.
#[test]
fn each_fixture_logs_what_it_expects() {
    let names = fixture_names();
    assert_ne!(names, Vec::<String>::new());
    let mut failures = Vec::new();
    for name in &names {
        if let Err(failure) = parse_style_fixture(name) {
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `sprite` is one URL, whose ID is `default`, or an array of IDs and URLs.
#[test]
fn sprite_is_a_url_or_an_array_of_them() {
    let default = ("default", "https://example.com/default/markers");
    let hiking = ("hiking", "https://example.com/hiking/markers");
    for (sprite, expected) in [
        (r#""https://example.com/default/markers""#, vec![default]),
        ("[]", vec![]),
        (r#"[{"id": "default", "url": "https://example.com/default/markers"}]"#, vec![default]),
        (
            r#"[{"id": "default", "url": "https://example.com/default/markers"},
                {"id": "hiking", "url": "https://example.com/hiking/markers"}]"#,
            vec![default, hiking],
        ),
    ] {
        let mut parser = Parser::new(&StyleRegistry::with_builtins());
        parser.parse(&format!(r#"{{"version": 8, "sprite": {sprite}}}"#)).unwrap();
        let sprites: Vec<_> =
            parser.sprites.iter().map(|sprite| (sprite.id.as_str(), sprite.sheet_url().unwrap_or(""))).collect();
        assert_eq!(expected, sprites, "{sprite}");
    }
}

#[test]
fn only_font_sprites_require_experimental_style() {
    use crate::sprite::SpriteSource;

    let json = r#"{"version":8,"sprite":[
        {"id":"bad","org.maplibre.mlnrs:type":false,"url":"invalid"},
        {"id":"icons","org.maplibre.mlnrs:type":"test","url":"{name}"},
        {"id":"map","url":"sheet"},
        {"id":"routes","org.maplibre.mlnrs:type":"font","org.maplibre.mlnrs:font":"Signs",
         "org.maplibre.mlnrs:assets":{"express":"A12"}}
    ]}"#;
    let mut standard = Parser::new(&StyleRegistry::with_builtins());
    standard.parse(json).unwrap();
    assert_eq!(standard.sprites.len(), 2);
    assert!(
        matches!(standard.sprites[0].source(), SpriteSource::Plugin { kind, template, .. } if kind == "test" && template.as_deref().map(|t| t.url.as_str()) == Some("{name}"))
    );
    assert_eq!(standard.sprites[1], Sprite::new("map", "sheet"));

    let mut experimental = Parser::new(&StyleRegistry::experimental_builtins());
    experimental.parse(json).unwrap();
    assert_eq!(experimental.sprites[..2], standard.sprites);
    assert!(matches!(experimental.sprites[2].source(), SpriteSource::Font { assets: Some(_), .. }));
}

#[test]
fn font_sprite_assets_are_optional_for_direct_text_shaping() {
    use crate::sprite::SpriteSource;

    let json = r#"{"version":8,"sprite":[
        {"id":"shields","org.maplibre.mlnrs:type":"font","org.maplibre.mlnrs:font":"AmericanaShields"},
        {"id":"empty","org.maplibre.mlnrs:type":"font","org.maplibre.mlnrs:font":"Signs","org.maplibre.mlnrs:assets":{}},
        {"id":"bad_assets","org.maplibre.mlnrs:type":"font","org.maplibre.mlnrs:font":"Signs","org.maplibre.mlnrs:assets":[]}
    ]}"#;
    let mut parser = Parser::new(&StyleRegistry::experimental_builtins());
    parser.parse(json).unwrap();
    assert_eq!(parser.sprites.len(), 1);
    assert!(matches!(
        parser.sprites[0].source(),
        SpriteSource::Font { family, assets: None } if family == "AmericanaShields"
    ));
    assert!(SpriteSource::is_valid_font_text("shield|US:I|90"));
    assert!(!SpriteSource::is_valid_font_text(""));
    assert!(!SpriteSource::is_valid_font_text("line1\nline2"));
    assert!(!SpriteSource::is_valid_font_text(&"a".repeat(257)));
}

#[test]
fn resource_urls_include_only_registered_sprite_plugin_assets() {
    let json = r#"{"version":8,"sprite":[
        {
            "id":"known",
            "org.maplibre.mlnrs:type":"svg",
            "url":"https://example.org/icons/{name}.svg",
            "org.maplibre.mlnrs:assets":{
                "park":{"url":"https://example.org/tree.svg"},
                "inline":{"inline":"<svg/>"}
            }
        },
        {
            "id":"unknown",
            "org.maplibre.mlnrs:type":"unregistered",
            "org.maplibre.mlnrs:assets":{
                "other":{"url":"https://example.org/ignored.bin"}
            }
        }
    ]}"#;

    let mut without = Parser::new(&StyleRegistry::with_builtins());
    without.parse(json).unwrap();
    assert!(without.resource_urls().is_empty());

    let mut registry = StyleRegistry::builtins();
    registry.add_sprite_type("svg");
    let mut with_svg = Parser::new(&Arc::new(registry));
    with_svg.parse(json).unwrap();
    assert_eq!(with_svg.resource_urls().iter().collect::<Vec<_>>(), ["https://example.org/tree.svg"]);
}

#[test]
fn plugin_sprite_assets_are_validated_individually() {
    use crate::sprite::SpriteSource;

    let json = r#"{"version":8,"sprite":[
        {
            "id":"mixed",
            "org.maplibre.mlnrs:type":"svg",
            "org.maplibre.mlnrs:assets":{
                "good":{"url":"https://example.org/good.svg","scale":2},
                "empty_url":{"url":""},
                "bad_url":{"url":42},
                "not_object":"nope",
                "":{"url":"https://example.org/unnamed.svg"}
            }
        },
        {
            "id":"template_survives",
            "org.maplibre.mlnrs:type":"svg",
            "url":"https://example.org/{name}.svg",
            "org.maplibre.mlnrs:assets":{"broken":123}
        },
        {
            "id":"all_bad",
            "org.maplibre.mlnrs:type":"svg",
            "org.maplibre.mlnrs:assets":{"broken":{"url":""}}
        },
        {
            "id":"bad_template",
            "org.maplibre.mlnrs:type":"svg",
            "url":"https://example.org/no-placeholder.svg",
            "org.maplibre.mlnrs:assets":{"good":{"url":"https://example.org/good.svg"}}
        },
        {
            "id":"bad_assets_field",
            "org.maplibre.mlnrs:type":"svg",
            "url":"https://example.org/{name}.svg",
            "org.maplibre.mlnrs:assets":[]
        }
    ]}"#;

    let mut parser = Parser::new(&StyleRegistry::with_builtins());
    parser.parse(json).unwrap();
    let ids: Vec<_> = parser.sprites.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["mixed", "template_survives"]);

    let SpriteSource::Plugin { assets, template, .. } = parser.sprites[0].source() else {
        panic!("expected plugin sprite");
    };
    assert_eq!(template.as_deref(), None);
    assert_eq!(assets.len(), 1);
    assert_eq!(assets["good"].url.as_deref(), Some("https://example.org/good.svg"));

    let SpriteSource::Plugin { assets, template, .. } = parser.sprites[1].source() else {
        panic!("expected plugin sprite");
    };
    assert_eq!(template.as_deref().map(|t| t.url.as_str()), Some("https://example.org/{name}.svg"));
    assert!(assets.is_empty());

    assert!(parser.warnings.iter().any(|w| w.contains("Invalid sprite asset")));
}

#[test]
fn plugin_sprite_collection_options_apply_to_templates_and_merge_into_assets() {
    use crate::sprite::SpriteSource;

    let json = r#"{"version":8,"sprite":[
        {
            "id":"flags",
            "org.maplibre.mlnrs:type":"svg",
            "url":"https://example.org/{name}.svg",
            "org.maplibre.mlnrs:options":{"size":36,"theme":"light"},
            "org.maplibre.mlnrs:assets":{
                "inherited":{"url":"https://example.org/a.svg"},
                "overridden":{"inline":"<svg/>","size":64},
                "cleared":{"inline":"<svg/>","size":null}
            }
        },
        {
            "id":"non_object_options",
            "org.maplibre.mlnrs:type":"svg",
            "url":"https://example.org/{name}.svg",
            "org.maplibre.mlnrs:options":[1,2]
        },
        {
            "id":"url_in_options",
            "org.maplibre.mlnrs:type":"svg",
            "url":"https://example.org/{name}.svg",
            "org.maplibre.mlnrs:options":{"url":"https://example.org/nope.svg"}
        },
        {
            "id":"font_with_options",
            "org.maplibre.mlnrs:type":"font",
            "org.maplibre.mlnrs:font":"Signs",
            "org.maplibre.mlnrs:options":{"size":24}
        }
    ]}"#;

    let mut parser = Parser::new(&StyleRegistry::experimental_builtins());
    parser.parse(json).unwrap();
    assert_eq!(parser.sprites.len(), 1);
    let SpriteSource::Plugin { template, assets, .. } = parser.sprites[0].source() else {
        unreachable!("expected plugin sprite");
    };
    let parsed_defaults: mln_wire::json::Value =
        mln_wire::json::parse_str(&template.as_deref().expect("template").options).unwrap();
    assert_eq!(parsed_defaults, mln_wire::json!({"size": 36, "theme": "light"}));

    let inherited: mln_wire::json::Value = mln_wire::json::parse_str(&assets["inherited"].options).unwrap();
    assert_eq!(inherited, mln_wire::json!({"size": 36, "theme": "light"}));

    let overridden: mln_wire::json::Value = mln_wire::json::parse_str(&assets["overridden"].options).unwrap();
    assert_eq!(overridden, mln_wire::json!({"inline": "<svg/>", "size": 64, "theme": "light"}));

    let cleared: mln_wire::json::Value = mln_wire::json::parse_str(&assets["cleared"].options).unwrap();
    assert_eq!(cleared, mln_wire::json!({"inline": "<svg/>", "size": null, "theme": "light"}));
}

fn font_stacks(stacks: &[&[&str]]) -> VecSet<FontStack> {
    stacks.iter().map(|stack| stack.iter().map(|font| (*font).to_owned()).collect()).collect()
}

/// The font stacks are every stack a symbol layer with text can name.
#[test]
fn font_stacks_are_every_stack_a_label_can_use() {
    let mut parser = Parser::new(&StyleRegistry::with_builtins());
    let _ = parser.parse(&std::fs::read_to_string(fixtures_dir().join("font_stacks.json")).unwrap());
    assert_eq!(font_stacks(&[&["a"], &["a", "b"], &["a", "b", "c"]]), parser.font_stacks());

    let arial_helvetica = font_stacks(&[&["Arial"], &["Helvetica"]]);
    for (layout, expected) in [
        (r#"{"text-font": ["a"]}"#, font_stacks(&[])),
        (
            r#"{"text-field": "a", "text-font": ["case", ["==", "a", ["string", ["get", "text-font"]]],
                ["literal", ["Arial"]], ["literal", ["Helvetica"]]]}"#,
            arial_helvetica.clone(),
        ),
        (
            r#"{"text-field": "a", "text-font": ["match", ["get", "text-font"], "a",
                ["literal", ["Arial"]], ["literal", ["Helvetica"]]]}"#,
            arial_helvetica.clone(),
        ),
        (
            r#"{"text-field": "a", "text-font": ["array", "string", ["step", ["get", "text-font"],
                ["literal", ["Arial"]], 0, ["literal", ["Helvetica"]]]]}"#,
            arial_helvetica,
        ),
        // A stack read from the feature names no fonts to load.
        (r#"{"text-field": "a", "text-font": ["array", "string", ["get", "text-font"]]}"#, font_stacks(&[])),
    ] {
        let mut parser = Parser::new(&StyleRegistry::with_builtins());
        let _ = parser.parse(&format!(
            r#"{{"version": 8, "layers": [{{"id": "symbol", "type": "symbol", "source": "vector", "layout": {layout}}}]}}"#
        ));
        assert_eq!(expected, parser.font_stacks(), "{layout}");
    }
}

/// A `unicode-range` with a multibyte character where a range's `U+` goes is
/// invalid, not a panic, and the face keeps its valid ranges.
#[test]
fn a_unicode_range_with_a_multibyte_character_is_invalid() {
    let mut parser = Parser::new(&StyleRegistry::with_builtins());
    parser
        .parse(
            r#"{
        "version": 8,
        "font-faces": {
            "Face": [{ "url": "face.ttf", "unicode-range": ["Ué0-FF", "U+0-FF"] }]
        }
    }"#,
        )
        .unwrap();
    let faces = parser.font_faces.unwrap();
    assert_eq!(faces.len(), 1);
    assert_eq!(faces[0].ranges, vec![(0, 0xFF)]);
}

#[test]
fn fallback_font_faces_need_a_url_and_valid_ranges() {
    let faces = parse_fallback_font_faces(
        r#"[{"url": "a.ttf", "unicode-range": ["U+1000-109F", "U+A9E0-A9FF"]}, {"url": "b.ttf"}]"#,
    )
    .unwrap();
    assert_eq!(faces.len(), 2);
    assert_eq!(faces[0].name, "");
    assert_eq!(faces[0].url, "a.ttf");
    assert_eq!(faces[0].ranges, vec![(0x1000, 0x109F), (0xA9E0, 0xA9FF)]);
    assert_eq!(faces[1].ranges, vec![(0, 0x0010_FFFF)]);

    assert!(parse_fallback_font_faces("{}").is_err());
    assert!(parse_fallback_font_faces("[1]").is_err());
    assert!(parse_fallback_font_faces(r#"[{"unicode-range": ["U+0-FF"]}]"#).is_err());
    assert!(parse_fallback_font_faces(r#"[{"url": "a.ttf", "unicode-range": ["U+XYZ-FF"]}]"#).is_err());
}

#[test]
fn font_options_require_the_experimental_registry_and_prefix() {
    use crate::font_face::{FontPalette, FontVariation};

    let json = r##"{
        "version": 8,
        "font-faces": {
            "Light": [{"url": "a.ttf", "org.maplibre.mlnrs:base-palette": "light"}],
            "Dark": [{"url": "a.ttf", "org.maplibre.mlnrs:base-palette": "dark",
                      "org.maplibre.mlnrs:font-feature-settings": {
                          "zero": 1, "cv01": 2, "liga": 0, "bad": 1, "a\tbz": 1, "frac": -1, "tnum": 0.5, "smcp": 4294967296
                      },
                      "org.maplibre.mlnrs:font-variation-settings": {
                          "wght": 550, "slnt": -7.5, "FILL": 1, "longer": 1, "a\tbz": 1, "GRAD": "2", "opsz": 1e50
                      },
                      "org.maplibre.mlnrs:override-colors": {"2": "#00ff00", "65535": "#ffaa00", "01": "red", "+3": "blue", "0": "rgba(255, 0, 0, 0.5)"}}],
            "Index": [{"url": "a.ttf", "org.maplibre.mlnrs:base-palette": 3}],
            "Plain": [{"url": "a.ttf", "font-variation-settings": {"wght": 700}, "font-feature-settings": {"zero": 1},
                       "base-palette": 1, "override-colors": {"0": "red"}}],
            "Invalid": {"url": "a.ttf"}
        }
    }"##;
    let mut standard = Parser::new(&StyleRegistry::with_builtins());
    standard.parse(json).unwrap();
    let faces = standard.font_faces.unwrap();
    assert_eq!(faces.len(), 4);
    for face in faces.iter() {
        assert_eq!(face.palette, FontPalette::Index(0));
        assert_eq!(face.palette_overrides, []);
        assert_eq!(face.variations, []);
        assert_eq!(face.features, []);
    }

    let mut parser = Parser::new(&StyleRegistry::experimental_builtins());
    parser.parse(json).unwrap();
    let faces = parser.font_faces.unwrap();
    assert_eq!(faces.len(), 4);
    let by_name = |name: &str| faces.iter().find(|f| f.name == name).unwrap();
    assert_eq!(by_name("Light").palette, FontPalette::Light);
    assert_eq!(by_name("Dark").palette, FontPalette::Dark);
    assert_eq!(by_name("Dark").palette_overrides, vec![(0, [255, 0, 0, 128]), (2, [0, 255, 0, 255])]);
    assert_eq!(by_name("Index").palette, FontPalette::Index(3));
    assert_eq!(by_name("Plain").palette, FontPalette::Index(0));
    assert_eq!(by_name("Plain").palette_overrides, []);
    assert_eq!(by_name("Plain").variations, []);
    assert_eq!(by_name("Plain").features, []);
    assert_eq!(by_name("Dark").features, [(*b"cv01", 2), (*b"liga", 0), (*b"zero", 1)]);
    assert_eq!(
        by_name("Dark").variations,
        [
            FontVariation::new(*b"FILL", 1.0).unwrap(),
            FontVariation::new(*b"slnt", -7.5).unwrap(),
            FontVariation::new(*b"wght", 550.0).unwrap(),
        ]
    );
}

/// A document nested past 127 levels is refused, however deep, without
/// overflowing the stack.
#[test]
fn nesting_past_the_depth_limit_is_refused() {
    let parse = |depth: usize| {
        let json = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
        Parser::new(&StyleRegistry::with_builtins()).parse(&json).unwrap_err().to_string()
    };

    assert_eq!(parse(127), "style must be an object");
    assert!(parse(128).starts_with("recursion limit exceeded"));
    // Deep enough to overflow the stack if the parser recursed through it all.
    assert!(parse(1_000_000).starts_with("recursion limit exceeded"));
}

/// The JSON depth limit is what bounds how deeply expressions and filters
/// nest, so the deepest style it admits parses on a 1 MiB stack, the browser
/// build's default. "interpolate" uses the most stack per level.
#[test]
fn deepest_admitted_style_parses_on_a_1_mib_stack() {
    let nest =
        |wrap: &str, base: &str, depth: usize| (0..depth).fold(base.to_owned(), |inner, _| wrap.replace('X', &inner));
    let style = |depth: usize| {
        let filter = nest(r#"["all", X, ["==", ["get", "a"], 1]]"#, r#"["==", ["get", "a"], 1]"#, depth);
        let radius =
            nest(r#"["interpolate", ["linear"], ["get", "a"], 0, X, 1, 0]"#, r#"["number", ["get", "a"]]"#, depth);
        format!(
            r#"{{"version": 8, "sources": {{"s": {{"type": "vector", "tiles": ["http://example.com/{{z}}/{{x}}/{{y}}"]}}}},
                "layers": [{{"id": "c", "type": "circle", "source": "s", "source-layer": "l",
                             "filter": {filter}, "paint": {{"circle-radius": {radius}}}}}]}}"#
        )
    };
    let fits = |depth: usize| mln_wire::json::parse_str(&style(depth)).is_ok();
    let depth = (0..200).take_while(|&depth| fits(depth)).last().unwrap();
    assert!(depth >= 120, "{depth}");

    let json = style(depth);
    std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(move || {
            let mut parser = Parser::new(&StyleRegistry::with_builtins());
            parser.parse(&json).unwrap();
            assert_eq!(parser.layers.len(), 1);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A layout or paint property that a layer can't set is skipped with a
/// warning; the layer keeps its other properties. That holds for a layer that
/// refers to another with `ref` too.
#[test]
fn invalid_properties_are_skipped() {
    let mut parser = Parser::new(&StyleRegistry::with_builtins());
    parser
        .parse(
            r#"{
        "version": 8,
        "sources": {"s": {"type": "geojson", "data": {"type": "FeatureCollection", "features": []}}},
        "layers": [
            {"id": "a", "type": "circle", "source": "s",
             "layout": {"visibility": "maybe", "circle-sort-key": 1},
             "paint": {"circle-color": "not a color", "circle-foo": 1, "circle-radius": 5}},
            {"id": "b", "ref": "a", "paint": {"circle-opacity": "opaque", "circle-radius": 7}}
        ]
    }"#,
        )
        .unwrap();

    let ids: Vec<_> = parser.layers.iter().map(Layer::id).collect();
    assert_eq!(ids, ["a", "b"]);
    let property = |layer: usize, name: &str| {
        let property = parser.layers[layer].property(name);
        (property.kind(), property.value().clone())
    };
    assert_eq!(property(0, "circle-radius"), (Kind::Constant, Value::Double(5.0)));
    assert_eq!(property(0, "circle-sort-key"), (Kind::Constant, Value::Double(1.0)));
    assert_eq!(property(0, "circle-color").0, Kind::Undefined);
    assert_eq!(property(0, "visibility").0, Kind::Undefined);
    assert_eq!(property(1, "circle-radius"), (Kind::Constant, Value::Double(7.0)));
    assert_eq!(property(1, "circle-opacity").0, Kind::Undefined);

    let mut warnings = parser.warnings;
    warnings.sort();
    assert_eq!(
        warnings,
        [
            "layer 'a' doesn't support property 'circle-foo'",
            "value must be a number",
            "value must be a valid color",
            "value must be a valid enumeration value",
            "value must be a valid enumeration value",
        ],
    );
}

#[test]
fn ref_layers_deref_in_json_and_warn_on_cycles_or_missing_targets() {
    let mut parser = Parser::new(&StyleRegistry::with_builtins());
    parser
        .parse(
            r#"{
        "version": 8,
        "sources": {"s": {"type": "geojson", "data": {"type": "FeatureCollection", "features": []}}},
        "layers": [
            {"id": "forward", "ref": "base", "paint": {"circle-radius": 9}},
            {"id": "base", "type": "circle", "source": "s",
             "layout": {"circle-sort-key": 2},
             "paint": {"circle-radius": 3}},
            {"id": "chained", "ref": "forward", "paint": {"circle-radius": 11}},
            {"id": "cycle_a", "ref": "cycle_b"},
            {"id": "cycle_b", "ref": "cycle_a"},
            {"id": "missing", "ref": "nope"}
        ]
    }"#,
        )
        .unwrap();

    let ids: Vec<_> = parser.layers.iter().map(Layer::id).collect();
    assert_eq!(ids, ["forward", "base", "chained"]);
    assert_eq!(parser.layers[0].property("circle-radius").value(), &Value::Double(9.0));
    assert_eq!(parser.layers[0].property("circle-sort-key").value(), &Value::Double(2.0));
    assert_eq!(parser.layers[2].property("circle-radius").value(), &Value::Double(11.0));
    assert_eq!(parser.layers[2].property("circle-sort-key").value(), &Value::Double(2.0));

    let mut warnings = parser.warnings;
    warnings.sort();
    assert_eq!(
        warnings,
        [
            "layer 'cycle_a': layer reference is circular",
            "layer 'cycle_b': layer reference is circular",
            "layer 'missing': layer references an unknown layer 'nope'",
        ],
    );
}
