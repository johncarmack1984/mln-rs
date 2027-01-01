use std::sync::Arc;
use std::time::Duration;

use rstest::rstest;

use super::*;
use crate::expression::formatted::TEXT_OVERRIDE_COLORS;
use crate::feature::Value;
use crate::layers::SymbolLayout;
use crate::layers::background_layer_properties::paint_slots as bg_paint;
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::{PropValue, Scalar};
use crate::tests::util::parse_json;
use crate::types::SymbolHeightAnchorType;

fn convert(json: &str) -> Result<Layer, String> {
    let mut error = Error::default();
    convert_layer(&StyleRegistry::with_builtins(), &Convertible::from(&parse_json(json)), &mut error)
        .ok_or(error.message)
}

/// `json`, a symbol layer on the source `s` with the layout members `layout`.
fn symbol(layout: &str) -> String {
    format!(r#"{{"id": "symbol", "type": "symbol", "source": "s", "layout": {{{layout}}}}}"#)
}

fn keys(value: &Value) -> Vec<&str> {
    let Value::Object(object) = value else { panic!("{value:?} isn't an object") };
    let mut keys: Vec<_> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    keys
}

/// The collision groups property of a symbol layer that sets `groups` in its layout.
fn collision_groups(groups: &str) -> PropValue {
    let json = symbol(&format!(r#""org.maplibre.mlnrs:symbol-collision-groups": {groups}"#));
    let mut error = Error::default();
    let layer =
        convert_layer(&StyleRegistry::experimental_builtins(), &Convertible::from(&parse_json(&json)), &mut error)
            .unwrap();
    layer.style().collision_groups().unwrap().clone()
}

#[test]
fn a_symbol_layer_is_in_the_collision_groups_its_layout_names() {
    assert_eq!(convert(&symbol("")).unwrap().style().collision_groups(), Some(&PropValue::Undefined));
    assert_eq!(
        collision_groups(r#"["pins", "labels"]"#),
        PropValue::Constant(Scalar::StringVec(vec!["pins".to_owned(), "labels".to_owned()]))
    );
    assert_eq!(collision_groups("[]"), PropValue::Constant(Scalar::StringVec(Vec::new())));
    assert_eq!(
        collision_groups(r#"["literal", ["pins"]]"#),
        PropValue::Constant(Scalar::StringVec(vec!["pins".to_owned()]))
    );

    assert!(
        collision_groups(r#"["step", ["zoom"], ["literal", ["pins"]], 10, ["literal", ["default"]]]"#).is_expression()
    );
    assert!(collision_groups(r#"["global-state", "groups"]"#).is_expression());

    for invalid_value in [r#""pins""#, r#"["get", "groups"]"#] {
        let invalid = parse_json(&symbol(&format!(r#""org.maplibre.mlnrs:symbol-collision-groups": {invalid_value}"#)));
        assert!(
            convert_layer(&StyleRegistry::experimental_builtins(), &Convertible::from(&invalid), &mut Error::default())
                .is_none(),
            "{invalid_value}"
        );
    }
}

#[test]
fn a_layer_reads_its_root_members_and_transitions() {
    let layer = convert(
        r#"{"type": "symbol", "id": "symbol", "source": "composite", "source-layer": "landmarks",
            "filter": ["has", "monuments"], "minzoom": 12, "maxzoom": 18}"#,
    )
    .unwrap();
    assert_eq!(
        ("symbol", "composite", "landmarks", 12.0, 18.0),
        (layer.id(), layer.source_id(), layer.source_layer(), layer.min_zoom(), layer.max_zoom())
    );
    assert_eq!(crate::conversion::value_to_json(&layer.filter().serialize()), parse_json(r#"["has", "monuments"]"#));

    let background = convert(
        r#"{"type": "background", "id": "background",
            "paint": {"background-color-transition": {"duration": 400, "delay": 500}}}"#,
    )
    .unwrap();
    let options = background.style().paint().transition_at(bg_paint::BACKGROUND_COLOR);
    assert_eq!((Some(Duration::from_millis(400)), Some(Duration::from_millis(500))), (options.duration, options.delay));
}

/// A layer serializes the members it sets and no defaults, to JSON that
/// converts back to the same layer.
#[test]
fn a_layer_serializes_only_the_members_it_sets() {
    let background = convert(r#"{"type": "background", "id": "background"}"#).unwrap();
    assert_eq!(["id", "type"], *keys(&background.serialize()));

    let layer = convert(
        r#"{"type": "symbol", "id": "symbol", "source": "composite", "source-layer": "landmarks",
            "filter": ["has", "monuments"], "minzoom": 12, "maxzoom": 18,
            "layout": {
                "visibility": "none",
                "text-field": ["format", "Hello", ["image", ["get", "world"]], "Example",
                               {"text-color": "rgba(128, 255, 39, 1)"}],
                "icon-image": ["image", ["get", "landmark_image"]],
                "text-size": 24
            },
            "paint": {"text-color": "turquoise", "text-color-transition": {"duration": 300, "delay": 100}}}"#,
    )
    .unwrap();
    let serialized = layer.serialize();
    assert_eq!(
        ["filter", "id", "layout", "maxzoom", "minzoom", "paint", "source", "source-layer", "type"],
        *keys(&serialized)
    );
    let Value::Object(object) = &serialized else { unreachable!() };
    assert_eq!(["icon-image", "text-field", "text-size", "visibility"], *keys(&object["layout"]));
    assert_eq!(["text-color", "text-color-transition"], *keys(&object["paint"]));

    let again = convert(&crate::conversion::value_to_json(&serialized).to_string()).unwrap();
    assert_eq!(serialized, again.serialize());
}

#[test]
fn set_property_changes_the_root_members() {
    let mut layer = convert(r#"{"type": "symbol", "id": "symbol", "source": "composite"}"#).unwrap();
    for (name, json) in
        [("source", r#""composite_2""#), ("source-layer", r#""poi""#), ("minzoom", "1"), ("maxzoom", "22")]
    {
        assert!(layer.set_property(name, &Convertible::from(&parse_json(json)), None).is_none(), "{name}");
    }
    assert_eq!(
        ("composite_2", "poi", 1.0, 22.0),
        (layer.source_id(), layer.source_layer(), layer.min_zoom(), layer.max_zoom())
    );
}

#[test]
fn an_invalid_layer_is_refused_with_a_reason() {
    for (json, error) in [
        ("[]".to_owned(), "layer must be an object"),
        (r#"{"type": "background"}"#.to_owned(), "layer must have an id"),
        (r#"{"id": 1, "type": "background"}"#.to_owned(), "layer id must be a string"),
        (r#"{"id": "a"}"#.to_owned(), "layer must have a type"),
        (r#"{"id": "a", "type": "background", "layout": 1}"#.to_owned(), "layer 'a': layout must be an object"),
        (r#"{"id": "a", "type": "background", "paint": 1}"#.to_owned(), "layer 'a': paint must be an object"),
        // An array that isn't an expression, such as an array of sections.
        (symbol(r#""text-field": [["foo"]]"#), "value must be a string"),
        (symbol(r#""text-field": [["foo", {"font-scale": 2}], [["image", "bar"]]]"#), "value must be a string"),
        (symbol(r#""text-field": [1]"#), "value must be a string"),
        (symbol(r#""icon-image": [["foo"]]"#), "value must be a string"),
        // `viewport-glyph` is a value of `text-rotation-alignment` only.
        (symbol(r#""text-pitch-alignment": "viewport-glyph""#), "value must be a valid enumeration value"),
        (symbol(r#""icon-rotation-alignment": "viewport-glyph""#), "value must be a valid enumeration value"),
        (symbol(r#""icon-pitch-alignment": "viewport-glyph""#), "value must be a valid enumeration value"),
        (symbol(r#""symbol-height-anchor": "sky""#), "value must be a valid enumeration value"),
        // Properties placed in the wrong scope are rejected.
        (symbol(r#""text-color": "red""#), "layer 'symbol' doesn't support property 'text-color'"),
        (
            symbol(r#""text-color-transition": {"duration": 100}"#),
            "layer 'symbol' doesn't support property 'text-color-transition'",
        ),
        (symbol(r#""minzoom": 5"#), "layer 'symbol' doesn't support property 'minzoom'"),
        (
            r#"{"id": "symbol", "type": "symbol", "source": "s", "paint": {"text-size": 12}}"#.to_owned(),
            "layer 'symbol' doesn't support property 'text-size'",
        ),
        (
            r#"{"id": "symbol", "type": "symbol", "source": "s", "paint": {"visibility": "none"}}"#.to_owned(),
            "layer 'symbol' doesn't support property 'visibility'",
        ),
        (
            r#"{"id": "symbol", "type": "symbol", "source": "s", "paint": {"minzoom": 5}}"#.to_owned(),
            "layer 'symbol' doesn't support property 'minzoom'",
        ),
    ] {
        assert_eq!(Err(error.to_owned()), convert(&json).map(|_| ()), "{json}");
    }
    assert!(convert(&symbol(r#""text-rotation-alignment": "viewport-glyph""#)).is_ok());
}

/// `symbol-height-anchor` takes a constant or a zoom expression, and is
/// `ground` where a layer leaves it out.
#[test]
fn symbol_height_anchor_defaults_to_the_ground() {
    let evaluate = |layout: &str, zoom: f64| {
        let layer = convert(&symbol(layout)).unwrap();
        let evaluated = layer.style().evaluate_layout(&PropertyEvaluationParameters::new(zoom));
        SymbolLayout::new(&evaluated).symbol_height_anchor()
    };
    let step = r#""symbol-height-anchor": ["step", ["zoom"], "ground", 12, "absolute"]"#;
    for (layout, zoom, expected) in [
        ("", 10.0, SymbolHeightAnchorType::Ground),
        (r#""symbol-height-anchor": "absolute""#, 10.0, SymbolHeightAnchorType::Absolute),
        (step, 10.0, SymbolHeightAnchorType::Ground),
        (step, 13.0, SymbolHeightAnchorType::Absolute),
    ] {
        assert_eq!(expected, evaluate(layout, zoom), "{layout} at {zoom}");
    }
}

fn layer_with_section_palette() -> Layer {
    let field = r##"["format", "a", {"org.maplibre.mlnrs:text-override-colors":{"4":"#afa"}}, "b", {}]"##;
    let json = symbol(&format!(r#""text-field":{field}"#));
    let registry = StyleRegistry::experimental_builtins();
    let mut layer = convert_layer(&registry, &Convertible::from(&parse_json(&json)), &mut Error::default()).unwrap();
    let palette = parse_json(r#"{"4":"blue", "0":["get","cap"], "42":"white"}"#);
    assert!(
        layer.set_property(TEXT_OVERRIDE_COLORS, &Convertible::from(&palette), Some(PropertyScope::Paint)).is_none()
    );
    layer
}

#[rstest]
#[case::fourth_index(r#"{"1":"red", "2":"blue", "3":"white"}"#)]
#[case::foreground(r#"{"65535":"red"}"#)]
#[case::leading_zero(r#"{"02":"red"}"#)]
#[case::invalid_key_even_when_null(r#"{"00":null}"#)]
#[case::invalid_color(r#"{"0":4}"#)]
#[case::array("[]")]
fn an_invalid_palette_edit_leaves_the_layer_unchanged(#[case] json: &str) {
    let mut layer = layer_with_section_palette();
    let before = layer.serialize();
    let value = parse_json(json);
    assert!(layer.set_property(TEXT_OVERRIDE_COLORS, &Convertible::from(&value), Some(PropertyScope::Paint)).is_some());
    assert_eq!(layer.serialize(), before);
}

#[rstest]
#[case::fourth_index(r#"["format", "X", {"org.maplibre.mlnrs:text-override-colors":{"5":"red"}}]"#)]
#[case::leading_zero(r#"["format", "X", {"org.maplibre.mlnrs:text-override-colors":{"00":"red"}}]"#)]
#[case::image(r#"["format", ["image", "X"], {"org.maplibre.mlnrs:text-override-colors":{"4":"red"}}]"#)]
fn an_invalid_section_palette_leaves_the_layer_unchanged(#[case] json: &str) {
    let mut layer = layer_with_section_palette();
    let before = layer.serialize();
    assert!(
        layer.set_property("text-field", &Convertible::from(&parse_json(json)), Some(PropertyScope::Layout)).is_some()
    );
    assert_eq!(layer.serialize(), before);
}

#[test]
fn a_palette_round_trip_preserves_layer_and_section_overrides() {
    let before = layer_with_section_palette().serialize();
    let registry = StyleRegistry::experimental_builtins();
    let copy = convert_layer(&registry, &Convertible::from(&before), &mut Error::default()).unwrap();
    assert_eq!(copy.serialize(), before);
}

#[test]
fn changing_palette_values_reuses_layout_but_removing_an_index_invalidates_it() {
    let mut layer = layer_with_section_palette();
    let before = Arc::clone(layer.style());
    let mut needs_layout = |json: &str| {
        let value = parse_json(json);
        assert!(
            layer.set_property(TEXT_OVERRIDE_COLORS, &Convertible::from(&value), Some(PropertyScope::Paint)).is_none()
        );
        layer.style().relayout_difference(before.as_ref())
    };
    assert!(!needs_layout(r#"{"0":"green","42":"red","4":"pink"}"#));
    assert!(needs_layout(r#"{"0":"green"}"#));
}

#[test]
fn a_section_palette_requires_experimental_style() {
    let field = r#"["format", "a", {"org.maplibre.mlnrs:text-override-colors":{"4":"red"}}]"#;
    assert!(convert(&symbol(&format!(r#""text-field":{field}"#))).is_err());
}

#[test]
fn palette_paint_and_its_transition_require_experimental_style() {
    for (suffix, value) in [("", r#"{"0":"green"}"#), ("-transition", r#"{"duration":120}"#)] {
        let json = format!(
            r#"{{"id":"color","type":"symbol","source":"s","paint":{{"org.maplibre.mlnrs:text-override-colors{suffix}":{value}}}}}"#
        );
        assert!(convert(&json).is_err());
        let layer = convert_layer(
            &StyleRegistry::experimental_builtins(),
            &Convertible::from(&parse_json(&json)),
            &mut Error::default(),
        )
        .unwrap();
        assert!(matches!(
            layer.property(&format!("org.maplibre.mlnrs:text-override-colors{suffix}")).value(),
            Value::Object(_)
        ));
    }
}
