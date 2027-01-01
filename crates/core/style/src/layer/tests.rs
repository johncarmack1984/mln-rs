use super::*;
use crate::filter::convert_filter;
use crate::layers::line_layer_properties::paint_slots as line_paint;
use crate::property::{PropValue, Scalar};
use crate::tests::util::{new_layer, parse_json};

/// Sets the property `name` of `layer` from style JSON.
fn set(layer: &mut Layer, name: &str, json: &str) {
    let error = layer.set_property(name, &Convertible::from(&parse_json(json)), None);
    assert!(error.is_none(), "{name}: {error:?}");
}

type Change<'a> = &'a dyn Fn(&mut Layer);

/// A change gives the layer new style data, which is what a style's version
/// compares, and a change to the value the layer has keeps its style data.
#[test]
fn only_a_change_replaces_the_style_data() {
    let mut layer = new_layer("line", "line", "source");
    let filter = parse_json(r#"["==", "foo", "bar"]"#);
    let filter =
        convert_filter(&Convertible::from(&filter), &Functions::with_builtins(), &mut Error::default()).unwrap();
    let changes: [(&str, Change<'_>); 7] = [
        ("filter", &|layer| layer.set_filter(&filter)),
        ("visibility", &|layer| layer.set_visibility(VisibilityType::None)),
        ("a paint property", &|layer| set(layer, "line-color", r##""#ff0000""##)),
        ("a layout property", &|layer| set(layer, "line-cap", r#""round""#)),
        ("a transition", &|layer| set(layer, "line-color-transition", r#"{"duration": 300}"#)),
        ("source layer", &|layer| layer.set_source_layer("roads")),
        ("source", &|layer| layer.set_source_id("other-source")),
    ];
    for (name, change) in changes {
        let before = Arc::clone(layer.style());
        change(&mut layer);
        assert!(!Arc::ptr_eq(&before, layer.style()), "a new {name}");
        let changed = Arc::clone(layer.style());
        change(&mut layer);
        assert!(Arc::ptr_eq(&changed, layer.style()), "the same {name}");
    }
}

/// A line's floor width, a property the style can't set, follows its
/// `line-width`.
#[test]
fn the_floor_width_follows_the_line_width() {
    let mut layer = new_layer("line", "line", "source");
    set(&mut layer, "line-width", "3");
    let transitioning = layer.style().untransitioned_paint();
    assert_eq!(
        PropValue::Constant(Scalar::Float(3.0)),
        *transitioning.get(line_paint::LINE_FLOOR_WIDTH).unwrap().value()
    );
}

/// Only a symbol layer's filter may read the camera: its placement evaluates
/// that part as the camera moves.
#[test]
fn only_a_symbol_layer_filter_reads_the_camera() {
    let filter = parse_json(r#"[">", ["pitch"], 30]"#);
    for (kind, reads_camera) in [("symbol", true), ("circle", false), ("fill", false), ("line", false)] {
        let mut layer = new_layer(kind, "layer", "source");
        let error = layer.set_property("filter", &Convertible::from(&filter), None);
        assert_eq!(error.is_none(), reads_camera, "{kind}: {error:?}");
    }
}
