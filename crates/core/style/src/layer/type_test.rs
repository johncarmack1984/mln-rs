//! What changes of a layer lay its tiles out again, per layer type.

use crate::conversion::Convertible;
use crate::layer::Layer;
use crate::tests::util::{new_layer, parse_json};

/// Whether setting each `(name, json)` of `changes` on a copy of `layer`
/// lays its tiles out again.
fn relayouts(mut layer: Layer, changes: &[(&str, &str)]) -> bool {
    let before = std::sync::Arc::clone(layer.style());
    for (name, json) in changes {
        let value = parse_json(json);
        let error = layer.set_property(name, &Convertible::from(&value), None);
        assert!(error.is_none(), "{name}: {error:?}");
    }
    before.layout_difference(&**layer.style())
}

const FILTER: (&str, &str) = ("filter", r#"["==", "class", "road"]"#);
const HIDDEN: (&str, &str) = ("visibility", r#""none""#);

#[test]
fn geometry_types_relayout_on_the_filter_and_visibility() {
    for kind in ["circle", "fill", "fill-extrusion", "heatmap", "line", "symbol"] {
        assert!(relayouts(new_layer(kind, "l", "s"), &[FILTER]), "{kind}");
        assert!(relayouts(new_layer(kind, "l", "s"), &[HIDDEN]), "{kind}");
    }
}

#[test]
fn geometry_types_relayout_on_the_source_and_source_layer() {
    for kind in ["circle", "fill", "fill-extrusion", "heatmap", "line", "symbol"] {
        assert!(relayouts(new_layer(kind, "l", "s"), &[("source", r#""other""#)]), "{kind}");
        assert!(relayouts(new_layer(kind, "l", "s"), &[("source-layer", r#""water""#)]), "{kind}");
    }
}

#[test]
fn types_without_geometry_never_relayout() {
    let layers = [
        ("background", ("background-opacity", "0.5")),
        ("color-relief", ("color-relief-opacity", "0.5")),
        ("hillshade", ("hillshade-exaggeration", "0.1")),
        ("raster", ("raster-opacity", "0.5")),
    ];
    for (kind, change) in layers {
        assert!(!relayouts(new_layer(kind, "l", "s"), &[HIDDEN, change]), "{kind}");
    }
}

#[test]
fn layout_properties_relayout() {
    let changes = [
        ("circle", ("circle-sort-key", "1")),
        ("fill", ("fill-sort-key", "1")),
        ("fill-extrusion", ("fill-extrusion-rounded-corner-distance", "2")),
        ("line", ("line-cap", r#""round""#)),
        ("symbol", ("text-size", "20")),
    ];
    for (kind, change) in changes {
        assert!(relayouts(new_layer(kind, "l", "s"), &[change]), "{kind}");
    }
}

#[test]
fn data_driven_paint_values_relayout_and_constants_dont() {
    let changes = [
        ("circle", "circle-color"),
        ("fill", "fill-color"),
        ("fill-extrusion", "fill-extrusion-color"),
        ("heatmap", "heatmap-weight"),
        ("line", "line-color"),
        ("symbol", "text-color"),
    ];
    for (kind, name) in changes {
        let constant = if name.ends_with("-color") { r##""#ff0000""## } else { "2" };
        assert!(!relayouts(new_layer(kind, "l", "s"), &[(name, constant)]), "{kind} {name}");
        let data_driven = if name.ends_with("-color") { r#"["get", "color"]"# } else { r#"["get", "weight"]"# };
        assert!(relayouts(new_layer(kind, "l", "s"), &[(name, data_driven)]), "{kind} {name}");
    }
}

/// The spec's `cross-faded-data-driven` properties: their values are
/// dependencies of the layout.
const CROSS_FADED: [(&str, &str, &str, &str); 4] = [
    ("fill", "fill-pattern", r#""dots""#, r#"["get", "pattern"]"#),
    ("fill-extrusion", "fill-extrusion-pattern", r#""dots""#, r#"["get", "pattern"]"#),
    ("line", "line-pattern", r#""dots""#, r#"["get", "pattern"]"#),
    ("line", "line-dasharray", "[2, 1]", r#"["get", "dashes"]"#),
];

#[test]
fn cross_faded_properties_relayout_on_a_constant_or_an_expression() {
    for (kind, name, constant, expression) in CROSS_FADED {
        assert!(relayouts(new_layer(kind, "l", "s"), &[(name, constant)]), "{name} {constant}");
        assert!(relayouts(new_layer(kind, "l", "s"), &[(name, expression)]), "{name} {expression}");
    }
}

#[test]
fn a_change_between_two_constant_patterns_relayouts() {
    for (kind, name, constant, _) in CROSS_FADED {
        let mut layer = new_layer(kind, "l", "s");
        let value = parse_json(constant);
        assert!(layer.set_property(name, &Convertible::from(&value), None).is_none());
        let other = if name == "line-dasharray" { "[3, 1]" } else { r#""stripes""# };
        assert!(relayouts(layer, &[(name, other)]), "{name}");
    }
}

#[test]
fn a_background_pattern_never_relayouts() {
    assert!(!relayouts(new_layer("background", "l", "s"), &[("background-pattern", r#""dots""#)]));
}

/// A symbol layer with the `text-field` `text_field` and a green
/// `text-color`.
fn green_symbol(text_field: &str) -> Layer {
    let mut layer = new_layer("symbol", "l", "s");
    for (name, json) in [("text-field", text_field), ("text-color", r#""green""#)] {
        let value = parse_json(json);
        assert!(layer.set_property(name, &Convertible::from(&value), None).is_none());
    }
    layer
}

#[test]
fn a_constant_text_color_relayouts_while_a_section_overrides_it() {
    let overriding = green_symbol(r#"["format", "a", {"text-color": "blue"}]"#);
    assert!(relayouts(overriding, &[("text-color", r##""#ff0000""##)]));
    let plain = green_symbol(r#""a""#);
    assert!(!relayouts(plain, &[("text-color", r##""#ff0000""##)]));
}

#[test]
fn fill_rounded_corners_relayout_only_when_they_turn_on() {
    let name = "fill-rounded-corner-distance";
    let zoom_function = r#"["interpolate", ["linear"], ["zoom"], 10, 0, 16, 20]"#;
    let rounded = |json: &str| {
        let mut layer = new_layer("fill", "l", "s");
        let value = parse_json(json);
        assert!(layer.set_property(name, &Convertible::from(&value), None).is_none());
        layer
    };
    // (from, to, whether the change lays the tiles out again)
    let cases = [
        (None, "0", false),
        (None, "5", true),
        (None, zoom_function, true),
        (Some("5"), "10", false),
        (Some("5"), zoom_function, false),
        // Rounded tiles draw sharp corners at 0, and keep the arcs that a
        // transition down to 0 moves along.
        (Some("5"), "0", false),
        (Some(zoom_function), "0", false),
    ];
    for (from, to, expected) in cases {
        let layer = from.map_or_else(|| new_layer("fill", "l", "s"), rounded);
        assert_eq!(relayouts(layer, &[(name, to)]), expected, "{from:?} -> {to}");
    }
}

#[test]
fn fill_outlines_relayout_only_when_they_turn_on() {
    let aa = "fill-antialias";
    let outline = "fill-outline-color";
    let pattern = "fill-pattern";
    let zoom_aa = r#"["step", ["zoom"], false, 10, true]"#;
    let with_props = |props: &[(&str, &str)]| {
        let mut layer = new_layer("fill", "l", "s");
        for &(name, json) in props {
            let value = parse_json(json);
            assert!(layer.set_property(name, &Convertible::from(&value), None).is_none());
        }
        layer
    };
    // Default fill-antialias is true: disabling it doesn't relayout, enabling it from false does.
    assert!(!relayouts(with_props(&[]), &[(aa, "false")]));
    assert!(!relayouts(with_props(&[]), &[(aa, "true")]));
    assert!(!relayouts(with_props(&[]), &[(aa, zoom_aa)]));
    assert!(relayouts(with_props(&[(aa, "false")]), &[(aa, "true")]));
    assert!(relayouts(with_props(&[(aa, "false")]), &[(aa, zoom_aa)]));
    assert!(relayouts(with_props(&[(aa, "false")]), &[(aa, "null")]));
    // Setting a constant fill-outline-color while antialias is false still doesn't draw outlines.
    assert!(!relayouts(with_props(&[(aa, "false")]), &[(outline, r##""#ff0000""##)]));
    // Pattern + constant fill-outline-color suppresses outlines; removing outline-color re-enables them.
    assert!(!relayouts(with_props(&[(pattern, r#""dots""#)]), &[(outline, r##""#ff0000""##)]));
    assert!(relayouts(with_props(&[(pattern, r#""dots""#), (outline, r##""#ff0000""##)]), &[(outline, "null")]));
}

#[test]
fn fill_extrusion_wall_occlusion_relayouts_only_when_it_turns_on() {
    let intensity = "fill-extrusion-ambient-occlusion-wall-intensity";
    let radius = "fill-extrusion-ambient-occlusion-wall-radius";
    let zoom_fn = r#"["interpolate", ["linear"], ["zoom"], 10, 0, 16, 0.5]"#;
    let with_props = |props: &[(&str, &str)]| {
        let mut layer = new_layer("fill-extrusion", "l", "s");
        for &(name, json) in props {
            let value = parse_json(json);
            assert!(layer.set_property(name, &Convertible::from(&value), None).is_none());
        }
        layer
    };
    assert!(!relayouts(with_props(&[]), &[(intensity, "0")]));
    assert!(relayouts(with_props(&[]), &[(intensity, "0.5")]));
    assert!(relayouts(with_props(&[]), &[(intensity, zoom_fn)]));
    assert!(!relayouts(with_props(&[(intensity, "0.5")]), &[(intensity, "0.8")]));
    assert!(!relayouts(with_props(&[(intensity, "0.5")]), &[(intensity, "0")]));
    assert!(!relayouts(with_props(&[(intensity, "0.5"), (radius, "0")]), &[(intensity, "0.8")]));
    assert!(relayouts(with_props(&[(intensity, "0.5"), (radius, "0")]), &[(radius, "3")]));
}
