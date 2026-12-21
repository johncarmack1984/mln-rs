use approx::assert_abs_diff_eq;

use super::*;
use crate::error::ErrorKind;
use crate::tests::util::parse_json;

fn convert(json: &str) -> Result<Projection, String> {
    let mut error = Error::default();
    convert_projection(&Convertible::from(&parse_json(json)), &Functions::with_builtins(), &mut error)
        .ok_or(error.message)
}

use crate::feature::Value;
use crate::property::table::Kind;

fn definition(name: &str) -> ProjectionDefinition {
    ProjectionDefinition::new(name)
}

fn between(from: &str, to: &str, transition: f64) -> ProjectionDefinition {
    ProjectionDefinition::between(from, to, transition)
}

#[test]
fn a_projection_evaluates_by_zoom() {
    let interpolated = r#"{"type": ["interpolate", ["linear"], ["zoom"], 10, "vertical-perspective", 12, "mercator"]}"#;
    for (json, zoom, expected) in [
        ("{}", 3.0, definition("mercator")),
        // A registered projection evaluates to its own name.
        (r#"{"type": "EPSG:3413"}"#, 3.0, definition("EPSG:3413")),
        (r#"{"type": "org.maplibre.mlnrs.plugin.planar"}"#, 3.0, definition("org.maplibre.mlnrs.plugin.planar")),
        (r#"{"type": "identity"}"#, 3.0, definition("identity")),
        // The globe preset is vertical-perspective until zoom 11, mercator from
        // zoom 12, and blends in between.
        (r#"{"type": "globe"}"#, 11.0, definition("vertical-perspective")),
        (r#"{"type": "globe"}"#, 11.5, between("vertical-perspective", "mercator", 0.5)),
        (r#"{"type": "globe"}"#, 12.0, definition("mercator")),
        (
            r#"{"type": ["vertical-perspective", "mercator", 0.25]}"#,
            3.0,
            between("vertical-perspective", "mercator", 0.25),
        ),
        (interpolated, 9.0, definition("vertical-perspective")),
        (interpolated, 11.0, between("vertical-perspective", "mercator", 0.5)),
        (interpolated, 13.0, definition("mercator")),
    ] {
        assert_eq!(expected, convert(json).unwrap().evaluate(zoom), "{json} at {zoom}");
    }
}

/// Stops part way to the globe blend by their shares of it: a reversed stop
/// counts its complement, and the globe preset its share at the zoom.
#[test]
fn transitions_blend_by_their_share_of_the_globe() {
    let stops = |from: &str, to: &str| {
        format!(r#"{{"type": ["interpolate", ["linear"], ["zoom"], 0, ["literal", {from}], 10, ["literal", {to}]]}}"#)
    };
    let quarter = r#"["mercator", "vertical-perspective", 0.25]"#;
    let reversed = r#"["vertical-perspective", "mercator", 0.25]"#;
    let to_globe = r#"{"type": ["interpolate", ["linear"], ["zoom"], 0, "mercator", 20, "globe"]}"#.to_owned();
    for (json, zoom, share) in [
        (stops(quarter, quarter), 0.0, 0.25),
        (stops(quarter, quarter), 5.0, 0.25),
        (stops(reversed, quarter), 0.0, 0.75),
        (stops(reversed, quarter), 2.5, 0.625),
        (stops(reversed, quarter), 10.0, 0.25),
        (to_globe.clone(), 5.0, 0.25),
        (to_globe.clone(), 11.5, 0.575 * 0.5),
        (to_globe, 15.0, 0.0),
    ] {
        let transition = convert(&json).unwrap().evaluate(zoom).transition_state();
        assert_abs_diff_eq!(share, transition, epsilon = 1e-6);
    }
}

/// Only a projection that never shows a globe keeps the flat, unsubdivided
/// geometry.
#[test]
fn only_a_flat_projection_skips_subdivision() {
    for (json, expected) in [
        ("{}", SubdivisionGranularitySetting::none()),
        (r#"{"type": "mercator"}"#, SubdivisionGranularitySetting::none()),
        (r#"{"type": "org.maplibre.mlnrs.plugin.planar"}"#, SubdivisionGranularitySetting::none()),
        (r#"{"type": "globe"}"#, SubdivisionGranularitySetting::globe()),
        (r#"{"type": "vertical-perspective"}"#, SubdivisionGranularitySetting::globe()),
        (r#"{"type": ["mercator", "vertical-perspective", 0]}"#, SubdivisionGranularitySetting::globe()),
        (
            r#"{"type": ["interpolate", ["linear"], ["zoom"], 10, "vertical-perspective", 12, "mercator"]}"#,
            SubdivisionGranularitySetting::globe(),
        ),
    ] {
        assert_eq!(expected, convert(json).unwrap().subdivision_granularity(), "{json}");
    }
}

#[test]
fn an_invalid_projection_is_refused_with_a_reason() {
    for (json, error) in [
        ("3", "projection must be an object"),
        (r#"{"type": 3}"#, "value must be a string or an array of [from, to, transition]"),
        // Bare names without a colon or dot (other than built-in `identity`)
        // are kept for built-in projections.
        (
            r#"{"type": "equal-earth"}"#,
            "projection type must be mercator, vertical-perspective, globe, identity or a registered name with a colon or dot",
        ),
        (
            r#"{"type": ["mercator", "EPSG:3413", 0.5]}"#,
            r#"the registered projection "EPSG:3413" works only as a plain name, not in a transition"#,
        ),
        // An expression takes built-in projections only.
        (
            r#"{"type": ["step", ["zoom"], "EPSG:25832", 10, "vertical-perspective"]}"#,
            r#"[2]: Could not parse projectionDefinition from value '"EPSG:25832"'"#,
        ),
    ] {
        assert_eq!(Err(error.to_owned()), convert(json).map(|_| ()), "{json}");
    }
}

/// A registered projection is stored as a constant definition, reads back as
/// `type`, and gives way to another projection that replaces it.
#[test]
fn a_registered_projection_is_its_name() {
    let mut projection = convert(r#"{"type": "EPSG:3413"}"#).unwrap();
    assert_eq!(Some("EPSG:3413"), projection.plain_name());
    assert_eq!(Some(&definition("EPSG:3413")), projection.kind().as_constant());
    assert_eq!((Kind::Constant, Value::String("EPSG:3413".to_owned())), {
        let property = projection.property("type");
        (property.kind(), property.value().clone())
    });

    // An unknown bare name or oversized/NUL name is rejected, changing nothing.
    let too_long = format!("test:{}", "a".repeat(123));
    for name in ["orthographic", "", "test:bad\0name", too_long.as_str()] {
        let kind = projection.set_name(name).err().map(|error| error.kind);
        assert_eq!(Some(ErrorKind::InvalidArgument), kind, "{name:?}");
    }
    assert_eq!(Some("EPSG:3413"), projection.plain_name());
    projection.set_name("identity").unwrap();
    assert_eq!(Some("identity"), projection.plain_name());
    projection.set_name("org.maplibre.mlnrs.plugin.planar").unwrap();
    assert_eq!(Some("org.maplibre.mlnrs.plugin.planar"), projection.plain_name());
    projection.set_name("globe").unwrap();
    assert_eq!(Some("globe"), projection.plain_name());

    projection.set_type(PropertyValue::Constant(definition("globe")));
    assert_eq!(Some("globe"), projection.plain_name());
    assert_eq!(Value::String("globe".to_owned()), *projection.property("type").value());

    // Built-in `identity` and dot-namespaced registered projections convert from their name.
    assert_eq!(Some("identity"), convert(r#"{"type": "identity"}"#).unwrap().plain_name());
    assert_eq!(
        Some("org.maplibre.mlnrs.plugin.planar"),
        convert(r#"{"type": "org.maplibre.mlnrs.plugin.planar"}"#).unwrap().plain_name()
    );
}

#[test]
fn set_property_takes_only_the_type() {
    let mut projection = Projection::new();
    let globe = serde_json::json!("globe");
    assert!(projection.set_property("type", &Convertible::from(&globe), &Functions::with_builtins()).is_none());
    assert_eq!(Some(&definition("globe")), projection.kind().as_constant());
    assert!(projection.set_property("bogus", &Convertible::from(&globe), &Functions::with_builtins()).is_some());
}
