use super::*;
use crate::color::Color;
use crate::expression::EvaluationContext;
use crate::expression::dsl::{format, get, literal_str};
use crate::feature::Value;
use crate::padding::Padding;
use crate::property::evaluated::EvalProp;
use crate::property::scalar::{ConstDefault, ScalarType};
use crate::property::view::DataDriven;
use crate::tests::util::{StubGeometryTileFeature, parse_json, property_map};
use crate::types::{ColorArray, FillExtrusionRoofShapeType, LineJoinType, NumberArray, VariableAnchorOffsetCollection};

fn test_spec(kind: ValueKind, allow_data_expressions: bool) -> PropertySpec {
    let mut flags = PropertyFlags::NONE;
    if allow_data_expressions {
        flags |= PropertyFlags::DATA_DRIVEN;
    }
    if kind.is_interpolated_default() {
        flags |= PropertyFlags::INTERPOLATED;
    }
    let default = match kind {
        ValueKind::Float => ConstDefault::Value(Scalar::Float(0.0)),
        ValueKind::Vec2 => ConstDefault::Value(Scalar::Vec2([0.0, 0.0])),
        ValueKind::Color => ConstDefault::Value(Scalar::Color(Color::NONE)),
        ValueKind::Padding => ConstDefault::Value(Scalar::Padding(Padding::uniform(0.0))),
        ValueKind::NumberArray => ConstDefault::Value(Scalar::NumberArray(NumberArray::empty())),
        ValueKind::ColorArray => ConstDefault::Value(Scalar::ColorArray(ColorArray::empty())),
        ValueKind::Formatted => ConstDefault::Value(Scalar::Formatted(crate::expression::Formatted::empty())),
        ValueKind::VariableAnchorOffsetCollection => {
            ConstDefault::Value(Scalar::VariableAnchorOffsetCollection(VariableAnchorOffsetCollection::empty()))
        }
        _ => ConstDefault::Value(Scalar::Bool(false)),
    };
    PropertySpec::paint("test", kind, default).with_flags(flags)
}

fn convert_with_spec(spec: &PropertySpec, json: &str) -> Result<PropValue, String> {
    let value = parse_json(json);
    convert_prop_value(spec, &Convertible::from(&value), &Functions::with_builtins(), false).map_err(|e| e.message)
}

fn convert_kind(kind: ValueKind, json: &str, allow_data_expressions: bool) -> Result<PropValue, String> {
    convert_with_spec(&test_spec(kind, allow_data_expressions), json)
}

fn eval_prop_expr<T: ScalarType>(prop: &PropValue, cx: &EvaluationContext<'_>, default: T) -> T {
    let expression = Arc::clone(prop.as_expression().expect("expected expression"));
    let eval = EvalProp::PerFeature { expression, default: default.into_scalar() };
    DataDriven::<T>::new(&eval).evaluate(cx)
}

#[test]
fn a_constant_expression_becomes_a_constant() {
    let converted = convert_kind(ValueKind::Vec2, r#"["literal", [1, 2]]"#, false).unwrap();
    assert_eq!(Some(&[1.0, 2.0]), converted.as_constant::<[f32; 2]>());
}

/// A number expression that evaluates to NaN or infinity takes the property's
/// default, whether it folds to a constant or reads the feature.
#[test]
fn non_finite_takes_the_default() {
    let feature = StubGeometryTileFeature::new(property_map(&[
        ("x", Value::Double(-1.0)),
        ("zero", Value::Double(0.0)),
        ("huge", Value::Double(100.0)),
    ]));
    let context = EvaluationContext::from_feature(Some(&feature));
    for json in [
        r#"["sqrt", -1]"#,
        r#"["sqrt", ["get", "x"]]"#,
        r#"["/", 1, 0]"#,
        r#"["/", -1, 0]"#,
        r#"["/", 1, ["get", "zero"]]"#,
        r#"["^", 10, 100]"#,
        r#"["^", 10, ["get", "huge"]]"#,
    ] {
        let converted = convert_kind(ValueKind::Float, json, true).unwrap_or_else(|error| panic!("{json}: {error}"));
        assert_eq!(eval_prop_expr(&converted, &context, 16.0_f32), 16.0, "{json}");
    }
}

#[test]
fn an_invalid_value_is_refused_with_a_reason() {
    for (json, error) in [
        (r#"{"stops":[]}"#, "function must have at least one stop"),
        (r#"{"stops":[1]}"#, "function stop must be an array"),
        (r#"{"stops":[[]]}"#, "function stop must have two elements"),
        (r#"{"stops":[[0,1,2]]}"#, "function stop must have two elements"),
        (r#"{"stops":[[0,"x"]]}"#, "Expected number but found string instead."),
        ("{}", "function value must specify stops"),
        ("[]", "value must be a number"),
        (r#"{"stops":[[0,0]],"base":false}"#, "function base must be a number"),
        (r#"{"stops":[[0,0]],"default":"x"}"#, r#"wrong type for "default": value must be a number"#),
        (r#"["get", "x"]"#, "data expressions not supported"),
    ] {
        assert_eq!(Err(error.to_owned()), convert_kind(ValueKind::Float, json, false).map(|_| ()), "{json}");
    }
    assert!(convert_kind(ValueKind::Float, r#"{"stops":[[-1,-1]]}"#, false).is_ok());
}

/// A roof shape that the spec doesn't have is a flat roof, as a constant and
/// as what an expression gives a feature, rather than an error.
#[test]
fn a_roof_shape_the_spec_lacks_is_flat() {
    let spec = crate::layers::FILL_EXTRUSION_LAYOUT_SCHEMA
        .get(crate::layers::fill_extrusion_layer_properties::layout_slots::FILL_EXTRUSION_ROOF_SHAPE)
        .unwrap();
    let constant =
        |json: &str| convert_with_spec(spec, json).map(|v| v.as_constant::<FillExtrusionRoofShapeType>().copied());
    assert_eq!(constant(r#""gabled""#), Ok(Some(FillExtrusionRoofShapeType::Gabled)));
    assert_eq!(constant(r#""onion""#), Ok(Some(FillExtrusionRoofShapeType::Flat)));
    assert_eq!(constant("3"), Err("value must be a string".to_owned()));

    let by_feature = convert_with_spec(spec, r#"["get", "shape"]"#).unwrap();
    let shape = |name: &str| {
        let feature = StubGeometryTileFeature::new(property_map(&[("shape", Value::String(name.to_owned()))]));
        let context = EvaluationContext::from_feature(Some(&feature));
        eval_prop_expr(&by_feature, &context, FillExtrusionRoofShapeType::Flat)
    };
    assert_eq!(shape("hipped"), FillExtrusionRoofShapeType::Hipped);
    assert_eq!(shape("onion"), FillExtrusionRoofShapeType::Flat);
}

/// A formatted property's identity function formats the property it reads.
#[test]
fn a_formatted_identity_function_formats_the_property() {
    let converted = convert_kind(ValueKind::Formatted, r#"{"property": "name", "type": "identity"}"#, true).unwrap();
    assert_eq!(
        converted.as_expression().unwrap().expression().serialize(),
        format(get(literal_str("name"))).serialize()
    );
}

/// An identity function's `default` replaces a feature value that doesn't
/// convert to the property's type, not only a missing one.
#[test]
fn an_identity_default_replaces_a_value_that_doesnt_convert() {
    let feature = StubGeometryTileFeature::new(property_map(&[("p", Value::String("bogus".to_owned()))]));
    let context = EvaluationContext::from_feature(Some(&feature));

    let join_spec = PropertySpec::layout_enum("line-join", LineJoinType::Miter as u16, LineJoinType::SPEC)
        .with_flags(PropertyFlags::DATA_DRIVEN);
    let join = convert_with_spec(&join_spec, r#"{"type": "identity", "property": "p", "default": "bevel"}"#).unwrap();
    assert_eq!(eval_prop_expr(&join, &context, LineJoinType::Miter), LineJoinType::Bevel);

    let default = parse_json(r#"["left", [1, 2]]"#);
    let default = convert::<VariableAnchorOffsetCollection>(&Convertible::from(&default), &mut Error::default());
    let offsets = convert_kind(
        ValueKind::VariableAnchorOffsetCollection,
        r#"{"type": "identity", "property": "p", "default": ["left", [1, 2]]}"#,
        true,
    )
    .unwrap();
    let evaluated = eval_prop_expr(&offsets, &context, VariableAnchorOffsetCollection::default());
    assert_eq!(Some(evaluated), default);
}

/// A property's `interpolated` decides whether a zoom function without a
/// type blends or steps, and a scalar coerces to `numberArray` and
/// `colorArray` but not to `line-dasharray`.
#[test]
fn array_properties_interpolate_and_coerce_as_their_spec_says() {
    use crate::layer::Layer;
    use crate::layers::hillshade_layer_properties::paint_slots;
    use crate::layers::{LineLayoutStyle, LinePaintStyle};
    use crate::tests::util::new_layer;

    let set = |layer: &mut Layer, name: &str, json: &str| {
        let value = parse_json(json);
        layer.set_property(name, &Convertible::from(&value), None)
    };

    // Hillshade's numberArray and colorArray coerce scalars and interpolate.
    let mut hillshade = new_layer("hillshade", "h", "dem");
    for (property, json) in [
        ("hillshade-illumination-direction", "180"),
        ("hillshade-illumination-altitude", r#"["interpolate", ["linear"], ["zoom"], 0, 10, 10, 50]"#),
        ("hillshade-highlight-color", r##""#ff0000""##),
        ("hillshade-shadow-color", r#"{"stops": [[0, ["black", "white"]], [10, ["white", "black"]]]}"#),
    ] {
        assert!(set(&mut hillshade, property, json).is_none(), "{property}: {json}");
    }
    let paint = hillshade.style().paint();
    assert_eq!(
        paint.slot(paint_slots::HILLSHADE_ILLUMINATION_DIRECTION).as_constant::<NumberArray>(),
        Some(&NumberArray::new(vec![180.0]))
    );
    assert_eq!(
        eval_prop_expr(
            paint.slot(paint_slots::HILLSHADE_ILLUMINATION_ALTITUDE),
            &EvaluationContext::new(5.0),
            NumberArray::default()
        ),
        NumberArray::new(vec![30.0])
    );
    let gray = Color::rgba(0.5, 0.5, 0.5, 1.0);
    assert_eq!(
        eval_prop_expr(
            paint.slot(paint_slots::HILLSHADE_SHADOW_COLOR),
            &EvaluationContext::new(5.0),
            ColorArray::default()
        ),
        ColorArray::new(vec![gray, gray])
    );

    // A property that doesn't interpolate steps through a zoom function
    // without a type and refuses an exponential one, and `line-dasharray`
    // refuses a bare number.
    let mut line = new_layer("line", "l", "src");
    assert!(set(&mut line, "line-dasharray", "2").is_some());
    for (property, stops) in
        [("line-dasharray", r"[[0, [1, 1]], [10, [4, 4]]]"), ("line-sort-key", "[[0, 0], [10, 10]]")]
    {
        assert!(
            set(&mut line, property, &format!(r#"{{"type": "exponential", "stops": {stops}}}"#)).is_some(),
            "{property} refuses an exponential function"
        );
        assert!(
            set(&mut line, property, &format!(r#"{{"stops": {stops}}}"#)).is_none(),
            "{property} steps through a function without a type"
        );
    }
    let line_paint = LinePaintStyle::new(line.style().paint());
    let line_layout = LineLayoutStyle::new(line.style().layout());
    assert_eq!(
        eval_prop_expr(line_paint.line_dasharray(), &EvaluationContext::new(5.0), Vec::<f32>::new()),
        vec![1.0, 1.0]
    );
    assert_eq!(eval_prop_expr(line_layout.line_sort_key(), &EvaluationContext::new(5.0), -1.0_f32), 0.0);

    // The arrays' implicit coercions keep their operators' names, and an
    // interpolated colorArray keeps its exact colors through serializing and
    // parsing again.
    let global = convert_kind(ValueKind::NumberArray, r#"["global-state", "altitude"]"#, false).unwrap();
    assert_eq!(global.as_expression().unwrap().expression().operator(), "to-number-array");
    let global = convert_kind(ValueKind::ColorArray, r#"["global-state", "highlight"]"#, false).unwrap();
    assert_eq!(global.as_expression().unwrap().expression().operator(), "to-color-array");
    let color_array_spec = test_spec(ValueKind::ColorArray, false);
    let interpolated = convert_with_spec(
        &color_array_spec,
        r#"["interpolate", ["linear"], ["zoom"], 0, ["rgba", 127.5, 127.5, 127.5, 1], 10, "white"]"#,
    )
    .unwrap();
    let before = eval_prop_expr(&interpolated, &EvaluationContext::new(0.0), ColorArray::default());
    let serialized = interpolated.as_expression().unwrap().expression().serialize();
    let reparsed =
        convert_prop_value(&color_array_spec, &Convertible::from(&serialized), &Functions::with_builtins(), false)
            .unwrap();
    assert_eq!(before, ColorArray::new(vec![gray]));
    assert_eq!(eval_prop_expr(&reparsed, &EvaluationContext::new(0.0), ColorArray::default()), before);
}

/// Wide-gamut stops and `["rgba", ...]` stops preserve exact interpolation and
/// channel values across JSON serialization round-trips on both `color` and
/// `colorArray` properties, while `to-string` stays clipped to integer sRGB.
#[test]
fn wide_gamut_and_rgba_stops_round_trip_through_json() {
    use crate::expression::value::{Value as ExprValue, to_string};

    let color_spec = test_spec(ValueKind::Color, false);
    let color_array_spec = test_spec(ValueKind::ColorArray, false);

    for op in ["interpolate", "interpolate-hcl", "interpolate-lab", "interpolate-oklch", "interpolate-oklab"] {
        let color_json = format!(
            r#"["{op}", ["linear"], ["zoom"], 0, "color(display-p3 0 1 0)", 10, "color(display-p3 -0.1 -0.1 -0.1)"]"#
        );
        let original = convert_with_spec(&color_spec, &color_json).unwrap();
        let serialized = original.as_expression().unwrap().expression().serialize();
        let reparsed =
            convert_prop_value(&color_spec, &Convertible::from(&serialized), &Functions::with_builtins(), false)
                .unwrap();
        assert_eq!(reparsed.as_expression().unwrap().expression().serialize(), serialized, "{op}");
        for zoom in [0.0, 5.0, 10.0] {
            let cx = EvaluationContext::new(zoom);
            assert_eq!(
                eval_prop_expr(&reparsed, &cx, Color::default()),
                eval_prop_expr(&original, &cx, Color::default()),
                "{op} color at zoom {zoom}"
            );
        }

        let array_json = format!(
            r#"["{op}", ["linear"], ["zoom"], 0, ["literal", ["color(display-p3 0 1 0)", "rgba(9,0,0,0.2)"]], 10, ["literal", ["white", "color(display-p3 0 1 0 / 0)"]]]"#
        );
        let original = convert_with_spec(&color_array_spec, &array_json).unwrap();
        let serialized = original.as_expression().unwrap().expression().serialize();
        let reparsed =
            convert_prop_value(&color_array_spec, &Convertible::from(&serialized), &Functions::with_builtins(), false)
                .unwrap();
        assert_eq!(reparsed.as_expression().unwrap().expression().serialize(), serialized, "{op}");
        for zoom in [0.0, 5.0, 10.0] {
            let cx = EvaluationContext::new(zoom);
            assert_eq!(
                eval_prop_expr(&reparsed, &cx, ColorArray::default()),
                eval_prop_expr(&original, &cx, ColorArray::default()),
                "{op} colorArray at zoom {zoom}"
            );
        }
    }

    // `["rgba", 9, 0, 0, 0.2]` matches `"rgba(9,0,0,0.2)"` bit-for-bit across
    // `ColorArray` round-trips.
    let rgba_expr = convert_with_spec(
        &color_array_spec,
        r#"["interpolate", ["linear"], ["zoom"], 0, ["rgba", 9, 0, 0, 0.2], 10, "white"]"#,
    )
    .unwrap();
    let expected = ColorArray::new(vec![Color::parse("rgba(9,0,0,0.2)").unwrap()]);
    let serialized = rgba_expr.as_expression().unwrap().expression().serialize();
    let reparsed =
        convert_prop_value(&color_array_spec, &Convertible::from(&serialized), &Functions::with_builtins(), false)
            .unwrap();
    assert_eq!(eval_prop_expr(&rgba_expr, &EvaluationContext::new(0.0), ColorArray::default()), expected);
    assert_eq!(eval_prop_expr(&reparsed, &EvaluationContext::new(0.0), ColorArray::default()), expected);

    // `to-string` of a `ColorArray` stays sRGB-clipped with integer channels.
    let wide = ColorArray::new(vec![
        Color::parse("color(display-p3 0 1 0)").unwrap(),
        Color::parse("rgba(127.4, 0, 0, 0.5)").unwrap(),
    ]);
    assert_eq!(to_string(&ExprValue::ColorArray(wide)), r#"["rgba(0,255,0,1)","rgba(127,0,0,0.5)"]"#);
}

/// A padding and a transition between two projections are arrays in JSON,
/// which an expression takes for a call unless `literal` holds them.
#[test]
fn padding_and_projection_literals_round_trip_through_json() {
    use crate::types::ProjectionDefinition;

    let padding_spec = test_spec(ValueKind::Padding, false);
    let original =
        convert_with_spec(&padding_spec, r#"["step", ["zoom"], ["literal", [4, 4, 4, 4]], 10, ["literal", [2, 1]]]"#)
            .unwrap();
    let serialized = original.as_expression().unwrap().expression().serialize();
    let reparsed =
        convert_prop_value(&padding_spec, &Convertible::from(&serialized), &Functions::with_builtins(), false).unwrap();
    for (zoom, padding) in [(0.0, Padding::uniform(4.0)), (10.0, Padding::new(2.0, 1.0, 2.0, 1.0))] {
        let cx = EvaluationContext::new(zoom);
        assert_eq!(eval_prop_expr(&original, &cx, Padding::default()), padding, "zoom {zoom}");
        assert_eq!(eval_prop_expr(&reparsed, &cx, Padding::default()), padding, "zoom {zoom}");
    }

    let proj_json =
        parse_json(r#"["step", ["zoom"], ["literal", ["mercator", "vertical-perspective", 0.5]], 10, "mercator"]"#);
    let options = ParseOptions { allow_data_expressions: false, convert_tokens: false, interpolated: true };
    let functions = Functions::with_builtins();
    let mut err = Error::default();
    let ParsedTyped::Expression { expr: orig_expr, .. } =
        parse_typed_value::<ProjectionDefinition>(&Convertible::from(&proj_json), options, &functions, &mut err)
            .unwrap()
    else {
        panic!("expected expression");
    };
    let serialized = orig_expr.serialize();
    let ParsedTyped::Expression { expr: reparsed_expr, .. } =
        parse_typed_value::<ProjectionDefinition>(&Convertible::from(&serialized), options, &functions, &mut err)
            .unwrap()
    else {
        panic!("expected reparsed expression");
    };
    let between = ProjectionDefinition::between("mercator", "vertical-perspective", 0.5);
    for (zoom, projection) in [(0.0, between), (10.0, ProjectionDefinition::new("mercator"))] {
        let cx = EvaluationContext::new(zoom);
        assert_eq!(ProjectionDefinition::evaluate(&orig_expr, &cx), Some(projection.clone()), "zoom {zoom}");
        assert_eq!(ProjectionDefinition::evaluate(&reparsed_expr, &cx), Some(projection), "zoom {zoom}");
    }
}

/// `["elevation"]` reads in the properties whose spec gives it, and fails in
/// the others, which have no elevation to give it.
#[test]
fn only_the_properties_that_give_the_elevation_read_it() {
    use crate::tests::util::new_layer;
    let color = r##"["interpolate", ["linear"], ["elevation"], 0, "#000000", 10, "#ffffff"]"##;
    for (layer_type, name, json, reads) in [
        ("fill-extrusion", "fill-extrusion-color", color, true),
        ("color-relief", "color-relief-color", color, true),
        ("fill-extrusion", "fill-extrusion-height", r#"["elevation"]"#, false),
        ("fill", "fill-color", color, false),
        ("line", "line-gradient", color, false),
        ("heatmap", "heatmap-color", color, false),
    ] {
        let mut layer = new_layer(layer_type, layer_type, "source");
        let value = parse_json(json);
        let error = layer.set_property(name, &Convertible::from(&value), None);
        if reads {
            assert!(error.is_none(), "{name}: {error:?}");
        } else {
            assert_eq!(
                error.map(|error| error.message),
                Some(r#""elevation" expressions not supported"#.to_owned()),
                "{name}"
            );
        }
    }
}
