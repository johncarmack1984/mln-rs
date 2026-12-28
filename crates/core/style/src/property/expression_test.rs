use super::*;
use crate::conversion::Convertible;
use crate::expression::dsl::{get_str, literal, number};
use crate::expression::{Functions, ParsingContext, Type};
use crate::feature::Value as FeatureValue;
use crate::tests::util::{StubGeometryTileFeature, property_map};

/// Where the expression fails, as `number` does on a string, the property
/// takes the default it's evaluated with.
#[test]
fn falls_back_to_the_given_default_where_evaluation_fails() {
    let no_default = PropertyExpression::<f32>::from_expr(number(get_str("property"), None));
    let with_default =
        PropertyExpression::<f32>::from_expr(number(get_str("property"), Some(literal(Value::Number(0.0)))));
    for (value, expression, evaluated) in [
        (FeatureValue::Uint(1), &with_default, 1.0),
        (FeatureValue::Double(1.0), &with_default, 1.0),
        (FeatureValue::String("1".into()), &with_default, 0.0),
        (FeatureValue::String("1".into()), &no_default, 2.0),
    ] {
        let feature = StubGeometryTileFeature::new(property_map(&[("property", value.clone())]));
        assert_eq!(expression.evaluate(&EvaluationContext::from_feature(Some(&feature)), 2.0), evaluated, "{value:?}");
    }
}

/// The global state an evaluation carries wins; the captured one serves an
/// evaluation that carries none.
#[test]
fn captured_global_state_serves_where_the_evaluation_carries_none() {
    let functions = Functions::with_builtins();
    let json = serde_json::json!(["to-number", ["global-state", "width"]]);
    let mut ctx = ParsingContext::with_expected(&functions, Type::Number);
    let mut expression =
        PropertyExpression::<f32>::from_expr(ctx.parse_expression(&Convertible::from(&json), None).unwrap());
    assert_eq!(expression.global_state_refs(), Some(&VecSet::from(["width".to_owned()])));
    let width = |width: f64| GlobalStateMap::from([("width".to_owned(), FeatureValue::Double(width))]);

    assert_eq!(expression.evaluate(&EvaluationContext::new(0.0), 0.0), 0.0);
    assert_eq!(expression.evaluate(&EvaluationContext::new(0.0).with_global_state(Some(&width(3.0))), 0.0), 3.0);
    expression.capture_global_state(Some(Arc::new(width(3.0))));
    assert_eq!(expression.evaluate(&EvaluationContext::new(0.0), 0.0), 3.0);
    assert_eq!(expression.evaluate(&EvaluationContext::new(0.0).with_global_state(Some(&width(7.0))), 0.0), 7.0);

    let plain = PropertyExpression::<f32>::from_expr(number(get_str("width"), None));
    assert_eq!(plain.global_state_refs(), None);
}

/// Cached zoom interpolators produce the same interpolation factors before
/// and after wire round-tripping across linear, exponential, cubic-bezier,
/// nested `let`, and `step` zoom curves.
#[test]
fn zoom_interpolation_factor_survives_wire_round_trip() {
    let functions = Functions::with_builtins();
    let registry = crate::registry::StyleRegistry::with_builtins();
    let levels = Range::new(0.0, 2.0);
    let bezier = CubicBezierInterpolator::new(0.25, 0.1, 0.25, 1.0);
    let expected_bezier = bezier.solve(0.5) as f32;

    for (json, expected) in [
        (serde_json::json!(["interpolate", ["linear"], ["zoom"], 0, 0, 2, 10]), 0.5_f32),
        (serde_json::json!(["interpolate", ["exponential", 2], ["zoom"], 0, 0, 2, 10]), (1.0_f64 / 3.0) as f32),
        (
            serde_json::json!(["interpolate", ["cubic-bezier", 0.25, 0.1, 0.25, 1.0], ["zoom"], 0, 0, 2, 10]),
            expected_bezier,
        ),
        (
            serde_json::json!(["let", "s", 2, ["interpolate", ["exponential", 2], ["zoom"], 0, 0, 2, ["var", "s"]]]),
            (1.0_f64 / 3.0) as f32,
        ),
        (serde_json::json!(["step", ["zoom"], 0, 1, 10]), 0.0_f32),
    ] {
        let mut ctx = ParsingContext::with_expected(&functions, Type::Number);
        let parsed = ctx.parse_layer_property_expression(&Convertible::from(&json)).unwrap();
        let expression = PropertyExpression::<f32>::from_expr(parsed);
        assert_eq!(expression.interpolation_factor(levels, 1.0), expected, "{json}");

        let encoded = mln_wire::to_vec(&expression).unwrap();
        let decoded: PropertyExpression<f32> = mln_wire::from_slice_in(&encoded, &*registry).unwrap();
        assert_eq!(decoded.interpolation_factor(levels, 1.0), expected, "{json} after wire");
    }
}
