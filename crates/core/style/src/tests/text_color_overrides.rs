//! A formatted section's `text-color` overriding a symbol layer's.

use std::sync::Arc;

use super::util::{StubGeometryTileFeature, parse_json, property_map};
use crate::collections::VecSet;
use crate::color::Color;
use crate::conversion::Convertible;
use crate::expression::dsl::{get_str, string, to_color};
use crate::expression::formatted::{Formatted, FormattedSection};
use crate::expression::value::{ObjectType, Value};
use crate::expression::{Dependency, EvaluationContext, Functions, GlobalStateMap, ParsingContext, Type};
use crate::feature::Value as FeatureValue;
use crate::layer::{LayerStyle, StyleLayerType};
use crate::layers::symbol_layer::{SymbolLayerPaintPropertyOverrides, format_section_override};
use crate::layers::symbol_layer_properties::{layout_slots, paint_slots};
use crate::layers::{SYMBOL_LAYOUT_SCHEMA, SYMBOL_PAINT_SCHEMA, Symbol, SymbolPaint};
use crate::property::convert::convert_prop_value;
use crate::property::evaluated::EvalProp;
use crate::property::expression::{PropertyExpressionInner, StyleExpr};
use crate::property::scalar::{Scalar, ValueKind};
use crate::property::set::LayoutValues;
use crate::property::value::PropValue;
use crate::property::view::DataDriven;

fn text_color_override(default: &PropValue) -> StyleExpr {
    Arc::clone(format_section_override(default, "text-color".to_owned()).as_expression().unwrap())
}

fn eval_color(expression: &StyleExpr, cx: &EvaluationContext<'_>, default: Color) -> Color {
    let eval = EvalProp::PerFeature { expression: Arc::clone(expression), default: Scalar::Color(default) };
    DataDriven::<Color>::new(&eval).evaluate(cx)
}

fn label_color_state() -> Arc<GlobalStateMap> {
    Arc::new(GlobalStateMap::from([("labelColor".to_owned(), FeatureValue::String("red".to_owned()))]))
}

fn label_color_expression() -> StyleExpr {
    let json = parse_json(r#"["to-color", ["global-state", "labelColor"]]"#);
    let mut ctx = ParsingContext::with_expected(&Functions::with_builtins(), Type::Color);
    PropertyExpressionInner::from_expr(ctx.parse_expression(&Convertible::from(&json), None).unwrap(), ValueKind::Color)
}

fn feature_color() -> PropValue {
    PropValue::Expression(PropertyExpressionInner::from_expr(
        to_color(string(get_str("color"), None), None),
        ValueKind::Color,
    ))
}

/// A section's `text-color` wins; elsewhere the layer's own value shows,
/// with the global state it captured where the evaluation carries none.
#[test]
fn a_section_overrides_the_layers_text_color() {
    let red_feature = StubGeometryTileFeature::new(property_map(&[("color", FeatureValue::String("red".to_owned()))]));
    let blue_section = Value::Object(ObjectType::from([("text-color".to_owned(), Value::Color(Color::blue()))]));
    let plain = EvaluationContext::from_feature(Some(&red_feature));
    let in_section = plain.with_formatted_section(Some(&blue_section));

    let mut captured = label_color_expression();
    Arc::make_mut(&mut captured).capture_global_state(Some(label_color_state()));
    for (default, plain_color) in [
        (PropValue::Constant(Scalar::Color(Color::green())), Color::green()),
        (feature_color(), Color::red()),
        (PropValue::Expression(captured), Color::red()),
    ] {
        let expression = text_color_override(&default);
        assert_eq!(eval_color(&expression, &plain, Color::default()), plain_color);
        assert_eq!(eval_color(&expression, &in_section, Color::default()), Color::blue());
    }

    // An override reads each feature's section, even over a constant.
    let constant = text_color_override(&PropValue::Constant(Scalar::Color(Color::green())));
    assert_eq!(constant.dependencies(), Dependency::OVERRIDE | Dependency::FEATURE);
}

#[test]
fn overrides_differ_by_their_default_and_property() {
    let override_of = |default: PropValue, property: &str| format_section_override(&default, property.to_owned());
    let red_text = override_of(PropValue::Constant(Scalar::Color(Color::red())), "text-color");
    let green_text = override_of(PropValue::Constant(Scalar::Color(Color::green())), "text-color");
    assert_ne!(red_text, green_text);
    assert_ne!(green_text, override_of(PropValue::Constant(Scalar::Color(Color::green())), "text-halo-color"));
    assert_ne!(red_text, override_of(feature_color(), "text-color"));
    assert_eq!(red_text, override_of(PropValue::Constant(Scalar::Color(Color::red())), "text-color"));
}

/// A `text-field` whose section overrides `text-color`.
fn overridden_text_field() -> LayoutValues {
    let mut formatted = Formatted::from_plain("");
    formatted.sections.push(FormattedSection::new("section text".to_owned(), None, None, Some(Color::green())));
    let mut layout = LayoutValues::new(&SYMBOL_LAYOUT_SCHEMA);
    *layout.get_mut(layout_slots::TEXT_FIELD).unwrap() = PropValue::Constant(Scalar::Formatted(formatted));
    layout
}

/// A `text-field` overrides `text-color` where a section of it sets one: a
/// constant's section, a `format` section, or one nested in another
/// expression.
#[test]
fn a_text_field_overrides_text_color_where_a_section_sets_it() {
    let spec = SYMBOL_LAYOUT_SCHEMA.get(layout_slots::TEXT_FIELD).unwrap();
    let field = |json: &str| {
        convert_prop_value(spec, &Convertible::from(&parse_json(json)), &Functions::with_builtins(), false)
            .unwrap_or_else(|error| panic!("{json}: {}", error.message))
    };
    let overrides = SymbolLayerPaintPropertyOverrides::has_overrides;
    assert!(!overrides(&PropValue::Undefined));
    assert!(!overrides(&PropValue::Constant(Scalar::Formatted(Formatted::from_plain("")))));
    assert!(overrides(overridden_text_field().slot(layout_slots::TEXT_FIELD)));
    for (json, expected) in [
        (r#"["format", ["get", "name"], {}]"#, false),
        (r#"["format", ["get", "name"], {"text-color": "red"}]"#, true),
        (
            r#"["match", ["get", "x"], "a", ["format", "first", {}], ["format", "second", {"text-color": "blue"}]]"#,
            true,
        ),
        (r#"["match", ["get", "x"], "a", ["format", "first", {}], ["format", "second", {}]]"#, false),
    ] {
        let value = field(json);
        assert_eq!(overrides(&value), expected, "{json}");
        let expression = Arc::clone(value.as_expression().expect("an expression"));
        assert_eq!(overrides(&per_feature_formatted(expression)), expected, "{json} evaluated");
    }
}

fn per_feature_formatted(expression: StyleExpr) -> EvalProp {
    EvalProp::PerFeature { expression, default: Scalar::Formatted(Formatted::default()) }
}

/// While a section may override it, a change of the paint `text-color` is a
/// layout change.
#[test]
fn an_overridable_text_color_change_is_a_layout_change() {
    let mut current = LayerStyle::new(Arc::new(Symbol), String::new(), String::new());
    let mut updated = current.clone();
    current.paint_mut().get_mut(paint_slots::TEXT_COLOR).unwrap().value =
        PropValue::Constant(Scalar::Color(Color::green()));
    updated.paint_mut().get_mut(paint_slots::TEXT_COLOR).unwrap().value =
        PropValue::Constant(Scalar::Color(Color::green()));
    assert!(!current.layout_difference(&updated));

    // Without section overrides, a constant text-color change does not relayout.
    current.paint_mut().get_mut(paint_slots::TEXT_COLOR).unwrap().value =
        PropValue::Constant(Scalar::Color(Color::red()));
    assert!(!current.layout_difference(&updated));

    // With section overrides, the same constant text-color change triggers layout diff.
    let overridden = overridden_text_field();
    *current.layout_mut() = overridden.clone();
    *updated.layout_mut() = overridden;
    assert!(current.layout_difference(&updated));
    updated.paint_mut().get_mut(paint_slots::TEXT_COLOR).unwrap().value =
        PropValue::Constant(Scalar::Color(Color::red()));
    assert!(!current.layout_difference(&updated));
}

/// A `text-color` that reads only global state, evaluated to a constant,
/// keeps that dependency, its keys and the state under the override.
#[test]
fn an_overridden_global_state_text_color_keeps_its_state() {
    let mut style = LayerStyle::new(Arc::new(Symbol), String::new(), String::new());
    *style.layout_mut() = overridden_text_field();
    style.paint_mut().get_mut(paint_slots::TEXT_COLOR).unwrap().value = PropValue::Expression(label_color_expression());
    let mut parameters = crate::property::evaluation::PropertyEvaluationParameters::new(0.0);
    parameters.global_state = Some(label_color_state());
    let paint = Symbol
        .paint_for_evaluation(&style)
        .untransitioned(&SYMBOL_PAINT_SCHEMA)
        .evaluate(&SYMBOL_PAINT_SCHEMA, &parameters);

    let text_color = SymbolPaint::new(&paint).text_color();
    let EvalProp::PerFeature { expression, .. } = text_color.raw() else {
        panic!("not per feature: {:?}", text_color.raw());
    };
    assert!(expression.dependencies().intersects(Dependency::GLOBAL_STATE));
    assert_eq!(expression.global_state_refs(), Some(&VecSet::from(["labelColor".to_owned()])));
    let feature = StubGeometryTileFeature::new(property_map(&[]));
    assert_eq!(text_color.evaluate(&EvaluationContext::with_zoom_feature(0.0, Some(&feature))), Color::red());
}
