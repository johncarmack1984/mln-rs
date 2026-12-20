use crate::color::Color;
use crate::expression::value::to_feature_value;
use crate::expression::{Formatted, Image, Value as ExpressionValue};
use crate::feature::Value;
use crate::geo::LatLng;
use crate::padding::Padding;
use crate::property::color_ramp::ColorRampPropertyValue;
use crate::property::expression::PropertyExpressionBase;
use crate::property::table::{Kind, StyleProperty};
use crate::property::transition::PropertyTransition;
use crate::property::value::PropertyValue;
use crate::types::{ColorArray, NumberArray, Position, ProjectionDefinition, Rotation, VariableAnchorOffsetCollection};

/// Makes a `Value` from a style value.
pub(crate) trait ValueFactory {
    fn make_value(&self) -> Value;
}

impl ValueFactory for Color {
    fn make_value(&self) -> Value {
        Value::String(self.serialize_string())
    }
}

impl ValueFactory for Padding {
    fn make_value(&self) -> Value {
        self.serialize()
    }
}

impl ValueFactory for ProjectionDefinition {
    fn make_value(&self) -> Value {
        self.serialize()
    }
}

impl ValueFactory for VariableAnchorOffsetCollection {
    fn make_value(&self) -> Value {
        self.serialize()
    }
}

impl ValueFactory for NumberArray {
    fn make_value(&self) -> Value {
        self.serialize()
    }
}

impl ValueFactory for ColorArray {
    fn make_value(&self) -> Value {
        self.serialize()
    }
}

/// Widened to a double.
impl ValueFactory for f32 {
    fn make_value(&self) -> Value {
        Value::Double(f64::from(*self))
    }
}

impl ValueFactory for f64 {
    fn make_value(&self) -> Value {
        Value::Double(*self)
    }
}

impl ValueFactory for bool {
    fn make_value(&self) -> Value {
        Value::Bool(*self)
    }
}

impl ValueFactory for String {
    fn make_value(&self) -> Value {
        Value::String(self.clone())
    }
}

/// The spherical coordinates as an array.
impl ValueFactory for Position {
    fn make_value(&self) -> Value {
        self.spherical().make_value()
    }
}

impl ValueFactory for Rotation {
    fn make_value(&self) -> Value {
        Value::Double(self.angle())
    }
}

/// `[longitude, latitude]`, as the style spec writes a coordinate.
impl ValueFactory for LatLng {
    fn make_value(&self) -> Value {
        Value::Array(vec![Value::Double(self.longitude()), Value::Double(self.latitude())])
    }
}

/// The image's ID.
impl ValueFactory for Image {
    fn make_value(&self) -> Value {
        Value::String(self.id().to_owned())
    }
}

/// The constant `format` expression that makes the text. A plain string could
/// parse back as a `{token}` expression.
impl ValueFactory for Formatted {
    fn make_value(&self) -> Value {
        to_feature_value(&ExpressionValue::Formatted(self.clone()))
    }
}

/// An array of the elements' values.
impl<T: ValueFactory, const N: usize> ValueFactory for [T; N] {
    fn make_value(&self) -> Value {
        Value::Array(self.iter().map(ValueFactory::make_value).collect())
    }
}

impl<T: ValueFactory> ValueFactory for Vec<T> {
    fn make_value(&self) -> Value {
        Value::Array(self.iter().map(ValueFactory::make_value).collect())
    }
}

pub(crate) fn make_value<T: ValueFactory>(arg: &T) -> Value {
    arg.make_value()
}

#[inline(never)]
fn make_expression_style_property(expr: &PropertyExpressionBase) -> StyleProperty {
    StyleProperty::new(expr.expression().serialize(), Kind::Expression)
}

pub(crate) fn make_style_property<T: ValueFactory>(value: &PropertyValue<T>) -> StyleProperty {
    match value {
        PropertyValue::Undefined => StyleProperty::default(),
        PropertyValue::Constant(t) => StyleProperty::new(make_value(t), Kind::Constant),
        PropertyValue::Expression(fn_) => make_expression_style_property(fn_),
    }
}

#[must_use]
pub(crate) fn make_transition_style_property(value: &PropertyTransition) -> StyleProperty {
    if !value.is_defined() {
        return StyleProperty::default();
    }
    StyleProperty::new(value.serialize(), Kind::Transition)
}

#[must_use]
pub(crate) fn make_color_ramp_style_property(value: &ColorRampPropertyValue) -> StyleProperty {
    match value.expression() {
        Some(expression) => StyleProperty::new(expression.serialize(), Kind::Expression),
        None => StyleProperty::default(),
    }
}
