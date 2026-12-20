use std::sync::Arc;

use crate::conversion::to_value::ValueFactory;
use crate::conversion::{Converter, Convertible, Error};
use crate::expression::{EvaluationContext, Expr, Functions, Type, Value, ValueConverter};
use crate::feature;
use crate::property::convert::{Parsed, parse_property_for_info};
use crate::property::expression::PropertyExpression;
use crate::property::table::PropertyInfo;
use crate::property::value::PropertyValue;

/// A roof's main slope bearing or the orientation of its ridge.
#[derive(Clone, Copy, Debug, Default, PartialEq, mln_wire::Wire)]
pub enum RoofDirection {
    /// Follow the footprint, which may have several wings.
    #[default]
    Undefined,
    /// Main slope downhill in degrees clockwise from north.
    Bearing(f32),
    /// Ridge along the long axis of the footprint's minimum-area rectangle.
    Along,
    /// Ridge perpendicular to that axis.
    Across,
}

impl RoofDirection {
    fn orientation(s: &str) -> Option<Self> {
        match s {
            "along" => Some(Self::Along),
            "across" => Some(Self::Across),
            _ => None,
        }
    }

    fn invalid() -> Error {
        Error::new("expected a roof bearing in degrees, 'along' or 'across'")
    }

    fn extended(value: &Convertible<'_>) -> Result<Self, Error> {
        value
            .to_double()
            .map(|d| Self::Bearing(d as f32))
            .or_else(|| Self::orientation(&value.to_string()?))
            .ok_or_else(Self::invalid)
    }

    /// In an opted-in style a feature property can hold either a bearing
    /// or an orientation. A number assertion on a get would lose the latter.
    pub(crate) fn parse_experimental(
        value: &Convertible<'_>,
        info: &PropertyInfo,
        functions: &Arc<Functions>,
    ) -> Result<PropertyValue<Self>, Error> {
        let default = |v: &Convertible<'_>, error: &mut Error| {
            Self::extended(v).map(|d| d.to_expression_value()).map_err(|e| *error = e).ok()
        };
        match parse_property_for_info(value, || Type::Value, default, info, functions)? {
            Parsed::Undefined => Ok(PropertyValue::Undefined),
            Parsed::Constant => Self::extended(value).map(PropertyValue::Constant),
            Parsed::Expression(base, fallback) => {
                if let Some(literal) = base.expression().literal_value() {
                    return Self::from_expression_value(literal).map(PropertyValue::Constant).ok_or_else(Self::invalid);
                }
                if !matches!(base.expression().ty(), Type::Number | Type::String | Type::Value) {
                    return Err(Self::invalid());
                }
                Ok(PropertyValue::Expression(PropertyExpression::from_parts(base, fallback)))
            }
        }
    }
}

impl Converter for RoofDirection {
    fn convert(value: &Convertible<'_>, error: &mut Error) -> Option<Self> {
        if let Some(s) = value.to_string().filter(|s| Self::orientation(s).is_some()) {
            *error = Error::new(format!("enable experimental style features to use roof direction '{s}'"));
            return None;
        }
        f32::convert(value, error).map(Self::Bearing)
    }
}

impl ValueConverter for RoofDirection {
    fn expression_type() -> Type {
        Type::Number
    }

    fn evaluate(expression: &Expr, context: &EvaluationContext<'_>) -> Option<Self> {
        if expression.has_type(&Type::Number) {
            return f32::evaluate(expression, context).map(Self::Bearing);
        }
        Self::from_expression_value(&expression.evaluate(context).ok()?)
    }

    fn to_expression_value(&self) -> Value {
        match self {
            Self::Undefined => Value::Null,
            Self::Bearing(d) => d.to_expression_value(),
            Self::Along => Value::String("along".into()),
            Self::Across => Value::String("across".into()),
        }
    }

    fn from_expression_value(value: &Value) -> Option<Self> {
        match value {
            Value::String(s) => Self::orientation(s),
            _ => f32::from_expression_value(value).map(Self::Bearing),
        }
    }
}

impl ValueFactory for RoofDirection {
    fn make_value(&self) -> feature::Value {
        crate::expression::value::to_feature_value(&self.to_expression_value())
    }
}
