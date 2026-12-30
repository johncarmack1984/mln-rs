use std::sync::Arc;

use crate::conversion::{Converter, Convertible, Error, convert};
use crate::expression::type_::Type;
use crate::expression::{Dependency, Functions, ParsingContext, Value, ValueConverter, is_expression};
use crate::layer::PropertyScope;
use crate::property::expression::{PropertyExpression, PropertyExpressionBase};
use crate::property::function::{has_tokens, parse_converted, parse_function, token_string_expression};
use crate::property::table::PropertyInfo;
use crate::property::value::PropertyValue;

/// Converts a property's value: a constant, an expression, or a legacy
/// function or (with `options.convert_tokens`) `{token}` string, which become
/// the expressions they stand for. Expressions parse against `functions`.
pub fn convert_property_value<T>(
    value: &Convertible<'_>,
    error: &mut Error,
    options: ParseOptions,
    functions: &Arc<Functions>,
) -> Option<PropertyValue<T>>
where
    T: Converter + ValueConverter + Clone,
{
    if value.is_undefined() {
        return Some(PropertyValue::Undefined);
    }
    let convert_default =
        |value: &Convertible<'_>, error: &mut Error| convert::<T>(value, error).map(|d| d.to_expression_value());
    let parsed = parse_property_value(value, T::expression_type, convert_default, options, functions, false, error)?;
    parsed.into_property(value, false, error)
}

impl Parsed {
    pub(super) fn into_property<T: Converter + ValueConverter>(
        self,
        value: &Convertible<'_>,
        experimental_style: bool,
        error: &mut Error,
    ) -> Option<PropertyValue<T>> {
        let constant =
            |v: T| PropertyValue::Constant(if experimental_style { v } else { v.experimental_fallback().unwrap_or(v) });
        match self {
            Self::Undefined => Some(PropertyValue::Undefined),
            Self::Constant => Some(constant(convert::<T>(value, error)?)),
            Self::Expression(mut base, default_value) => {
                // Feature values are known only at layout, often on a tile worker.
                base.experimental_style = experimental_style;
                let expression = PropertyExpression::from_parts(base, default_value);
                // A literal with no value as T, such as NaN, stays an expression.
                let literal = expression.expression().literal_value().and_then(T::from_expression_value);
                Some(literal.map_or(PropertyValue::Expression(expression), constant))
            }
        }
    }
}

/// How [`convert_property_value`] reads a property's value.
#[derive(Clone, Copy, Debug)]
pub struct ParseOptions {
    /// Whether the value may be an expression that reads the feature.
    pub allow_data_expressions: bool,
    /// Whether a string constant's `{token}`s become an expression.
    pub convert_tokens: bool,
    /// Whether a legacy function for this property may interpolate between stops.
    pub interpolated: bool,
}

impl From<&PropertyInfo> for ParseOptions {
    fn from(info: &PropertyInfo) -> Self {
        ParseOptions {
            allow_data_expressions: info.data_driven,
            convert_tokens: info.tokens,
            interpolated: info.interpolated,
        }
    }
}

/// A property's value as [`parse_property_value`] leaves it for
/// [`convert_property_value`] to give its type.
pub(crate) enum Parsed {
    /// Undefined (`null` / missing).
    Undefined,
    /// A constant, to convert to the property's type.
    Constant,
    /// An expression, a literal if it's constant, and a legacy function's
    /// `default`.
    Expression(PropertyExpressionBase, Option<Value>),
}

/// Converts and validates a style property value against `info`, running all
/// non-type-specific parsing and dependency checks once.
#[inline(never)]
pub(crate) fn parse_property_for_info(
    value: &Convertible<'_>,
    expected: fn() -> Type,
    convert_default: fn(&Convertible<'_>, &mut Error) -> Option<Value>,
    info: &PropertyInfo,
    functions: &Arc<Functions>,
    experimental: bool,
) -> Result<Parsed, Error> {
    if value.is_undefined() {
        return Ok(Parsed::Undefined);
    }
    let mut error = Error::default();
    let parsed = parse_property_value(
        value,
        expected,
        convert_default,
        ParseOptions::from(info),
        functions,
        experimental && info.name == "text-field",
        &mut error,
    )
    .ok_or(error)?;
    if let Parsed::Expression(ref base, _) = parsed {
        let deps = base.dependencies();
        check_elevation(deps, info.elevation)?;
        let defers_to_tile =
            deps.intersects(Dependency::FEATURE | Dependency::IMAGE | Dependency::ELEVATION | Dependency::TILE);
        let allow_camera = info.scope == PropertyScope::Paint && !info.cross_faded && !defers_to_tile;
        check_camera(deps, allow_camera)?;
        let allow_tile = info.scope == PropertyScope::Layout || info.data_driven;
        check_tile(deps, allow_tile)?;
        let allow_feature_state = info.scope == PropertyScope::Paint && info.data_driven && !info.cross_faded;
        check_feature_state(deps, allow_feature_state)?;
    }
    Ok(parsed)
}

/// The part of [`convert_property_value`] that doesn't depend on the
/// property's type, compiled once rather than for each type.
#[inline(never)]
fn parse_property_value(
    value: &Convertible<'_>,
    expected: fn() -> Type,
    convert_default: fn(&Convertible<'_>, &mut Error) -> Option<Value>,
    options: ParseOptions,
    functions: &Arc<Functions>,
    allow_section_palette: bool,
    error: &mut Error,
) -> Option<Parsed> {
    let mut default_value = None;
    let parsed = if is_expression(value, functions) {
        let mut ctx = ParsingContext::with_expected(functions, expected());
        ctx.allow_section_palette = allow_section_palette;
        let parsed = ctx.parse_layer_property_expression(value);
        if parsed.is_none() {
            error.message = ctx.combined_errors();
        }
        parsed?
    } else if value.is_object() {
        if let Some(default) = value.object_member("default") {
            let Some(default) = convert_default(&default, error) else {
                error.message = format!(r#"wrong type for "default": {}"#, error.message);
                return None;
            };
            default_value = Some(default);
        }
        parse_function(value, &expected(), options.interpolated, options.convert_tokens, functions, error)?
    } else if let Some(string) = value.to_string().filter(|s| options.convert_tokens && has_tokens(s)) {
        parse_converted(&token_string_expression(&string), &expected(), functions, error)?
    } else {
        return Some(Parsed::Constant);
    };
    let base = PropertyExpressionBase::new(Arc::new(parsed));
    if !options.allow_data_expressions && !base.is_feature_constant() {
        error.message = "data expressions not supported".to_owned();
        None
    } else if !base.is_feature_constant()
        || !base.is_zoom_constant()
        || !base.is_runtime_constant()
        || base.dependencies().intersects(Dependency::ELEVATION)
        || base.expression().literal_value().is_some()
    {
        Some(Parsed::Expression(base, default_value))
    } else {
        debug_assert!(false, "expected a literal expression");
        error.message = "expected a literal expression".to_owned();
        None
    }
}

/// Fails for a value of `dependencies` that reads `["elevation"]` in a
/// property that doesn't `allow` it, which has no elevation to give it.
pub(crate) fn check_elevation(dependencies: Dependency, allow: bool) -> Result<(), Error> {
    if !allow && dependencies.intersects(Dependency::ELEVATION) {
        return Err(Error::new(r#""elevation" expressions not supported"#));
    }
    Ok(())
}

/// Fails for a value of `dependencies` that reads camera state in a property
/// that doesn't `allow` it (layout properties, cross-faded properties, or
/// feature-dependent expressions).
pub(crate) fn check_camera(dependencies: Dependency, allow: bool) -> Result<(), Error> {
    if !allow && dependencies.intersects(Dependency::CAMERA) {
        return Err(Error::new("camera expressions are only supported in non-data-driven paint properties"));
    }
    Ok(())
}

/// Fails for a value of `dependencies` that reads tile state in a property
/// that doesn't evaluate per tile.
pub(crate) fn check_tile(dependencies: Dependency, allow: bool) -> Result<(), Error> {
    if !allow && dependencies.intersects(Dependency::TILE) {
        return Err(Error::new("tile expressions not supported"));
    }
    Ok(())
}

/// Fails for a value of `dependencies` that reads `["feature-state", ...]` in
/// a property that doesn't support feature state (layout or cross-faded
/// properties).
pub(crate) fn check_feature_state(dependencies: Dependency, allow: bool) -> Result<(), Error> {
    if !allow && dependencies.intersects(Dependency::FEATURE_STATE) {
        return Err(Error::new(r#""feature-state" expressions not supported"#));
    }
    Ok(())
}

#[cfg(test)]
#[path = "convert_test.rs"]
mod tests;
