//! Converts style JSON values into concrete [`PropValue`]s (constants,
//! expressions, legacy functions, `{token}` strings, keyed maps, and color
//! ramps) according to a [`PropertySpec`].

use std::sync::Arc;

use crate::collections::VecMap;
use crate::conversion::{Converter, Convertible, Error, convert};
use crate::expression::type_::Type;
use crate::expression::{Dependency, Expr, Functions, ParsingContext, Value, ValueConverter, is_expression};
use crate::layer::PropertyScope;
use crate::property::expression::PropertyExpressionInner;
use crate::property::function::{has_tokens, parse_converted, parse_function, token_string_expression};
use crate::property::scalar::{EnumSpec, Scalar, ValueKind, unknown_variant_message};
use crate::property::schema::{PropertyFlags, PropertySpec};
use crate::property::value::PropValue;

/// How property value parsing reads a style JSON value.
#[derive(Clone, Copy, Debug)]
pub struct ParseOptions {
    /// Whether the value may be an expression that reads the feature.
    pub allow_data_expressions: bool,
    /// Whether a string constant's `{token}`s become an expression.
    pub convert_tokens: bool,
    /// Whether a legacy function for this property may interpolate between stops.
    pub interpolated: bool,
}

impl From<&PropertySpec> for ParseOptions {
    fn from(spec: &PropertySpec) -> Self {
        Self {
            allow_data_expressions: spec.is_data_driven(),
            convert_tokens: spec.flags.contains(PropertyFlags::TOKENS),
            interpolated: spec.flags.contains(PropertyFlags::INTERPOLATED),
        }
    }
}

/// Converts and validates a style JSON `value` for `spec` into a [`PropValue`].
pub fn convert_prop_value(
    spec: &PropertySpec,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    experimental_style: bool,
) -> Result<PropValue, Error> {
    if spec.kind == ValueKind::ColorRamp {
        return parse_color_ramp_prop(spec, value, functions);
    }
    if spec.is_map() {
        return convert_map_prop(spec, value, functions, experimental_style);
    }
    convert_single_prop(spec, value, functions, experimental_style)
}

fn convert_map_prop(
    spec: &PropertySpec,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    experimental_style: bool,
) -> Result<PropValue, Error> {
    if value.is_undefined() {
        return Ok(PropValue::Undefined);
    }
    if !value.is_object() {
        return Err(Error::new("value must be an object"));
    }
    let mut entries = VecMap::new();
    if let Some(error) =
        value.each_member(|key, member| match convert_single_prop(spec, member, functions, experimental_style) {
            Ok(PropValue::Undefined) => None,
            Ok(converted) => {
                entries.insert(key.to_owned(), converted);
                None
            }
            Err(error) => Some(Error::new(format!("{key}: {}", error.message))),
        })
    {
        return Err(error);
    }
    Ok(PropValue::Map(Box::new(entries)))
}

fn convert_single_prop(
    spec: &PropertySpec,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    experimental_style: bool,
) -> Result<PropValue, Error> {
    if value.is_undefined() {
        return Ok(PropValue::Undefined);
    }
    let options = ParseOptions::from(spec);
    let expected = spec.kind.expression_type();
    let allow_section_palette = experimental_style && spec.name() == "text-field";
    let mut error = Error::default();
    let mut default_scalar: Option<Scalar> = None;

    let parsed = if is_expression(value, functions) {
        let mut ctx = ParsingContext::with_expected(functions, expected);
        ctx.allow_section_palette = allow_section_palette;
        let Some(expr) = ctx.parse_layer_property_expression(value) else {
            return Err(Error::new(ctx.combined_errors()));
        };
        expr
    } else if value.is_object() {
        if let Some(default_val) = value.object_member("default") {
            let Some(scalar) = Scalar::from_convertible(spec, &default_val, experimental_style, &mut error) else {
                return Err(Error::new(format!(r#"wrong type for "default": {}"#, error.message)));
            };
            default_scalar = Some(scalar);
        }
        let Some(expr) =
            parse_function(value, &expected, options.interpolated, options.convert_tokens, functions, &mut error)
        else {
            return Err(error);
        };
        expr
    } else if let Some(string) = value.to_string().filter(|s| options.convert_tokens && has_tokens(s)) {
        let Some(expr) = parse_converted(&token_string_expression(&string), &expected, functions, &mut error) else {
            return Err(error);
        };
        expr
    } else {
        let Some(scalar) = Scalar::from_convertible(spec, value, experimental_style, &mut error) else {
            return Err(error);
        };
        return Ok(PropValue::Constant(scalar));
    };

    let inner = PropertyExpressionInner::new(Arc::new(parsed), spec.kind)
        .with_default(default_scalar)
        .with_experimental(experimental_style);

    if !options.allow_data_expressions && !inner.is_feature_constant() {
        return Err(Error::new("data expressions not supported"));
    }

    let is_valid = !inner.is_feature_constant()
        || !inner.is_zoom_constant()
        || !inner.is_runtime_constant()
        || inner.dependencies().intersects(Dependency::ELEVATION)
        || inner.expression().literal_value().is_some();
    if !is_valid {
        debug_assert!(false, "expected a literal expression");
        return Err(Error::new("expected a literal expression"));
    }

    let deps = inner.dependencies();
    check_elevation(deps, spec.flags.contains(PropertyFlags::ELEVATION))?;
    let defers_to_tile =
        deps.intersects(Dependency::FEATURE | Dependency::IMAGE | Dependency::ELEVATION | Dependency::TILE);
    let cross_faded_layout = spec.flags.is_cross_faded_data_driven();
    let allow_camera = spec.scope == PropertyScope::Paint
        && !cross_faded_layout
        && !defers_to_tile
        && !spec.flags.contains(PropertyFlags::PAINT_LAYS_OUT);
    check_camera(deps, allow_camera)?;
    if spec.resource.is_some() && deps.intersects(Dependency::CAMERA) {
        return Err(Error::new("a resource property's URL can't depend on the camera"));
    }
    let allow_tile = spec.scope == PropertyScope::Layout || spec.is_data_driven();
    check_tile(deps, allow_tile)?;
    let allow_feature_state = spec.scope == PropertyScope::Paint && spec.is_data_driven() && !cross_faded_layout;
    check_feature_state(deps, allow_feature_state)?;

    // A literal expression folds to a Constant when it converts cleanly to
    // the property's Scalar; literals with no valid value (e.g. NaN or an
    // invalid dynamic enum string) stay as an Expression.
    if let Some(literal) = inner.expression().literal_value() {
        if let Some(scalar) = Scalar::from_expression_value(spec, literal, experimental_style, true) {
            return Ok(PropValue::Constant(scalar));
        }
        // Dynamic enum literal expressions that don't match a variant are
        // rejected at parse time just like constant strings were before.
        if spec.kind == ValueKind::Enum
            && spec.enum_spec.as_ref().is_some_and(EnumSpec::is_dynamic)
            && let Some(name) = literal.as_str()
        {
            return Err(Error::new(unknown_variant_message(spec, name)));
        }
    }

    Ok(PropValue::Expression(Arc::new(inner)))
}

/// Converts a color-ramp property expression for `spec`.
fn parse_color_ramp_prop(
    spec: &PropertySpec,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
) -> Result<PropValue, Error> {
    if value.is_undefined() {
        return Ok(PropValue::Undefined);
    }
    let mut error = Error::default();
    let expr = parse_color_ramp_expr(value, &mut error, functions).ok_or(error)?;
    let deps = expr.dependencies();
    check_elevation(deps, spec.flags.contains(PropertyFlags::ELEVATION))?;
    check_tile(deps, false)?;
    Ok(PropValue::ColorRamp(expr))
}

/// Parses a color-ramp expression from `value` (returns `None` on error, or
/// `Some(Arc<Expr>)` for a valid color-ramp expression).
pub(crate) fn parse_color_ramp_expr(
    value: &Convertible<'_>,
    error: &mut Error,
    functions: &Arc<Functions>,
) -> Option<Arc<Expr>> {
    if !is_expression(value, functions) {
        error.message = "color ramp must be an expression".to_owned();
        return None;
    }
    let mut ctx = ParsingContext::with_expected(functions, Type::Color);
    let Some(expression) = ctx.parse_layer_property_expression(value) else {
        error.message = ctx.combined_errors();
        return None;
    };
    let deps = expression.dependencies();
    if deps.intersects(Dependency::FEATURE) && !deps.intersects(Dependency::ELEVATION) {
        error.message = "data expressions not supported".to_owned();
        return None;
    }
    if deps.intersects(Dependency::ZOOM) {
        error.message = "zoom expressions not supported".to_owned();
        return None;
    }
    Some(Arc::from(expression))
}

/// Parsed outcome for standalone non-`Scalar` property values (used by
/// `Projection`).
pub(crate) enum ParsedTyped<T> {
    Undefined,
    Constant(T),
    Expression { expr: Arc<Expr>, default: Option<Value> },
}

/// Parses a standalone typed property value (such as `ProjectionDefinition`).
pub(crate) fn parse_typed_value<T>(
    value: &Convertible<'_>,
    options: ParseOptions,
    functions: &Arc<Functions>,
    error: &mut Error,
) -> Option<ParsedTyped<T>>
where
    T: Converter + ValueConverter,
{
    if value.is_undefined() {
        return Some(ParsedTyped::Undefined);
    }
    let expected = T::expression_type();
    let mut default_value = None;
    let parsed = if is_expression(value, functions) {
        let mut ctx = ParsingContext::with_expected(functions, expected);
        let parsed = ctx.parse_layer_property_expression(value);
        if parsed.is_none() {
            error.message = ctx.combined_errors();
        }
        parsed?
    } else if value.is_object() {
        if let Some(default) = value.object_member("default") {
            let Some(default) = convert::<T>(&default, error).map(|d| d.to_expression_value()) else {
                error.message = format!(r#"wrong type for "default": {}"#, error.message);
                return None;
            };
            default_value = Some(default);
        }
        parse_function(value, &expected, options.interpolated, options.convert_tokens, functions, error)?
    } else if let Some(string) = value.to_string().filter(|s| options.convert_tokens && has_tokens(s)) {
        parse_converted(&token_string_expression(&string), &expected, functions, error)?
    } else {
        return convert::<T>(value, error).map(ParsedTyped::Constant);
    };

    let deps = parsed.dependencies();
    if !options.allow_data_expressions && deps.intersects(Dependency::FEATURE) {
        error.message = "data expressions not supported".to_owned();
        return None;
    }
    if let Some(literal) = parsed.literal_value().and_then(T::from_expression_value) {
        return Some(ParsedTyped::Constant(literal));
    }
    Some(ParsedTyped::Expression { expr: Arc::new(parsed), default: default_value })
}

/// Fails for a value of `dependencies` that reads `["elevation"]` in a
/// property that doesn't `allow` it.
pub(crate) fn check_elevation(dependencies: Dependency, allow: bool) -> Result<(), Error> {
    if !allow && dependencies.intersects(Dependency::ELEVATION) {
        return Err(Error::new(r#""elevation" expressions not supported"#));
    }
    Ok(())
}

/// Fails for a value of `dependencies` that reads camera state in a property
/// that doesn't `allow` it.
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
/// a property that doesn't support feature state.
pub(crate) fn check_feature_state(dependencies: Dependency, allow: bool) -> Result<(), Error> {
    if !allow && dependencies.intersects(Dependency::FEATURE_STATE) {
        return Err(Error::new(r#""feature-state" expressions not supported"#));
    }
    Ok(())
}

#[cfg(test)]
#[path = "convert_test.rs"]
mod tests;
