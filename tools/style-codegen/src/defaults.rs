// The `ConstDefault` expression for a property's default, in the schemas'
// `static` tables.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use serde_json::Value;

use crate::spec::Property;
use crate::types::{EvaluatedType, evaluated_type};

/// The properties without a default that have no value until a style gives
/// them one, and whose layer draws something else where they have none.
const NO_VALUE: [&str; 9] = [
    "fill-extrusion-roof-color",
    "fill-extrusion-roof-direction",
    "fill-extrusion-roof-height",
    "org.maplibre.mlnrs:background-lighting-mix",
    "org.maplibre.mlnrs:fill-lighting-mix",
    "org.maplibre.mlnrs:line-lighting-mix",
    "org.maplibre.mlnrs:raster-lighting-mix",
    "org.maplibre.mlnrs:hillshade-lighting-mix",
    "org.maplibre.mlnrs:color-relief-lighting-mix",
];

/// The `ConstDefault` expression for `property`, which isn't an enum's or a
/// color ramp's: its spec default, or its type's empty value.
#[must_use]
pub(crate) fn const_default(property: &Property) -> TokenStream {
    let t = evaluated_type(property);
    let Some(value) = property.default() else {
        return scalar(&t, &if NO_VALUE.contains(&property.name.as_str()) { no_value(&t) } else { empty_value(&t) });
    };
    value_default(value, &t).unwrap_or_else(|| panic!("{}: default {value} is not a const {}", property.name, t.rust()))
}

/// The expression for a spec default `value` of type `t`, or `None` when it
/// isn't one.
fn value_default(value: &Value, t: &EvaluatedType) -> Option<TokenStream> {
    Some(match t {
        EvaluatedType::String => {
            let value = value.as_str()?;
            quote! { ConstDefault::str(#value) }
        }
        EvaluatedType::NumberArray => {
            let value = as_f32(value)?;
            quote! { ConstDefault::NumberArray(&[#value]) }
        }
        EvaluatedType::ColorArray => {
            let value = color(value.as_str()?);
            quote! { ConstDefault::ColorArray(&[#value]) }
        }
        EvaluatedType::Vector(element) if **element == EvaluatedType::String => {
            let values = value.as_array()?.iter().map(Value::as_str).collect::<Option<Vec<_>>>()?;
            quote! { ConstDefault::StringSlice(&[#(#values),*]) }
        }
        _ => scalar(t, &const_value(value, t)?),
    })
}

/// The default that holds `value`, an expression of type `t`.
fn scalar(t: &EvaluatedType, value: &TokenStream) -> TokenStream {
    let kind = format_ident!("{}", t.value_kind());
    quote! { ConstDefault::Value(Scalar::#kind(#value)) }
}

/// The expression for `value` as a `t`, or `None` when it isn't one that a
/// `static` can hold.
fn const_value(value: &Value, t: &EvaluatedType) -> Option<TokenStream> {
    Some(match t {
        EvaluatedType::Bool => {
            let value = value.as_bool()?;
            quote! { #value }
        }
        EvaluatedType::Float => {
            let value = as_f32(value)?;
            quote! { #value }
        }
        EvaluatedType::Double => {
            let value = value.as_f64()?;
            quote! { #value }
        }
        EvaluatedType::Color => color(value.as_str()?),
        EvaluatedType::Padding => match value.as_array() {
            None => {
                let all = as_f32(value)?;
                quote! { Padding::uniform(#all) }
            }
            Some(sides) => match sides.iter().map(as_f32).collect::<Option<Vec<_>>>()?.as_slice() {
                [all] => quote! { Padding::uniform(#all) },
                [top, right, bottom, left] => quote! { Padding::new(#top, #right, #bottom, #left) },
                _ => return None,
            },
        },
        EvaluatedType::Array(element, n) => {
            let items = value.as_array().filter(|items| items.len() == *n)?;
            let items = items.iter().map(|item| const_value(item, element)).collect::<Option<Vec<_>>>()?;
            quote! { [#(#items),*] }
        }
        EvaluatedType::Vector(_) if value.as_array()?.is_empty() => empty_value(t),
        EvaluatedType::Formatted | EvaluatedType::Image | EvaluatedType::VariableAnchorOffsetCollection
            if value.as_str()?.is_empty() =>
        {
            empty_value(t)
        }
        _ => return None,
    })
}

/// The expression for the value of a `t` that stands for none.
fn no_value(t: &EvaluatedType) -> TokenStream {
    match t {
        EvaluatedType::Float => quote! { crate::interpolate::NO_NUMBER },
        EvaluatedType::Color => quote! { Color::NONE },
        other => panic!("no value of a {}", other.rust()),
    }
}

/// The expression for the zero or empty `t`.
fn empty_value(t: &EvaluatedType) -> TokenStream {
    match t {
        EvaluatedType::Bool => quote! { false },
        EvaluatedType::Float => quote! { 0.0_f32 },
        EvaluatedType::Double => quote! { 0.0_f64 },
        EvaluatedType::String => quote! { String::new() },
        EvaluatedType::Color => color("transparent"),
        EvaluatedType::Padding => quote! { Padding::uniform(0.0_f32) },
        EvaluatedType::Position => quote! { Position::ZERO },
        EvaluatedType::Rotation => quote! { Rotation::ZERO },
        EvaluatedType::NumberArray => quote! { NumberArray::empty() },
        EvaluatedType::ColorArray => quote! { ColorArray::empty() },
        EvaluatedType::Formatted => quote! { Formatted::empty() },
        EvaluatedType::Image => quote! { Image::empty() },
        EvaluatedType::VariableAnchorOffsetCollection => quote! { VariableAnchorOffsetCollection::empty() },
        EvaluatedType::Vector(_) => quote! { Vec::new() },
        EvaluatedType::Array(element, n) => {
            let items = vec![empty_value(element); *n];
            quote! { [#(#items),*] }
        }
        EvaluatedType::Enum(name) => panic!("a {name} without a default"),
    }
}

/// The `const` expression for a CSS color.
fn color(css: &str) -> TokenStream {
    let straight =
        mln_style::color::Color::parse_straight(css).unwrap_or_else(|| panic!("Could not parse CSS color {css:?}"));
    match straight {
        [0.0, 0.0, 0.0, 1.0] => quote! { Color::black() },
        [1.0, 1.0, 1.0, 1.0] => quote! { Color::white() },
        straight => {
            let channels = straight.map(|channel| channel as f32);
            quote! { Color::rgba(#(#channels),*) }
        }
    }
}

/// The nearest `f32` to the spec's decimal.
fn as_f32(value: &Value) -> Option<f32> {
    let Value::Number(n) = value else { return None };
    n.to_string().parse().ok()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn default(value: &Value, t: &EvaluatedType) -> Option<String> {
        value_default(value, t).map(|tokens| tokens.to_string().replace(' ', ""))
    }

    #[test]
    fn floats_are_the_nearest_f32_to_the_decimal() {
        assert_eq!(
            default(&json!(0.85), &EvaluatedType::Float).unwrap(),
            "ConstDefault::Value(Scalar::Float(0.85f32))"
        );
        assert_eq!(default(&json!(1), &EvaluatedType::Float).unwrap(), "ConstDefault::Value(Scalar::Float(1f32))");
    }

    #[test]
    fn colors_are_straight_rgba_or_named() {
        assert_eq!(
            default(&json!("rgba(0, 0, 0, 0)"), &EvaluatedType::Color).unwrap(),
            "ConstDefault::Value(Scalar::Color(Color::rgba(0f32,0f32,0f32,0f32)))"
        );
        assert_eq!(
            default(&json!("#000"), &EvaluatedType::Color).unwrap(),
            "ConstDefault::Value(Scalar::Color(Color::black()))"
        );
    }

    #[test]
    fn padding_takes_one_or_four_values() {
        assert_eq!(
            default(&json!([2]), &EvaluatedType::Padding).unwrap(),
            "ConstDefault::Value(Scalar::Padding(Padding::uniform(2f32)))"
        );
        assert_eq!(
            default(&json!([1, 2, 3, 4]), &EvaluatedType::Padding).unwrap(),
            "ConstDefault::Value(Scalar::Padding(Padding::new(1f32,2f32,3f32,4f32)))"
        );
        assert_eq!(default(&json!([1, 2]), &EvaluatedType::Padding), None);
    }

    #[test]
    fn a_default_of_another_type_is_none() {
        assert_eq!(default(&json!("wide"), &EvaluatedType::Float), None);
        assert_eq!(default(&json!("named"), &EvaluatedType::Image), None);
    }
}
