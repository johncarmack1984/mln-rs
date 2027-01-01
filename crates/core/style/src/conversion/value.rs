// Conversions between `crate::feature::Value`, `mln_wire::json::Value`, and
// compact JSON text.

use std::fmt::Write as _;

use mln_wire::json::{Object as JsonObject, Value as Json, write_f64_json, write_string};

use crate::feature::{Value, ValueObject};

/// The JSON form of a value. A non-finite double has no JSON form and
/// becomes `null`.
#[must_use]
pub fn value_to_json(value: &Value) -> Json {
    match value {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Uint(u) => Json::Uint(*u),
        Value::Int(i) => Json::Int(*i),
        Value::Double(d) => {
            if d.is_finite() {
                Json::Double(*d)
            } else {
                Json::Null
            }
        }
        Value::String(s) => Json::String(s.clone()),
        Value::Array(a) => Json::Array(a.iter().map(value_to_json).collect()),
        Value::Object(o) => {
            Json::Object(JsonObject::from_pairs(o.iter().map(|(k, v)| (k.clone(), value_to_json(v))).collect()))
        }
    }
}

/// The value of a JSON value, arrays and objects included.
#[must_use]
pub fn json_to_value(json: &Json) -> Value {
    match json {
        Json::Null => Value::Null,
        Json::Bool(b) => Value::Bool(*b),
        Json::Uint(u) => Value::Uint(*u),
        Json::Int(i) => Value::Int(*i),
        Json::Double(d) => Value::Double(*d),
        Json::String(s) => Value::String(s.clone()),
        Json::Array(array) => Value::Array(array.iter().map(json_to_value).collect()),
        Json::Object(object) => {
            Value::Object(object.iter().map(|(key, member)| (key.to_owned(), json_to_value(member))).collect())
        }
    }
}

/// Consumes an owned JSON value into a feature [`Value`] without cloning strings
/// or reallocating arrays.
#[must_use]
pub fn into_feature_value(json: Json) -> Value {
    match json {
        Json::Null => Value::Null,
        Json::Bool(b) => Value::Bool(b),
        Json::Uint(u) => Value::Uint(u),
        Json::Int(i) => Value::Int(i),
        Json::Double(d) => Value::Double(d),
        Json::String(s) => Value::String(s),
        Json::Array(array) => Value::Array(array.into_iter().map(into_feature_value).collect()),
        Json::Object(object) => {
            Value::Object(object.into_iter().map(|(key, member)| (key, into_feature_value(member))).collect())
        }
    }
}

/// Appends a feature [`Value`] directly as compact JSON text without allocating
/// an intermediate [`mln_wire::json::Value`] tree. Non-finite doubles become `null`.
pub fn write_feature_value(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Uint(u) => {
            let _ = write!(out, "{u}");
        }
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Double(d) => write_f64_json(out, *d),
        Value::String(s) => write_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_feature_value(out, item);
            }
            out.push(']');
        }
        Value::Object(object) => write_feature_object(out, object),
    }
}

/// Appends a feature [`ValueObject`] directly as a compact JSON object.
pub fn write_feature_object(out: &mut String, object: &ValueObject) {
    out.push('{');
    for (i, (key, val)) in object.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_string(out, key);
        out.push(':');
        write_feature_value(out, val);
    }
    out.push('}');
}

/// Formats a feature [`Value`] directly as compact JSON text.
#[must_use]
pub fn feature_value_to_string(value: &Value) -> String {
    let mut out = String::new();
    write_feature_value(&mut out, value);
    out
}

/// Formats a feature [`ValueObject`] directly as a compact JSON object.
#[must_use]
pub fn feature_object_to_string(object: &ValueObject) -> String {
    let mut out = String::new();
    write_feature_object(&mut out, object);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversion::Convertible;

    /// A value reads as the JSON it stringifies to.
    #[test]
    fn reads_as_its_json() {
        let json = mln_wire::json::parse_str(r#"{"a": [1, -2, 3.5, "s", true, null], "b": {"c": 1}}"#).unwrap();
        let value = Value::Object(
            [
                (
                    "a".to_owned(),
                    Value::Array(vec![
                        Value::Uint(1),
                        Value::Int(-2),
                        Value::Double(3.5),
                        Value::String("s".to_owned()),
                        Value::Bool(true),
                        Value::Null,
                    ]),
                ),
                ("b".to_owned(), Value::Object([("c".to_owned(), Value::Uint(1))].into())),
            ]
            .into(),
        );
        let (j, v) = (Convertible::from(&json), Convertible::from(&value));
        assert_eq!(j.is_object(), v.is_object());
        assert!(v.object_member("missing").is_none());
        let (ja, va) = (j.object_member("a").unwrap(), v.object_member("a").unwrap());
        assert_eq!(ja.array_length(), va.array_length());
        for i in 0..ja.array_length() {
            let (jm, vm) = (ja.array_member(i), va.array_member(i));
            assert_eq!(jm.is_undefined(), vm.is_undefined());
            assert_eq!(jm.to_value(), vm.to_value());
            assert_eq!(jm.to_number(), vm.to_number());
            assert_eq!(jm.to_double(), vm.to_double());
            assert_eq!(jm.to_string(), vm.to_string());
            assert_eq!(jm.to_bool(), vm.to_bool());
        }
        let mut names = Vec::new();
        v.each_member(|name, _| {
            names.push(name.to_owned());
            None
        });
        assert_eq!(names, ["a", "b"]);
        assert_eq!(j.to_owned_value(), value);
        assert_eq!(v.to_owned_value(), value);
    }

    #[test]
    fn json_round_trips_through_values() {
        let json = mln_wire::json::parse_str(r#"{"a": [1, -2, 3.5, "s", true, null], "b": {"c": {"d": []}}}"#).unwrap();
        let value = json_to_value(&json);
        assert_eq!(value_to_json(&value), json);
        assert_eq!(into_feature_value(json.clone()), value);
        assert_eq!(feature_value_to_string(&value), mln_wire::json::to_string(&json));
    }

    #[test]
    fn keeps_non_finite_numbers() {
        assert!(Convertible::from(&Value::Double(f64::NAN)).to_number().unwrap().is_nan());
        assert_eq!(Convertible::from(&Value::Double(f64::INFINITY)).to_double(), Some(f64::INFINITY));
        assert_eq!(feature_value_to_string(&Value::Double(f64::NAN)), "null");
        assert_eq!(feature_value_to_string(&Value::Double(f64::INFINITY)), "null");
    }
}
