// A front end of Convertible over the feature `Value` itself, so that
// what `Layer::serialize()` returns converts back without a detour through
// JSON text. A tile worker in another wasm instance gets its layers this way
// (mln_style's wire.rs). It reads a value
// as the JSON front end reads the JSON that the value stringifies to, except
// that a non-finite number stays a number (JSON has no form for it).

use mln_wire::json::{Object as JsonObject, Value as Json};

use super::convertible::{ConversionTraits, Convertible, Error};
use crate::feature::Value;

/// What a missing member reads as, as in the JSON front end.
static NULL: Value = Value::Null;

impl ConversionTraits for Value {
    fn is_undefined(&self) -> bool {
        matches!(self, Value::Null)
    }

    fn is_array(&self) -> bool {
        matches!(self, Value::Array(_))
    }

    fn array_length(&self) -> usize {
        match self {
            Value::Array(a) => a.len(),
            _ => 0,
        }
    }

    fn array_member(&self, i: usize) -> Convertible<'_> {
        match self {
            Value::Array(a) => Convertible::new(a.get(i).unwrap_or(&NULL)),
            _ => Convertible::new(&NULL),
        }
    }

    fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }

    fn object_member(&self, name: &str) -> Option<Convertible<'_>> {
        match self {
            Value::Object(o) => o.get(name).map(|m| Convertible::new(m)),
            _ => None,
        }
    }

    fn each_member(&self, f: &mut dyn FnMut(&str, &Convertible<'_>) -> Option<Error>) -> Option<Error> {
        let Value::Object(o) = self else {
            return None;
        };
        for (name, value) in o {
            let result = f(name, &Convertible::new(value));
            if result.is_some() {
                return result;
            }
        }
        None
    }

    fn to_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn to_number(&self) -> Option<f32> {
        self.to_double().map(|d| d as f32)
    }

    fn to_double(&self) -> Option<f64> {
        match self {
            Value::Uint(u) => Some(*u as f64),
            Value::Int(i) => Some(*i as f64),
            Value::Double(d) => Some(*d),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    fn to_value(&self) -> Option<Value> {
        match self {
            Value::Null | Value::Bool(_) | Value::Uint(_) | Value::Int(_) | Value::Double(_) | Value::String(_) => {
                Some(self.clone())
            }
            Value::Array(_) | Value::Object(_) => None,
        }
    }

    fn to_owned_value(&self) -> Value {
        self.clone()
    }

    fn to_json_value(&self) -> Json {
        value_to_json(self)
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(value_to_json(&json_to_value(&json)), json);
    }

    #[test]
    fn keeps_non_finite_numbers() {
        assert!(Convertible::from(&Value::Double(f64::NAN)).to_number().unwrap().is_nan());
        assert_eq!(Convertible::from(&Value::Double(f64::INFINITY)).to_double(), Some(f64::INFINITY));
    }
}
