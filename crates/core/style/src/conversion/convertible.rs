// A `Convertible` is a read-only view of a JSON-like value from one of the
// supported front ends (`mln_wire::json::Value`,
// `mln_wire::json::BorrowedValue`, or `crate::feature::Value`).
//
// The array and object accessors are total: a non-array has length 0, a member
// past the end or of a non-array is null (undefined), and a non-object has no
// members. The `Value` front end reads a value as the JSON front end reads the
// JSON that the value stringifies to, except that a non-finite number stays a
// number (JSON has no form for it).

#[cfg(not(target_family = "wasm"))]
use mln_wire::json::BorrowedValue;
use mln_wire::json::Value as Json;

use crate::feature::Value;

static NULL_JSON: Json = Json::Null;
#[cfg(not(target_family = "wasm"))]
static BORROWED_NULL: BorrowedValue<'static> = BorrowedValue::Null;
static NULL_VALUE: Value = Value::Null;

#[derive(Clone, Debug, Default, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct Error {
    pub message: String,
}

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Error { message: message.into() }
    }
}

/// A read-only view of a JSON-like value.
#[derive(Clone, Copy)]
pub enum Convertible<'a> {
    Json(&'a Json),
    #[cfg(not(target_family = "wasm"))]
    Borrowed(&'a BorrowedValue<'a>),
    Value(&'a Value),
}

#[expect(clippy::wrong_self_convention, reason = "callers pass Convertible::to_* as fn(&Convertible<'_>)")]
impl<'a> Convertible<'a> {
    /// Whether the value is undefined or a JSON null.
    #[must_use]
    pub fn is_undefined(&self) -> bool {
        match *self {
            Self::Json(v) => v.is_null(),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.is_null(),
            Self::Value(v) => matches!(v, Value::Null),
        }
    }

    #[must_use]
    pub fn is_array(&self) -> bool {
        match *self {
            Self::Json(v) => v.is_array(),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.is_array(),
            Self::Value(v) => matches!(v, Value::Array(_)),
        }
    }

    #[must_use]
    pub fn array_length(&self) -> usize {
        match *self {
            Self::Json(v) => v.as_array().map_or(0, <[Json]>::len),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.as_array().map_or(0, <[_]>::len),
            Self::Value(v) => match v {
                Value::Array(a) => a.len(),
                _ => 0,
            },
        }
    }

    #[must_use]
    pub fn array_member(&self, i: usize) -> Convertible<'a> {
        match *self {
            Self::Json(v) => Self::Json(v.as_array().and_then(|a| a.get(i)).unwrap_or(&NULL_JSON)),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => Self::Borrowed(v.as_array().and_then(|a| a.get(i)).unwrap_or(&BORROWED_NULL)),
            Self::Value(v) => Self::Value(match v {
                Value::Array(a) => a.get(i).unwrap_or(&NULL_VALUE),
                _ => &NULL_VALUE,
            }),
        }
    }

    #[must_use]
    pub fn is_object(&self) -> bool {
        match *self {
            Self::Json(v) => v.is_object(),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.is_object(),
            Self::Value(v) => matches!(v, Value::Object(_)),
        }
    }

    #[must_use]
    pub fn object_member(&self, name: &str) -> Option<Convertible<'a>> {
        match *self {
            Self::Json(v) => v.as_object()?.get(name).map(Self::Json),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => borrowed::member(v.as_object()?, name).map(Self::Borrowed),
            Self::Value(v) => match v {
                Value::Object(o) => o.get(name).map(Self::Value),
                _ => None,
            },
        }
    }

    /// Calls `f` once per key and value; stops at, and returns, the first
    /// error `f` returns.
    pub fn each_member(&self, mut f: impl FnMut(&str, &Convertible<'_>) -> Option<Error>) -> Option<Error> {
        self.each_member_dyn(&mut f)
    }

    fn each_member_dyn(&self, f: &mut dyn FnMut(&str, &Convertible<'_>) -> Option<Error>) -> Option<Error> {
        match *self {
            Self::Json(v) => {
                let object = v.as_object()?;
                for (name, value) in object.iter() {
                    let result = f(name, &Self::Json(value));
                    if result.is_some() {
                        return result;
                    }
                }
                None
            }
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => borrowed::each_member(v.as_object()?, f),
            Self::Value(v) => {
                let Value::Object(o) = v else {
                    return None;
                };
                for (name, value) in o {
                    let result = f(name, &Self::Value(value));
                    if result.is_some() {
                        return result;
                    }
                }
                None
            }
        }
    }

    #[must_use]
    pub fn to_bool(&self) -> Option<bool> {
        match *self {
            Self::Json(v) => v.as_bool(),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.as_bool(),
            Self::Value(v) => match v {
                Value::Bool(b) => Some(*b),
                _ => None,
            },
        }
    }

    /// A JSON number as `f32`.
    #[must_use]
    pub fn to_number(&self) -> Option<f32> {
        self.to_double().map(|d| d as f32)
    }

    #[must_use]
    pub fn to_double(&self) -> Option<f64> {
        match *self {
            Self::Json(v) => v.as_f64(),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.as_f64(),
            Self::Value(v) => match v {
                Value::Uint(u) => Some(*u as f64),
                Value::Int(i) => Some(*i as f64),
                Value::Double(d) => Some(*d),
                _ => None,
            },
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&'a str> {
        match *self {
            Self::Json(v) => v.as_str(),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.as_str(),
            Self::Value(v) => match v {
                Value::String(s) => Some(s),
                _ => None,
            },
        }
    }

    #[must_use]
    pub fn to_string(&self) -> Option<String> {
        self.as_str().map(str::to_owned)
    }

    /// A null, boolean, number or string as a [`Value`]; numbers prefer `u64`,
    /// then `i64`, then `f64`.
    #[must_use]
    pub fn to_value(&self) -> Option<Value> {
        match *self {
            Self::Json(v) => match v {
                Json::Null => Some(Value::Null),
                Json::Bool(b) => Some(Value::Bool(*b)),
                Json::Uint(u) => Some(Value::Uint(*u)),
                Json::Int(i) => Some(Value::Int(*i)),
                Json::Double(d) => Some(Value::Double(*d)),
                Json::String(s) => Some(Value::String(s.clone())),
                Json::Array(_) | Json::Object(_) => None,
            },
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => match v {
                BorrowedValue::Null => Some(Value::Null),
                BorrowedValue::Bool(b) => Some(Value::Bool(*b)),
                BorrowedValue::Uint(u) => Some(Value::Uint(*u)),
                BorrowedValue::Int(i) => Some(Value::Int(*i)),
                BorrowedValue::Double(d) => Some(Value::Double(*d)),
                BorrowedValue::Str(s) => Some(Value::String(s.to_string())),
                BorrowedValue::Array(_) | BorrowedValue::Object(_) => None,
            },
            Self::Value(v) => match v {
                Value::Null | Value::Bool(_) | Value::Uint(_) | Value::Int(_) | Value::Double(_) | Value::String(_) => {
                    Some(v.clone())
                }
                Value::Array(_) | Value::Object(_) => None,
            },
        }
    }

    /// The whole value, arrays and objects included, as a [`Value`], undefined
    /// as null.
    #[must_use]
    pub fn to_owned_value(&self) -> Value {
        match *self {
            Self::Json(v) => super::json_to_value(v),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => borrowed::to_value(v),
            Self::Value(v) => v.clone(),
        }
    }

    /// The whole value, arrays and objects included, as a document-order
    /// [`mln_wire::json::Value`], undefined as null.
    #[must_use]
    pub fn to_json_value(&self) -> Json {
        match *self {
            Self::Json(v) => v.clone(),
            #[cfg(not(target_family = "wasm"))]
            Self::Borrowed(v) => v.to_owned_value(),
            Self::Value(v) => super::value_to_json(v),
        }
    }

    /// Parses this value as GeoJSON, reporting any error message in `error`.
    pub fn to_geojson(&self, error: &mut Error) -> Option<crate::feature::geojson::GeoJson> {
        match crate::feature::geojson::from_convertible(self) {
            Ok(geojson) => Some(geojson),
            Err(err) => {
                error.message = err.to_string();
                None
            }
        }
    }
}

impl std::fmt::Debug for Convertible<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Convertible")
    }
}

impl<'a> From<&'a Json> for Convertible<'a> {
    fn from(value: &'a Json) -> Self {
        Self::Json(value)
    }
}

#[cfg(not(target_family = "wasm"))]
impl<'a, 'ctx> From<&'a BorrowedValue<'ctx>> for Convertible<'a> {
    fn from(value: &'a BorrowedValue<'ctx>) -> Self {
        Self::Borrowed(value)
    }
}

impl<'a> From<&'a Value> for Convertible<'a> {
    fn from(value: &'a Value) -> Self {
        Self::Value(value)
    }
}

#[cfg(not(target_family = "wasm"))]
mod borrowed {
    use std::borrow::Cow;

    use mln_wire::json::BorrowedValue;

    use super::{Convertible, Error};
    use crate::feature::Value;
    use crate::hash::{HashSet, RandomState};

    pub(super) fn member<'a, 'ctx>(
        entries: &'a [(Cow<'ctx, str>, BorrowedValue<'ctx>)],
        key: &str,
    ) -> Option<&'a BorrowedValue<'ctx>> {
        entries.iter().rev().find(|(name, _)| **name == *key).map(|(_, value)| value)
    }

    fn has_duplicate_keys(entries: &[(Cow<'_, str>, BorrowedValue<'_>)]) -> bool {
        if entries.len() <= 16 {
            entries.iter().enumerate().any(|(i, (name, _))| entries[..i].iter().any(|(earlier, _)| earlier == name))
        } else {
            let mut seen = HashSet::with_capacity_and_hasher(entries.len(), RandomState::default());
            !entries.iter().all(|(name, _)| seen.insert(&**name))
        }
    }

    pub(super) fn each_member(
        entries: &[(Cow<'_, str>, BorrowedValue<'_>)],
        f: &mut dyn FnMut(&str, &Convertible<'_>) -> Option<Error>,
    ) -> Option<Error> {
        if !has_duplicate_keys(entries) {
            for (name, value) in entries {
                let result = f(name, &Convertible::Borrowed(value));
                if result.is_some() {
                    return result;
                }
            }
            return None;
        }
        let mut seen = HashSet::default();
        for (name, _) in entries {
            if seen.insert(&**name)
                && let Some(value) = member(entries, name)
            {
                let result = f(name, &Convertible::Borrowed(value));
                if result.is_some() {
                    return result;
                }
            }
        }
        None
    }

    pub(super) fn to_value(json: &BorrowedValue<'_>) -> Value {
        match json {
            BorrowedValue::Null => Value::Null,
            BorrowedValue::Bool(b) => Value::Bool(*b),
            BorrowedValue::Uint(u) => Value::Uint(*u),
            BorrowedValue::Int(i) => Value::Int(*i),
            BorrowedValue::Double(d) => Value::Double(*d),
            BorrowedValue::Str(s) => Value::String(s.to_string()),
            BorrowedValue::Array(items) => Value::Array(items.iter().map(to_value).collect()),
            BorrowedValue::Object(entries) => {
                // `VecMap::from_iter` inserts sequentially so later duplicate
                // keys overwrite earlier ones.
                Value::Object(entries.iter().map(|(k, v)| (k.to_string(), to_value(v))).collect())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_each_json_type() {
        let v = mln_wire::json::parse_str(r#"{"a": [1, -2, 3.5, "s", true, null], "b": {"c": 1}}"#).unwrap();
        let c = Convertible::from(&v);
        assert!(c.is_object());
        assert!(!c.is_array());
        assert!(c.object_member("missing").is_none());
        let a = c.object_member("a").unwrap();
        assert!(a.is_array());
        assert_eq!(a.array_length(), 6);
        assert_eq!(a.array_member(0).to_value(), Some(Value::Uint(1)));
        assert_eq!(a.array_member(1).to_value(), Some(Value::Int(-2)));
        assert_eq!(a.array_member(2).to_value(), Some(Value::Double(3.5)));
        assert_eq!(a.array_member(2).to_number(), Some(3.5f32));
        assert_eq!(a.array_member(3).to_string(), Some("s".to_owned()));
        assert_eq!(a.array_member(3).to_number(), None);
        assert_eq!(a.array_member(4).to_bool(), Some(true));
        assert!(a.array_member(5).is_undefined());
        assert_eq!(a.array_member(5).to_value(), Some(Value::Null));
        assert_eq!(a.to_value(), None);
    }

    #[test]
    fn each_member_short_circuits() {
        let v = mln_wire::json::parse_str(r#"{"a": 1, "b": 2, "c": 3}"#).unwrap();
        let c = Convertible::from(&v);
        let mut seen = 0;
        let result = c.each_member(|name, _| {
            seen += 1;
            (name == "b").then(|| Error::new("stop"))
        });
        assert_eq!(result, Some(Error::new("stop")));
        assert_eq!(seen, 2);
    }

    #[test]
    fn accessors_outside_their_preconditions() {
        let number = Json::Uint(1);
        let c = Convertible::from(&number);
        assert_eq!(c.array_length(), 0);
        assert!(c.array_member(0).is_undefined());
        assert!(c.object_member("a").is_none());
        assert_eq!(c.each_member(|_, _| Some(Error::new("member"))), None);
        let array = Json::Array(vec![Json::Uint(1)]);
        assert!(Convertible::from(&array).array_member(1).is_undefined());
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn borrowed_value_handles_duplicate_keys_and_covariance() {
        fn wrap<'a>(v: &'a BorrowedValue<'_>) -> Convertible<'a> {
            Convertible::from(v)
        }

        let raw = r#"{"a": 1, "b": 2, "a": 3}"#;
        let borrowed = mln_wire::json::parse_borrowed(raw).unwrap();
        let c = wrap(&borrowed);
        let copy = c;
        assert_eq!(copy.object_member("a").unwrap().to_value(), Some(Value::Uint(3)));
        let mut pairs = Vec::new();
        assert_eq!(
            copy.each_member(|k, v| {
                pairs.push((k.to_owned(), v.to_value()));
                None
            }),
            None
        );
        assert_eq!(pairs, vec![("a".to_owned(), Some(Value::Uint(3))), ("b".to_owned(), Some(Value::Uint(2)))]);
        assert_eq!(copy.to_json_value(), mln_wire::json::parse_str(raw).unwrap());
    }
}
