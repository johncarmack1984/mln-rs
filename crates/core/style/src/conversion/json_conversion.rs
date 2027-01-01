// Front ends of `Convertible` over `mln_wire::json::Value` and (on non-JS
// targets) `mln_wire::json::BorrowedValue<'_>`.
//
// The array and object accessors are total: a non-array has length 0, a member
// past the end or of a non-array is null (undefined), and a non-object has no
// members.

use mln_wire::json::Value as Json;

use super::convertible::{ConversionTraits, Convertible, Error};
use crate::feature::Value;

static NULL: Json = Json::Null;

impl ConversionTraits for Json {
    fn is_undefined(&self) -> bool {
        self.is_null()
    }

    fn is_array(&self) -> bool {
        self.is_array()
    }

    fn array_length(&self) -> usize {
        self.as_array().map_or(0, <[Json]>::len)
    }

    fn array_member(&self, i: usize) -> Convertible<'_> {
        Convertible::new(self.as_array().and_then(|a| a.get(i)).unwrap_or(&NULL))
    }

    fn is_object(&self) -> bool {
        self.is_object()
    }

    fn object_member(&self, name: &str) -> Option<Convertible<'_>> {
        self.as_object()?.get(name).map(|m| Convertible::new(m))
    }

    fn each_member(&self, f: &mut dyn FnMut(&str, &Convertible<'_>) -> Option<Error>) -> Option<Error> {
        let object = self.as_object()?;
        for (name, value) in object.iter() {
            let result = f(name, &Convertible::new(value));
            if result.is_some() {
                return result;
            }
        }
        None
    }

    fn to_bool(&self) -> Option<bool> {
        self.as_bool()
    }

    fn to_number(&self) -> Option<f32> {
        self.as_f64().map(|d| d as f32)
    }

    fn to_double(&self) -> Option<f64> {
        self.as_f64()
    }

    fn as_str(&self) -> Option<&str> {
        self.as_str()
    }

    fn to_value(&self) -> Option<Value> {
        match self {
            Json::Null => Some(Value::Null),
            Json::Bool(b) => Some(Value::Bool(*b)),
            Json::Uint(u) => Some(Value::Uint(*u)),
            Json::Int(i) => Some(Value::Int(*i)),
            Json::Double(d) => Some(Value::Double(*d)),
            Json::String(s) => Some(Value::String(s.clone())),
            Json::Array(_) | Json::Object(_) => None,
        }
    }

    fn to_owned_value(&self) -> Value {
        super::json_to_value(self)
    }

    fn to_json_value(&self) -> Json {
        self.clone()
    }
}

#[cfg(not(target_family = "wasm"))]
mod borrowed {
    use std::borrow::Cow;

    use mln_wire::json::BorrowedValue;

    use super::{ConversionTraits, Convertible, Error, Json};
    use crate::feature::Value;
    use crate::hash::{HashSet, RandomState};

    static BORROWED_NULL: BorrowedValue<'static> = BorrowedValue::Null;

    fn member<'a, 'ctx>(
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

    fn borrowed_to_value(json: &BorrowedValue<'_>) -> Value {
        match json {
            BorrowedValue::Null => Value::Null,
            BorrowedValue::Bool(b) => Value::Bool(*b),
            BorrowedValue::Uint(u) => Value::Uint(*u),
            BorrowedValue::Int(i) => Value::Int(*i),
            BorrowedValue::Double(d) => Value::Double(*d),
            BorrowedValue::Str(s) => Value::String(s.to_string()),
            BorrowedValue::Array(items) => Value::Array(items.iter().map(borrowed_to_value).collect()),
            BorrowedValue::Object(entries) => {
                // `VecMap::from_iter` inserts sequentially so later duplicate
                // keys overwrite earlier ones.
                Value::Object(entries.iter().map(|(k, v)| (k.to_string(), borrowed_to_value(v))).collect())
            }
        }
    }

    impl ConversionTraits for BorrowedValue<'_> {
        fn is_undefined(&self) -> bool {
            self.is_null()
        }

        fn is_array(&self) -> bool {
            self.is_array()
        }

        fn array_length(&self) -> usize {
            self.as_array().map_or(0, <[_]>::len)
        }

        fn array_member(&self, i: usize) -> Convertible<'_> {
            Convertible::new(self.as_array().and_then(|a| a.get(i)).unwrap_or(&BORROWED_NULL))
        }

        fn is_object(&self) -> bool {
            self.is_object()
        }

        fn object_member(&self, name: &str) -> Option<Convertible<'_>> {
            member(self.as_object()?, name).map(|v| Convertible::new(v))
        }

        fn each_member(&self, f: &mut dyn FnMut(&str, &Convertible<'_>) -> Option<Error>) -> Option<Error> {
            let entries = self.as_object()?;
            if !has_duplicate_keys(entries) {
                for (name, value) in entries {
                    let result = f(name, &Convertible::new(value));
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
                    let result = f(name, &Convertible::new(value));
                    if result.is_some() {
                        return result;
                    }
                }
            }
            None
        }

        fn to_bool(&self) -> Option<bool> {
            self.as_bool()
        }

        fn to_number(&self) -> Option<f32> {
            self.as_f64().map(|d| d as f32)
        }

        fn to_double(&self) -> Option<f64> {
            self.as_f64()
        }

        fn as_str(&self) -> Option<&str> {
            self.as_str()
        }

        fn to_value(&self) -> Option<Value> {
            match self {
                BorrowedValue::Null => Some(Value::Null),
                BorrowedValue::Bool(b) => Some(Value::Bool(*b)),
                BorrowedValue::Uint(u) => Some(Value::Uint(*u)),
                BorrowedValue::Int(i) => Some(Value::Int(*i)),
                BorrowedValue::Double(d) => Some(Value::Double(*d)),
                BorrowedValue::Str(s) => Some(Value::String(s.to_string())),
                BorrowedValue::Array(_) | BorrowedValue::Object(_) => None,
            }
        }

        fn to_owned_value(&self) -> Value {
            borrowed_to_value(self)
        }

        fn to_json_value(&self) -> Json {
            self.to_owned_value()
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
}
