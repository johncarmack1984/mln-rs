//! Wire-native JSON values, compact JSON serialization, and platform-appropriate
//! JSON parsing without `serde` or `serde_json`.
//!
//! [`Value`] preserves object member order (document order) with unique keys,
//! and encodes to the exact same `mln_wire` binary representation as
//! `mln_style::feature::Value`:
//!
//! - tag `0`: `Null`
//! - tag `1`: `Bool(bool)`
//! - tag `2`: `Uint(u64)` (LEB128 varint)
//! - tag `3`: `Int(i64)` (zigzag LEB128 varint)
//! - tag `4`: `Double(f64)` (little-endian IEEE 754)
//! - tag `5`: `String(String)` (length varint + UTF-8 bytes)
//! - tag `6`: `Array(Vec<Value>)` (length varint + items)
//! - tag `7`: `Object(Object)` (length varint + `(key, value)` pairs)
//!
//! On `wasm32` with the `js` feature, [`parse_bytes`] and [`parse_str`] delegate
//! to the browser's native `TextDecoder` + `JSON.parse` and encode the result
//! into `mln_wire` bytes, keeping the Wasm binary free of JSON parser code.
//! Elsewhere, a pure-Rust RFC 8259 parser reads directly into [`BorrowedValue`]
//! (borrowing unescaped strings) or owned [`Value`].

mod float;
#[cfg(not(all(target_family = "wasm", feature = "js")))]
mod parse;
mod stringify;
#[cfg(all(target_family = "wasm", feature = "js"))]
mod web;

use std::borrow::Cow;
use std::fmt;
use std::ops::{Index, IndexMut};

pub use float::{DisplayF32, DisplayF64, f32_to_shortest_f64, format_f64_js, parse_f64, write_f64_js, write_f64_json};
#[cfg(not(all(target_family = "wasm", feature = "js")))]
pub use parse::Scanner;
pub use stringify::{to_js_string, to_string, write_js_value, write_string, write_value};

use crate::{Reader, Wire, Writer, write_len, write_tag};

/// Maximum JSON container nesting depth accepted by the parser and wire decoder.
pub const MAX_DEPTH: usize = 127;

/// Why JSON text or wire bytes failed to parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    message: String,
}

impl JsonError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for JsonError {}

/// Owned JSON input: UTF-8 JSON text, `mln_wire` JSON bytes, or a parsed
/// [`Value`].
///
/// Carrying raw `Wire(Vec<u8>)` lets FFI boundaries copy caller bytes without
/// running recursive decoding on arbitrary caller stacks, deferring parsing to
/// the engine or parse thread.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonInput {
    Text(String),
    Wire(Vec<u8>),
    Value(Value),
}

impl JsonInput {
    /// Borrows this input as a [`JsonSlice`].
    #[must_use]
    pub fn as_slice(&self) -> JsonSlice<'_> {
        match self {
            Self::Text(text) => JsonSlice::Text(text),
            Self::Wire(wire) => JsonSlice::Wire(wire),
            Self::Value(value) => JsonSlice::Value(value),
        }
    }

    /// Whether a text or wire payload has zero bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        match self {
            Self::Text(text) => text.is_empty(),
            Self::Wire(wire) => wire.is_empty(),
            Self::Value(_) => false,
        }
    }

    /// Parses `Text` / `Wire` into a [`Value`], or returns `Value` directly.
    pub fn parse(self) -> Result<Value, JsonError> {
        match self {
            Self::Text(text) => parse_str(&text),
            Self::Wire(wire) => parse_wire(&wire),
            Self::Value(value) => Ok(value),
        }
    }
}

impl From<String> for JsonInput {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for JsonInput {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<&String> for JsonInput {
    fn from(text: &String) -> Self {
        Self::Text(text.clone())
    }
}

impl From<Value> for JsonInput {
    fn from(value: Value) -> Self {
        Self::Value(value)
    }
}

/// Borrowed JSON input: UTF-8 JSON text, `mln_wire` JSON bytes, or a parsed
/// [`Value`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JsonSlice<'a> {
    Text(&'a str),
    Wire(&'a [u8]),
    Value(&'a Value),
}

impl<'a> JsonSlice<'a> {
    /// Whether a text or wire payload has zero bytes.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        match self {
            Self::Text(text) => text.is_empty(),
            Self::Wire(wire) => wire.is_empty(),
            Self::Value(_) => false,
        }
    }

    /// Parses `Text` / `Wire` into an owned [`Value`], or clones `Value`.
    pub fn parse(self) -> Result<Value, JsonError> {
        match self {
            Self::Text(text) => parse_str(text),
            Self::Wire(wire) => parse_wire(wire),
            Self::Value(value) => Ok(value.clone()),
        }
    }

    /// Borrows a pre-parsed [`Value`] or parses `Text` / `Wire` into an owned
    /// [`Value`].
    pub fn to_cow(self) -> Result<Cow<'a, Value>, JsonError> {
        match self {
            Self::Value(value) => Ok(Cow::Borrowed(value)),
            other => other.parse().map(Cow::Owned),
        }
    }

    /// Copies into an owned [`JsonInput`].
    #[must_use]
    pub fn to_owned_input(self) -> JsonInput {
        match self {
            Self::Text(text) => JsonInput::Text(text.to_owned()),
            Self::Wire(wire) => JsonInput::Wire(wire.to_vec()),
            Self::Value(value) => JsonInput::Value(value.clone()),
        }
    }
}

impl<'a> From<&'a str> for JsonSlice<'a> {
    fn from(text: &'a str) -> Self {
        Self::Text(text)
    }
}

impl<'a> From<&'a String> for JsonSlice<'a> {
    fn from(text: &'a String) -> Self {
        Self::Text(text.as_str())
    }
}

impl<'a> From<&'a Value> for JsonSlice<'a> {
    fn from(value: &'a Value) -> Self {
        Self::Value(value)
    }
}

impl<'a> From<&'a JsonInput> for JsonSlice<'a> {
    fn from(input: &'a JsonInput) -> Self {
        input.as_slice()
    }
}

/// A JSON object's members in document order, with unique keys.
///
/// Equality compares key-value sets regardless of member order.
#[derive(Clone, Debug, Default)]
pub struct Object {
    entries: Vec<(String, Value)>,
}

impl PartialEq for Object {
    fn eq(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len() && self.entries.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl Object {
    #[must_use]
    pub const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { entries: Vec::with_capacity(capacity) }
    }

    /// Constructs an object from `(key, value)` pairs in document order,
    /// keeping each key once at its first position with its last value.
    #[must_use]
    pub fn from_pairs(entries: Vec<(String, Value)>) -> Self {
        let mut object = Self { entries };
        object.deduplicate();
        object
    }

    /// Deduplicates keys in place: first position, last value.
    fn deduplicate(&mut self) {
        if self.entries.len() <= 1 {
            return;
        }
        if self.entries.len() <= 16 {
            let mut out: Vec<(String, Value)> = Vec::with_capacity(self.entries.len());
            for (k, v) in self.entries.drain(..) {
                if let Some(existing) = out.iter_mut().find(|(ek, _)| *ek == k) {
                    existing.1 = v;
                } else {
                    out.push((k, v));
                }
            }
            self.entries = out;
        } else {
            let mut positions = crate::hash::HashMap::<String, usize>::with_capacity_and_hasher(
                self.entries.len(),
                crate::hash::Hasher::default(),
            );
            let mut out: Vec<(String, Value)> = Vec::with_capacity(self.entries.len());
            for (k, v) in self.entries.drain(..) {
                if let Some(&idx) = positions.get(&k) {
                    out[idx].1 = v;
                } else {
                    let idx = out.len();
                    positions.insert(k.clone(), idx);
                    out.push((k, v));
                }
            }
            self.entries = out;
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        self.entries.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.iter().any(|(k, _)| k == key)
    }

    /// Inserts `(key, value)`. Replaces an existing key's value in place;
    /// otherwise appends at the end.
    pub fn insert(&mut self, key: String, value: Value) -> Option<Value> {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| *k == key) {
            Some(std::mem::replace(existing, value))
        } else {
            self.entries.push((key, value));
            None
        }
    }

    /// Inserts `(key, value)` only if `key` is absent.
    pub fn insert_if_absent(&mut self, key: String, value: Value) {
        if !self.contains_key(&key) {
            self.entries.push((key, value));
        }
    }

    /// Removes `key`, preserving the order of remaining members.
    pub fn remove(&mut self, key: &str) -> Option<Value> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        Some(self.entries.remove(pos).1)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Value)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = (&str, &mut Value)> {
        self.entries.iter_mut().map(|(k, v)| (k.as_str(), v))
    }

    pub fn keys(&self) -> impl ExactSizeIterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }

    #[must_use]
    pub fn as_slice(&self) -> &[(String, Value)] {
        &self.entries
    }
}

impl IntoIterator for Object {
    type Item = (String, Value);
    type IntoIter = std::vec::IntoIter<(String, Value)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a> IntoIterator for &'a Object {
    type Item = &'a (String, Value);
    type IntoIter = std::slice::Iter<'a, (String, Value)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

impl Extend<(String, Value)> for Object {
    fn extend<T: IntoIterator<Item = (String, Value)>>(&mut self, iter: T) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl FromIterator<(String, Value)> for Object {
    fn from_iter<T: IntoIterator<Item = (String, Value)>>(iter: T) -> Self {
        Self::from_pairs(iter.into_iter().collect())
    }
}

/// A document-order JSON value that encodes directly with `mln_wire`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Uint(u64),
    Int(i64),
    Double(f64),
    String(String),
    Array(Vec<Value>),
    Object(Object),
}

impl Value {
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[must_use]
    pub const fn is_bool(&self) -> bool {
        matches!(self, Self::Bool(_))
    }

    #[must_use]
    pub const fn is_number(&self) -> bool {
        matches!(self, Self::Uint(_) | Self::Int(_) | Self::Double(_))
    }

    #[must_use]
    pub const fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }

    #[must_use]
    pub const fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }

    #[must_use]
    pub const fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint(u) => Some(u),
            Self::Int(i) => u64::try_from(i).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(i) => Some(i),
            Self::Uint(u) => i64::try_from(u).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Uint(u) => Some(u as f64),
            Self::Int(i) => Some(i as f64),
            Self::Double(d) => Some(d),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Value>> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_object(&self) -> Option<&Object> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }

    pub const fn as_object_mut(&mut self) -> Option<&mut Object> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object()?.get(key)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        self.as_object_mut()?.get_mut(key)
    }

    #[must_use]
    pub fn take(&mut self) -> Value {
        std::mem::replace(self, Value::Null)
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&to_string(self))
    }
}

impl PartialEq<bool> for Value {
    fn eq(&self, other: &bool) -> bool {
        matches!(self, Self::Bool(b) if b == other)
    }
}

impl PartialEq<str> for Value {
    fn eq(&self, other: &str) -> bool {
        matches!(self, Self::String(s) if s == other)
    }
}

impl PartialEq<&str> for Value {
    fn eq(&self, other: &&str) -> bool {
        matches!(self, Self::String(s) if s == other)
    }
}

impl PartialEq<String> for Value {
    fn eq(&self, other: &String) -> bool {
        matches!(self, Self::String(s) if s == other)
    }
}

impl PartialEq<u64> for Value {
    fn eq(&self, other: &u64) -> bool {
        self.as_u64() == Some(*other)
    }
}

impl PartialEq<i64> for Value {
    fn eq(&self, other: &i64) -> bool {
        self.as_i64() == Some(*other)
    }
}

impl PartialEq<f64> for Value {
    fn eq(&self, other: &f64) -> bool {
        self.as_f64() == Some(*other)
    }
}

impl PartialEq<u32> for Value {
    fn eq(&self, other: &u32) -> bool {
        self.as_u64() == Some(u64::from(*other))
    }
}

impl PartialEq<i32> for Value {
    fn eq(&self, other: &i32) -> bool {
        self.as_i64() == Some(i64::from(*other))
    }
}

impl PartialEq<Value> for bool {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for str {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for &str {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for String {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for u64 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for i64 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for f64 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for u32 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

impl PartialEq<Value> for i32 {
    fn eq(&self, other: &Value) -> bool {
        other == self
    }
}

static NULL: Value = Value::Null;

impl Index<&str> for Value {
    type Output = Value;

    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).unwrap_or(&NULL)
    }
}

impl IndexMut<&str> for Value {
    fn index_mut(&mut self, key: &str) -> &mut Self::Output {
        if !self.is_object() {
            *self = Self::Object(Object::new());
        }
        match self {
            Self::Object(map) => &mut map[key],
            other => other,
        }
    }
}

impl Index<usize> for Value {
    type Output = Value;

    fn index(&self, index: usize) -> &Self::Output {
        self.as_array().and_then(|a| a.get(index)).unwrap_or(&NULL)
    }
}

impl Index<&str> for Object {
    type Output = Value;

    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).unwrap_or(&NULL)
    }
}

impl IndexMut<&str> for Object {
    fn index_mut(&mut self, key: &str) -> &mut Self::Output {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            return &mut self.entries[pos].1;
        }
        self.entries.push((key.to_owned(), Value::Null));
        let last = self.entries.len() - 1;
        &mut self.entries[last].1
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<u8> for Value {
    fn from(v: u8) -> Self {
        Self::Uint(u64::from(v))
    }
}
impl From<u16> for Value {
    fn from(v: u16) -> Self {
        Self::Uint(u64::from(v))
    }
}
impl From<u32> for Value {
    fn from(v: u32) -> Self {
        Self::Uint(u64::from(v))
    }
}
impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Self::Uint(v)
    }
}
impl From<usize> for Value {
    fn from(v: usize) -> Self {
        Self::Uint(v as u64)
    }
}
impl From<i8> for Value {
    fn from(v: i8) -> Self {
        u64::try_from(v).map_or_else(|_| Self::Int(i64::from(v)), Self::Uint)
    }
}
impl From<i16> for Value {
    fn from(v: i16) -> Self {
        u64::try_from(v).map_or_else(|_| Self::Int(i64::from(v)), Self::Uint)
    }
}
impl From<i32> for Value {
    fn from(v: i32) -> Self {
        u64::try_from(v).map_or_else(|_| Self::Int(i64::from(v)), Self::Uint)
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        u64::try_from(v).map_or(Self::Int(v), Self::Uint)
    }
}
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Self::Double(f64::from(v))
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Self::Double(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Self {
        Self::Array(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Clone + Into<Value>> From<&[T]> for Value {
    fn from(v: &[T]) -> Self {
        Self::Array(v.iter().cloned().map(Into::into).collect())
    }
}
impl<T: Into<Value>, const N: usize> From<[T; N]> for Value {
    fn from(v: [T; N]) -> Self {
        Self::Array(v.into_iter().map(Into::into).collect())
    }
}
impl From<&String> for Value {
    fn from(v: &String) -> Self {
        Self::String(v.clone())
    }
}
impl From<&Value> for Value {
    fn from(v: &Value) -> Self {
        v.clone()
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        v.map_or(Self::Null, Into::into)
    }
}
impl From<Object> for Value {
    fn from(v: Object) -> Self {
        Self::Object(v)
    }
}

/// Constructs an [`mln_wire::json::Value`](crate::json::Value) from a JSON
/// literal.
#[macro_export]
macro_rules! json {
    (null) => {
        $crate::json::Value::Null
    };
    (true) => {
        $crate::json::Value::Bool(true)
    };
    (false) => {
        $crate::json::Value::Bool(false)
    };
    ([]) => {
        $crate::json::Value::Array(::std::vec::Vec::new())
    };
    ([ $($tt:tt)+ ]) => {
        $crate::json::Value::Array($crate::__json_array!([] $($tt)+))
    };
    ({}) => {
        $crate::json::Value::Object($crate::json::Object::new())
    };
    ({ $($tt:tt)+ }) => {
        $crate::json::Value::Object({
            let mut object = $crate::json::Object::new();
            $crate::__json_object!(object () ($($tt)+) ($($tt)+));
            object
        })
    };
    ($other:expr) => {
        $crate::json::Value::from($other)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __json_array {
    ([ $($elems:expr,)* ]) => {
        vec![ $($elems,)* ]
    };
    ([ $($elems:expr),* ]) => {
        vec![ $($elems),* ]
    };
    ([ $($elems:expr,)* ] null $($rest:tt)*) => {
        $crate::__json_array!([ $($elems,)* $crate::json!(null) ] $($rest)*)
    };
    ([ $($elems:expr,)* ] true $($rest:tt)*) => {
        $crate::__json_array!([ $($elems,)* $crate::json!(true) ] $($rest)*)
    };
    ([ $($elems:expr,)* ] false $($rest:tt)*) => {
        $crate::__json_array!([ $($elems,)* $crate::json!(false) ] $($rest)*)
    };
    ([ $($elems:expr,)* ] [ $($array:tt)* ] $($rest:tt)*) => {
        $crate::__json_array!([ $($elems,)* $crate::json!([ $($array)* ]) ] $($rest)*)
    };
    ([ $($elems:expr,)* ] { $($object:tt)* } $($rest:tt)*) => {
        $crate::__json_array!([ $($elems,)* $crate::json!({ $($object)* }) ] $($rest)*)
    };
    ([ $($elems:expr,)* ] $next:expr, $($rest:tt)*) => {
        $crate::__json_array!([ $($elems,)* $crate::json!($next), ] $($rest)*)
    };
    ([ $($elems:expr,)* ] $last:expr) => {
        $crate::__json_array!([ $($elems,)* $crate::json!($last) ])
    };
    ([ $($elems:expr),* ] , $($rest:tt)*) => {
        $crate::__json_array!([ $($elems,)* ] $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __json_object {
    ($object:ident () () ()) => {};
    ($object:ident ($($key:tt)+) (: null $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!(@done $object ($($key)+) ($crate::json!(null)) ($($rest)*));
    };
    ($object:ident ($($key:tt)+) (: true $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!(@done $object ($($key)+) ($crate::json!(true)) ($($rest)*));
    };
    ($object:ident ($($key:tt)+) (: false $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!(@done $object ($($key)+) ($crate::json!(false)) ($($rest)*));
    };
    ($object:ident ($($key:tt)+) (: [ $($array:tt)* ] $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!(@done $object ($($key)+) ($crate::json!([ $($array)* ])) ($($rest)*));
    };
    ($object:ident ($($key:tt)+) (: { $($map:tt)* } $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!(@done $object ($($key)+) ($crate::json!({ $($map)* })) ($($rest)*));
    };
    ($object:ident ($($key:tt)+) (: $value:expr , $($rest:tt)*) $copy:tt) => {
        $object.insert(::std::string::String::from($($key)+), $crate::json!($value));
        $crate::__json_object!($object () ($($rest)*) ($($rest)*));
    };
    ($object:ident ($($key:tt)+) (: $value:expr) $copy:tt) => {
        $object.insert(::std::string::String::from($($key)+), $crate::json!($value));
    };
    (@done $object:ident ($($key:tt)+) ($value:expr) ( , $($rest:tt)*)) => {
        $object.insert(::std::string::String::from($($key)+), $value);
        $crate::__json_object!($object () ($($rest)*) ($($rest)*));
    };
    (@done $object:ident ($($key:tt)+) ($value:expr) ()) => {
        $object.insert(::std::string::String::from($($key)+), $value);
    };
    ($object:ident () (($key:expr) : $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!($object ($key) (: $($rest)*) (: $($rest)*));
    };
    ($object:ident ($($key:tt)*) (: $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!($object ($($key)*) (: $($rest)*) (: $($rest)*));
    };
    ($object:ident ($($key:tt)*) ($tt:tt $($rest:tt)*) $copy:tt) => {
        $crate::__json_object!($object ($($key)* $tt) ($($rest)*) ($($rest)*));
    };
}

impl Wire for Value {
    fn write(&self, w: &mut Writer<'_>) {
        match self {
            Self::Null => write_tag(w, 0),
            Self::Bool(b) => {
                write_tag(w, 1);
                b.write(w);
            }
            Self::Uint(u) => {
                write_tag(w, 2);
                u.write(w);
            }
            Self::Int(i) => {
                write_tag(w, 3);
                i.write(w);
            }
            Self::Double(d) => {
                write_tag(w, 4);
                d.write(w);
            }
            Self::String(s) => {
                write_tag(w, 5);
                s.write(w);
            }
            Self::Array(items) => {
                write_tag(w, 6);
                write_len(w, items.len());
                for item in items {
                    item.write(w);
                }
            }
            Self::Object(object) => {
                write_tag(w, 7);
                write_len(w, object.len());
                for (k, v) in object {
                    k.write(w);
                    v.write(w);
                }
            }
        }
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        read_value_depth(r, 0)
    }
}

fn read_value_depth(r: &mut Reader<'_>, depth: usize) -> Option<Value> {
    Some(match r.tag()? {
        0 => Value::Null,
        1 => Value::Bool(bool::read(r)?),
        2 => Value::Uint(u64::read(r)?),
        3 => Value::Int(i64::read(r)?),
        4 => {
            let d = f64::read(r)?;
            if !d.is_finite() {
                return r.fail("non-finite JSON number");
            }
            Value::Double(d)
        }
        5 => Value::String(String::read(r)?),
        6 => {
            if depth >= MAX_DEPTH {
                return r.fail("JSON nesting too deep");
            }
            let len = r.length()?;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_value_depth(r, depth + 1)?);
            }
            Value::Array(items)
        }
        7 => {
            if depth >= MAX_DEPTH {
                return r.fail("JSON nesting too deep");
            }
            let len = r.length()?;
            let mut entries = Vec::with_capacity(len);
            for _ in 0..len {
                let key = String::read(r)?;
                let value = read_value_depth(r, depth + 1)?;
                entries.push((key, value));
            }
            Value::Object(Object::from_pairs(entries))
        }
        _ => return r.fail_tag(),
    })
}

/// A borrowed JSON tree whose unescaped strings slice directly into the input
/// text and whose objects keep members in a `Vec` in document order without
/// hashing.
#[cfg(not(all(target_family = "wasm", feature = "js")))]
#[derive(Clone, Debug, PartialEq)]
pub enum BorrowedValue<'a> {
    Null,
    Bool(bool),
    Uint(u64),
    Int(i64),
    Double(f64),
    Str(Cow<'a, str>),
    Array(Vec<BorrowedValue<'a>>),
    Object(Vec<(Cow<'a, str>, BorrowedValue<'a>)>),
}

#[cfg(not(all(target_family = "wasm", feature = "js")))]
impl<'a> BorrowedValue<'a> {
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[must_use]
    pub const fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }

    #[must_use]
    pub const fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint(u) => Some(u),
            Self::Int(i) => u64::try_from(i).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(i) => Some(i),
            Self::Uint(u) => i64::try_from(u).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Uint(u) => Some(u as f64),
            Self::Int(i) => Some(i as f64),
            Self::Double(d) => Some(d),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[BorrowedValue<'a>]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_object(&self) -> Option<&[(Cow<'a, str>, BorrowedValue<'a>)]> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }

    /// Converts this borrowed tree into an owned [`Value`].
    #[must_use]
    pub fn into_owned(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(b),
            Self::Uint(u) => Value::Uint(u),
            Self::Int(i) => Value::Int(i),
            Self::Double(d) => Value::Double(d),
            Self::Str(s) => Value::String(s.into_owned()),
            Self::Array(items) => Value::Array(items.into_iter().map(Self::into_owned).collect()),
            Self::Object(entries) => Value::Object(Object::from_pairs(
                entries.into_iter().map(|(k, v)| (k.into_owned(), v.into_owned())).collect(),
            )),
        }
    }

    /// Clones this borrowed tree into an owned [`Value`].
    #[must_use]
    pub fn to_owned_value(&self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(*b),
            Self::Uint(u) => Value::Uint(*u),
            Self::Int(i) => Value::Int(*i),
            Self::Double(d) => Value::Double(*d),
            Self::Str(s) => Value::String(s.to_string()),
            Self::Array(items) => Value::Array(items.iter().map(Self::to_owned_value).collect()),
            Self::Object(entries) => Value::Object(Object::from_pairs(
                entries.iter().map(|(k, v)| (k.to_string(), v.to_owned_value())).collect(),
            )),
        }
    }
}

/// Parses UTF-8 JSON text into a borrowed tree (zero-copy unescaped strings).
#[cfg(not(all(target_family = "wasm", feature = "js")))]
pub fn parse_borrowed(text: &str) -> Result<BorrowedValue<'_>, JsonError> {
    parse::parse_borrowed(text)
}

/// Parses UTF-8 JSON text into an owned [`Value`].
///
/// On browser Wasm (`target_family = "wasm"` with `feature = "js"`), this
/// delegates to the browser's `JSON.parse` via `json_wire.js`: non-finite
/// overflows (`1e400`) and unpaired surrogates are rejected and 64-bit integer
/// literals in `[i64::MIN, u64::MAX]` are preserved via ES2025 `context.source`,
/// while JS collapses whole-number floats (`30.0` → `Uint(30)`) and `-0`
/// (`Double(-0.0)`), matching JS `Number` semantics.
pub fn parse_str(text: &str) -> Result<Value, JsonError> {
    #[cfg(all(target_family = "wasm", feature = "js"))]
    {
        web::parse_bytes(text.as_bytes())
    }
    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    {
        parse::parse_borrowed(text).map(BorrowedValue::into_owned)
    }
}

/// Parses UTF-8 JSON bytes into an owned [`Value`].
pub fn parse_bytes(bytes: &[u8]) -> Result<Value, JsonError> {
    #[cfg(all(target_family = "wasm", feature = "js"))]
    {
        web::parse_bytes(bytes)
    }
    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    {
        let text = std::str::from_utf8(bytes).map_err(|e| JsonError::new(format!("invalid UTF-8: {e}")))?;
        parse::parse_borrowed(text).map(BorrowedValue::into_owned)
    }
}

/// Decodes a [`Value`] from `mln_wire` bytes.
pub fn parse_wire(bytes: &[u8]) -> Result<Value, JsonError> {
    crate::from_slice::<Value>(bytes).map_err(|e| JsonError::new(e.to_string()))
}

/// Encodes a [`Value`] into `mln_wire` bytes.
#[must_use]
pub fn to_wire(value: &Value) -> Vec<u8> {
    let mut w = Writer::new();
    value.write(&mut w);
    w.finish().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_round_trip_all_types() {
        let mut obj = Object::new();
        obj.insert("null".into(), Value::Null);
        obj.insert("bool".into(), Value::Bool(true));
        obj.insert("uint".into(), Value::Uint(u64::MAX));
        obj.insert("int".into(), Value::Int(i64::MIN));
        obj.insert("double".into(), Value::Double(1.25));
        obj.insert("str".into(), Value::String("hello \"world\"\n\t".into()));
        obj.insert("arr".into(), Value::Array(vec![Value::Uint(1), Value::Int(-2), Value::Null]));
        let val = Value::Object(obj);

        let wire = to_wire(&val);
        let decoded = parse_wire(&wire).unwrap();
        assert_eq!(decoded, val);
    }

    #[test]
    fn wire_enforces_exact_nesting_and_finite_doubles() {
        // 127 empty nested arrays succeed; 128 fail.
        let mut ok = [6u8, 1u8].repeat(MAX_DEPTH - 1);
        ok.extend_from_slice(&[6, 0]);
        assert!(parse_wire(&ok).is_ok());

        let mut too_deep = [6u8, 1u8].repeat(MAX_DEPTH);
        too_deep.extend_from_slice(&[6, 0]);
        assert!(parse_wire(&too_deep).is_err());

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bytes = vec![4u8];
            bytes.extend_from_slice(&bad.to_le_bytes());
            assert!(parse_wire(&bytes).is_err());
        }
    }

    #[test]
    fn duplicate_keys_keep_first_position_and_last_value() {
        for count in [3, 20] {
            let fillers: Vec<_> = (0..count).map(|i| format!("\"k{i}\": {i}")).collect();
            let text = format!("{{\"a\": 1, \"b\": 2, {}, \"a\": 3}}", fillers.join(", "));
            let val = parse_str(&text).unwrap();
            let obj = val.as_object().unwrap();
            assert_eq!(obj.as_slice()[0], ("a".to_owned(), Value::Uint(3)));
            assert_eq!(obj.as_slice()[1], ("b".to_owned(), Value::Uint(2)));
            assert_eq!(obj.len(), count + 2);
        }
    }

    #[test]
    fn rfc8259_parsing_and_errors() {
        let text = r#"{"a": [1, -2, 3.5, "s", "e\"s\n\t\b\f\r\/\\", "\u0041\uD83D\uDE00", true, false, null, -0, 18446744073709551615, -9223372036854775808, 1e-320], "b": {"c": 1}}"#;
        let v = parse_str(text).unwrap();
        let a = v["a"].as_array().unwrap();
        assert_eq!(a[0], Value::Uint(1));
        assert_eq!(a[1], Value::Int(-2));
        assert_eq!(a[2], Value::Double(3.5));
        assert_eq!(a[3], Value::String("s".into()));
        assert_eq!(a[4], Value::String("e\"s\n\t\x08\x0c\r/\\".into()));
        assert_eq!(a[5], Value::String("A😀".into()));
        assert_eq!(a[6], Value::Bool(true));
        assert_eq!(a[7], Value::Bool(false));
        assert_eq!(a[8], Value::Null);
        assert_eq!(a[9].as_f64(), Some(0.0));
        #[cfg(not(all(target_family = "wasm", feature = "js")))]
        assert_eq!(a[9], Value::Int(0));
        assert_eq!(a[10], Value::Uint(u64::MAX));
        assert_eq!(a[11], Value::Int(i64::MIN));
        assert_eq!(a[12], Value::Double(1e-320));

        // Invalid inputs.
        for bad in [
            "",
            "   ",
            "01",
            "-01",
            "+1",
            "1.",
            ".5",
            "1e",
            "1e+",
            "1e400",
            "[1,]",
            r#"{"a":1,}"#,
            "1 2",
            "\"unterminated",
            "\"raw\nnewline\"",
            r#""\x""#,
            r#""\u123""#,
            r#""\uD83D""#,
            r#""\uDE00""#,
            r#""\uD83D\u0041""#,
            "tru",
            "fals",
            "nul",
            "{1:2}",
        ] {
            assert!(parse_str(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn stringify_round_trips_and_formats_js_numbers() {
        let v = parse_str(r#"{"a":[1,-2,3.5,30.0,"x\"y\n\u0001",true,false,null]}"#).unwrap();
        let s = to_string(&v);
        assert_eq!(s, r#"{"a":[1,-2,3.5,30.0,"x\"y\n\u0001",true,false,null]}"#);
        assert_eq!(parse_str(&s).unwrap(), v);

        let js = to_js_string(&v);
        assert_eq!(js, r#"{"a":[1,-2,3.5,30,"x\"y\n\u0001",true,false,null]}"#);
        assert_eq!(to_string(&Value::Double(f64::NAN)), "null");
        assert_eq!(to_string(&Value::Double(f64::INFINITY)), "null");
        assert_eq!(to_js_string(&Value::Double(-0.0)), "0");
    }

    #[cfg(not(all(target_family = "wasm", feature = "js")))]
    #[test]
    fn borrowed_strings_avoid_allocation_when_unescaped() {
        let text = r#"{"key": "value", "escaped": "a\"b"}"#;
        let doc = parse_borrowed(text).unwrap();
        let entries = doc.as_object().unwrap();
        assert!(matches!(entries[0].0, Cow::Borrowed("key")));
        assert!(matches!(entries[0].1, BorrowedValue::Str(Cow::Borrowed("value"))));
        assert_eq!(entries[1].1.as_str(), Some("a\"b"));
    }

    #[test]
    fn parser_enforces_recursion_limit() {
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert!(parse_str(&deep).is_err());
        let ok = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(parse_str(&ok).is_ok());
    }
}
