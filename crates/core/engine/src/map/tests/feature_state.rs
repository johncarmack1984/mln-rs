//! The feature state that a map keeps: without a style, across its style's
//! changes, and through each call's selector. The `mln-rs` package's
//! integration tests draw it.

use mln_style::error::ErrorKind;
use mln_style::feature::{FeatureState, Identifier, Value};

use crate::exec::queue::Queue;
use crate::map::{FeatureStateSelector, Map, MapOptions};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};

const EMPTY_STYLE: &str = r#"{"version":8,"sources":{},"layers":[]}"#;
const EMPTY_GEOJSON_SOURCE: &str = r#"{"type":"geojson","data":{"type":"FeatureCollection","features":[]}}"#;

fn map(run_loop: &Queue<()>) -> Map {
    super::test_map(StubFileSource::on_queue(run_loop, ResponseType::Manual), MapOptions::default())
}

fn state(entries: &[(&str, Value)]) -> FeatureState {
    entries.iter().map(|(key, value)| ((*key).to_owned(), value.clone())).collect()
}

/// The feature `id` of the source "points".
fn feature(id: &str) -> FeatureStateSelector {
    FeatureStateSelector::feature("points", Identifier::String(id.to_owned()))
}

/// Every feature of the source "points".
fn source() -> FeatureStateSelector {
    FeatureStateSelector { feature_id: None, ..feature("") }
}

/// The map keeps state before it has a style, and each of its feature state
/// calls checks its selector as the store's key ([`FeatureStateSelector`]'s
/// own tests say which it refuses).
#[test]
fn the_map_keeps_state_without_a_style_and_checks_each_selector() {
    fn kind<T>(result: Result<T, mln_style::error::Error>) -> ErrorKind {
        result.map(drop).unwrap_err().kind()
    }

    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.set_feature_state(&feature("a"), state(&[("hover", Value::Bool(true))])).unwrap();
    assert_eq!(state(&[("hover", Value::Bool(true))]), map.feature_state(&feature("a")).unwrap());
    map.remove_feature_state(&source()).unwrap();
    assert!(map.feature_state(&feature("a")).unwrap().is_empty());

    assert_eq!(ErrorKind::InvalidArgument, kind(map.set_feature_state(&source(), state(&[("n", Value::Null)]))));
    assert_eq!(ErrorKind::InvalidArgument, kind(map.feature_state(&source())));
    assert_eq!(ErrorKind::InvalidArgument, kind(map.remove_feature_state(&source().with_state_key("n"))));
}

/// A removed source takes its own state with it, and a style load every
/// source's.
#[test]
fn a_style_load_and_a_removed_source_clear_the_state() {
    let run_loop = Queue::<()>::new();
    let mut map = map(&run_loop);
    map.load_style_json(EMPTY_STYLE);
    map.add_source_json("points", EMPTY_GEOJSON_SOURCE).unwrap();
    let other = FeatureStateSelector::feature("other", Identifier::Uint(1));
    map.set_feature_state(&feature("a"), state(&[("n", Value::Uint(1))])).unwrap();
    map.set_feature_state(&other, state(&[("n", Value::Uint(2))])).unwrap();

    assert!(map.remove_source("points").is_some());
    assert!(map.feature_state(&feature("a")).unwrap().is_empty());
    assert!(!map.feature_state(&other).unwrap().is_empty());

    map.load_style_json(EMPTY_STYLE);
    assert!(map.feature_state(&other).unwrap().is_empty());
}
