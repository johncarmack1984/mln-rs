//! Experimental shared render targets and layer destinations.

use std::sync::Arc;

use crate::conversion::{Convertible, Error};
use crate::member::{ErasedMember, Member, Place};

/// A shared attachment, optionally capped in texels per logical pixel.
#[derive(Debug, PartialEq)]
pub struct Target {
    pub id: Arc<str>,
    pub high_precision: bool,
    pub max_scale: Option<f32>,
}

pub static DESTINATION: Member<Arc<str>> =
    Member::layer("org.maplibre.mlnrs:destination-target", |value, _| name(value));

pub static TARGETS: Member<Vec<Target>> = Member::root("org.maplibre.mlnrs:targets", |value, _| {
    if !value.is_array() {
        return Err(Error::new("expected an array of targets"));
    }
    let mut targets = Vec::with_capacity(value.array_length());
    for i in 0..value.array_length() {
        let target =
            parse_target(&value.array_member(i), &targets).map_err(|e| Error::new(format!("[{i}]: {}", e.message)))?;
        targets.push(target);
    }
    Ok(targets)
});

/// These names belong to core even when experimental style features are disabled.
#[must_use]
pub fn member(place: Place, name: &str) -> Option<&'static dyn ErasedMember> {
    match place {
        Place::Root if name == TARGETS.name() => Some(&TARGETS),
        Place::Layer if name == DESTINATION.name() => Some(&DESTINATION),
        _ => None,
    }
}

fn name(value: &Convertible<'_>) -> Result<Arc<str>, Error> {
    value.to_string().map(Arc::from).ok_or_else(|| Error::new("expected a target's id"))
}

fn parse_target(value: &Convertible<'_>, previous: &[Target]) -> Result<Target, Error> {
    if !value.is_object() {
        return Err(Error::new("expected a target"));
    }
    if let Some(error) = value.each_member(|key, _| {
        (!matches!(key, "id" | "precision" | "max-scale")).then(|| Error::new(format!("no member \"{key}\"")))
    }) {
        return Err(error);
    }
    let id = name(&value.object_member("id").ok_or_else(|| Error::new("expected an id"))?)?;
    if previous.iter().any(|target| target.id == id) {
        return Err(Error::new(format!("a second target \"{id}\"")));
    }
    let high_precision = match value.object_member("precision").filter(|v| !v.is_undefined()) {
        None => false,
        Some(v) => match v.to_string().as_deref() {
            Some("standard") => false,
            Some("high") => true,
            _ => return Err(Error::new("expected a precision of \"standard\" or \"high\"")),
        },
    };
    let max_scale = value
        .object_member("max-scale")
        .filter(|v| !v.is_undefined())
        .map(|v| {
            v.to_number()
                .filter(|n| n.is_finite() && *n >= 0.125)
                .ok_or_else(|| Error::new("expected a max-scale number of at least 0.125"))
        })
        .transpose()?;
    Ok(Target { id, high_precision, max_scale })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;
    use crate::{Style, StyleRegistry};

    const STYLE: &str = r#"{"version":8,"sources":{},"org.maplibre.mlnrs:targets":[{"id":"t","max-scale":0.5,"precision":"high"}],"layers":[{"id":"bg","type":"background","org.maplibre.mlnrs:destination-target":"t"}]}"#;

    #[test]
    fn targets_require_the_host_to_opt_in() {
        let mut style = Style::from_json(&StyleRegistry::with_builtins(), STYLE).unwrap();
        assert!(style.root_property_json(TARGETS.name()).unwrap().is_none());
        assert!(!style.layer_json("bg").unwrap().contains(DESTINATION.name()));
        assert!(style.set_root_property_json(TARGETS.name(), "[]").unwrap_err().message().contains("experimental"));
        assert!(
            style
                .set_layer_property_json("bg", DESTINATION.name(), r#""t""#)
                .unwrap_err()
                .message()
                .contains("experimental")
        );
    }

    #[test]
    fn targets_round_trip_without_a_plugin() {
        let mut style = Style::from_json(&StyleRegistry::experimental_builtins(), STYLE).unwrap();
        assert_eq!(
            style.root_property_json(TARGETS.name()).unwrap().as_deref(),
            Some(r#"[{"id":"t","max-scale":0.5,"precision":"high"}]"#)
        );
        assert_eq!(
            style.members().get(&TARGETS).unwrap(),
            &[Target { id: "t".into(), high_precision: true, max_scale: Some(0.5) }]
        );
        assert_eq!(style.layer("bg").unwrap().members().get(&DESTINATION).map(AsRef::as_ref), Some("t"));
        assert_refused(
            style.set_layer_property_json("bg", DESTINATION.name(), "1").unwrap_err().message(),
            "expected a target's id",
        );
    }

    #[track_caller]
    fn root_refusal(name: &str, json: &str) -> String {
        let error = Style::new(StyleRegistry::experimental_builtins()).set_root_property_json(name, json).unwrap_err();
        assert_eq!(ErrorKind::InvalidArgument, error.kind(), "{}", error.message());
        error.into_message()
    }

    #[track_caller]
    fn assert_refused(message: &str, says: &str) {
        assert!(message.contains(says), "{message:?} doesn't say {says:?}");
    }

    #[test]
    fn the_targets_refuse_what_isnt_a_list_of_distinct_targets() {
        let targets = TARGETS.name();
        assert_refused(&root_refusal(targets, r#"{"id":"a"}"#), "expected an array of targets");
        assert_refused(&root_refusal(targets, r#"["a"]"#), "[0]: expected a target");
        assert_refused(&root_refusal(targets, r#"[{"precision":"high"}]"#), "[0]: expected an id");
        assert_refused(&root_refusal(targets, r#"[{"id":1}]"#), "[0]: expected a target's id");
        assert_refused(&root_refusal(targets, r#"[{"id":"a","size":2}]"#), r#"[0]: no member "size""#);
        assert_refused(&root_refusal(targets, r#"[{"id":"a"},{"id":"a"}]"#), r#"[1]: a second target "a""#);
        let precision = root_refusal(targets, r#"[{"id":"a","precision":"low"}]"#);
        assert_refused(&precision, r#"[0]: expected a precision of "standard" or "high""#);
        let bad_scale_member = root_refusal(targets, r#"[{"id":"a","scale":1}]"#);
        assert_refused(&bad_scale_member, r#"[0]: no member "scale""#);
        let bad_scale_str = root_refusal(targets, r#"[{"id":"a","max-scale":"device"}]"#);
        assert_refused(&bad_scale_str, r"[0]: expected a max-scale number of at least 0.125");
        let bad_scale_low = root_refusal(targets, r#"[{"id":"a","max-scale":0.1}]"#);
        assert_refused(&bad_scale_low, r"[0]: expected a max-scale number of at least 0.125");
        let bad_scale_zero = root_refusal(targets, r#"[{"id":"a","max-scale":0}]"#);
        assert_refused(&bad_scale_zero, r"[0]: expected a max-scale number of at least 0.125");
        let bad_scale_neg = root_refusal(targets, r#"[{"id":"a","max-scale":-1}]"#);
        assert_refused(&bad_scale_neg, r"[0]: expected a max-scale number of at least 0.125");
        let bad_scale_inf = root_refusal(targets, r#"[{"id":"a","max-scale":1e40}]"#);
        assert_refused(&bad_scale_inf, r"[0]: expected a max-scale number of at least 0.125");
    }
}
