use std::sync::Arc;

use super::*;
use crate::conversion::{Converter, Convertible, Error};
use crate::expression::{Functions, GlobalStateMap, Image, ValueConverter, dsl};
use crate::feature::Value;
use crate::interpolate::NO_NUMBER;
use crate::light::LightProperties;
use crate::property::convert::{ParseOptions, convert_property_value};
use crate::property::evaluation::ZoomHistory;
use crate::property::expression::PropertyExpression;
use crate::property::value::PropertyValue;
use crate::tests::util::{parse_json, start};

fn parameters(elapsed: Duration, global_state: Option<Arc<GlobalStateMap>>) -> PropertyEvaluationParameters {
    let mut zoom_history = ZoomHistory::default();
    zoom_history.update(0.0, Some(start() + elapsed));
    let mut parameters =
        PropertyEvaluationParameters::with_zoom_history(zoom_history, Some(start() + elapsed), Duration::ZERO);
    parameters.global_state = global_state;
    parameters
}

fn evaluate(property: &mut TransitioningValue<PropertyValue<f32>>, elapsed: Duration) -> f32 {
    *property.evaluate(Evaluated::plain, &parameters(elapsed, None), 0.0).uniform()
}

fn ms(millis: u64) -> Duration {
    Duration::from_millis(millis)
}

/// A constant set with `options` after a constant 0.
fn from_zero_to_one(options: PropertyTransition) -> TransitioningValue<PropertyValue<f32>> {
    let zero = TransitioningValue::with_prior(
        PropertyValue::Constant(0.0),
        TransitioningValue::default(),
        &options,
        None,
        Some(start()),
    );
    TransitioningValue::with_prior(PropertyValue::Constant(1.0), zero, &options, None, Some(start()))
}

#[test]
fn a_constant_transitions_after_its_delay_easing_in_and_out() {
    let mut unset = TransitioningValue::<PropertyValue<f32>>::default();
    assert_eq!(evaluate(&mut unset, Duration::ZERO), 0.0);

    let untransitioned = PropertyTransition::default();
    let undelayed = PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() };
    let delayed = PropertyTransition { delay: Some(ms(1000)), ..undelayed };
    for (options, elapsed, value) in [
        (untransitioned, 0, 1.0),
        (undelayed, 0, 0.0),
        (undelayed, 500, 0.5),
        (undelayed, 1500, 1.0),
        (delayed, 500, 0.0),
        (delayed, 612, 0.0),
        (delayed, 1500, 0.5),
        (delayed, 2500, 1.0),
    ] {
        let mut property = from_zero_to_one(options);
        assert_eq!(evaluate(&mut property, ms(elapsed)), value, "{options:?} after {elapsed} ms");
    }
}

/// A value set in place of none, for a property whose default is no value,
/// shows at once, after its delay, and its transition is over then: there
/// was nothing to ease. A value set after it eases from it, before and
/// after the first transition would have ended. Unsetting it shows none at
/// once.
#[test]
fn a_transition_from_or_to_no_value_has_nothing_to_ease() {
    let options = PropertyTransition { duration: Some(ms(300)), ..PropertyTransition::default() };
    let at = |property: &mut TransitioningValue<PropertyValue<f32>>, elapsed: u64| {
        *property.evaluate(Evaluated::plain, &parameters(ms(elapsed), None), NO_NUMBER).uniform()
    };
    let unset = TransitioningValue::<PropertyValue<f32>>::default();
    let ten = TransitioningValue::with_prior(PropertyValue::Constant(10.0), unset, &options, None, Some(start()));
    let mut shown = ten.clone();
    assert_eq!(at(&mut shown, 150), 10.0);
    assert!(!shown.has_transition());

    let delayed = PropertyTransition { delay: Some(ms(100)), ..options };
    let mut late = TransitioningValue::with_prior(
        PropertyValue::Constant(10.0),
        TransitioningValue::default(),
        &delayed,
        None,
        Some(start()),
    );
    assert_eq!(at(&mut late, 50), NO_NUMBER);
    assert_eq!(at(&mut late, 100), 10.0);
    assert!(!late.has_transition());

    // Set again halfway through the first transition.
    let mut twenty = TransitioningValue::with_prior(
        PropertyValue::Constant(20.0),
        ten.clone(),
        &options,
        None,
        Some(start() + ms(150)),
    );
    assert_eq!(at(&mut twenty, 150), 10.0);
    assert_eq!(at(&mut twenty, 300), 15.0);
    assert_eq!(at(&mut twenty, 450), 20.0);

    let mut unset_again =
        TransitioningValue::with_prior(PropertyValue::Undefined, ten, &options, None, Some(start() + ms(300)));
    assert_eq!(at(&mut unset_again, 450), NO_NUMBER);
    assert!(!unset_again.has_transition());
}

/// A value set to what it already is starts no transition, whatever it
/// reads, and one it is in runs on as it was.
#[test]
fn a_value_set_to_what_it_already_is_transitions_no_further() {
    let again = TransitionParameters::new(
        Some(start() + ms(500)),
        PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() },
    );
    for value in [PropertyValue::Constant(1.0), parsed::<f32>(r#"["interpolate", ["linear"], ["zoom"], 0, 0, 10, 10]"#)]
    {
        let set = TransitionableValue::new(value);
        let property = set.transition(&untransitioned(), TransitioningValue::default());
        assert!(!set.transition(&again, property).has_transition(), "{set:?}");
    }

    let mut property =
        from_zero_to_one(PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() });
    assert_eq!(evaluate(&mut property, ms(500)), 0.5);
    property = TransitionableValue::new(PropertyValue::Constant(1.0)).transition(&again, property);
    assert_eq!(evaluate(&mut property, ms(500)), 0.5);
    assert_eq!(evaluate(&mut property, ms(1000)), 1.0);
    assert!(!property.has_transition());
}

/// A transition from a value that reads the zoom eases wherever the zoom
/// goes, though it starts where its two values are equal.
#[test]
fn a_transition_between_values_equal_at_one_zoom_eases_at_another() {
    let at = |property: &mut TransitioningValue<PropertyValue<f32>>, zoom: f64, elapsed: u64| {
        let now = Some(start() + ms(elapsed));
        let mut zoom_history = ZoomHistory::default();
        zoom_history.update(zoom, now);
        let parameters = PropertyEvaluationParameters::with_zoom_history(zoom_history, now, Duration::ZERO);
        *property.evaluate(Evaluated::plain, &parameters, 0.0).uniform()
    };
    let by_zoom = parsed::<f32>(r#"["interpolate", ["linear"], ["zoom"], 0, 0, 10, 10]"#);
    let mut property = TransitioningValue::with_prior(
        PropertyValue::Constant(0.0),
        TransitioningValue::new(by_zoom),
        &PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() },
        None,
        Some(start()),
    );
    assert_eq!(at(&mut property, 0.0, 0), 0.0);
    assert_eq!(at(&mut property, 10.0, 500), 5.0);
}

/// Evaluating past its end drops the transition.
#[test]
fn a_transition_ends_at_its_duration() {
    let mut property =
        from_zero_to_one(PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() });
    assert_eq!(evaluate(&mut property, ms(500)), 0.5);
    assert!(property.has_transition());
    assert_eq!(evaluate(&mut property, ms(1000)), 1.0);
    assert!(!property.has_transition());
}

/// A transition eases with the style's curve, or the default curve, which
/// eases in.
#[test]
fn a_transition_eases_with_the_styles_curve() {
    let transition = PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() };
    // (the host's easing, progress after 250 ms)
    for (easing, expected) in [(None, 0.0708), (Some(CubicBezierInterpolator::new(0.0, 0.0, 0.25, 1.0)), 0.5481)] {
        let property = TransitionableValue::new(PropertyValue::Constant(1.0_f32));
        let prior = TransitioningValue::new(PropertyValue::Constant(0.0_f32));
        let parameters = TransitionParameters { easing, ..TransitionParameters::new(Some(start()), transition) };
        let mut property = property.transition(&parameters, prior);
        let progress = evaluate(&mut property, ms(250));
        assert!((progress - expected).abs() < 1e-3, "{easing:?}: {progress}");
    }
}

/// A transition to a data-driven value shows the final value at once.
#[test]
fn a_transition_to_a_data_driven_value_ends_at_once() {
    let transition = PropertyTransition { delay: Some(ms(1000)), duration: Some(ms(1000)) };
    let zero = TransitioningValue::new(PropertyValue::Constant(0.0_f32));
    let expression = PropertyExpression::<f32>::from_expr(dsl::number(dsl::get_str("property_name"), None));
    let mut property =
        TransitioningValue::with_prior(PropertyValue::Expression(expression), zero, &transition, None, Some(start()));
    assert!(!property.evaluate(Evaluated::plain, &parameters(Duration::ZERO, None), 0.0).is_constant());
}

fn parsed<T: Converter + ValueConverter + Clone>(json: &str) -> PropertyValue<T> {
    let mut error = Error::default();
    let value = convert_property_value::<T>(
        &Convertible::from(&parse_json(json)),
        &mut error,
        ParseOptions { allow_data_expressions: true, convert_tokens: false, interpolated: T::INTERPOLATED },
        &Functions::with_builtins(),
    );
    value.unwrap_or_else(|| panic!("{json}: {}", error.message))
}

fn width(width: f64) -> Arc<GlobalStateMap> {
    Arc::new(GlobalStateMap::from_iter([("width".to_owned(), Value::Double(width))]))
}

/// A change of `changed_key` from `prior_state`, `elapsed` after the start,
/// with a one second transition.
fn state_change(
    prior_state: Arc<GlobalStateMap>,
    changed_key: &str,
    elapsed: u64,
    state_only: bool,
) -> TransitionParameters {
    TransitionParameters {
        now: Some(start() + ms(elapsed)),
        transition: PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() },
        easing: None,
        global_state_change: Some(GlobalStateChange {
            prior_state,
            changed_keys: Arc::new(VecSet::from_iter([changed_key.to_owned()])),
            state_only,
        }),
    }
}

fn untransitioned() -> TransitionParameters {
    TransitionParameters::new(Some(start()), PropertyTransition::default())
}

fn evaluate_with(
    property: &mut TransitioningValue<PropertyValue<f32>>,
    state: Arc<GlobalStateMap>,
    elapsed: u64,
) -> f32 {
    *property.evaluate(Evaluated::plain, &parameters(ms(elapsed), Some(state)), 0.0).uniform()
}

/// A global state change transitions a property that reads the changed key
/// from the value the prior state gave it; a change back halfway, with or
/// without a layer change in the same frame, starts from the value shown.
#[test]
fn a_global_state_change_transitions_from_the_value_shown() {
    for state_only in [true, false] {
        let set = TransitionableValue::new(parsed::<f32>(r#"["global-state", "width"]"#));
        let mut property = set.transition(&untransitioned(), TransitioningValue::default());
        assert_eq!(evaluate_with(&mut property, width(0.0), 0), 0.0);

        property = set.transition(&state_change(width(0.0), "width", 0, true), property);
        assert_eq!(evaluate_with(&mut property, width(1.0), 0), 0.0);
        assert_eq!(evaluate_with(&mut property, width(1.0), 500), 0.5);

        property = set.transition(&state_change(width(1.0), "width", 500, state_only), property);
        assert_eq!(evaluate_with(&mut property, width(0.0), 500), 0.5, "state only: {state_only}");
        assert_eq!(evaluate_with(&mut property, width(0.0), 2500), 0.0, "state only: {state_only}");
    }
}

#[test]
fn a_global_state_change_leaves_a_property_that_doesnt_read_the_key() {
    let set = TransitionableValue::new(parsed::<f32>(r#"["global-state", "width"]"#));
    let mut property = set.transition(&untransitioned(), TransitioningValue::default());
    property = set.transition(&state_change(width(0.0), "color", 0, true), property);
    assert!(!property.has_transition());
    assert_eq!(evaluate_with(&mut property, width(1.0), 0), 1.0);

    let mut light: LightProperties = LightProperties::default();
    light.intensity.value = parsed::<f32>(r#"["global-state", "width"]"#);
    let mut transitioning = light.transitioned(&untransitioned(), light.untransitioned());
    transitioning = light.transitioned(&state_change(width(0.0), "width", 0, true), transitioning);
    assert!(transitioning.intensity.has_transition());
    assert!(!transitioning.color.has_transition());
}

/// Pattern images are laid out into tiles, not interpolated, so a state
/// change applies at once.
#[test]
fn a_global_state_change_switches_a_pattern_at_once() {
    let set = TransitionableValue::new(parsed::<Image>(r#"["image", ["global-state", "pattern"]]"#));
    let mut property = set.transition(&untransitioned(), TransitioningValue::default());
    let prior_state = Arc::new(GlobalStateMap::from_iter([("pattern".to_owned(), Value::String("a".to_owned()))]));
    property = set.transition(&state_change(prior_state, "pattern", 0, true), property);
    assert!(!property.has_transition());
}
