use super::*;
use crate::expression::{GlobalStateMap, dsl};
use crate::feature::Value;
use crate::interpolate::NO_NUMBER;
use crate::layers::line_layer_properties::{LINE_PAINT_SCHEMA, LinePaint, paint_slots as line_slots};
use crate::light::{LIGHT_SCHEMA, slots as light_slots};
use crate::property::evaluation::ZoomHistory;
use crate::property::expression::PropertyExpressionInner;
use crate::tests::util::{parse_json, start};

static FLOAT_SPEC: PropertySpec =
    PropertySpec::paint("test", ValueKind::Float, ConstDefault::Value(Scalar::Float(0.0)))
        .with_flags(PropertyFlags::DATA_DRIVEN.union(PropertyFlags::INTERPOLATED).union(PropertyFlags::TRANSITIONS));

static OPTIONAL_FLOAT_SPEC: PropertySpec =
    PropertySpec::paint("test", ValueKind::Float, ConstDefault::Value(Scalar::Float(NO_NUMBER)))
        .with_flags(PropertyFlags::DATA_DRIVEN.union(PropertyFlags::INTERPOLATED).union(PropertyFlags::TRANSITIONS));

static PATTERN_SPEC: PropertySpec = PropertySpec::paint(
    "pattern",
    ValueKind::Image,
    ConstDefault::Value(Scalar::Image(crate::expression::Image::empty())),
)
.with_flags(PropertyFlags::DATA_DRIVEN.union(PropertyFlags::CROSS_FADED));

fn parameters(elapsed: Duration, global_state: Option<Arc<GlobalStateMap>>) -> PropertyEvaluationParameters {
    let mut zoom_history = ZoomHistory::default();
    zoom_history.update(0.0, Some(start() + elapsed));
    let mut parameters =
        PropertyEvaluationParameters::with_zoom_history(zoom_history, Some(start() + elapsed), Duration::ZERO);
    parameters.global_state = global_state;
    parameters
}

fn evaluate(property: &mut TransitioningProp, elapsed: Duration) -> f32 {
    property.evaluate(&FLOAT_SPEC, &parameters(elapsed, None)).uniform_copy::<f32>()
}

fn ms(millis: u64) -> Duration {
    Duration::from_millis(millis)
}

/// A constant set with `options` after a constant 0.
fn from_zero_to_one(options: PropertyTransition) -> TransitioningProp {
    let zero = TransitioningProp::with_prior(
        PropValue::Constant(Scalar::Float(0.0)),
        TransitioningProp::default(),
        &options,
        None,
        Some(start()),
    );
    TransitioningProp::with_prior(PropValue::Constant(Scalar::Float(1.0)), zero, &options, None, Some(start()))
}

#[test]
fn a_constant_transitions_after_its_delay_easing_in_and_out() {
    let mut unset = TransitioningProp::default();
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
    let at = |property: &mut TransitioningProp, elapsed: u64| {
        property.evaluate(&OPTIONAL_FLOAT_SPEC, &parameters(ms(elapsed), None)).uniform_copy::<f32>()
    };
    let unset = TransitioningProp::default();
    let ten =
        TransitioningProp::with_prior(PropValue::Constant(Scalar::Float(10.0)), unset, &options, None, Some(start()));
    let mut shown = ten.clone();
    assert_eq!(at(&mut shown, 150), 10.0);
    assert!(!shown.has_transition());

    let delayed = PropertyTransition { delay: Some(ms(100)), ..options };
    let mut late = TransitioningProp::with_prior(
        PropValue::Constant(Scalar::Float(10.0)),
        TransitioningProp::default(),
        &delayed,
        None,
        Some(start()),
    );
    assert_eq!(at(&mut late, 50), NO_NUMBER);
    assert_eq!(at(&mut late, 100), 10.0);
    assert!(!late.has_transition());

    // Set again halfway through the first transition.
    let mut twenty = TransitioningProp::with_prior(
        PropValue::Constant(Scalar::Float(20.0)),
        ten.clone(),
        &options,
        None,
        Some(start() + ms(150)),
    );
    assert_eq!(at(&mut twenty, 150), 10.0);
    assert_eq!(at(&mut twenty, 300), 15.0);
    assert_eq!(at(&mut twenty, 450), 20.0);

    let mut unset_again =
        TransitioningProp::with_prior(PropValue::Undefined, ten, &options, None, Some(start() + ms(300)));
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
    for value in [
        PropValue::Constant(Scalar::Float(1.0)),
        parsed(&FLOAT_SPEC, r#"["interpolate", ["linear"], ["zoom"], 0, 0, 10, 10]"#),
    ] {
        let set = TransitionableProp { value, transition: PropertyTransition::default() };
        let property =
            TransitioningProp::transition(&FLOAT_SPEC, &set, &untransitioned(), TransitioningProp::default());
        assert!(!TransitioningProp::transition(&FLOAT_SPEC, &set, &again, property).has_transition(), "{set:?}");
    }

    let mut property =
        from_zero_to_one(PropertyTransition { duration: Some(ms(1000)), ..PropertyTransition::default() });
    assert_eq!(evaluate(&mut property, ms(500)), 0.5);
    let set = TransitionableProp {
        value: PropValue::Constant(Scalar::Float(1.0)),
        transition: PropertyTransition::default(),
    };
    property = TransitioningProp::transition(&FLOAT_SPEC, &set, &again, property);
    assert_eq!(evaluate(&mut property, ms(500)), 0.5);
    assert_eq!(evaluate(&mut property, ms(1000)), 1.0);
    assert!(!property.has_transition());
}

/// A transition from a value that reads the zoom eases wherever the zoom
/// goes, though it starts where its two values are equal.
#[test]
fn a_transition_between_values_equal_at_one_zoom_eases_at_another() {
    let at = |property: &mut TransitioningProp, zoom: f64, elapsed: u64| {
        let now = Some(start() + ms(elapsed));
        let mut zoom_history = ZoomHistory::default();
        zoom_history.update(zoom, now);
        let parameters = PropertyEvaluationParameters::with_zoom_history(zoom_history, now, Duration::ZERO);
        property.evaluate(&FLOAT_SPEC, &parameters).uniform_copy::<f32>()
    };
    let by_zoom = parsed(&FLOAT_SPEC, r#"["interpolate", ["linear"], ["zoom"], 0, 0, 10, 10]"#);
    let mut property = TransitioningProp::with_prior(
        PropValue::Constant(Scalar::Float(0.0)),
        TransitioningProp::new(by_zoom),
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
        let property = TransitionableProp {
            value: PropValue::Constant(Scalar::Float(1.0)),
            transition: PropertyTransition::default(),
        };
        let prior = TransitioningProp::new(PropValue::Constant(Scalar::Float(0.0)));
        let parameters = TransitionParameters { easing, ..TransitionParameters::new(Some(start()), transition) };
        let mut property = TransitioningProp::transition(&FLOAT_SPEC, &property, &parameters, prior);
        let progress = evaluate(&mut property, ms(250));
        assert!((progress - expected).abs() < 1e-3, "{easing:?}: {progress}");
    }
}

/// During the delay a tile can prepare the rows while showing the old value.
#[test]
fn a_transition_to_a_data_driven_value_honors_delay_and_duration() {
    let transition = PropertyTransition { delay: Some(ms(1000)), duration: Some(ms(1000)) };
    let zero = TransitioningProp::new(PropValue::Constant(Scalar::Float(0.0)));
    let expression =
        PropertyExpressionInner::from_expr(dsl::number(dsl::get_str("property_name"), None), ValueKind::Float);
    let mut property =
        TransitioningProp::with_prior(PropValue::Expression(expression), zero, &transition, None, Some(start()));
    let mut at = |elapsed| property.evaluate(&FLOAT_SPEC, &parameters(ms(elapsed), None));
    assert_eq!(at(500).transition_progress(), Some(0.0));
    assert!(at(1500).transition_progress().is_some_and(|t| t > 0.0 && t < 1.0));
    assert!(matches!(at(2000), EvalProp::PerFeature { .. }));
}

fn parsed(spec: &PropertySpec, json: &str) -> PropValue {
    convert_prop_value(spec, &Convertible::from(&parse_json(json)), &Functions::with_builtins(), false)
        .unwrap_or_else(|err| panic!("{json}: {}", err.message))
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

fn evaluate_with(property: &mut TransitioningProp, state: Arc<GlobalStateMap>, elapsed: u64) -> f32 {
    property.evaluate(&FLOAT_SPEC, &parameters(ms(elapsed), Some(state))).uniform_copy::<f32>()
}

/// A global state change transitions a property that reads the changed key
/// from the value the prior state gave it; a change back halfway, with or
/// without a layer change in the same frame, starts from the value shown.
#[test]
fn a_global_state_change_transitions_from_the_value_shown() {
    for state_only in [true, false] {
        let set = TransitionableProp {
            value: parsed(&FLOAT_SPEC, r#"["global-state", "width"]"#),
            transition: PropertyTransition::default(),
        };
        let mut property =
            TransitioningProp::transition(&FLOAT_SPEC, &set, &untransitioned(), TransitioningProp::default());
        assert_eq!(evaluate_with(&mut property, width(0.0), 0), 0.0);

        property =
            TransitioningProp::transition(&FLOAT_SPEC, &set, &state_change(width(0.0), "width", 0, true), property);
        assert_eq!(evaluate_with(&mut property, width(1.0), 0), 0.0);
        assert_eq!(evaluate_with(&mut property, width(1.0), 500), 0.5);

        property = TransitioningProp::transition(
            &FLOAT_SPEC,
            &set,
            &state_change(width(1.0), "width", 500, state_only),
            property,
        );
        assert_eq!(evaluate_with(&mut property, width(0.0), 500), 0.5, "state only: {state_only}");
        assert_eq!(evaluate_with(&mut property, width(0.0), 2500), 0.0, "state only: {state_only}");
    }
}

#[test]
fn a_global_state_change_leaves_a_property_that_doesnt_read_the_key() {
    let set = TransitionableProp {
        value: parsed(&FLOAT_SPEC, r#"["global-state", "width"]"#),
        transition: PropertyTransition::default(),
    };
    let mut property =
        TransitioningProp::transition(&FLOAT_SPEC, &set, &untransitioned(), TransitioningProp::default());
    property = TransitioningProp::transition(&FLOAT_SPEC, &set, &state_change(width(0.0), "color", 0, true), property);
    assert!(!property.has_transition());
    assert_eq!(evaluate_with(&mut property, width(1.0), 0), 1.0);

    let mut light = PaintValues::new(&LIGHT_SCHEMA);
    light.get_mut(light_slots::INTENSITY).unwrap().value = parsed(&FLOAT_SPEC, r#"["global-state", "width"]"#);
    let mut transitioning = light.transitioned(&LIGHT_SCHEMA, &untransitioned(), light.untransitioned(&LIGHT_SCHEMA));
    transitioning = light.transitioned(&LIGHT_SCHEMA, &state_change(width(0.0), "width", 0, true), transitioning);
    assert!(transitioning.get(light_slots::INTENSITY).unwrap().has_transition());
    assert!(!transitioning.get(light_slots::COLOR).unwrap().has_transition());
}

/// Pattern images are laid out into tiles, not interpolated, so a state
/// change applies at once.
#[test]
fn a_global_state_change_switches_a_pattern_at_once() {
    let set = TransitionableProp {
        value: parsed(&PATTERN_SPEC, r#"["image", ["global-state", "pattern"]]"#),
        transition: PropertyTransition::default(),
    };
    let mut property =
        TransitioningProp::transition(&PATTERN_SPEC, &set, &untransitioned(), TransitioningProp::default());
    let prior_state = Arc::new(GlobalStateMap::from_iter([("pattern".to_owned(), Value::String("a".to_owned()))]));
    property =
        TransitioningProp::transition(&PATTERN_SPEC, &set, &state_change(prior_state, "pattern", 0, true), property);
    assert!(!property.has_transition());
}

static ENUM_SPEC: PropertySpec = PropertySpec::paint_enum("anchor", 0, crate::types::TranslateAnchorType::SPEC)
    .with_flags(PropertyFlags::TRANSITIONS);

/// Previous values of another length are another schema's: none is reused,
/// and every property is evaluated.
#[test]
fn previous_values_of_another_length_are_not_reused() {
    let values = PaintValues::new(&LIGHT_SCHEMA);
    let parameters = parameters(Duration::ZERO, None);
    let evaluated = values.untransitioned(&LIGHT_SCHEMA).evaluate(&LIGHT_SCHEMA, &parameters);
    assert_eq!(evaluated.len(), LIGHT_SCHEMA.len());

    let other = EvalProp::constant("other".to_owned());
    for previous in [
        EvaluatedProperties::default(),
        EvaluatedProperties::from_values(vec![other.clone()]),
        EvaluatedProperties::from_values(vec![other; LIGHT_SCHEMA.len() + 1]),
    ] {
        let mut transitioning = values.untransitioned(&LIGHT_SCHEMA);
        assert_eq!(transitioning.evaluate_with_previous(&LIGHT_SCHEMA, &parameters, &previous), evaluated);
    }
}

/// A map's entry that no previous value holds is evaluated, rather than taken
/// for the default that it would otherwise have had.
#[test]
fn a_map_evaluated_without_previous_values_has_its_entries_values() {
    let spec = PropertySpec::paint("map", ValueKind::Float, ConstDefault::Value(Scalar::Float(1.0)))
        .with_flags(PropertyFlags::IS_MAP);
    let schema = PropertySetSchema::dynamic(vec![spec]).unwrap();
    let mut values = PaintValues::new(&schema);
    let entry = PropValue::Constant(Scalar::Float(0.2));
    values.get_mut(0).unwrap().value = PropValue::Map(Box::new(VecMap::from_iter([("a".to_owned(), entry)])));
    let parameters =
        PropertyEvaluationParameters { has_crossfade: false, layer_changed: false, ..parameters(Duration::ZERO, None) };
    let expected = EvaluatedProperties::from_values(vec![EvalProp::Map(VecMap::from_iter([(
        "a".to_owned(),
        EvalProp::constant(0.2_f32),
    )]))]);

    let mut transitioning = values.untransitioned(&schema);
    assert_eq!(transitioning.evaluate(&schema, &parameters), expected);
    for previous in [EvaluatedProperties::default(), EvaluatedProperties::defaults(&LIGHT_SCHEMA)] {
        assert_eq!(transitioning.evaluate_with_previous(&schema, &parameters, &previous), expected);
    }
    // A previous map without the entry, of the same schema.
    let previous = EvaluatedProperties::defaults(&schema);
    let layer_changed = PropertyEvaluationParameters { layer_changed: true, ..parameters };
    assert_eq!(transitioning.evaluate_with_previous(&schema, &layer_changed, &previous), expected);
}

/// `line-floor-width` is `line-width` at the integer zoom below, and
/// transitions as `line-width-transition` says.
#[test]
fn line_floor_width_follows_line_width_at_integer_zooms() {
    let at = |transitioning: &mut TransitioningProperties, elapsed| {
        let now = Some(start() + ms(elapsed));
        let mut zoom_history = ZoomHistory::default();
        zoom_history.update(5.5, now);
        let parameters = PropertyEvaluationParameters::with_zoom_history(zoom_history, now, Duration::ZERO);
        let evaluated = transitioning.evaluate(&LINE_PAINT_SCHEMA, &parameters);
        let paint = LinePaint::new(&evaluated);
        (*paint.line_width().uniform(), *paint.line_floor_width().uniform())
    };
    let mut paint = PaintValues::new(&LINE_PAINT_SCHEMA);
    let width = paint.get_mut(line_slots::LINE_WIDTH).unwrap();
    width.value = PropValue::Constant(Scalar::Float(0.0));
    let prior = paint.untransitioned(&LINE_PAINT_SCHEMA);

    let width = paint.get_mut(line_slots::LINE_WIDTH).unwrap();
    width.value = parsed(&FLOAT_SPEC, r#"["interpolate", ["linear"], ["zoom"], 0, 0, 10, 20]"#);
    width.transition.duration = Some(ms(1000));
    let mut transitioning = paint.transitioned(&LINE_PAINT_SCHEMA, &untransitioned(), prior);
    assert_eq!(at(&mut transitioning, 0), (0.0, 0.0));
    assert_eq!(at(&mut transitioning, 500), (5.5, 5.0));
    assert_eq!(at(&mut transitioning, 1000), (11.0, 10.0));
}

/// Setting a value through one handle leaves the values another shares.
#[test]
fn a_changed_evaluated_value_leaves_shared_ones() {
    let shared = EvaluatedProperties::defaults(&LIGHT_SCHEMA);
    let mut changed = shared.clone();
    *changed.get_mut(light_slots::INTENSITY).unwrap() = EvalProp::constant(0.25_f32);
    assert_eq!(changed.slot(light_slots::INTENSITY).uniform_copy::<f32>(), 0.25);
    assert_eq!(shared, EvaluatedProperties::defaults(&LIGHT_SCHEMA));
}

#[test]
fn a_value_matches_only_a_spec_of_its_kind_and_variants() {
    let variants = ENUM_SPEC.enum_spec.as_ref().map_or(0, crate::property::scalar::EnumSpec::len);
    let out_of_range = Scalar::Enum(u16::try_from(variants).unwrap());
    let parse = |json| parsed(&FLOAT_SPEC, json).as_expression().unwrap().as_ref().clone();
    let by_feature = |default| {
        let expression = parse(r#"["get", "x"]"#).with_default(default);
        PropValue::Expression(Arc::new(expression))
    };
    assert!(PropValue::Constant(Scalar::Enum(0)).matches_spec(&ENUM_SPEC));
    assert!(!PropValue::Constant(out_of_range.clone()).matches_spec(&ENUM_SPEC));
    assert!(!PropValue::Constant(Scalar::Float(0.0)).matches_spec(&ENUM_SPEC));
    assert!(by_feature(Some(Scalar::Float(1.0))).matches_spec(&FLOAT_SPEC));
    assert!(!by_feature(Some(Scalar::Bool(true))).matches_spec(&FLOAT_SPEC));

    let per_feature = |default| EvalProp::PerFeature { expression: Arc::new(parse(r#"["get", "x"]"#)), default };
    let fading = |to| EvalProp::CrossFaded(Arc::new(crate::property::FadedScalar { from: Scalar::Enum(0), to }));
    assert!(per_feature(Scalar::Float(0.0)).matches_spec(&FLOAT_SPEC));
    assert!(!per_feature(Scalar::Bool(true)).matches_spec(&FLOAT_SPEC));
    assert!(fading(Scalar::Enum(1)).matches_spec(&ENUM_SPEC));
    assert!(!fading(out_of_range).matches_spec(&ENUM_SPEC));
    assert!(!EvalProp::Map(VecMap::new()).matches_spec(&FLOAT_SPEC));
}
