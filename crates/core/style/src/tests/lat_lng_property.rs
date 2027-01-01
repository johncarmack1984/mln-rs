//! A `LatLng` as a property's value: parsed from `[longitude, latitude]`,
//! written back the same way, crossing the wire and transitioning the short
//! way around.

use std::sync::Arc;
use std::time::Duration;

use super::util::{parse_json, start};
use crate::conversion::{Convertible, Error};
use crate::expression::{EvaluationContext, Functions};
use crate::feature::Value;
use crate::geo::LatLng;
use crate::property::convert::convert_prop_value;
use crate::property::evaluated::EvalProp;
use crate::property::evaluation::{PropertyEvaluationParameters, ZoomHistory};
use crate::property::scalar::{ConstDefault, Scalar, ValueKind};
use crate::property::schema::{PropertyFlags, PropertySetSchema, PropertySpec};
use crate::property::set::PaintValues;
use crate::property::transition::{PropertyTransition, TransitionParameters};
use crate::property::value::PropValue;
use crate::property::view::DataDriven;

static POSITION_PROPERTIES: [PropertySpec; 1] =
    [PropertySpec::paint("position", ValueKind::LatLng, ConstDefault::Value(Scalar::LatLng(LatLng::ZERO)))
        .with_flags(PropertyFlags::INTERPOLATED.union(PropertyFlags::TRANSITIONS))];

static POSITION_SCHEMA: PropertySetSchema = crate::static_property_set_schema!(&POSITION_PROPERTIES, &[0]);

fn lat_lng(lat: f64, lon: f64) -> LatLng {
    LatLng::new(lat, lon).unwrap()
}

fn set(position: LatLng, transition: PropertyTransition) -> PaintValues {
    let mut values = PaintValues::new(&POSITION_SCHEMA);
    let slot = values.get_mut(0).unwrap();
    slot.value = PropValue::Constant(Scalar::LatLng(position));
    slot.transition = transition;
    values
}

fn convert(json: &str) -> Result<PropValue, Error> {
    convert_prop_value(
        &POSITION_PROPERTIES[0],
        &Convertible::from(&parse_json(json)),
        &Functions::with_builtins(),
        false,
    )
}

#[test]
fn converts_and_writes_longitude_first() {
    let value = convert("[170, 10]").unwrap();
    assert_eq!(value.as_constant::<LatLng>(), Some(&lat_lng(10.0, 170.0)));
    assert_eq!(*value.style_property(None).value(), Value::Array(vec![Value::Double(170.0), Value::Double(10.0)]));

    let literal = convert(r#"["literal", [170, 10]]"#).unwrap();
    assert_eq!(literal.as_constant::<LatLng>(), Some(&lat_lng(10.0, 170.0)));
    let by_zoom = convert(r#"["step", ["zoom"], ["literal", [170, 10]], 5, ["literal", [-170, -10]]]"#).unwrap();
    let by_zoom = Arc::clone(by_zoom.as_expression().expect("a zoom expression"));
    let eval = EvalProp::PerFeature { expression: by_zoom, default: Scalar::LatLng(LatLng::default()) };
    let evaluated = DataDriven::<LatLng>::new(&eval).evaluate(&EvaluationContext::with_zoom_feature(6.0, None));
    assert_eq!(evaluated, lat_lng(-10.0, -170.0));

    assert!(convert("[0, 91]").is_err());
    assert!(convert("[0]").is_err());
}

#[test]
fn crosses_the_wire() {
    let properties = set(lat_lng(-33.9, 151.2), PropertyTransition::default());
    let decoded: PaintValues = mln_wire::from_slice(&mln_wire::to_vec(&properties).unwrap()).unwrap();
    assert_eq!(decoded, properties);
}

#[test]
fn transitions_across_the_antimeridian() {
    let start = start();
    let parameters = |elapsed: Duration| {
        let mut zoom_history = ZoomHistory::default();
        zoom_history.update(0.0, Some(start + elapsed));
        PropertyEvaluationParameters::with_zoom_history(zoom_history, Some(start + elapsed), Duration::ZERO)
    };

    let from = set(lat_lng(0.0, 170.0), PropertyTransition::default());
    let to = set(lat_lng(0.0, -170.0), PropertyTransition { duration: Some(Duration::from_secs(1)), delay: None });
    let mut transitioning = to.transitioned(
        &POSITION_SCHEMA,
        &TransitionParameters::new(Some(start), PropertyTransition::default()),
        from.untransitioned(&POSITION_SCHEMA),
    );

    // Partway, it's between the two by way of 180, not 0.
    let midway = transitioning
        .evaluate(&POSITION_SCHEMA, &parameters(Duration::from_millis(500)))
        .slot(0)
        .uniform_copy::<LatLng>();
    assert!(midway.longitude().abs() > 170.0, "{midway:?}");
    let ended =
        transitioning.evaluate(&POSITION_SCHEMA, &parameters(Duration::from_secs(1))).slot(0).uniform_copy::<LatLng>();
    assert_eq!(ended, lat_lng(0.0, -170.0));
}
