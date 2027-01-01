use rstest::rstest;

use super::*;

fn float(name: impl Into<Cow<'static, str>>) -> PropertySpec {
    PropertySpec {
        name: name.into(),
        ..PropertySpec::paint("", ValueKind::Float, ConstDefault::Value(Scalar::Float(0.0)))
    }
}

fn layout_float(name: &'static str) -> PropertySpec {
    PropertySpec::layout(name, ValueKind::Float, ConstDefault::Value(Scalar::Float(0.0)))
}

fn layer(paint: Vec<PropertySpec>, layout: Vec<PropertySpec>) -> Result<LayerSchema, SchemaError> {
    LayerSchema::dynamic(LayerTypeInfo::borrowed("test", SourceKind::Geometry, true), paint, layout)
}

#[test]
fn a_schema_finds_its_styled_properties_by_name() {
    let properties = [float("b"), float("ab"), float("c"), float("a")];
    assert_eq!(PropertySetSchema::sorted_by_name(&properties), [3, 1, 0, 2]);

    let mut properties = properties.to_vec();
    properties.push(float("d").with_derived_from(2));
    let schema = PropertySetSchema::dynamic(properties).unwrap();
    assert_eq!((schema.len(), schema.styled_len()), (5, 4));
    assert_eq!(["a", "ab", "b", "c", "d"].map(|name| schema.find(name)), [Some(3), Some(1), Some(0), Some(2), None]);
}

#[rstest]
#[case::too_many((0..=MAX_PROPERTIES).map(|i| float(format!("p{i}"))).collect(), SchemaError::TooManyProperties)]
#[case::too_many_data_driven(
    (0..=MAX_DATA_DRIVEN_PROPERTIES).map(|i| float(format!("p{i}")).with_flags(PropertyFlags::DATA_DRIVEN)).collect(),
    SchemaError::TooManyDataDrivenProperties,
)]
#[case::derived_before_styled(
    vec![float("a"), float("b").with_derived_from(0), float("c")],
    SchemaError::DerivedBeforeStyled,
)]
#[case::derived_from_itself(vec![float("a"), float("b").with_derived_from(1)], SchemaError::InvalidDerivedSource)]
#[case::derived_from_another_kind(
    vec![
        PropertySpec::paint("a", ValueKind::Bool, ConstDefault::Value(Scalar::Bool(false))),
        float("b").with_derived_from(0),
    ],
    SchemaError::InvalidDerivedSource,
)]
#[case::default_of_another_kind(
    vec![PropertySpec::paint("a", ValueKind::Color, ConstDefault::Value(Scalar::Float(0.0)))],
    SchemaError::InvalidDefault,
)]
#[case::enum_without_variants(
    vec![PropertySpec::paint("a", ValueKind::Enum, ConstDefault::Value(Scalar::Enum(0)))],
    SchemaError::InvalidEnumVariants,
)]
#[case::enum_of_no_variants(vec![PropertySpec::paint_enum("a", 0, EnumSpec::Static(&[]))], SchemaError::InvalidEnumVariants)]
#[case::enum_of_more_variants_than_a_u16_indexes(
    vec![PropertySpec::paint_enum("a", 0, EnumSpec::Dynamic(vec!["x".into(); MAX_ENUM_VARIANTS + 1]))],
    SchemaError::InvalidEnumVariants,
)]
#[case::enum_default_out_of_range(
    vec![PropertySpec::paint_enum("a", 2, EnumSpec::Static(&["x", "y"]))],
    SchemaError::InvalidEnumDefault,
)]
#[case::enum_vec_without_variants(
    vec![PropertySpec::layout("a", ValueKind::EnumVec, ConstDefault::Value(Scalar::EnumVec(vec![])))],
    SchemaError::InvalidEnumVariants,
)]
#[case::enum_vec_default_out_of_range(
    vec![PropertySpec {
        default: ConstDefault::Value(Scalar::EnumVec(vec![1, 2])),
        ..PropertySpec::layout_enum_vec("a", EnumSpec::Static(&["x", "y"]))
    }],
    SchemaError::InvalidEnumDefault,
)]
#[case::duplicate_name(vec![float("a"), float("b"), float("a")], SchemaError::DuplicateName)]
fn a_set_of_properties_that_a_schema_cant_index_is_refused(
    #[case] properties: Vec<PropertySpec>,
    #[case] error: SchemaError,
) {
    assert_eq!(PropertySetSchema::dynamic(properties), Err(error));
}

#[test]
fn a_schema_holds_as_many_properties_as_its_limits() {
    let properties = (0..MAX_PROPERTIES).map(|i| {
        let flags = if i < MAX_DATA_DRIVEN_PROPERTIES { PropertyFlags::DATA_DRIVEN } else { PropertyFlags::NONE };
        float(format!("p{i}")).with_flags(flags)
    });
    let schema = PropertySetSchema::dynamic(properties.collect()).unwrap();
    assert_eq!(schema.find("p255"), Some(255));
}

/// Only paint properties have a bit each in a mask of constants.
#[test]
fn a_layer_schema_limits_data_driven_paint_but_not_layout() {
    let properties = |scope| {
        (0..=MAX_DATA_DRIVEN_PROPERTIES)
            .map(|i| PropertySpec { scope, ..float(format!("p{i}")).with_flags(PropertyFlags::DATA_DRIVEN) })
            .collect::<Vec<_>>()
    };
    assert_eq!(layer(vec![], properties(PropertyScope::Layout)).unwrap().layout.len(), MAX_DATA_DRIVEN_PROPERTIES + 1);
    assert_eq!(layer(properties(PropertyScope::Paint), vec![]), Err(SchemaError::TooManyDataDrivenProperties));
}

#[rstest]
#[case::a_name_in_both_scopes(vec![float("a")], vec![layout_float("a")], SchemaError::DuplicateName)]
#[case::a_layout_property_named_as_a_transition(
    vec![float("a")],
    vec![layout_float("a-transition")],
    SchemaError::TransitionNameCollision,
)]
#[case::a_paint_property_named_as_a_transition(
    vec![float("a"), float("a-transition")],
    vec![],
    SchemaError::TransitionNameCollision,
)]
#[case::a_layout_property_in_paint(vec![layout_float("a")], vec![], SchemaError::WrongScope)]
#[case::a_paint_property_in_layout(vec![], vec![float("a")], SchemaError::WrongScope)]
fn a_layer_schema_with_ambiguous_names_or_scopes_is_refused(
    #[case] paint: Vec<PropertySpec>,
    #[case] layout: Vec<PropertySpec>,
    #[case] error: SchemaError,
) {
    assert_eq!(layer(paint, layout), Err(error));
}

#[test]
fn a_schema_is_the_same_by_its_properties_and_not_by_its_type_s_name() {
    let schema = layer(vec![float("a"), float("b")], vec![]).unwrap();
    assert!(schema.same_schema(&schema));
    assert!(schema.same_schema(&schema.clone()));
    assert!(!schema.same_schema(&layer(vec![float("b"), float("a")], vec![]).unwrap()));
}

#[test]
fn a_default_reads_as_its_type() {
    let schema = PropertySetSchema::dynamic(vec![
        PropertySpec::paint("a", ValueKind::Float, ConstDefault::Value(Scalar::Float(3.0))),
        PropertySpec::paint("b", ValueKind::String, ConstDefault::str("text")),
    ])
    .unwrap();
    assert_eq!(schema.default_value::<f32>(0), 3.0);
    assert_eq!(schema.default_value::<String>(1), "text");
}
