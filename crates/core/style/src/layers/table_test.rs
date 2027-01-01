use crate::layer::PropertyScope;
use crate::layers::{FILL_LAYOUT_SCHEMA, FILL_PAINT_SCHEMA};
use crate::property::{LayoutValues, PaintValues, PropertyFlags, PropertySetSchema, PropertySpec};

#[rustfmt::skip]
#[path = "spec_table_test.rs"]
mod spec;

/// A layer type, light or sky: its name, its paint and layout schemas, and
/// the style spec's properties of it, paint before layout.
type SpecTable = (&'static str, &'static PropertySetSchema, &'static PropertySetSchema, &'static [SpecProp]);

/// What the style spec says of a property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpecProp {
    name: &'static str,
    scope: PropertyScope,
    data_driven: bool,
    tokens: bool,
    overridable: bool,
    cross_faded: bool,
    interpolated: bool,
    elevation: bool,
}

const fn paint(name: &'static str) -> SpecProp {
    SpecProp {
        name,
        scope: PropertyScope::Paint,
        data_driven: false,
        tokens: false,
        overridable: false,
        cross_faded: false,
        interpolated: false,
        elevation: false,
    }
}

const fn layout(name: &'static str) -> SpecProp {
    SpecProp { scope: PropertyScope::Layout, ..paint(name) }
}

impl SpecProp {
    const fn data_driven(self) -> Self {
        Self { data_driven: true, ..self }
    }

    const fn tokens(self) -> Self {
        Self { tokens: true, ..self }
    }

    const fn overridable(self) -> Self {
        Self { overridable: true, ..self }
    }

    const fn cross_faded(self) -> Self {
        Self { cross_faded: true, ..self }
    }

    const fn interpolated(self) -> Self {
        Self { interpolated: true, ..self }
    }

    const fn elevation(self) -> Self {
        Self { elevation: true, ..self }
    }

    fn of(spec: &'static PropertySpec) -> Self {
        Self {
            name: spec.name(),
            scope: spec.scope,
            data_driven: spec.is_data_driven(),
            tokens: spec.flags.contains(PropertyFlags::TOKENS),
            overridable: spec.flags.contains(PropertyFlags::OVERRIDABLE),
            cross_faded: spec.flags.is_cross_faded_data_driven(),
            interpolated: spec.flags.contains(PropertyFlags::INTERPOLATED),
            elevation: spec.flags.contains(PropertyFlags::ELEVATION),
        }
    }
}

#[test]
fn each_schema_has_the_spec_s_properties_in_its_slots() {
    for (owner, paint, layout, expected) in spec::SPEC_TABLES {
        let actual: Vec<SpecProp> =
            paint.styled_properties().iter().chain(layout.styled_properties()).map(SpecProp::of).collect();
        assert_eq!(actual, expected, "{owner}");
    }
}

#[test]
fn each_schema_finds_each_property_by_name_in_its_slot() {
    for (owner, paint, layout, expected) in spec::SPEC_TABLES {
        let mut paint_slot = 0;
        let mut layout_slot = 0;
        for prop in expected {
            match prop.scope {
                PropertyScope::Paint => {
                    assert_eq!(paint.find(prop.name), Some(paint_slot), "{owner}: {}", prop.name);
                    paint_slot += 1;
                }
                PropertyScope::Layout => {
                    assert_eq!(layout.find(prop.name), Some(layout_slot), "{owner}: {}", prop.name);
                    layout_slot += 1;
                }
            }
        }
    }
}

#[test]
fn a_slot_returns_the_value_of_its_set_and_a_slot_past_the_last_returns_none() {
    let mut fill_paint = PaintValues::new(&FILL_PAINT_SCHEMA);
    assert!(fill_paint.get(0).is_some());
    assert!(fill_paint.get_mut(0).is_some());
    assert!(fill_paint.get(FILL_PAINT_SCHEMA.styled_len()).is_none());
    assert!(fill_paint.get_mut(FILL_PAINT_SCHEMA.styled_len()).is_none());

    let mut fill_layout = LayoutValues::new(&FILL_LAYOUT_SCHEMA);
    assert!(fill_layout.get(0).is_some());
    assert!(fill_layout.get_mut(0).is_some());
    assert!(fill_layout.get(FILL_LAYOUT_SCHEMA.styled_len()).is_none());
    assert!(fill_layout.get_mut(FILL_LAYOUT_SCHEMA.styled_len()).is_none());

    let mut empty_paint = PaintValues::new(&PropertySetSchema::EMPTY);
    assert!(empty_paint.get(0).is_none());
    assert!(empty_paint.get_mut(0).is_none());
    let mut empty_layout = LayoutValues::new(&PropertySetSchema::EMPTY);
    assert!(empty_layout.get(0).is_none());
    assert!(empty_layout.get_mut(0).is_none());
}

#[test]
fn data_driven_view_borrows_constant_without_copying() {
    use crate::color::Color;
    use crate::property::{DataDriven, EvalProp, Scalar};

    let eval = EvalProp::Constant(Scalar::Color(Color::red()));
    let view = DataDriven::<Color>::new(&eval);
    let EvalProp::Constant(Scalar::Color(inner)) = &eval else { unreachable!() };
    assert!(std::ptr::eq(view.as_constant().unwrap(), inner));
    assert!(std::ptr::eq(view.uniform(), inner));
}
