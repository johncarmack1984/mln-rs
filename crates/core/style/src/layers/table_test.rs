use crate::layer::{LayoutSet, NoProperties, PaintSet, PropertyScope};
use crate::layers::{FillLayoutProperties, FillPaintProperties};
use crate::property::set::TransitionableValue;
use crate::property::table::PropertyVisitor;
use crate::property::value::StyleValue;

#[rustfmt::skip]
#[path = "spec_table_test.rs"]
mod spec;

#[test]
fn each_table_has_the_spec_s_properties_in_its_slots() {
    for (owner, table, spec) in spec::SPEC_TABLES {
        assert_eq!(table.iter().copied().collect::<Vec<_>>(), spec, "{owner}");
    }
}

#[test]
fn each_table_finds_each_property_by_name_in_its_slot() {
    for (owner, table, spec) in spec::SPEC_TABLES {
        for (slot, info) in spec.iter().enumerate() {
            assert_eq!(table.find(info.name, None), Some(slot), "{owner}: {}", info.name);
        }
    }
}

struct ScopeOfField;

impl<S> PropertyVisitor<S> for ScopeOfField {
    type Output = PropertyScope;

    fn paint<V: StyleValue>(
        self,
        _: fn(&S) -> &TransitionableValue<V>,
        _: fn(&mut S) -> &mut TransitionableValue<V>,
    ) -> PropertyScope {
        PropertyScope::Paint
    }

    fn layout<V: StyleValue>(self, _: fn(&S) -> &V, _: fn(&mut S) -> &mut V) -> PropertyScope {
        PropertyScope::Layout
    }
}

#[test]
fn a_slot_visits_the_field_of_its_set_and_a_slot_past_the_last_visits_nothing() {
    type Visit = fn(usize, ScopeOfField) -> Option<PropertyScope>;
    let cases: [(&str, Visit, usize, Option<PropertyScope>); 6] = [
        ("fill paint", <FillPaintProperties as PaintSet>::visit, 0, Some(PropertyScope::Paint)),
        (
            "fill paint past end",
            <FillPaintProperties as PaintSet>::visit,
            <FillPaintProperties as PaintSet>::TABLE.len(),
            None,
        ),
        ("fill layout", <FillLayoutProperties as LayoutSet>::visit, 0, Some(PropertyScope::Layout)),
        (
            "fill layout past end",
            <FillLayoutProperties as LayoutSet>::visit,
            <FillLayoutProperties as LayoutSet>::TABLE.len(),
            None,
        ),
        ("no paint", <NoProperties as PaintSet>::visit, 0, None),
        ("no layout", <NoProperties as LayoutSet>::visit, 0, None),
    ];
    for (set, visit_property, slot, scope) in cases {
        assert_eq!(visit_property(slot, ScopeOfField), scope, "{set}, slot {slot}");
    }
}
