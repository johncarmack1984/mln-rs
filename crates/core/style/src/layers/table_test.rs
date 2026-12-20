use crate::layer::{LayoutSet, NoProperties, PaintSet};
use crate::layers::{FillLayoutProperties, FillPaintProperties};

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

#[test]
fn a_slot_returns_the_field_of_its_set_and_a_slot_past_the_last_returns_none() {
    let mut fill_paint = FillPaintProperties::default();
    assert!(fill_paint.field(0).is_some());
    assert!(fill_paint.field_mut(0).is_some());
    assert!(fill_paint.field(<FillPaintProperties as PaintSet>::TABLE.len()).is_none());
    assert!(fill_paint.field_mut(<FillPaintProperties as PaintSet>::TABLE.len()).is_none());

    let mut fill_layout = FillLayoutProperties::default();
    assert!(fill_layout.field(0).is_some());
    assert!(fill_layout.field_mut(0).is_some());
    assert!(fill_layout.field(<FillLayoutProperties as LayoutSet>::TABLE.len()).is_none());
    assert!(fill_layout.field_mut(<FillLayoutProperties as LayoutSet>::TABLE.len()).is_none());

    let mut none = NoProperties;
    assert!(PaintSet::field(&none, 0).is_none());
    assert!(PaintSet::field_mut(&mut none, 0).is_none());
    assert!(LayoutSet::field(&none, 0).is_none());
    assert!(LayoutSet::field_mut(&mut none, 0).is_none());
}
