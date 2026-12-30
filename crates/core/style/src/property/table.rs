//! The properties of a layer type, the light or the sky, as one table each,
//! and the generic access by style-spec name that the style JSON, the runtime
//! and the C API use.
//!
//! A table lists each property's name, whether it is paint or layout, and how
//! its value converts. A property's slot is its index in the table. The type
//! that holds the values implements `Properties`, whose sets project a slot to
//! a type-erased [`StyleValueField`] so reading, converting, and comparing a
//! property compiles once per value type rather than per `(set, owner, value)`
//! combination.

use std::any::Any;
use std::cmp::Ordering;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::conversion::to_value::make_transition_style_property;
use crate::conversion::{Converter, Convertible, Error};
use crate::expression::Functions;
use crate::feature::{Value, ValueObject};
use crate::layer::{LayoutSet, PaintSet, PropertyScope};
use crate::property::transition::PropertyTransition;
use crate::property::value::StyleValue;

/// One property in a [`PropertyTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropertyInfo {
    /// The style-spec name.
    pub(crate) name: &'static str,
    pub(crate) scope: PropertyScope,
    /// Whether the value may be an expression that reads the feature.
    pub(crate) data_driven: bool,
    /// Whether a string constant's `{token}`s become an expression.
    pub(crate) tokens: bool,
    /// Whether a section of a formatted value can override the paint
    /// property's value.
    pub(crate) overridable: bool,
    /// Whether the property is `cross-faded-data-driven` in the spec: its
    /// values (patterns and dash arrays) are dependencies of the layout, so
    /// any change to one lays the layer out again.
    pub(crate) cross_faded: bool,
    /// Whether a legacy function for this property may interpolate between
    /// stops.
    pub(crate) interpolated: bool,
    /// Whether the value may be an expression that reads `["elevation"]`.
    pub(crate) elevation: bool,
}

impl PropertyInfo {
    #[must_use]
    pub const fn paint(name: &'static str) -> Self {
        PropertyInfo {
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

    #[must_use]
    pub const fn layout(name: &'static str) -> Self {
        PropertyInfo {
            name,
            scope: PropertyScope::Layout,
            data_driven: false,
            tokens: false,
            overridable: false,
            cross_faded: false,
            interpolated: false,
            elevation: false,
        }
    }

    #[must_use]
    pub const fn data_driven(self) -> Self {
        PropertyInfo { data_driven: true, ..self }
    }

    #[must_use]
    pub const fn tokens(self) -> Self {
        PropertyInfo { tokens: true, ..self }
    }

    #[must_use]
    pub const fn overridable(self) -> Self {
        PropertyInfo { overridable: true, ..self }
    }

    #[must_use]
    pub const fn cross_faded(self) -> Self {
        PropertyInfo { cross_faded: true, ..self }
    }

    #[must_use]
    pub const fn interpolated(self) -> Self {
        PropertyInfo { interpolated: true, ..self }
    }

    #[must_use]
    pub const fn elevation(self) -> Self {
        PropertyInfo { elevation: true, ..self }
    }
}

/// `a.cmp(b)`, in a constant.
const fn compare(a: &str, b: &str) -> Ordering {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut i = 0;
    while i < a.len() && i < b.len() {
        if a[i] != b[i] {
            return if a[i] < b[i] { Ordering::Less } else { Ordering::Greater };
        }
        i += 1;
    }
    if a.len() < b.len() {
        Ordering::Less
    } else if a.len() > b.len() {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Whether `name` is `"{base}-transition"`, in a constant.
const fn is_transition_of(name: &str, base: &str) -> bool {
    const SUFFIX: &[u8] = b"-transition";
    let (name, base) = (name.as_bytes(), base.as_bytes());
    if name.len() != base.len() + SUFFIX.len() {
        return false;
    }
    let mut i = 0;
    while i < base.len() {
        if name[i] != base[i] {
            return false;
        }
        i += 1;
    }
    let mut j = 0;
    while j < SUFFIX.len() {
        if name[base.len() + j] != SUFFIX[j] {
            return false;
        }
        j += 1;
    }
    true
}

/// The properties of one property set, with their slots in name order.
#[derive(Clone, Copy, Debug)]
pub struct SetTable {
    properties: &'static [PropertyInfo],
    by_name: &'static [u8],
}

impl SetTable {
    pub const EMPTY: SetTable = SetTable { properties: &[], by_name: &[] };

    /// `by_name` lists the slots of `properties` sorted by name.
    #[must_use]
    pub const fn new(properties: &'static [PropertyInfo], by_name: &'static [u8]) -> Self {
        SetTable { properties, by_name }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.properties.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.properties.is_empty()
    }

    /// The property in `slot`.
    fn info(&self, slot: usize) -> &PropertyInfo {
        &self.properties[slot]
    }

    fn find(&self, name: &str) -> Option<usize> {
        let name_of = |slot: u8| self.properties[usize::from(slot)].name;
        let (&first, &last) = (self.by_name.first()?, self.by_name.last()?);
        if name < name_of(first) || name > name_of(last) {
            return None;
        }
        let index = self.by_name.binary_search_by(|&slot| name_of(slot).cmp(name)).ok()?;
        Some(usize::from(self.by_name[index]))
    }
}

/// The properties of one layer type, the light or the sky, in the style
/// spec's order: paint properties, then layout properties.
#[derive(Debug)]
pub struct PropertyTable {
    paint: SetTable,
    layout: SetTable,
}

impl PropertyTable {
    /// Joins a paint table and a layout table into one.
    ///
    /// # Panics
    ///
    /// If a property has the wrong scope, a paint and a layout property have
    /// the same name, or a layout property collides with a paint property's
    /// `<name>-transition`. In a constant this fails the build.
    #[must_use]
    pub const fn joined(paint: &SetTable, layout: &SetTable) -> Self {
        let mut i = 0;
        while i < paint.properties.len() {
            assert!(matches!(paint.properties[i].scope, PropertyScope::Paint), "a paint table has a layout property");
            i += 1;
        }
        let mut j = 0;
        while j < layout.properties.len() {
            assert!(matches!(layout.properties[j].scope, PropertyScope::Layout), "a layout table has a paint property");
            j += 1;
        }
        let mut i = 0;
        while i < paint.properties.len() {
            let mut j = 0;
            while j < layout.properties.len() {
                let order = compare(paint.properties[i].name, layout.properties[j].name);
                assert!(!matches!(order, Ordering::Equal), "a paint and a layout property have the same name");
                assert!(
                    !is_transition_of(layout.properties[j].name, paint.properties[i].name),
                    "a layout property collides with a paint property's transition"
                );
                j += 1;
            }
            i += 1;
        }
        PropertyTable { paint: *paint, layout: *layout }
    }

    /// The property in `slot`.
    #[must_use]
    pub(crate) fn info(&self, slot: usize) -> &PropertyInfo {
        let paint = self.paint.len();
        if slot < paint { self.paint.info(slot) } else { self.layout.info(slot - paint) }
    }

    /// Every property, in slot order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &PropertyInfo> + Clone {
        self.paint.properties.iter().chain(self.layout.properties)
    }

    /// The slot of the property named `name`, restricted to `scope` when given.
    pub(crate) fn find(&self, name: &str, scope: Option<PropertyScope>) -> Option<usize> {
        let paint = self.paint.len();
        match scope {
            Some(PropertyScope::Paint) => self.paint.find(name),
            Some(PropertyScope::Layout) => self.layout.find(name).map(|slot| slot + paint),
            None => self.paint.find(name).or_else(|| self.layout.find(name).map(|slot| slot + paint)),
        }
    }

    /// The property that `name` sets: a property, or with `transition` true a
    /// paint property's `<name>-transition`.
    fn resolve(&self, name: &str, scope: Option<PropertyScope>) -> Option<(usize, bool)> {
        if let Some(slot) = self.find(name, scope) {
            return Some((slot, false));
        }
        if scope == Some(PropertyScope::Layout) {
            return None;
        }
        let slot = self.paint.find(name.strip_suffix("-transition")?)?;
        (self.paint.info(slot).scope == PropertyScope::Paint).then_some((slot, true))
    }
}

/// Which differences of a property's values count toward tile layout.
#[derive(Clone, Copy)]
pub struct ValueChecks {
    any: bool,
    data_driven: bool,
    constant: bool,
}

/// Type-erased access to a single style property field (`PropertyValue<T>` or
/// `ColorRampPropertyValue`), compiled once per value type rather than per
/// `(property set, owner slot, value type)` combination.
pub trait StyleValueField: Any {
    fn style_property(&self) -> StyleProperty;

    fn differs(&self, other: &dyn Any, checks: ValueChecks) -> bool;

    fn parse_if_changed(
        &self,
        value: &Convertible<'_>,
        info: &PropertyInfo,
        functions: &Arc<Functions>,
        error: &mut Option<Error>,
    ) -> Option<Box<dyn Any>>;

    fn apply(&mut self, value: Box<dyn Any>);
}

impl<V: StyleValue> StyleValueField for V {
    fn style_property(&self) -> StyleProperty {
        StyleValue::style_property(self)
    }

    fn differs(&self, other: &dyn Any, checks: ValueChecks) -> bool {
        let Some(other) = other.downcast_ref::<V>() else {
            return false;
        };
        if (checks.any || (checks.data_driven && (self.is_data_driven() || other.is_data_driven()))) && self != other {
            return true;
        }
        checks.constant && self.constant_differs(other)
    }

    fn parse_if_changed(
        &self,
        value: &Convertible<'_>,
        info: &PropertyInfo,
        functions: &Arc<Functions>,
        error: &mut Option<Error>,
    ) -> Option<Box<dyn Any>> {
        match V::convert(value, info, functions) {
            Ok(parsed) if *self != parsed => Some(Box::new(parsed)),
            Ok(_) => None,
            Err(e) => {
                *error = Some(e);
                None
            }
        }
    }

    fn apply(&mut self, value: Box<dyn Any>) {
        if let Ok(value) = value.downcast::<V>() {
            *self = *value;
        }
    }
}

impl<T> StyleValueField for crate::property::map::PropertyMapValue<T>
where
    crate::property::value::PropertyValue<T>: StyleValue<Type = T>,
    T: Clone + std::fmt::Debug + Default + crate::expression::ValueConverter + PartialEq + 'static,
{
    fn style_property(&self) -> StyleProperty {
        self.style_property()
    }
    fn differs(&self, other: &dyn Any, checks: ValueChecks) -> bool {
        other.downcast_ref::<Self>().is_some_and(|other| {
            ((checks.any || (checks.data_driven && checks.constant)) && self != other)
                || (checks.data_driven && self.has_data_driven_property_difference(other))
        })
    }
    fn parse_if_changed(
        &self,
        value: &Convertible<'_>,
        info: &PropertyInfo,
        functions: &Arc<Functions>,
        error: &mut Option<Error>,
    ) -> Option<Box<dyn Any>> {
        match Self::convert(value, info, functions) {
            Ok(parsed) if *self != parsed => Some(Box::new(parsed)),
            Ok(_) => None,
            Err(e) => {
                *error = Some(e);
                None
            }
        }
    }
    fn apply(&mut self, value: Box<dyn Any>) {
        if let Ok(value) = value.downcast::<Self>() {
            *self = *value;
        }
    }
}

/// A type that holds the paint and layout property sets in a table.
pub(crate) trait Properties: Clone + 'static {
    type Paint: PaintSet;
    type Layout: LayoutSet;

    const TABLE: &'static PropertyTable = &PropertyTable::joined(&Self::Paint::TABLE, &Self::Layout::TABLE);

    fn paint(&self) -> &Self::Paint;
    fn paint_mut(&mut self) -> &mut Self::Paint;

    fn layout(&self) -> Option<&Self::Layout> {
        None
    }

    fn layout_mut(&mut self) -> Option<&mut Self::Layout> {
        None
    }
}

/// Object-safe read view of a [`Properties`] owner so table queries compile
/// once rather than once per owner type.
trait PropertiesRef {
    fn paint_field(&self, slot: usize) -> Option<(&dyn StyleValueField, &PropertyTransition)>;
    fn layout_field(&self, slot: usize) -> Option<&dyn StyleValueField>;
}

impl<S: Properties> PropertiesRef for S {
    fn paint_field(&self, slot: usize) -> Option<(&dyn StyleValueField, &PropertyTransition)> {
        self.paint().field(slot)
    }

    fn layout_field(&self, slot: usize) -> Option<&dyn StyleValueField> {
        self.layout()?.field(slot)
    }
}

/// Why setting a property failed.
#[derive(Debug)]
pub enum SetPropertyError {
    /// The table has no property of that name.
    Unknown,
    /// The value doesn't convert.
    Invalid(Error),
}

/// The property `name` (or a paint property's `<name>-transition`) of `owner`,
/// undefined for a name the table lacks.
pub(crate) fn property<S: Properties>(owner: &S, name: &str) -> StyleProperty {
    property_in(S::TABLE, owner, name)
}

fn property_in(table: &PropertyTable, owner: &dyn PropertiesRef, name: &str) -> StyleProperty {
    match table.resolve(name, None) {
        Some((slot, transition)) => style_property_in(table, owner, slot, transition),
        None => StyleProperty::default(),
    }
}

fn style_property_in(table: &PropertyTable, owner: &dyn PropertiesRef, slot: usize, transition: bool) -> StyleProperty {
    let paint = table.paint.len();
    if slot < paint {
        owner.paint_field(slot).map_or_default(|(value, options)| {
            if transition { make_transition_style_property(options) } else { value.style_property() }
        })
    } else {
        owner.layout_field(slot - paint).map_or_default(StyleValueField::style_property)
    }
}

/// Where the owner of properties is kept, for [`set_property`] to read it
/// and to change it in place.
pub(crate) trait OwnerSlot<S> {
    /// The owner; `None` when the slot holds something else.
    fn get(&self) -> Option<&S>;

    /// The owner, to change: copied first if it is shared.
    fn make_mut(&mut self) -> Option<&mut S>;
}

impl<S: Clone> OwnerSlot<S> for Arc<S> {
    fn get(&self) -> Option<&S> {
        Some(self)
    }

    #[inline(never)]
    fn make_mut(&mut self) -> Option<&mut S> {
        Some(Arc::make_mut(self))
    }
}

/// An owner that isn't shared, changed in place.
pub(crate) struct InPlace<'a, S>(pub(crate) &'a mut S);

impl<S> OwnerSlot<S> for InPlace<'_, S> {
    fn get(&self) -> Option<&S> {
        Some(self.0)
    }

    fn make_mut(&mut self) -> Option<&mut S> {
        Some(self.0)
    }
}

/// Object-safe copy-on-write slot over a [`Properties`] owner.
trait PropertiesSlot {
    fn paint_field(&self, slot: usize) -> Option<(&dyn StyleValueField, &PropertyTransition)>;
    fn paint_field_mut(&mut self, slot: usize) -> Option<(&mut dyn StyleValueField, &mut PropertyTransition)>;
    fn layout_field(&self, slot: usize) -> Option<&dyn StyleValueField>;
    fn layout_field_mut(&mut self, slot: usize) -> Option<&mut dyn StyleValueField>;
}

struct Slot<'a, S, O>(&'a mut O, PhantomData<fn() -> S>);

impl<S: Properties, O: OwnerSlot<S>> PropertiesSlot for Slot<'_, S, O> {
    fn paint_field(&self, slot: usize) -> Option<(&dyn StyleValueField, &PropertyTransition)> {
        self.0.get()?.paint().field(slot)
    }

    fn paint_field_mut(&mut self, slot: usize) -> Option<(&mut dyn StyleValueField, &mut PropertyTransition)> {
        self.0.make_mut()?.paint_mut().field_mut(slot)
    }

    fn layout_field(&self, slot: usize) -> Option<&dyn StyleValueField> {
        self.0.get()?.layout()?.field(slot)
    }

    fn layout_field_mut(&mut self, slot: usize) -> Option<&mut dyn StyleValueField> {
        self.0.make_mut()?.layout_mut()?.field_mut(slot)
    }
}

/// Sets the property `name` (or a paint property's `<name>-transition`) of
/// the owner in `owner` from a style JSON value, whose expressions parse
/// against `functions`. The owner is copied only if the value changes it and
/// it is shared.
pub(crate) fn set_property<S: Properties, O: OwnerSlot<S>>(
    owner: &mut O,
    name: &str,
    scope: Option<PropertyScope>,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
) -> Result<(), SetPropertyError> {
    set_property_in(S::TABLE, &mut Slot::<S, O>(owner, PhantomData), name, scope, value, functions)
}

fn set_property_in(
    table: &PropertyTable,
    owner: &mut dyn PropertiesSlot,
    name: &str,
    scope: Option<PropertyScope>,
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
) -> Result<(), SetPropertyError> {
    let (slot, transition) = table.resolve(name, scope).ok_or(SetPropertyError::Unknown)?;
    let info = table.info(slot);
    let paint = table.paint.len();
    let mut error = None;
    if slot < paint {
        let Some((current, current_options)) = owner.paint_field(slot) else {
            return Ok(());
        };
        if transition {
            let mut conversion_error = Error::default();
            let options = <PropertyTransition as Converter>::convert(value, &mut conversion_error)
                .ok_or(SetPropertyError::Invalid(conversion_error))?;
            if *current_options != options
                && let Some((_, target_options)) = owner.paint_field_mut(slot)
            {
                *target_options = options;
            }
        } else if let Some(change) = current.parse_if_changed(value, info, functions, &mut error)
            && let Some((target, _)) = owner.paint_field_mut(slot)
        {
            target.apply(change);
        }
    } else {
        let layout_slot = slot - paint;
        let Some(current) = owner.layout_field(layout_slot) else {
            return Ok(());
        };
        if let Some(change) = current.parse_if_changed(value, info, functions, &mut error)
            && let Some(target) = owner.layout_field_mut(layout_slot)
        {
            target.apply(change);
        }
    }
    error.map_or(Ok(()), |e| Err(SetPropertyError::Invalid(e)))
}

/// Whether going from `a` to `b` changes a property that tiles are laid out
/// with: a layout property, a cross-faded paint property, a data-driven
/// paint property while either value differs by feature, or, with
/// `section_overrides`, an overridable paint property's constant.
pub(crate) fn layout_properties_differ<S: Properties>(a: &S, b: &S, section_overrides: bool) -> bool {
    layout_properties_differ_in(S::TABLE, a, b, section_overrides, true)
}

/// Whether properties other than ordinary per-feature paint require a new layout.
pub(crate) fn relayout_properties_differ<S: Properties>(a: &S, b: &S, section_overrides: bool) -> bool {
    layout_properties_differ_in(S::TABLE, a, b, section_overrides, false)
}

fn layout_properties_differ_in(
    table: &PropertyTable,
    a: &dyn PropertiesRef,
    b: &dyn PropertiesRef,
    section_overrides: bool,
    include_paint: bool,
) -> bool {
    let paint = table.paint.len();
    table.iter().enumerate().any(|(slot, info)| {
        let checks = ValueChecks {
            any: info.scope == PropertyScope::Layout || info.cross_faded,
            data_driven: info.data_driven && include_paint,
            constant: section_overrides && info.overridable,
        };
        if !(checks.any || checks.data_driven || checks.constant) {
            return false;
        }
        if slot < paint {
            match (a.paint_field(slot), b.paint_field(slot)) {
                (Some((a, _)), Some((b, _))) => a.differs(b, checks),
                _ => false,
            }
        } else {
            let layout_slot = slot - paint;
            match (a.layout_field(layout_slot), b.layout_field(layout_slot)) {
                (Some(a), Some(b)) => a.differs(b, checks),
                _ => false,
            }
        }
    })
}

/// Each defined property of `owner` and paint property transition, in table
/// order, with its name and scope.
pub(crate) fn defined_properties<S: Properties>(owner: &S) -> Vec<(String, PropertyScope, StyleProperty)> {
    defined_properties_in(S::TABLE, owner)
}

/// `defined_properties` over the `table` of an owner, compiled once rather
/// than for each owner.
fn defined_properties_in(
    table: &PropertyTable,
    owner: &dyn PropertiesRef,
) -> Vec<(String, PropertyScope, StyleProperty)> {
    let mut defined = Vec::new();
    let paint = table.iter().enumerate().filter(|(_, info)| info.scope == PropertyScope::Paint);
    let layout = table.iter().enumerate().filter(|(_, info)| info.scope == PropertyScope::Layout);
    let values = paint.clone().map(|(slot, info)| (slot, info, false));
    let transitions = paint.map(|(slot, info)| (slot, info, true));
    let layout = layout.map(|(slot, info)| (slot, info, false));
    for (slot, info, transition) in values.chain(transitions).chain(layout) {
        let property = style_property_in(table, owner, slot, transition);
        if property.kind() == Kind::Undefined {
            continue;
        }
        let name = if transition { format!("{}-transition", info.name) } else { info.name.to_owned() };
        defined.push((name, info.scope, property));
    }
    defined
}

/// Writes the defined properties of `owner` into a layer's style JSON `out`,
/// under "paint" and "layout". A key already there stays.
pub(crate) fn serialize_properties<S: Properties>(owner: &S, out: &mut ValueObject) {
    serialize_properties_in(S::TABLE, owner, out);
}

fn serialize_properties_in(table: &PropertyTable, owner: &dyn PropertiesRef, out: &mut ValueObject) {
    insert_properties(defined_properties_in(table, owner), out);
}

pub(crate) fn insert_properties(defined: Vec<(String, PropertyScope, StyleProperty)>, out: &mut ValueObject) {
    for (name, scope, property) in defined {
        let key = match scope {
            PropertyScope::Paint => "paint",
            PropertyScope::Layout => "layout",
        };
        if let Some(Value::Object(existing)) = out.get_mut(key) {
            existing.entry(name).or_insert_with(|| property.value().clone());
        } else {
            let mut inner = ValueObject::new();
            inner.insert(name, property.value().clone());
            out.insert(key.to_owned(), Value::Object(inner));
        }
    }
}

/// The names `S` accepts: each property, followed by its `-transition` for a
/// paint property.
pub(crate) fn names<S: Properties>() -> impl Iterator<Item = String> {
    names_in(S::TABLE)
}

fn names_in(table: &'static PropertyTable) -> impl Iterator<Item = String> {
    table.iter().flat_map(|info| {
        let transition = (info.scope == PropertyScope::Paint).then(|| format!("{}-transition", info.name));
        std::iter::once(info.name.to_owned()).chain(transition)
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    #[default]
    Undefined,
    Constant,
    Expression,
    Transition,
}

/// Generic representation of a style property.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StyleProperty {
    value: Value,
    kind: Kind,
}

impl StyleProperty {
    #[must_use]
    pub(crate) fn new(value: Value, kind: Kind) -> Self {
        StyleProperty { value, kind }
    }

    #[must_use]
    pub fn value(&self) -> &Value {
        &self.value
    }

    #[must_use]
    pub fn kind(&self) -> Kind {
        self.kind
    }
}

#[cfg(test)]
#[path = "table_test.rs"]
mod tests;
