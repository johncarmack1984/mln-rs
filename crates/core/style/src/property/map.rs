//! Keyed map property values (`{ "<key>": <value-or-expression>, ... }`) across
//! the style property stages.

use std::fmt::Debug;
use std::sync::Arc;

use crate::collections::{VecMap, VecSet};
use crate::conversion::{Convertible, Error};
use crate::expression::{Dependency, Functions, OverrideDefault, ValueConverter};
use crate::feature::{Value, ValueObject};
use crate::interpolate::Interpolate;
use crate::property::evaluated::{Evaluated, Evaluation};
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::set::{TransitionableValue, TransitioningValue};
use crate::property::table::{Kind, PropertyInfo, StyleProperty, StyleValueField};
use crate::property::transition::{PropertyTransition, TransitionParameters};
use crate::property::value::{PropertyValue, StyleValue};

/// A keyed map property's style value: undefined (empty), or an explicit object
/// mapping string keys to per-key [`PropertyValue`]s.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub enum PropertyMapValue<T> {
    #[default]
    Undefined,
    Defined(VecMap<String, PropertyValue<T>>),
}

impl<T> PropertyMapValue<T> {
    #[must_use]
    pub fn is_undefined(&self) -> bool {
        matches!(self, Self::Undefined)
    }

    #[must_use]
    pub fn entries(&self) -> Option<&VecMap<String, PropertyValue<T>>> {
        match self {
            Self::Undefined => None,
            Self::Defined(map) => Some(map),
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&PropertyValue<T>> {
        self.entries()?.get(key)
    }
}

impl<T> PropertyMapValue<T>
where
    PropertyValue<T>: StyleValue<Type = T>,
    T: Clone + Debug + Default + ValueConverter + PartialEq + 'static,
{
    /// Converts a style JSON object mapping string keys to values of `T` (or
    /// expressions evaluating to `T`). `null`/undefined resets the map to
    /// [`Self::Undefined`]; `null` entries inside the object are omitted.
    #[inline(never)]
    pub fn convert(value: &Convertible<'_>, info: &PropertyInfo, functions: &Arc<Functions>) -> Result<Self, Error> {
        if value.is_undefined() {
            return Ok(Self::Undefined);
        }
        if !value.is_object() {
            return Err(Error::new("value must be an object"));
        }
        let mut entries = VecMap::new();
        if let Some(error) =
            value.each_member(|key, member| match PropertyValue::<T>::convert(member, info, functions) {
                Ok(PropertyValue::Undefined) => None,
                Ok(converted) => {
                    entries.insert(key.to_owned(), converted);
                    None
                }
                Err(err) => Some(Error::new(format!("{key}: {}", err.message))),
            })
        {
            return Err(error);
        }
        Ok(Self::Defined(entries))
    }

    #[must_use]
    #[inline(never)]
    pub fn style_property(&self) -> StyleProperty {
        let Self::Defined(map) = self else {
            return StyleProperty::default();
        };
        let mut obj = ValueObject::new();
        let mut has_expression = false;
        for (key, value) in map {
            let prop = StyleValue::style_property(value);
            if prop.kind() == Kind::Undefined {
                continue;
            }
            if prop.kind() == Kind::Expression {
                has_expression = true;
            }
            obj.insert(key.clone(), prop.value().clone());
        }
        let kind = if has_expression { Kind::Expression } else { Kind::Constant };
        StyleProperty::new(Value::Object(obj), kind)
    }

    #[must_use]
    pub fn is_data_driven(&self) -> bool {
        self.entries().is_some_and(|map| map.values().any(StyleValue::is_data_driven))
    }

    /// Whether the set of data-driven `(key, expression)` entries differs
    /// between `self` and `other`. Edits to constant entries return `false` so
    /// they don't trigger tile relayout.
    #[must_use]
    #[inline(never)]
    pub fn has_data_driven_property_difference(&self, other: &Self) -> bool {
        let a = self.entries().into_iter().flat_map(VecMap::iter).filter(|(_, v)| v.is_data_driven());
        let b = other.entries().into_iter().flat_map(VecMap::iter).filter(|(_, v)| v.is_data_driven());
        !a.eq(b)
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.entries()
            .map_or(Dependency::NONE, |map| map.values().fold(Dependency::NONE, |acc, v| acc | v.dependencies()))
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        if let Some(map) = self.entries() {
            for value in map.values() {
                if let Some(prop_refs) = value.global_state_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            }
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        if let Some(map) = self.entries() {
            for value in map.values() {
                if let Some(prop_refs) = value.host_function_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            }
        }
    }
}

/// A keyed map paint property's value and transition options.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct TransitionableMap<T> {
    pub value: PropertyMapValue<T>,
    pub(crate) options: PropertyTransition,
}

impl<T> TransitionableMap<T>
where
    PropertyValue<T>: StyleValue<Type = T>,
    T: Clone + Debug + Default + ValueConverter + PartialEq + 'static,
{
    #[must_use]
    pub fn as_property_field(&self) -> (&dyn StyleValueField, &PropertyTransition) {
        (&self.value, &self.options)
    }
    pub fn as_property_field_mut(&mut self) -> (&mut dyn StyleValueField, &mut PropertyTransition) {
        (&mut self.value, &mut self.options)
    }

    #[must_use]
    pub fn untransitioned(&self) -> TransitioningMap<T> {
        let mut entries = VecMap::new();
        if let Some(map) = self.value.entries() {
            for (key, value) in map {
                entries.insert(key.clone(), TransitioningValue::new(value.clone()));
            }
        }
        TransitioningMap { entries }
    }

    /// A missing paint row has no value to interpolate from or to.
    #[must_use]
    pub fn transition_rows(
        &self,
        parameters: &TransitionParameters,
        prior: TransitioningMap<T>,
    ) -> TransitioningMap<T> {
        self.transition_entries(parameters, prior, MapKind::PaintRows)
    }

    #[must_use]
    pub fn transition(&self, parameters: &TransitionParameters, prior: TransitioningMap<T>) -> TransitioningMap<T> {
        self.transition_entries(parameters, prior, MapKind::Plugin)
    }

    fn transition_entries(
        &self,
        parameters: &TransitionParameters,
        mut prior: TransitioningMap<T>,
        kind: MapKind,
    ) -> TransitioningMap<T> {
        let mut entries = VecMap::new();
        for (key, value) in self.value.entries().into_iter().flatten() {
            let from = prior
                .entries
                .remove(key)
                .or_else(|| (kind == MapKind::Plugin).then(|| TransitioningValue::new(PropertyValue::Undefined)));
            let next = match from {
                Some(from) if kind == MapKind::Plugin || (!section_only(value) && !section_only(from.value())) => {
                    TransitionableValue { value: value.clone(), options: self.options }.transition(parameters, from)
                }
                _ => TransitioningValue::new(value.clone()),
            };
            entries.insert(key.clone(), next);
        }
        if kind == MapKind::Plugin {
            let removed = TransitionableValue { value: PropertyValue::Undefined, options: self.options };
            for (key, from) in prior.entries {
                let next = removed.transition(parameters, from);
                if next.has_transition() || !next.is_undefined() {
                    entries.insert(key, next);
                }
            }
        }
        TransitioningMap { entries }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MapKind {
    /// Each row keeps both per-feature endpoints, but a missing row has no default.
    PaintRows,
    /// Plugin entries can fade to the default. Per-feature values settle immediately.
    Plugin,
}

// A section can reserve a row even when the layer inherits the font's baked color.
fn section_only<T>(value: &PropertyValue<T>) -> bool {
    value
        .as_expression()
        .and_then(|e| e.expression().as_format_section_override())
        .is_some_and(|s| matches!(s.default_value(), OverrideDefault::Undefined))
}

/// A keyed map paint property in transition, tracking each key independently.
#[derive(Clone, Debug, Default)]
pub struct TransitioningMap<T> {
    entries: VecMap<String, TransitioningValue<PropertyValue<T>>>,
}

impl<T> TransitioningMap<T>
where
    PropertyValue<T>: StyleValue<Type = T>,
    T: Clone + Debug + Default + ValueConverter + Interpolate + PartialEq + 'static,
{
    #[must_use]
    pub fn has_transition(&self) -> bool {
        self.entries.values().any(TransitioningValue::has_transition)
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.entries.values().fold(Dependency::NONE, |acc, v| acc | v.value().dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        for v in self.entries.values() {
            if let Some(keys) = v.value().global_state_refs() {
                refs.extend(keys.iter().cloned());
            }
        }
    }
    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        for v in self.entries.values() {
            if let Some(keys) = v.value().host_function_refs() {
                refs.extend(keys.iter().cloned());
            }
        }
    }

    /// Preserve both endpoints of per-feature transitions for indexed paint rows.
    pub fn evaluate_rows(
        &mut self,
        evaluation: Evaluation<T>,
        parameters: &PropertyEvaluationParameters,
        default: &T,
        previous: Option<&EvaluatedMap<T>>,
    ) -> EvaluatedMap<T> {
        self.evaluate_entries(evaluation, parameters, default, previous, MapKind::PaintRows, false)
    }

    /// Evaluates every active key. When `omit_default` is true (used for
    /// absent sentinels such as [`Color::NONE`](crate::color::Color::NONE)),
    /// keys that evaluate to `Constant(default)` are omitted from the result.
    #[must_use]
    #[inline(never)]
    pub fn evaluate_with_previous(
        &mut self,
        evaluation: Evaluation<T>,
        parameters: &PropertyEvaluationParameters,
        default: &T,
        omit_default: bool,
        previous: &EvaluatedMap<T>,
    ) -> EvaluatedMap<T> {
        self.evaluate_entries(evaluation, parameters, default, Some(previous), MapKind::Plugin, omit_default)
    }

    fn evaluate_entries(
        &mut self,
        evaluation: Evaluation<T>,
        parameters: &PropertyEvaluationParameters,
        default: &T,
        previous: Option<&EvaluatedMap<T>>,
        kind: MapKind,
        omit_default: bool,
    ) -> EvaluatedMap<T> {
        let default_eval = Evaluated::Constant(default.clone());
        let fallback = (kind == MapKind::Plugin).then_some(&default_eval);
        let mut entries = VecMap::new();
        self.entries.retain(|key, entry| {
            let mut value = match previous.and_then(|map| map.get(key)).or(fallback) {
                Some(prev) => entry.evaluate_with_previous(evaluation, parameters, default.clone(), prev),
                None => entry.evaluate(evaluation, parameters, default.clone()),
            };
            if entry.is_undefined() && !entry.has_transition() {
                return false;
            }
            if kind == MapKind::Plugin {
                value = value.settled();
            }
            if !omit_default || value != default_eval {
                entries.insert(key.clone(), value);
            }
            true
        });
        EvaluatedMap { entries }
    }
}

/// A keyed map property evaluated for a frame.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct EvaluatedMap<T> {
    pub entries: VecMap<String, Evaluated<T>>,
}

impl<T> EvaluatedMap<T> {
    #[must_use]
    pub fn same_for_layout(&self, other: &Self) -> bool
    where
        T: PartialEq,
    {
        self.entries.len() == other.entries.len()
            && self.entries.iter().zip(&other.entries).all(|((a, x), (b, y))| a == b && x.same_for_layout(y))
    }
    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }
    #[must_use]
    pub fn is_constant(&self) -> bool {
        self.entries.values().all(Evaluated::is_constant)
    }

    #[must_use]
    pub fn is_key_constant(&self, key: &str) -> bool {
        self.entries.get(key).is_none_or(Evaluated::is_constant)
    }

    /// Whether `self` and `other` have the exact same set of non-constant
    /// (per-feature) keys.
    #[must_use]
    #[inline(never)]
    pub fn non_constant_keys_eq(&self, other: &Self) -> bool {
        let a = self.entries.iter().filter(|(_, v)| !v.is_constant()).map(|(k, _)| k.as_str());
        let b = other.entries.iter().filter(|(_, v)| !v.is_constant()).map(|(k, _)| k.as_str());
        a.eq(b)
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Evaluated<T>> {
        self.entries.get(key)
    }

    #[must_use]
    pub fn constant(&self, key: &str) -> Option<T>
    where
        T: Clone,
    {
        self.entries.get(key).and_then(Evaluated::constant)
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.entries.values().fold(Dependency::NONE, |acc, v| acc | v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        for value in self.entries.values() {
            if let Some(prop_refs) = value.global_state_refs() {
                refs.extend(prop_refs.iter().cloned());
            }
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        for value in self.entries.values() {
            if let Some(prop_refs) = value.host_function_refs() {
                refs.extend(prop_refs.iter().cloned());
            }
        }
    }
}
