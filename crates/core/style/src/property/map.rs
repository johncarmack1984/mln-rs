//! Keyed map property values (`{ "<key>": <value-or-expression>, ... }`) across
//! the style property stages.

use std::fmt::Debug;
use std::sync::Arc;

use crate::collections::{VecMap, VecSet};
use crate::conversion::{Convertible, Error};
use crate::expression::{Dependency, Functions, ValueConverter};
use crate::feature::{Value, ValueObject};
use crate::interpolate::Interpolate;
use crate::property::evaluated::{Evaluated, Evaluation};
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::set::{TransitionableValue, TransitioningValue};
use crate::property::table::{Kind, PropertyInfo, StyleProperty};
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
            let prop = value.style_property();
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
    pub fn untransitioned(&self) -> TransitioningMap<T> {
        let mut entries = VecMap::new();
        if let Some(map) = self.value.entries() {
            for (key, value) in map {
                entries.insert(key.clone(), TransitioningValue::new(value.clone()));
            }
        }
        TransitioningMap { entries }
    }

    #[must_use]
    #[inline(never)]
    pub fn transition(&self, parameters: &TransitionParameters, mut prior: TransitioningMap<T>) -> TransitioningMap<T> {
        let mut keys = VecSet::<String>::new();
        if let Some(map) = self.value.entries() {
            keys.extend(map.keys().cloned());
        }
        keys.extend(prior.entries.keys().cloned());

        let mut entries = VecMap::new();
        for key in keys {
            let target = self.value.get(&key).cloned().unwrap_or(PropertyValue::Undefined);
            let prior_entry =
                prior.entries.remove(&key).unwrap_or_else(|| TransitioningValue::new(PropertyValue::Undefined));
            let transitionable = TransitionableValue { value: target, options: self.options };
            let next = transitionable.transition(parameters, prior_entry);
            if next.has_transition() || !next.is_undefined() {
                entries.insert(key, next);
            }
        }
        TransitioningMap { entries }
    }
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
        let default_eval = Evaluated::Constant(default.clone());
        let mut entries = VecMap::new();
        for (key, entry) in &mut self.entries {
            let prev = previous.entries.get(key).unwrap_or(&default_eval);
            let eval = entry.evaluate_with_previous(evaluation, parameters, default.clone(), prev);
            let active = entry.has_transition() || !entry.is_undefined();
            if active && (!omit_default || eval != default_eval) {
                entries.insert(key.clone(), eval);
            }
        }
        self.entries.retain(|_, entry| entry.has_transition() || !entry.is_undefined());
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
