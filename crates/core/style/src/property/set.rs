//! Concrete, non-generic property collections across the property lifecycle:
//! [`LayoutValues`], [`PaintValues`], [`TransitioningProp`],
//! [`TransitioningProperties`], and [`EvaluatedProperties`].

use std::sync::Arc;
use std::time::Duration;

use crate::collections::{VecMap, VecSet};
use crate::color::Color;
use crate::constants::DEFAULT_STYLE_TRANSITION_EASE;
use crate::conversion::{Converter, Convertible, Error};
use crate::expression::{
    CubicBezierInterpolator, Dependency, Functions, OverrideDefault, collect_global_state_refs,
    collect_host_function_refs, global_state_refs_intersect, host_function_refs_intersect,
};
use crate::property::convert::convert_prop_value;
use crate::property::evaluated::{EvalProp, evaluate_prop};
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::scalar::{ConstDefault, Scalar, ValueKind};
use crate::property::schema::{PropertyFlags, PropertySetSchema, PropertySpec, SetPropertyError};
use crate::property::transition::{GlobalStateChange, PropertyTransition, TransitionParameters};
use crate::property::value::{PropValue, TransitionableProp};
use crate::time::Instant;
use crate::unitbezier::UnitBezier;

static UNDEFINED_PROP: PropValue = PropValue::Undefined;
static DEFAULT_EVAL: EvalProp = EvalProp::Constant(Scalar::Bool(false));

#[derive(Clone, Debug)]
struct Timing {
    /// When the transition started; without a clock it has already ended.
    start: Option<Instant>,
    delay: Duration,
    duration: Duration,
    easing: UnitBezier,
}

enum TimingStage {
    Delayed,
    Running(f64),
    Ended,
}

impl Timing {
    fn for_transition(
        transition: &PropertyTransition,
        easing: Option<CubicBezierInterpolator>,
        now: Option<Instant>,
    ) -> Option<Self> {
        if !transition.is_defined() {
            return None;
        }
        let easing = easing.map_or_else(
            || {
                let [x1, y1, x2, y2] = DEFAULT_STYLE_TRANSITION_EASE;
                UnitBezier::new(x1, y1, x2, y2)
            },
            |easing| easing.bezier,
        );
        Some(Self {
            start: now,
            delay: transition.delay.unwrap_or_default(),
            duration: transition.duration.unwrap_or_default(),
            easing,
        })
    }

    fn for_merged(options: &PropertyTransition, params: &TransitionParameters) -> Option<Self> {
        let transition = options.merged(&params.transition);
        Self::for_transition(&transition, params.easing, params.now)
    }

    fn stage(&self, now: Option<Instant>) -> TimingStage {
        let (Some(now), Some(start)) = (now, self.start) else {
            return TimingStage::Ended;
        };
        let Some(running) = now.saturating_duration_since(start).checked_sub(self.delay) else {
            return TimingStage::Delayed;
        };
        if running < self.duration {
            TimingStage::Running(running.div_duration_f64(self.duration))
        } else {
            TimingStage::Ended
        }
    }

    fn solve(&self, t: f64) -> f64 {
        self.easing.solve(t, 1e-6)
    }
}

#[derive(Clone, Debug)]
struct TransitionPrior {
    value: TransitioningProp,
    timing: Timing,
    /// Whether an evaluation has verified that this transition actually eases.
    eases: bool,
}

fn needs_reevaluation(parameters: &PropertyEvaluationParameters, has_transition: bool, value: &PropValue) -> bool {
    if parameters.layer_changed || parameters.has_crossfade || has_transition {
        return true;
    }
    let deps = value.dependencies();
    if parameters.zoom_changed && deps.intersects(Dependency::ZOOM) {
        return true;
    }
    if parameters.camera_changed && deps.intersects(Dependency::CAMERA) {
        return true;
    }
    if parameters.host_changed && deps.intersects(Dependency::HOST) {
        let intersects = match value {
            PropValue::Expression(expr) => host_function_refs_intersect(
                expr.host_function_refs(),
                parameters.invalidated_host_functions.as_deref(),
            ),
            PropValue::ColorRamp(expr) => {
                let mut refs = VecSet::new();
                collect_host_function_refs(expr.as_ref(), &mut refs);
                host_function_refs_intersect(Some(&refs), parameters.invalidated_host_functions.as_deref())
            }
            _ => false,
        };
        if intersects {
            return true;
        }
    }
    if parameters.global_state_changed && deps.intersects(Dependency::GLOBAL_STATE) {
        let intersects = match value {
            PropValue::Expression(expr) => {
                global_state_refs_intersect(expr.global_state_refs(), parameters.changed_global_state_keys.as_deref())
            }
            PropValue::ColorRamp(expr) => {
                let mut refs = VecSet::new();
                collect_global_state_refs(expr.as_ref(), &mut refs);
                global_state_refs_intersect(Some(&refs), parameters.changed_global_state_keys.as_deref())
            }
            _ => false,
        };
        if intersects {
            return true;
        }
    }
    false
}

/// A section can reserve a paint row even when the layer inherits the font's
/// baked color.
fn section_only(value: &PropValue) -> bool {
    value
        .as_expression()
        .and_then(|e| e.expression().as_format_section_override())
        .is_some_and(|s| matches!(s.default_value(), OverrideDefault::Undefined))
}

/// Concrete transitioning state for a single property (scalar, cross-faded,
/// data-driven, color ramp, or keyed map).
#[derive(Clone, Debug)]
pub struct TransitioningProp(TransitioningInner);

#[derive(Clone, Debug)]
enum TransitioningInner {
    Single { value: PropValue, prior: Option<Box<TransitionPrior>> },
    Map(VecMap<String, TransitioningProp>),
}

impl Default for TransitioningProp {
    fn default() -> Self {
        Self(TransitioningInner::Single { value: PropValue::Undefined, prior: None })
    }
}

impl TransitioningProp {
    #[must_use]
    pub fn new(value: PropValue) -> Self {
        Self(TransitioningInner::Single { value, prior: None })
    }

    /// Creates an untransitioned state from `prop` according to `spec`.
    #[must_use]
    pub fn untransitioned(spec: &PropertySpec, prop: &PropValue) -> Self {
        if spec.is_map() {
            let mut entries = VecMap::new();
            if let Some(map) = prop.as_map() {
                for (key, value) in map {
                    entries.insert(key.clone(), Self::new(value.clone()));
                }
            }
            Self(TransitioningInner::Map(entries))
        } else {
            Self::new(prop.clone())
        }
    }

    fn with_timing(value: PropValue, prior: Self, timing: Option<Timing>) -> Self {
        let prior = timing.map(|timing| Box::new(TransitionPrior { value: prior, timing, eases: false }));
        Self(TransitioningInner::Single { value, prior })
    }

    #[cfg(test)]
    pub(crate) fn with_prior(
        value: PropValue,
        prior: Self,
        transition: &PropertyTransition,
        easing: Option<CubicBezierInterpolator>,
        now: Option<Instant>,
    ) -> Self {
        Self::with_timing(value, prior, Timing::for_transition(transition, easing, now))
    }

    /// Transitions `prop` from `prior` using `params` and `spec`.
    #[must_use]
    pub fn transition(
        spec: &PropertySpec,
        prop: &TransitionableProp,
        params: &TransitionParameters,
        prior: Self,
    ) -> Self {
        if !spec.flags.contains(PropertyFlags::TRANSITIONS) {
            return Self::untransitioned(spec, &prop.value);
        }
        if spec.is_map() {
            return Self::transition_map(spec, prop, params, prior);
        }
        Self::transition_single(spec, &prop.value, &prop.transition, params, prior)
    }

    fn transition_single(
        spec: &PropertySpec,
        value: &PropValue,
        options: &PropertyTransition,
        params: &TransitionParameters,
        mut prior: Self,
    ) -> Self {
        let (state_only, reads_changed_state) = params.global_state_change.as_ref().map_or((false, false), |change| {
            prior.retain_prior_global_state(spec, change);
            (change.state_only, value.transitions_on_global_state_change(spec, Some(&change.changed_keys)))
        });
        if !reads_changed_state && (state_only || prior.value() == value) {
            return prior;
        }
        Self::with_timing(value.clone(), prior, Timing::for_merged(options, params))
    }

    fn transition_map(
        spec: &PropertySpec,
        prop: &TransitionableProp,
        params: &TransitionParameters,
        prior: Self,
    ) -> Self {
        let mut prior_map = match prior.0 {
            TransitioningInner::Map(m) => m,
            TransitioningInner::Single { .. } => VecMap::new(),
        };
        let is_rows = spec.flags.contains(PropertyFlags::PAINT_ROWS_MAP);
        let mut entries = VecMap::new();
        if let Some(map) = prop.value.as_map() {
            for (key, value) in map {
                let from = prior_map.remove(key).or_else(|| (!is_rows).then(|| Self::new(PropValue::Undefined)));
                let next = match from {
                    Some(from) if !is_rows || (!section_only(value) && !section_only(from.value())) => {
                        Self::transition_single(spec, value, &prop.transition, params, from)
                    }
                    _ => Self::new(value.clone()),
                };
                entries.insert(key.clone(), next);
            }
        }
        if !is_rows {
            for (key, from) in prior_map {
                let next = Self::transition_single(spec, &PropValue::Undefined, &prop.transition, params, from);
                if next.has_transition() || !next.is_undefined() {
                    entries.insert(key, next);
                }
            }
        }
        Self(TransitioningInner::Map(entries))
    }

    fn retain_prior_global_state(&mut self, spec: &PropertySpec, change: &GlobalStateChange) {
        match &mut self.0 {
            TransitioningInner::Single { value, prior } => {
                value.retain_prior_global_state(spec, change);
                if let Some(prior) = prior {
                    prior.value.retain_prior_global_state(spec, change);
                }
            }
            TransitioningInner::Map(entries) => {
                for entry in entries.values_mut() {
                    entry.retain_prior_global_state(spec, change);
                }
            }
        }
    }

    #[must_use]
    pub fn has_transition(&self) -> bool {
        match &self.0 {
            TransitioningInner::Single { prior, .. } => prior.is_some(),
            TransitioningInner::Map(entries) => entries.values().any(Self::has_transition),
        }
    }

    #[must_use]
    pub fn is_undefined(&self) -> bool {
        match &self.0 {
            TransitioningInner::Single { value, .. } => value.is_undefined(),
            TransitioningInner::Map(entries) => entries.is_empty(),
        }
    }

    #[must_use]
    pub fn value(&self) -> &PropValue {
        match &self.0 {
            TransitioningInner::Single { value, .. } => value,
            TransitioningInner::Map(_) => &UNDEFINED_PROP,
        }
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        match &self.0 {
            TransitioningInner::Single { value, .. } => value.dependencies(),
            TransitioningInner::Map(entries) => {
                entries.values().fold(Dependency::NONE, |acc, v| acc | v.dependencies())
            }
        }
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        match &self.0 {
            TransitioningInner::Single { value, .. } => value.collect_global_state_refs(refs),
            TransitioningInner::Map(entries) => {
                for entry in entries.values() {
                    entry.collect_global_state_refs(refs);
                }
            }
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        match &self.0 {
            TransitioningInner::Single { value, .. } => value.collect_host_function_refs(refs),
            TransitioningInner::Map(entries) => {
                for entry in entries.values() {
                    entry.collect_host_function_refs(refs);
                }
            }
        }
    }

    fn needs_reevaluation(&self, spec: &PropertySpec, parameters: &PropertyEvaluationParameters) -> bool {
        if spec.is_map() {
            return match &self.0 {
                TransitioningInner::Map(map) => {
                    parameters.layer_changed
                        || parameters.has_crossfade
                        || map.values().any(|entry| match &entry.0 {
                            TransitioningInner::Single { value, prior } => {
                                needs_reevaluation(parameters, prior.is_some(), value)
                            }
                            TransitioningInner::Map(_) => true,
                        })
                }
                TransitioningInner::Single { .. } => true,
            };
        }
        match &self.0 {
            TransitioningInner::Single { value, prior } => needs_reevaluation(parameters, prior.is_some(), value),
            TransitioningInner::Map(_) => true,
        }
    }

    /// Evaluates this transitioning property at `parameters`.
    pub fn evaluate(&mut self, spec: &PropertySpec, parameters: &PropertyEvaluationParameters) -> EvalProp {
        self.evaluate_inner(spec, parameters, None)
    }

    /// Evaluates this transitioning property, reusing `previous` where the
    /// value cannot have changed.
    pub fn evaluate_with_previous(
        &mut self,
        spec: &PropertySpec,
        parameters: &PropertyEvaluationParameters,
        previous: &EvalProp,
    ) -> EvalProp {
        self.evaluate_inner(spec, parameters, Some(previous))
    }

    fn evaluate_inner(
        &mut self,
        spec: &PropertySpec,
        parameters: &PropertyEvaluationParameters,
        previous: Option<&EvalProp>,
    ) -> EvalProp {
        if spec.is_map() {
            return self.evaluate_map(spec, parameters, previous);
        }
        let TransitioningInner::Single { value, prior } = &mut self.0 else {
            return EvalProp::Constant(spec.default.to_scalar());
        };
        if let Some(prev) = previous
            && !needs_reevaluation(parameters, prior.is_some(), value)
        {
            return prev.clone();
        }
        let result = evaluate_single(spec, value, prior, parameters);
        if spec.flags.contains(PropertyFlags::SETTLE_FEATURE_TRANSITIONS) { result.settled() } else { result }
    }

    fn evaluate_map(
        &mut self,
        spec: &PropertySpec,
        parameters: &PropertyEvaluationParameters,
        previous: Option<&EvalProp>,
    ) -> EvalProp {
        let TransitioningInner::Map(map) = &mut self.0 else {
            return EvalProp::Map(VecMap::new());
        };
        let is_rows = spec.flags.contains(PropertyFlags::PAINT_ROWS_MAP);
        let omit_default = !is_rows && spec.default == ConstDefault::Value(Scalar::Color(Color::NONE));
        let default_eval = EvalProp::Constant(spec.default.to_scalar());
        let previous_map = previous.and_then(EvalProp::as_map);
        // An entry missing from the previous values had the default, if that
        // is left out of them.
        let omitted = (omit_default && previous_map.is_some()).then_some(&default_eval);

        let mut entries = VecMap::new();
        map.retain(|key, entry| {
            let prev = previous_map.and_then(|m| m.get(key)).or(omitted);
            let mut val = match &mut entry.0 {
                TransitioningInner::Single { value, prior } => {
                    if let Some(prev) = prev
                        && !needs_reevaluation(parameters, prior.is_some(), value)
                    {
                        prev.clone()
                    } else {
                        evaluate_single(spec, value, prior, parameters)
                    }
                }
                TransitioningInner::Map(_) => default_eval.clone(),
            };
            if entry.is_undefined() && !entry.has_transition() {
                return false;
            }
            if !is_rows || spec.flags.contains(PropertyFlags::SETTLE_FEATURE_TRANSITIONS) {
                val = val.settled();
            }
            if !omit_default || val != default_eval {
                entries.insert(key.clone(), val);
            }
            true
        });
        EvalProp::Map(entries)
    }
}

fn evaluate_single(
    spec: &PropertySpec,
    value: &PropValue,
    prior: &mut Option<Box<TransitionPrior>>,
    parameters: &PropertyEvaluationParameters,
) -> EvalProp {
    let final_value = evaluate_prop(spec, value, parameters);
    if spec.kind == ValueKind::ColorRamp {
        *prior = None;
        return final_value;
    }
    let Some(prior_box) = prior.as_deref_mut() else {
        return final_value;
    };
    let stage = prior_box.timing.stage(parameters.now);
    if matches!(stage, TimingStage::Ended) || (value.is_data_driven() && !spec.kind.supports_feature_transition()) {
        *prior = None;
        return final_value;
    }
    let prior_value = match &mut prior_box.value.0 {
        TransitioningInner::Single { value: pv, prior: pp } => evaluate_single(spec, pv, pp, parameters),
        TransitioningInner::Map(_) => EvalProp::Constant(spec.default.to_scalar()),
    };
    let TimingStage::Running(t) = stage else {
        if !prior_value.is_constant() || !final_value.is_constant() {
            return prior_value.transition_to(final_value, 0.0, parameters.z, spec.kind);
        }
        return prior_value;
    };
    if !prior_box.eases {
        // Values that read nothing but the style evaluate the same for as
        // long as the transition runs. Between two of them, a transition
        // whose first step is its final value shows nothing else: they are
        // equal, or one is no value, which nothing blends with.
        let fixed = !prior_box.value.has_transition()
            && prior_box.value.dependencies() == Dependency::NONE
            && value.dependencies() == Dependency::NONE;
        if fixed && prior_value.interpolate_constants(&final_value, 0.0) == final_value {
            *prior = None;
            return final_value;
        }
        prior_box.eases = true;
    }
    prior_value.transition_to(final_value, prior_box.timing.solve(t), parameters.z, spec.kind)
}

/// A style JSON value parsed for a property of a [`PropertySetSchema`], or
/// for the property's `-transition`.
#[derive(Debug)]
pub(crate) enum ParsedPropertyEdit {
    Value { slot: usize, value: PropValue },
    Transition { slot: usize, transition: PropertyTransition },
}

impl ParsedPropertyEdit {
    /// Parses `value` for the property at `slot` of `schema`, or with
    /// `is_transition`, for its `-transition`.
    pub(crate) fn parse(
        schema: &PropertySetSchema,
        slot: usize,
        is_transition: bool,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
        experimental_style: bool,
    ) -> Result<Self, SetPropertyError> {
        if is_transition {
            let mut error = Error::default();
            return match <PropertyTransition as Converter>::convert(value, &mut error) {
                Some(transition) => Ok(Self::Transition { slot, transition }),
                None => Err(SetPropertyError::Invalid(error)),
            };
        }
        let spec = schema.get(slot).ok_or(SetPropertyError::Unknown)?;
        let value =
            convert_prop_value(spec, value, functions, experimental_style).map_err(SetPropertyError::Invalid)?;
        Ok(Self::Value { slot, value })
    }
}

/// Concrete storage for a layer's unevaluated layout properties.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct LayoutValues {
    values: Box<[PropValue]>,
}

impl LayoutValues {
    #[must_use]
    pub fn new(schema: &PropertySetSchema) -> Self {
        Self { values: vec![PropValue::Undefined; schema.styled_len()].into_boxed_slice() }
    }

    #[must_use]
    pub fn from_values(values: Box<[PropValue]>) -> Self {
        Self { values }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[PropValue] {
        &self.values
    }

    #[inline]
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&PropValue> {
        self.values.get(slot)
    }

    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, slot: usize) -> Option<&mut PropValue> {
        self.values.get_mut(slot)
    }

    /// Returns the value at `slot`, or [`PropValue::Undefined`] if out of bounds.
    #[inline]
    #[must_use]
    pub fn slot(&self, slot: usize) -> &PropValue {
        self.values.get(slot).unwrap_or(&UNDEFINED_PROP)
    }

    /// Whether [`apply`](Self::apply) of `edit` changes a value.
    pub(crate) fn changes(&self, edit: &ParsedPropertyEdit) -> bool {
        match edit {
            ParsedPropertyEdit::Value { slot, value } => self.get(*slot).is_some_and(|current| current != value),
            ParsedPropertyEdit::Transition { .. } => false,
        }
    }

    /// Sets the value of `edit`; a layout property has no transition.
    pub(crate) fn apply(&mut self, edit: ParsedPropertyEdit) {
        if let ParsedPropertyEdit::Value { slot, value } = edit
            && let Some(current) = self.get_mut(slot)
        {
            *current = value;
        }
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.values.iter().fold(Dependency::NONE, |acc, v| acc | v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        for v in &self.values {
            v.collect_global_state_refs(refs);
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        for v in &self.values {
            v.collect_host_function_refs(refs);
        }
    }

    /// Evaluates every evaluated layout property in `schema` for `parameters`.
    #[must_use]
    pub fn evaluate(
        &self,
        schema: &PropertySetSchema,
        parameters: &PropertyEvaluationParameters,
    ) -> EvaluatedProperties {
        let values = schema
            .properties()
            .iter()
            .enumerate()
            .map(|(slot, spec)| {
                if spec.flags.contains(PropertyFlags::UNEVALUATED) {
                    EvalProp::Constant(Scalar::Bool(false))
                } else {
                    evaluate_prop(spec, self.slot(slot), parameters)
                }
            })
            .collect();
        EvaluatedProperties { values }
    }

    #[must_use]
    pub(crate) fn matches_schema(&self, schema: &PropertySetSchema) -> bool {
        self.values.len() == schema.styled_len()
            && self.values.iter().zip(schema.styled_properties()).all(|(v, s)| v.matches_spec(s))
    }
}

/// Concrete storage for a layer's, light's, or sky's unevaluated paint
/// properties and their transition options.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct PaintValues {
    values: Box<[TransitionableProp]>,
}

impl PaintValues {
    #[must_use]
    pub fn new(schema: &PropertySetSchema) -> Self {
        Self { values: vec![TransitionableProp::default(); schema.styled_len()].into_boxed_slice() }
    }

    #[must_use]
    pub fn from_values(values: Box<[TransitionableProp]>) -> Self {
        Self { values }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[TransitionableProp] {
        &self.values
    }

    #[inline]
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&TransitionableProp> {
        self.values.get(slot)
    }

    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, slot: usize) -> Option<&mut TransitionableProp> {
        self.values.get_mut(slot)
    }

    /// Returns the property value at `slot`, or [`PropValue::Undefined`] if out of bounds.
    #[inline]
    #[must_use]
    pub fn slot(&self, slot: usize) -> &PropValue {
        self.values.get(slot).map_or(&UNDEFINED_PROP, |p| &p.value)
    }

    /// Returns the transition options at `slot`, or default if out of bounds.
    #[inline]
    #[must_use]
    pub fn transition_at(&self, slot: usize) -> PropertyTransition {
        self.values.get(slot).map_or_default(|p| p.transition)
    }

    /// Whether [`apply`](Self::apply) of `edit` changes a value or a
    /// transition.
    pub(crate) fn changes(&self, edit: &ParsedPropertyEdit) -> bool {
        match edit {
            ParsedPropertyEdit::Value { slot, value } => self.get(*slot).is_some_and(|current| current.value != *value),
            ParsedPropertyEdit::Transition { slot, transition } => {
                self.get(*slot).is_some_and(|current| current.transition != *transition)
            }
        }
    }

    /// Sets the value or the transition of `edit`.
    pub(crate) fn apply(&mut self, edit: ParsedPropertyEdit) {
        match edit {
            ParsedPropertyEdit::Value { slot, value } => {
                if let Some(current) = self.get_mut(slot) {
                    current.value = value;
                }
            }
            ParsedPropertyEdit::Transition { slot, transition } => {
                if let Some(current) = self.get_mut(slot) {
                    current.transition = transition;
                }
            }
        }
    }

    /// Sets the property `name` of `schema`, or its `<name>-transition`, from
    /// a style JSON value of a standard style.
    pub(crate) fn set_property(
        &mut self,
        schema: &PropertySetSchema,
        name: &str,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Result<(), SetPropertyError> {
        let (slot, is_transition) = schema.resolve_paint(name).ok_or(SetPropertyError::Unknown)?;
        self.apply(ParsedPropertyEdit::parse(schema, slot, is_transition, value, functions, false)?);
        Ok(())
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.values.iter().fold(Dependency::NONE, |acc, p| acc | p.value.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        for p in &self.values {
            p.value.collect_global_state_refs(refs);
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        for p in &self.values {
            p.value.collect_host_function_refs(refs);
        }
    }

    /// Creates a [`TransitioningProperties`] set with nothing to transition
    /// from, expanding any derived properties from their source slots.
    #[must_use]
    pub fn untransitioned(&self, schema: &PropertySetSchema) -> TransitioningProperties {
        let values = schema
            .properties()
            .iter()
            .enumerate()
            .map(|(slot, spec)| {
                let source = spec.derived_from.map_or(slot, usize::from);
                TransitioningProp::untransitioned(spec, self.slot(source))
            })
            .collect();
        TransitioningProperties { values }
    }

    /// Creates a [`TransitioningProperties`] set in transition from `prior`,
    /// expanding any derived properties from their source slots.
    #[must_use]
    pub fn transitioned(
        &self,
        schema: &PropertySetSchema,
        parameters: &TransitionParameters,
        prior: TransitioningProperties,
    ) -> TransitioningProperties {
        let mut prior_iter = prior.values.into_vec().into_iter();
        let default_prop = TransitionableProp::default();
        let values = schema
            .properties()
            .iter()
            .enumerate()
            .map(|(slot, spec)| {
                let source = spec.derived_from.map_or(slot, usize::from);
                let prop = self.values.get(source).unwrap_or(&default_prop);
                match prior_iter.next() {
                    Some(prior_entry) => TransitioningProp::transition(spec, prop, parameters, prior_entry),
                    None => TransitioningProp::untransitioned(spec, &prop.value),
                }
            })
            .collect();
        TransitioningProperties { values }
    }

    #[must_use]
    pub(crate) fn matches_schema(&self, schema: &PropertySetSchema) -> bool {
        self.values.len() == schema.styled_len()
            && self.values.iter().zip(schema.styled_properties()).all(|(p, s)| p.value.matches_spec(s))
    }
}

/// Concrete storage for paint properties currently in transition.
#[derive(Clone, Debug, Default)]
pub struct TransitioningProperties {
    values: Box<[TransitioningProp]>,
}

impl TransitioningProperties {
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&TransitioningProp> {
        self.values.get(slot)
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[TransitioningProp] {
        &self.values
    }

    #[must_use]
    pub fn has_transition(&self) -> bool {
        self.values.iter().any(TransitioningProp::has_transition)
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.values.iter().fold(Dependency::NONE, |acc, v| acc | v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        for v in &self.values {
            v.collect_global_state_refs(refs);
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        for v in &self.values {
            v.collect_host_function_refs(refs);
        }
    }

    /// Evaluates every property in `schema` for `parameters`.
    #[must_use]
    pub fn evaluate(
        &mut self,
        schema: &PropertySetSchema,
        parameters: &PropertyEvaluationParameters,
    ) -> EvaluatedProperties {
        let values = self
            .values
            .iter_mut()
            .zip(schema.properties())
            .map(|(entry, spec)| entry.evaluate(spec, parameters))
            .collect();
        EvaluatedProperties { values }
    }

    /// Evaluates every property in `schema`, reusing `previous` without
    /// allocating when no slot's evaluated value changes. A `previous` of
    /// another length holds the values of another schema and isn't used.
    #[must_use]
    pub fn evaluate_with_previous(
        &mut self,
        schema: &PropertySetSchema,
        parameters: &PropertyEvaluationParameters,
        previous: &EvaluatedProperties,
    ) -> EvaluatedProperties {
        let len = self.values.len();
        if previous.len() != len {
            return self.evaluate(schema, parameters);
        }
        let mut out: Option<Vec<EvalProp>> = None;
        let entries = self.values.iter_mut().zip(schema.properties()).zip(previous.as_slice());
        for (slot, ((entry, spec), prev)) in entries.enumerate() {
            if !entry.needs_reevaluation(spec, parameters) {
                if let Some(buf) = &mut out {
                    buf.push(prev.clone());
                }
                continue;
            }
            // A map's entries can still be reused one by one.
            let next = if spec.is_map() {
                entry.evaluate_with_previous(spec, parameters, prev)
            } else {
                entry.evaluate(spec, parameters)
            };
            if let Some(buf) = &mut out {
                buf.push(next);
            } else if *prev != next {
                let mut buf = Vec::with_capacity(len);
                buf.extend(previous.as_slice().iter().take(slot).cloned());
                buf.push(next);
                out = Some(buf);
            }
        }
        out.map_or_else(|| previous.clone(), EvaluatedProperties::from_values)
    }
}

/// Concrete storage for evaluated paint or layout properties for one frame.
#[derive(Clone, Debug)]
pub struct EvaluatedProperties {
    values: Arc<[EvalProp]>,
}

impl Default for EvaluatedProperties {
    fn default() -> Self {
        Self { values: Arc::from([]) }
    }
}

impl PartialEq for EvaluatedProperties {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.values, &other.values) || self.values.as_ref() == other.values.as_ref()
    }
}

impl mln_wire::Wire for EvaluatedProperties {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        mln_wire::write_varint(w, self.values.len() as u64);
        for v in self.values.iter() {
            v.write(w);
        }
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        let values = Vec::<EvalProp>::read(r)?;
        Some(Self { values: Arc::from(values) })
    }
}

impl EvaluatedProperties {
    /// Constructs default-evaluated constant properties for `schema`.
    #[must_use]
    pub fn defaults(schema: &PropertySetSchema) -> Self {
        let values = schema
            .properties()
            .iter()
            .map(|spec| {
                if spec.kind == ValueKind::ColorRamp {
                    EvalProp::ColorRamp(None)
                } else if spec.is_map() {
                    EvalProp::Map(VecMap::new())
                } else if spec.flags.contains(PropertyFlags::UNEVALUATED) {
                    EvalProp::Constant(Scalar::Bool(false))
                } else {
                    EvalProp::Constant(spec.default.to_scalar())
                }
            })
            .collect();
        Self { values }
    }

    /// Whether these are evaluated values of `schema`'s properties (for
    /// values read from `mln_wire`).
    #[must_use]
    pub fn matches_schema(&self, schema: &PropertySetSchema) -> bool {
        self.values.len() == schema.len()
            && self.values.iter().zip(schema.properties()).all(|(value, spec)| value.matches_spec(spec))
    }

    #[must_use]
    pub fn from_values(values: impl Into<Arc<[EvalProp]>>) -> Self {
        Self { values: values.into() }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[EvalProp] {
        &self.values
    }

    #[inline]
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&EvalProp> {
        self.values.get(slot)
    }

    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, slot: usize) -> Option<&mut EvalProp> {
        Arc::make_mut(&mut self.values).get_mut(slot)
    }

    /// Returns the evaluated property at `slot`, or a dummy constant if out of
    /// bounds (never panics).
    #[inline]
    #[must_use]
    pub fn slot(&self, slot: usize) -> &EvalProp {
        self.values.get(slot).unwrap_or(&DEFAULT_EVAL)
    }

    /// Combined dependencies of all per-feature values.
    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.values.iter().fold(Dependency::NONE, |acc, v| acc | v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        for v in self.values.iter() {
            v.collect_global_state_refs(refs);
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        for v in self.values.iter() {
            v.collect_host_function_refs(refs);
        }
    }

    /// Bit `i` is set when the `i`-th data-driven property in `schema`, a
    /// paint schema, is constant for every feature.
    #[must_use]
    pub fn constants_mask(&self, schema: &PropertySetSchema) -> u64 {
        let mut mask = 0u64;
        let mut bit = 0u32;
        for (spec, value) in schema.properties().iter().zip(self.values.iter()) {
            if spec.is_data_driven() {
                // A paint schema has at most 64, so that each has its bit.
                if value.is_constant() {
                    mask |= 1u64.checked_shl(bit).unwrap_or(0);
                }
                bit += 1;
            }
        }
        mask
    }

    /// Whether `self` and `other` agree on constant vs. per-feature evaluation
    /// for every data-driven property, including per-key constancy inside maps.
    #[must_use]
    pub fn has_same_constants(&self, schema: &PropertySetSchema, other: &Self) -> bool {
        if self.constants_mask(schema) != other.constants_mask(schema) || self.values.len() != other.values.len() {
            return false;
        }
        for (spec, (a, b)) in schema.properties().iter().zip(self.values.iter().zip(other.values.iter())) {
            if spec.is_map() && !a.non_constant_keys_eq(b) {
                return false;
            }
        }
        true
    }

    /// Whether any data-driven property currently interpolates per-feature values.
    #[must_use]
    pub fn has_feature_transition(&self, schema: &PropertySetSchema) -> bool {
        schema
            .properties()
            .iter()
            .zip(self.values.iter())
            .any(|(spec, value)| spec.is_data_driven() && value.has_feature_transition())
    }

    /// Whether `self` and `other`, evaluated from the same layer style,
    /// produce the same tile layout.
    #[must_use]
    pub fn same_for_layout(&self, schema: &PropertySetSchema, other: &Self) -> bool {
        if self.values.len() != other.values.len() {
            return false;
        }
        schema.properties().iter().zip(self.values.iter().zip(other.values.iter())).all(|(spec, (a, b))| {
            if !spec.is_data_driven() {
                return true;
            }
            if spec.flags.contains(PropertyFlags::CROSS_FADED) {
                a.same_for_pattern_layout(b)
            } else {
                a.same_for_layout(b)
            }
        })
    }
}

#[cfg(test)]
#[path = "set_test.rs"]
mod tests;
