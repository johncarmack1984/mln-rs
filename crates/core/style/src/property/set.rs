//! The values a property holds on its way from the style to the screen.
//!
//! [`TransitionableValue`] is a value as the style sets it,
//! [`TransitioningValue`] is one moving from an earlier value, and
//! [`Evaluated`] is one evaluated at a zoom. A property set's struct holds
//! these through `property::stage`, and `derive(PropertySet)` writes the code
//! that moves it between them.

use std::fmt::Debug;
use std::time::Duration;

use crate::collections::VecSet;
use crate::constants::DEFAULT_STYLE_TRANSITION_EASE;
use crate::expression::{
    CubicBezierInterpolator, Dependency, global_state_refs_intersect, host_function_refs_intersect,
};
use crate::interpolate::Interpolate;
use crate::property::evaluated::{Evaluated, Evaluation};
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::table::StyleValueField;
use crate::property::transition::{GlobalStateChange, PropertyTransition, TransitionParameters};
use crate::property::value::StyleValue;
use crate::time::Instant;
use crate::unitbezier::UnitBezier;

/// A value, and the values it transitions from.
#[derive(Clone, Debug, Default)]
pub struct TransitioningValue<V> {
    value: V,
    /// Only a property in transition needs its previous value and timing.
    prior: Option<Box<Prior<V>>>,
}

#[derive(Clone, Debug)]
struct Prior<V> {
    value: TransitioningValue<V>,
    timing: Timing,
    /// Whether an evaluation has looked for something to ease and kept the
    /// transition, so that those after it don't look again.
    eases: bool,
}

#[derive(Clone, Debug)]
struct Timing {
    /// When the transition was set up; without a clock it has already ended.
    start: Option<Instant>,
    delay: Duration,
    duration: Duration,
    easing: UnitBezier,
}

/// Where a transition stands at a time.
enum Stage {
    /// Its delay hasn't passed yet.
    Delayed,
    /// It is this share of the way from the prior value, in [0, 1).
    Running(f64),
    Ended,
}

impl Timing {
    #[inline(never)]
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
        Some(Timing {
            start: now,
            delay: transition.delay.unwrap_or_default(),
            duration: transition.duration.unwrap_or_default(),
            easing,
        })
    }

    #[inline(never)]
    fn for_merged(options: &PropertyTransition, params: &TransitionParameters) -> Option<Self> {
        let transition = options.merged(&params.transition);
        Self::for_transition(&transition, params.easing, params.now)
    }

    #[inline(never)]
    fn stage(&self, now: Option<Instant>) -> Stage {
        let (Some(now), Some(start)) = (now, self.start) else {
            return Stage::Ended;
        };
        let Some(running) = now.saturating_duration_since(start).checked_sub(self.delay) else {
            return Stage::Delayed;
        };
        if running < self.duration { Stage::Running(running.div_duration_f64(self.duration)) } else { Stage::Ended }
    }

    #[inline(never)]
    fn solve(&self, t: f64) -> f64 {
        self.easing.solve(t, 1e-6)
    }
}

#[inline(never)]
fn needs_reevaluation(
    parameters: &PropertyEvaluationParameters,
    has_transition: bool,
    dependencies: Dependency,
    host_function_refs: Option<&VecSet<String>>,
    global_state_refs: Option<&VecSet<String>>,
) -> bool {
    parameters.layer_changed
        || parameters.has_crossfade
        || has_transition
        || (parameters.zoom_changed && dependencies.intersects(Dependency::ZOOM))
        || (parameters.camera_changed && dependencies.intersects(Dependency::CAMERA))
        || (parameters.host_changed
            && dependencies.intersects(Dependency::HOST)
            && host_function_refs_intersect(host_function_refs, parameters.invalidated_host_functions.as_deref()))
        || (parameters.global_state_changed
            && dependencies.intersects(Dependency::GLOBAL_STATE)
            && global_state_refs_intersect(global_state_refs, parameters.changed_global_state_keys.as_deref()))
}

impl<V: StyleValue> TransitioningValue<V> {
    #[must_use]
    pub fn new(value: V) -> Self {
        TransitioningValue { value, prior: None }
    }

    fn with_timing(value: V, prior: TransitioningValue<V>, timing: Option<Timing>) -> Self {
        let prior = timing.map(|timing| Box::new(Prior { value: prior, timing, eases: false }));
        TransitioningValue { value, prior }
    }

    /// A transition from `prior` that starts at `now`, or one that has
    /// already ended for `None`, eased by `easing` or
    /// [`DEFAULT_STYLE_TRANSITION_EASE`].
    #[cfg(test)]
    pub(crate) fn with_prior(
        value: V,
        prior: TransitioningValue<V>,
        transition: &PropertyTransition,
        easing: Option<CubicBezierInterpolator>,
        now: Option<Instant>,
    ) -> Self {
        Self::with_timing(value, prior, Timing::for_transition(transition, easing, now))
    }

    /// The value at `parameters.now`, as `evaluation` says, with `default`
    /// for an undefined value. A transition drops the value it came from
    /// once it has ended, when it ends in a data-driven value, and when it
    /// starts to run with nothing to ease.
    ///
    /// Not inlined: the property sets call these once
    /// per property, so inlining copies them into every call.
    #[inline(never)]
    pub fn evaluate(
        &mut self,
        evaluation: Evaluation<V::Type>,
        parameters: &PropertyEvaluationParameters,
        default: V::Type,
    ) -> Evaluated<V::Type>
    where
        V::Type: Interpolate + PartialEq,
    {
        let final_value = self.value.evaluate(evaluation, parameters, default.clone());
        let Some(prior) = self.prior.as_deref_mut() else {
            return final_value;
        };
        let stage = prior.timing.stage(parameters.now);
        if matches!(stage, Stage::Ended) || self.value.is_data_driven() {
            // Transitions to data-driven properties are not supported: snap
            // to the data-driven value, so that layout sees the expression
            // and populates vertex buffers from it.
            self.prior = None;
            return final_value;
        }
        let prior_value = prior.value.evaluate(evaluation, parameters, default);
        let Stage::Running(t) = stage else {
            return prior_value;
        };
        if !prior.eases {
            // Values that read nothing but the style evaluate the same for
            // as long as the transition runs. Between two of them, a
            // transition whose first step is its final value shows nothing
            // else: they are equal, or one is no value, which nothing
            // blends with.
            let fixed = !prior.value.has_transition()
                && prior.value.value.dependencies() == Dependency::NONE
                && self.value.dependencies() == Dependency::NONE;
            if fixed && prior_value.interpolate(&final_value, 0.0) == final_value {
                self.prior = None;
                return final_value;
            }
            prior.eases = true;
        }
        prior_value.interpolate(&final_value, prior.timing.solve(t))
    }

    pub fn has_transition(&self) -> bool {
        self.prior.is_some()
    }

    pub fn is_undefined(&self) -> bool {
        self.value.is_undefined()
    }

    /// Keeps every step that reads a key changed by `change` on the state from
    /// before it, so that a new transition starts from what this one shows.
    pub(crate) fn retain_prior_global_state(&mut self, change: &GlobalStateChange) {
        self.value.retain_prior_global_state(change);
        if let Some(prior) = &mut self.prior {
            prior.value.retain_prior_global_state(change);
        }
    }

    pub fn value(&self) -> &V {
        &self.value
    }

    /// Evaluates the value if it may have changed since `previous`, or
    /// copies `previous`.
    #[inline(never)]
    pub fn evaluate_with_previous(
        &mut self,
        evaluation: Evaluation<V::Type>,
        parameters: &PropertyEvaluationParameters,
        default: V::Type,
        previous: &Evaluated<V::Type>,
    ) -> Evaluated<V::Type>
    where
        V::Type: Interpolate + PartialEq,
    {
        if needs_reevaluation(
            parameters,
            self.has_transition(),
            self.value.dependencies(),
            self.value.host_function_refs(),
            self.value.global_state_refs(),
        ) {
            self.evaluate(evaluation, parameters, default)
        } else {
            previous.clone()
        }
    }
}

/// A value as the style sets it, and how it transitions.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct TransitionableValue<V> {
    pub value: V,
    pub(crate) options: PropertyTransition,
}

impl<V: StyleValue> TransitionableValue<V> {
    /// A value that transitions with the style's default transition.
    #[must_use]
    pub fn new(value: V) -> Self {
        TransitionableValue { value, options: PropertyTransition::default() }
    }

    /// Type-erased access to the value and transition options, for
    /// `derive(PropertySet)`'s [`PaintSet`](crate::layer::PaintSet) impl.
    #[doc(hidden)]
    #[inline]
    pub fn as_property_field(&self) -> (&dyn StyleValueField, &PropertyTransition) {
        (&self.value, &self.options)
    }

    /// Mutable type-erased access to the value and transition options, for
    /// `derive(PropertySet)`'s [`PaintSet`](crate::layer::PaintSet) impl.
    #[doc(hidden)]
    #[inline]
    pub fn as_property_field_mut(&mut self) -> (&mut dyn StyleValueField, &mut PropertyTransition) {
        (&mut self.value, &mut self.options)
    }

    /// The value, in transition from `prior` as `params` and the value's
    /// own options say. A value that `prior` already has, and that reads no
    /// changed global state, has nothing to transition to: it stays as
    /// `prior`, in the transition that is under way, if one is.
    #[inline(never)]
    pub fn transition(&self, params: &TransitionParameters, mut prior: TransitioningValue<V>) -> TransitioningValue<V> {
        let (state_only, reads_changed_state) = params.global_state_change.as_ref().map_or((false, false), |change| {
            prior.retain_prior_global_state(change);
            (change.state_only, self.value.transitions_on_global_state_change(Some(&change.changed_keys)))
        });
        if !reads_changed_state && (state_only || prior.value == self.value) {
            return prior;
        }
        TransitioningValue::with_timing(self.value.clone(), prior, Timing::for_merged(&self.options, params))
    }
}

/// What an overridable property's override reads: whether a formatted
/// section sets a text color.
pub trait OverridableSection {
    fn has_text_color(&self) -> bool;
}

impl OverridableSection for crate::expression::formatted::FormattedSection {
    fn has_text_color(&self) -> bool {
        self.text_color.is_some()
    }
}

impl OverridableSection for crate::expression::forms::format::FormatExpressionSection {
    fn has_text_color(&self) -> bool {
        self.text_color.is_some()
    }
}

#[cfg(test)]
#[path = "set_test.rs"]
mod tests;
