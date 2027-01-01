//! Concrete evaluated property values ([`EvalProp`]) for a single frame.

use std::sync::Arc;

use crate::collections::{VecMap, VecSet};
use crate::expression::{Dependency, EvaluationContext, Expr};
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::expression::{PropertyExpressionInner, StyleExpr};
use crate::property::scalar::{Scalar, ScalarType, ValueKind};
use crate::property::schema::{PropertyFlags, PropertySpec};
use crate::property::value::PropValue;
use crate::wire::optional_expression;

/// A value that fades from one image or dash array to the next while the zoom
/// crosses an integer.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct Faded<T> {
    pub from: T,
    pub to: T,
}

/// Non-generic cross-faded pair stored inside [`EvalProp::CrossFaded`].
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub struct FadedScalar {
    pub from: Scalar,
    pub to: Scalar,
}

/// A transition between two evaluated property values, at least one of which
/// differs by feature: the eased share of the way from `from` to `to`.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub struct EvalTransition {
    pub from: EvalProp,
    pub to: EvalProp,
    pub progress: f32,
    /// Camera zoom at which feature expressions contribute to this frame.
    pub zoom: f64,
}

/// Concrete evaluated value of a single style property for one frame.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub enum EvalProp {
    /// Same value for every feature.
    Constant(Scalar),
    /// Same value for every feature, cross-fading between two zoom stops.
    CrossFaded(Arc<FadedScalar>),
    /// Differs by feature: evaluates `expression` per feature with `default`
    /// fallback.
    PerFeature { expression: StyleExpr, default: Scalar },
    /// Per-feature transition whose endpoints are evaluated in each tile.
    Transition(Box<EvalTransition>),
    /// Keyed map property evaluated per key.
    Map(VecMap<String, EvalProp>),
    /// Color-ramp expression (or `None` when undefined).
    ColorRamp(#[wire(with = "optional_expression")] Option<Arc<Expr>>),
}

const _: () = assert!(size_of::<EvalProp>() <= 48);

impl Default for EvalProp {
    fn default() -> Self {
        Self::Constant(Scalar::Bool(false))
    }
}

impl EvalProp {
    /// Constructs a constant evaluated property from any [`ScalarType`].
    #[inline]
    #[must_use]
    pub fn constant<T: ScalarType>(value: T) -> Self {
        Self::Constant(value.into_scalar())
    }

    #[inline]
    #[must_use]
    pub fn is_constant(&self) -> bool {
        match self {
            Self::Constant(_) | Self::CrossFaded(_) | Self::ColorRamp(_) => true,
            Self::PerFeature { .. } | Self::Transition(_) => false,
            Self::Map(entries) => entries.values().all(Self::is_constant),
        }
    }

    /// Whether `self` and `other` lay out a tile identically when their style
    /// layer is unchanged, ignoring the value of a constant or cross-faded
    /// property.
    #[must_use]
    pub fn same_for_layout(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant(_) | Self::CrossFaded(_), Self::Constant(_) | Self::CrossFaded(_))
            | (Self::ColorRamp(_), Self::ColorRamp(_)) => true,
            (Self::PerFeature { expression: a, default: da }, Self::PerFeature { expression: b, default: db }) => {
                a.same_for_layout(b) && da == db
            }
            (Self::Map(a), Self::Map(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|((ka, va), (kb, vb))| ka == kb && va.same_for_layout(vb))
            }
            _ => false,
        }
    }

    /// Like [`same_for_layout`](Self::same_for_layout), but also requires
    /// constant and cross-faded values to match (for pattern properties whose
    /// constant names tile layout resolves into the atlas).
    #[must_use]
    pub fn same_for_pattern_layout(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant(a), Self::Constant(b)) => a == b,
            (Self::CrossFaded(a), Self::CrossFaded(b)) => a == b,
            (Self::Constant(a), Self::CrossFaded(b)) | (Self::CrossFaded(b), Self::Constant(a)) => {
                *a == b.from && *a == b.to
            }
            (Self::PerFeature { expression: a, default: da }, Self::PerFeature { expression: b, default: db }) => {
                a.same_for_layout(b) && da == db
            }
            _ => false,
        }
    }

    /// Whether two map properties have the exact same set of non-constant
    /// (per-feature) keys.
    #[must_use]
    pub fn non_constant_keys_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Map(a), Self::Map(b)) => {
                let ka = a.iter().filter(|(_, v)| !v.is_constant()).map(|(k, _)| k.as_str());
                let kb = b.iter().filter(|(_, v)| !v.is_constant()).map(|(k, _)| k.as_str());
                ka.eq(kb)
            }
            _ => false,
        }
    }

    /// Returns `self`, or for a transition, the value it transitions to.
    #[must_use]
    pub fn settled(self) -> Self {
        match self {
            Self::Transition(transition) => transition.to,
            value => value,
        }
    }

    /// The eased progress of a per-feature transition, or `None`.
    #[inline]
    #[must_use]
    pub fn transition_progress(&self) -> Option<f32> {
        match self {
            Self::Transition(transition) => Some(transition.progress),
            _ => None,
        }
    }

    /// Whether this property (or any entry in a map property) has an active
    /// per-feature transition.
    #[must_use]
    pub fn has_feature_transition(&self) -> bool {
        match self {
            Self::Transition(_) => true,
            Self::Map(entries) => entries.values().any(|v| v.transition_progress().is_some()),
            _ => false,
        }
    }

    /// Borrows the uniform [`Scalar`] for every feature: the constant, the
    /// faded-to value, the per-feature default, or a transition's `from`
    /// uniform value.
    #[inline]
    #[must_use]
    pub fn uniform_scalar(&self) -> Option<&Scalar> {
        match self {
            Self::Constant(s) => Some(s),
            Self::CrossFaded(f) => Some(&f.to),
            Self::PerFeature { default, .. } => Some(default),
            Self::Transition(t) => t.from.uniform_scalar(),
            Self::Map(_) | Self::ColorRamp(_) => None,
        }
    }

    /// Borrows the uniform value as `&T` without cloning or boxing.
    #[inline]
    #[must_use]
    pub fn uniform_ref<T: ScalarType>(&self) -> &T {
        self.uniform_scalar().and_then(T::borrow_scalar).unwrap_or_else(|| T::default_ref())
    }

    /// Copies a `Copy` uniform value out directly.
    #[inline]
    #[must_use]
    pub fn uniform_copy<T: ScalarType + Copy>(&self) -> T {
        self.uniform_scalar().and_then(T::from_scalar).unwrap_or_default()
    }

    /// Borrows the constant [`Scalar`] if this property is `EvalProp::Constant`.
    #[inline]
    #[must_use]
    pub fn as_constant_scalar(&self) -> Option<&Scalar> {
        match self {
            Self::Constant(s) => Some(s),
            _ => None,
        }
    }

    /// Borrows the faded scalar pair for `CrossFaded`, or the same scalar
    /// twice for `Constant` / `PerFeature`.
    #[inline]
    #[must_use]
    pub fn faded_scalars(&self) -> Option<Faded<&Scalar>> {
        match self {
            Self::Constant(s) => Some(Faded { from: s, to: s }),
            Self::PerFeature { default, .. } => Some(Faded { from: default, to: default }),
            Self::CrossFaded(f) => Some(Faded { from: &f.from, to: &f.to }),
            Self::Transition(t) => t.to.faded_scalars(),
            Self::Map(_) | Self::ColorRamp(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_map(&self) -> Option<&VecMap<String, EvalProp>> {
        match self {
            Self::Map(m) => Some(m),
            _ => None,
        }
    }

    /// The expression of a per-feature value, or of a transition's target.
    #[must_use]
    pub fn expression(&self) -> Option<&StyleExpr> {
        match self {
            Self::PerFeature { expression, .. } => Some(expression),
            Self::Transition(t) => t.to.expression(),
            Self::Constant(_) | Self::CrossFaded(_) | Self::Map(_) | Self::ColorRamp(_) => None,
        }
    }

    /// Per-feature dependencies remaining after frame evaluation.
    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        match self {
            Self::Constant(_) | Self::CrossFaded(_) | Self::ColorRamp(_) => Dependency::NONE,
            Self::PerFeature { expression, .. } => expression.dependencies(),
            Self::Transition(t) => t.from.dependencies() | t.to.dependencies(),
            Self::Map(entries) => entries.values().fold(Dependency::NONE, |acc, v| acc | v.dependencies()),
        }
    }

    /// Collects the global-state keys of all contributing per-feature
    /// endpoints, including interrupted transitions.
    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        match self {
            Self::Constant(_) | Self::CrossFaded(_) | Self::ColorRamp(_) => {}
            Self::PerFeature { expression, .. } => {
                if let Some(keys) = expression.global_state_refs() {
                    refs.extend(keys.iter().cloned());
                }
            }
            Self::Transition(t) => {
                t.from.collect_global_state_refs(refs);
                t.to.collect_global_state_refs(refs);
            }
            Self::Map(entries) => {
                for v in entries.values() {
                    v.collect_global_state_refs(refs);
                }
            }
        }
    }

    /// Collects the host-function names of all contributing per-feature
    /// endpoints, including interrupted transitions.
    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        match self {
            Self::Constant(_) | Self::CrossFaded(_) | Self::ColorRamp(_) => {}
            Self::PerFeature { expression, .. } => {
                if let Some(names) = expression.host_function_refs() {
                    refs.extend(names.iter().cloned());
                }
            }
            Self::Transition(t) => {
                t.from.collect_host_function_refs(refs);
                t.to.collect_host_function_refs(refs);
            }
            Self::Map(entries) => {
                for v in entries.values() {
                    v.collect_host_function_refs(refs);
                }
            }
        }
    }

    /// Evaluates this property into a [`Scalar`] for `context` using `spec`
    /// (for dynamic/plugin layers).
    #[must_use]
    pub fn evaluate_scalar(&self, spec: &PropertySpec, context: &EvaluationContext<'_>) -> Scalar {
        match self {
            Self::Constant(s) => s.clone(),
            Self::CrossFaded(f) => f.to.clone(),
            Self::PerFeature { expression, default } => {
                expression.try_evaluate_scalar(spec, context).unwrap_or_else(|| default.clone())
            }
            Self::Transition(t) => t.to.evaluate_scalar(spec, context),
            Self::Map(_) | Self::ColorRamp(_) => spec.default.to_scalar(),
        }
    }

    /// Whether this is an evaluated value of `spec`'s property (used when
    /// reading from `mln_wire`).
    #[must_use]
    pub(crate) fn matches_spec(&self, spec: &PropertySpec) -> bool {
        if spec.flags.contains(PropertyFlags::UNEVALUATED) {
            return *self == Self::default();
        }
        match self {
            Self::Map(entries) => spec.is_map() && entries.values().all(|value| value.matches_value(spec)),
            value => !spec.is_map() && value.matches_value(spec),
        }
    }

    /// Whether this is a value of `spec`'s property, or an entry of its map.
    fn matches_value(&self, spec: &PropertySpec) -> bool {
        match self {
            Self::Constant(value) => value.matches_spec(spec),
            Self::CrossFaded(faded) => faded.from.matches_spec(spec) && faded.to.matches_spec(spec),
            Self::PerFeature { expression, default } => expression.matches_spec(spec) && default.matches_spec(spec),
            Self::Transition(transition) => transition.from.matches_value(spec) && transition.to.matches_value(spec),
            Self::Map(_) => false,
            Self::ColorRamp(_) => spec.kind == ValueKind::ColorRamp,
        }
    }

    /// Interpolates two constants. Anything else keeps `self`.
    #[must_use]
    pub(crate) fn interpolate_constants(&self, to: &Self, t: f64) -> Self {
        match (self, to) {
            (Self::Constant(a), Self::Constant(b)) => Self::Constant(a.interpolate(b, t)),
            _ => self.clone(),
        }
    }

    /// Combines `self` (prior) and `to` (target) at eased progress `t`.
    #[must_use]
    pub(crate) fn transition_to(self, to: Self, t: f64, zoom: f64, kind: ValueKind) -> Self {
        match (&self, &to) {
            (Self::Constant(_), Self::Constant(_)) => self.interpolate_constants(&to, t),
            (Self::CrossFaded(_), _) | (_, Self::CrossFaded(_)) => self,
            _ if self == to => to,
            (Self::Transition(previous), _) if previous.to == to => self,
            _ if kind.supports_feature_transition()
                && !(self.dependencies() | to.dependencies()).intersects(Dependency::ELEVATION) =>
            {
                Self::Transition(Box::new(EvalTransition { from: self, to, progress: t as f32, zoom }))
            }
            (_, Self::PerFeature { .. }) => to,
            _ => self,
        }
    }
}

fn needs_per_feature(expr: &PropertyExpressionInner, parameters: &PropertyEvaluationParameters) -> bool {
    let deps = expr.dependencies();
    let needs_tile = deps.intersects(Dependency::TILE) && parameters.canonical.is_none();
    deps.intersects(Dependency::FEATURE | Dependency::IMAGE | Dependency::ELEVATION) || needs_tile
}

fn uniform_context(parameters: &PropertyEvaluationParameters, integer_zoom: bool) -> EvaluationContext<'_> {
    let z = if integer_zoom { parameters.z.floor() } else { parameters.z };
    EvaluationContext::new(z)
        .with_global_state(parameters.global_state.as_deref())
        .with_camera(parameters.camera)
        .with_canonical_tile_id(parameters.canonical.as_ref())
}

fn eval_per_feature(
    expression: &StyleExpr,
    parameters: &PropertyEvaluationParameters,
    integer_zoom: bool,
    default: Scalar,
) -> EvalProp {
    EvalProp::PerFeature { expression: expression.prepare_per_feature(parameters, integer_zoom), default }
}

/// Evaluates a single (non-map) [`PropValue`] according to `spec` and
/// `parameters`.
#[must_use]
pub fn evaluate_prop(spec: &PropertySpec, value: &PropValue, parameters: &PropertyEvaluationParameters) -> EvalProp {
    if spec.kind == ValueKind::ColorRamp {
        return match value {
            PropValue::ColorRamp(expr) => EvalProp::ColorRamp(Some(Arc::clone(expr))),
            _ => EvalProp::ColorRamp(None),
        };
    }
    let flags = spec.flags;
    if flags.contains(PropertyFlags::CROSS_FADED_OR_DATA_DRIVEN) {
        eval_cross_faded_or_per_feature(spec, value, parameters)
    } else if flags.contains(PropertyFlags::CROSS_FADED) && flags.contains(PropertyFlags::DATA_DRIVEN) {
        eval_cross_faded_per_feature(spec, value, parameters)
    } else if flags.contains(PropertyFlags::CROSS_FADED) {
        eval_cross_faded(spec, value, parameters)
    } else if flags.contains(PropertyFlags::INTEGER_ZOOM) {
        eval_uniform_or_per_feature(spec, value, parameters, true)
    } else {
        eval_uniform_or_per_feature(spec, value, parameters, false)
    }
}

fn eval_uniform_or_per_feature(
    spec: &PropertySpec,
    value: &PropValue,
    parameters: &PropertyEvaluationParameters,
    integer_zoom: bool,
) -> EvalProp {
    let expression = match value {
        PropValue::Constant(constant) => return EvalProp::Constant(constant.clone()),
        PropValue::Expression(expression) => expression,
        PropValue::Undefined | PropValue::Map(_) | PropValue::ColorRamp(_) => {
            return EvalProp::Constant(spec.default.to_scalar());
        }
    };
    if needs_per_feature(expression, parameters) {
        return eval_per_feature(expression, parameters, integer_zoom, spec.default.to_scalar());
    }
    let context = uniform_context(parameters, integer_zoom);
    EvalProp::Constant(expression.evaluate_scalar(spec, &context, spec.default.to_scalar()))
}

fn eval_cross_faded(spec: &PropertySpec, value: &PropValue, parameters: &PropertyEvaluationParameters) -> EvalProp {
    let expression = match value {
        PropValue::Constant(constant) => return EvalProp::Constant(constant.clone()),
        PropValue::Expression(expression) => expression,
        PropValue::Undefined | PropValue::Map(_) | PropValue::ColorRamp(_) => {
            return EvalProp::Constant(spec.default.to_scalar());
        }
    };
    let context = uniform_context(parameters, false);
    let at = |zoom| {
        let context = EvaluationContext { zoom: Some(zoom), ..context };
        expression.evaluate_scalar(spec, &context, spec.default.to_scalar())
    };
    let z = parameters.z;
    let from = at(if z > parameters.zoom_history.last_integer_zoom { z - 1.0 } else { z + 1.0 });
    let to = at(z);
    if from == to { EvalProp::Constant(to) } else { EvalProp::CrossFaded(Arc::new(FadedScalar { from, to })) }
}

fn eval_cross_faded_per_feature(
    spec: &PropertySpec,
    value: &PropValue,
    parameters: &PropertyEvaluationParameters,
) -> EvalProp {
    EvalProp::Constant(match value {
        PropValue::Constant(constant) => constant.clone(),
        PropValue::Expression(expression) => {
            if !expression.is_feature_constant() || !expression.is_runtime_constant() {
                return eval_per_feature(expression, parameters, false, spec.default.to_scalar());
            }
            let context = EvaluationContext::new(parameters.z.floor())
                .with_camera(parameters.camera)
                .with_canonical_tile_id(parameters.canonical.as_ref());
            expression.evaluate_scalar(spec, &context, spec.default.to_scalar())
        }
        PropValue::Undefined | PropValue::Map(_) | PropValue::ColorRamp(_) => spec.default.to_scalar(),
    })
}

fn eval_cross_faded_or_per_feature(
    spec: &PropertySpec,
    value: &PropValue,
    parameters: &PropertyEvaluationParameters,
) -> EvalProp {
    if let PropValue::Expression(expression) = value
        && (!expression.is_feature_constant()
            || (expression.dependencies().intersects(Dependency::TILE) && parameters.canonical.is_none()))
    {
        return eval_per_feature(expression, parameters, false, spec.default.to_scalar());
    }
    eval_cross_faded(spec, value, parameters)
}
