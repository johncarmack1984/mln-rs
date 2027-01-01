//! Non-generic style property expression wrapper ([`StyleExpr`]).

use std::sync::Arc;

use mln_wire::shared;

use crate::collections::VecSet;
use crate::expression::value::from_expression_values;
use crate::expression::{
    CubicBezierInterpolator, Dependency, EvaluationContext, ExponentialInterpolator, Expr, GlobalStateMap,
    Interpolator, ValueConverter, ZoomCurve, collect_global_state_refs, collect_host_function_refs,
    find_zoom_curve_checked,
};
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::scalar::{EnumSpec, Scalar, ScalarType, ValueKind};
use crate::property::schema::PropertySpec;
use crate::range::Range;
use crate::wire::SharedExpression;

fn collect_global_state_refs_shared(expression: &Expr) -> Option<Arc<VecSet<String>>> {
    if !expression.has(Dependency::GLOBAL_STATE) {
        return None;
    }
    let mut refs = VecSet::new();
    collect_global_state_refs(expression, &mut refs);
    Some(Arc::new(refs))
}

fn collect_host_function_refs_shared(expression: &Expr) -> Option<Arc<VecSet<String>>> {
    if !expression.has(Dependency::HOST) {
        return None;
    }
    let mut refs = VecSet::new();
    collect_host_function_refs(expression, &mut refs);
    Some(Arc::new(refs))
}

/// Cached easing for the expression's top-level zoom curve, avoiding an AST
/// walk in [`PropertyExpressionInner::interpolation_factor`]. `CubicBezier` is
/// behind an `Arc` so [`PropertyExpressionInner`] stays compact for the common
/// exponential and non-zoom cases.
#[derive(Clone, Debug)]
enum ZoomInterpolator {
    None,
    Step,
    Exponential(ExponentialInterpolator),
    CubicBezier(Arc<CubicBezierInterpolator>),
}

/// Shared, non-generic style property expression handle.
pub type StyleExpr = Arc<PropertyExpressionInner>;

/// Non-generic payload of a style property expression: the shared [`Expr`],
/// its expected [`ValueKind`], precomputed constness/zoom-curve metadata,
/// captured global state, and optional legacy function default.
#[derive(Clone, Debug)]
pub struct PropertyExpressionInner {
    expression: Arc<Expr>,
    kind: ValueKind,
    captured_global_state: Option<Arc<GlobalStateMap>>,
    global_state_refs: Option<Arc<VecSet<String>>>,
    host_function_refs: Option<Arc<VecSet<String>>>,
    zoom_interpolator: ZoomInterpolator,
    /// A legacy function's `default`, for values its expression can't convert.
    default_value: Option<Scalar>,
    /// Whether the style accepts experimental values from this expression.
    pub(crate) experimental_style: bool,
    use_integer_zoom: bool,
    global_state_pinned: bool,
    is_zoom_constant: bool,
    is_feature_constant: bool,
    is_runtime_constant: bool,
}

impl PropertyExpressionInner {
    #[must_use]
    pub fn new(expression: Arc<Expr>, kind: ValueKind) -> Self {
        let global_state_refs = collect_global_state_refs_shared(expression.as_ref());
        let host_function_refs = collect_host_function_refs_shared(expression.as_ref());
        let is_zoom_constant = !expression.has(Dependency::ZOOM);
        let is_feature_constant = !expression.has(Dependency::FEATURE);
        let is_runtime_constant = !expression.has(
            Dependency::IMAGE | Dependency::GLOBAL_STATE | Dependency::CAMERA | Dependency::HOST | Dependency::TILE,
        );
        let zoom_interpolator = if is_zoom_constant {
            ZoomInterpolator::None
        } else {
            match find_zoom_curve_checked(expression.as_ref()) {
                None => ZoomInterpolator::None,
                Some(ZoomCurve::Step(_)) => ZoomInterpolator::Step,
                Some(ZoomCurve::Interpolate(curve)) => match curve.interpolator() {
                    Interpolator::Exponential(i) => ZoomInterpolator::Exponential(i),
                    Interpolator::CubicBezier(i) => ZoomInterpolator::CubicBezier(Arc::new(i)),
                },
            }
        };
        Self {
            expression,
            kind,
            captured_global_state: None,
            global_state_refs,
            host_function_refs,
            zoom_interpolator,
            default_value: None,
            experimental_style: false,
            use_integer_zoom: false,
            global_state_pinned: false,
            is_zoom_constant,
            is_feature_constant,
            is_runtime_constant,
        }
    }

    #[must_use]
    pub fn from_expr(expression: Expr, kind: ValueKind) -> StyleExpr {
        Arc::new(Self::new(Arc::new(expression), kind))
    }

    #[must_use]
    pub fn with_default(mut self, default_value: Option<Scalar>) -> Self {
        self.default_value = default_value;
        self
    }

    #[must_use]
    pub fn with_experimental(mut self, experimental: bool) -> Self {
        self.experimental_style = experimental;
        self
    }

    #[inline]
    #[must_use]
    pub const fn kind(&self) -> ValueKind {
        self.kind
    }

    #[inline]
    #[must_use]
    pub const fn is_zoom_constant(&self) -> bool {
        self.is_zoom_constant
    }

    #[inline]
    #[must_use]
    pub const fn is_feature_constant(&self) -> bool {
        self.is_feature_constant
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_runtime_constant(&self) -> bool {
        self.is_runtime_constant
    }

    #[inline]
    #[must_use]
    pub const fn experimental_style(&self) -> bool {
        self.experimental_style
    }

    #[inline]
    #[must_use]
    pub fn default_value(&self) -> Option<&Scalar> {
        self.default_value.as_ref()
    }

    #[must_use]
    pub fn interpolation_factor(&self, input_levels: Range<f64>, input_value: f64) -> f32 {
        match &self.zoom_interpolator {
            ZoomInterpolator::Exponential(i) => i.interpolation_factor(input_levels, input_value) as f32,
            ZoomInterpolator::CubicBezier(i) => i.interpolation_factor(input_levels, input_value) as f32,
            ZoomInterpolator::Step => 0.0,
            ZoomInterpolator::None => {
                debug_assert!(false);
                0.0
            }
        }
    }

    #[must_use]
    pub fn covering_stops(&self, lower: f64, upper: f64) -> Range<f64> {
        match self.zoom_curve() {
            None => {
                debug_assert!(false);
                Range::new(0.0, 0.0)
            }
            Some(ZoomCurve::Interpolate(z)) => z.covering_stops(lower, upper),
            Some(ZoomCurve::Step(z)) => z.covering_stops(lower, upper),
        }
    }

    /// The zooms of the stops of the expression's zoom curve, in order. Empty
    /// if it has no zoom curve.
    #[must_use]
    pub fn zoom_stops(&self) -> Vec<f64> {
        match self.zoom_curve() {
            None => Vec::new(),
            Some(ZoomCurve::Interpolate(curve)) => curve.stop_inputs().collect(),
            Some(ZoomCurve::Step(curve)) => curve.stop_inputs().collect(),
        }
    }

    #[inline]
    #[must_use]
    pub fn expression(&self) -> &Expr {
        self.expression.as_ref()
    }

    /// The expression, as the `Arc` that values of the property share.
    #[inline]
    #[must_use]
    pub fn shared_expression(&self) -> &Arc<Expr> {
        &self.expression
    }

    #[inline]
    #[must_use]
    pub const fn use_integer_zoom(&self) -> bool {
        self.use_integer_zoom
    }

    /// Captures a snapshot of the style's global state so later per-feature
    /// evaluations resolve `global-state` without explicit plumbing. Only
    /// retained when the expression depends on `GLOBAL_STATE` and isn't pinned.
    pub fn capture_global_state(&mut self, global_state: Option<Arc<GlobalStateMap>>) {
        if self.expression.has(Dependency::GLOBAL_STATE) && !self.global_state_pinned {
            self.captured_global_state = global_state;
        }
    }

    /// Pins `global_state` so transitions keep evaluating with the prior state.
    pub(crate) fn pin_global_state(&mut self, global_state: Arc<GlobalStateMap>) {
        if self.global_state_pinned {
            return;
        }
        self.captured_global_state = Some(global_state);
        self.global_state_pinned = true;
    }

    #[must_use]
    pub fn captured_global_state(&self) -> Option<&Arc<GlobalStateMap>> {
        self.captured_global_state.as_ref()
    }

    /// None if the expression does not reference the global state.
    #[must_use]
    pub fn global_state_refs(&self) -> Option<&VecSet<String>> {
        self.global_state_refs.as_deref()
    }

    /// None if the expression does not call any host-dependent function.
    #[must_use]
    pub fn host_function_refs(&self) -> Option<&VecSet<String>> {
        self.host_function_refs.as_deref()
    }

    #[inline]
    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.expression.dependencies()
    }

    #[must_use]
    pub(crate) fn zoom_curve(&self) -> Option<ZoomCurve<'_>> {
        find_zoom_curve_checked(self.expression.as_ref())
    }

    /// Calls `evaluate` with `context`, or with a copy of it that reads the
    /// captured global state where that applies.
    #[inline]
    fn in_effective_context<R>(
        &self,
        context: &EvaluationContext<'_>,
        evaluate: impl FnOnce(&EvaluationContext<'_>) -> R,
    ) -> R {
        match &self.captured_global_state {
            Some(captured) if self.global_state_pinned || context.global_state.is_none() => {
                evaluate(&context.with_global_state(Some(captured)))
            }
            _ => evaluate(context),
        }
    }

    /// Whether `self` and `other` share the same expression and evaluation
    /// state, so a tile laid out with one matches the other.
    #[must_use]
    pub fn same_for_layout(&self, other: &Self) -> bool {
        let same_global = match (&self.captured_global_state, &other.captured_global_state) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        Arc::ptr_eq(&self.expression, &other.expression)
            && self.kind == other.kind
            && same_global
            && self.use_integer_zoom == other.use_integer_zoom
            && self.global_state_pinned == other.global_state_pinned
            && self.experimental_style == other.experimental_style
            && self.default_value == other.default_value
    }

    /// Prepares a handle for per-feature evaluation. Returns `Arc::clone(self)`
    /// with zero allocations when `use_integer_zoom` and captured global state
    /// are unchanged.
    #[must_use]
    pub(crate) fn prepare_per_feature(
        self: &Arc<Self>,
        parameters: &PropertyEvaluationParameters,
        integer_zoom: bool,
    ) -> StyleExpr {
        let capture_gs = self.expression.has(Dependency::GLOBAL_STATE) && !self.global_state_pinned;
        let same_gs = if capture_gs {
            match (&self.captured_global_state, &parameters.global_state) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
        } else {
            true
        };
        if self.use_integer_zoom == integer_zoom && same_gs {
            return Arc::clone(self);
        }
        let mut cloned = (**self).clone();
        cloned.use_integer_zoom = integer_zoom;
        if capture_gs {
            cloned.captured_global_state = parameters.global_state.clone();
        }
        Arc::new(cloned)
    }

    /// Evaluates the expression at `context` into a `T`, falling back to its
    /// legacy function default if it has one. `None` where neither gives a
    /// value that the style accepts.
    #[inline]
    #[must_use]
    pub fn try_evaluate<T: ScalarType>(&self, context: &EvaluationContext<'_>) -> Option<T> {
        let accepted = |value: &T| self.experimental_style || value.experimental_fallback().is_none();
        self.in_effective_context(context, |context| T::evaluate(&self.expression, context))
            .filter(accepted)
            .or_else(|| self.default_value.as_ref().and_then(T::from_scalar).filter(accepted))
    }

    /// Evaluates the expression at `context` into the index of a variant of
    /// `variants`, falling back to its legacy function default if it has one.
    #[must_use]
    pub fn try_evaluate_enum(&self, variants: &EnumSpec, context: &EvaluationContext<'_>) -> Option<u16> {
        self.in_effective_context(context, |cx| variants.evaluate(&self.expression, cx))
            .or_else(|| self.default_value.as_ref()?.as_enum_index())
    }

    /// Like [`try_evaluate`](Self::try_evaluate), into a [`Scalar`] according
    /// to `spec`.
    #[must_use]
    pub(crate) fn try_evaluate_scalar(&self, spec: &PropertySpec, context: &EvaluationContext<'_>) -> Option<Scalar> {
        self.in_effective_context(context, |context| {
            Scalar::evaluate_expr(spec, &self.expression, context, self.experimental_style)
        })
        .or_else(|| {
            let accepted = |default: &&Scalar| {
                self.experimental_style
                    || default.as_enum_index().is_none_or(|index| !spec.is_experimental_variant(index))
            };
            self.default_value.as_ref().filter(accepted).cloned()
        })
    }

    /// Evaluates the expression at `context` into a [`Scalar`], falling back
    /// to `final_default` when evaluation fails or produces no valid value.
    #[must_use]
    pub(crate) fn evaluate_scalar(
        &self,
        spec: &PropertySpec,
        context: &EvaluationContext<'_>,
        final_default: Scalar,
    ) -> Scalar {
        self.try_evaluate_scalar(spec, context).unwrap_or(final_default)
    }

    /// Whether this is an expression of `spec`'s property (used when reading
    /// from `mln_wire`).
    #[must_use]
    pub(crate) fn matches_spec(&self, spec: &PropertySpec) -> bool {
        self.kind == spec.kind && self.default_value.as_ref().is_none_or(|default| default.matches_spec(spec))
    }

    /// Static possible outputs converted to `T` (for `text-font` stacks and
    /// resource URL enumeration).
    #[must_use]
    pub fn possible_outputs<T: ValueConverter>(&self) -> Vec<Option<T>> {
        from_expression_values::<T>(&self.expression.possible_outputs())
    }
}

impl PartialEq for PropertyExpressionInner {
    fn eq(&self, other: &Self) -> bool {
        let same_global_state = match (&self.captured_global_state, &other.captured_global_state) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        self.kind == other.kind
            && self.experimental_style == other.experimental_style
            && self.use_integer_zoom == other.use_integer_zoom
            && self.global_state_pinned == other.global_state_pinned
            && same_global_state
            && self.default_value == other.default_value
            && (Arc::ptr_eq(&self.expression, &other.expression) || self.expression == other.expression)
    }
}

impl mln_wire::Wire for PropertyExpressionInner {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        shared::write::<SharedExpression>(&self.expression, w);
        self.kind.write(w);
        self.captured_global_state.write(w);
        self.default_value.write(w);
        w.push(
            u8::from(self.use_integer_zoom)
                | u8::from(self.global_state_pinned) << 1
                | u8::from(self.experimental_style) << 2,
        );
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        let expression = shared::read::<SharedExpression>(r)?;
        let kind = ValueKind::read(r)?;
        let mut inner = Self::new(expression, kind);
        inner.captured_global_state = mln_wire::Wire::read(r)?;
        inner.default_value = mln_wire::Wire::read(r)?;
        let flags = r.byte()?;
        if flags > 0b111 {
            return r.fail("invalid property expression flags");
        }
        inner.use_integer_zoom = flags & 1 != 0;
        inner.global_state_pinned = flags & 2 != 0;
        inner.experimental_style = flags & 4 != 0;
        Some(inner)
    }
}

#[cfg(test)]
#[path = "expression_test.rs"]
mod tests;
