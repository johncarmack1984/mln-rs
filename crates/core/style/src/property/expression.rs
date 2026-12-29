use std::sync::Arc;

use mln_wire::shared;

use crate::collections::VecSet;
use crate::expression::value::from_expression_values;
use crate::expression::{
    CubicBezierInterpolator, Dependency, EvaluationContext, ExponentialInterpolator, Expr, GlobalStateMap,
    Interpolator, Value, ValueConverter, ZoomCurve, collect_global_state_refs, collect_host_function_refs,
    find_zoom_curve_checked,
};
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
/// walk in [`PropertyExpressionBase::interpolation_factor`]. `CubicBezier` is
/// behind an `Arc` so `PropertyExpressionBase` stays compact for the common
/// exponential and non-zoom cases.
#[derive(Clone, Debug)]
enum ZoomInterpolator {
    None,
    Step,
    Exponential(ExponentialInterpolator),
    CubicBezier(Arc<CubicBezierInterpolator>),
}

/// A shared expression plus its precomputed constness flags and zoom
/// interpolator. Stop queries still find the zoom curve in `expression` on
/// demand, since a [`ZoomCurve`] borrows from it.
#[derive(Clone, Debug)]
pub struct PropertyExpressionBase {
    expression: Arc<Expr>,
    captured_global_state: Option<Arc<GlobalStateMap>>,
    global_state_refs: Option<Arc<VecSet<String>>>,
    host_function_refs: Option<Arc<VecSet<String>>>,
    zoom_interpolator: ZoomInterpolator,
    /// Whether the style accepts experimental values from this expression.
    pub(crate) experimental_style: bool,
    use_integer_zoom: bool,
    global_state_pinned: bool,
    is_zoom_constant: bool,
    is_feature_constant: bool,
    is_runtime_constant: bool,
}

impl PropertyExpressionBase {
    pub(crate) fn new(expression: Arc<Expr>) -> Self {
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
        PropertyExpressionBase {
            expression,
            captured_global_state: None,
            global_state_refs,
            host_function_refs,
            zoom_interpolator,
            experimental_style: false,
            use_integer_zoom: false,
            global_state_pinned: false,
            is_zoom_constant,
            is_feature_constant,
            is_runtime_constant,
        }
    }

    #[must_use]
    pub fn is_zoom_constant(&self) -> bool {
        self.is_zoom_constant
    }

    #[must_use]
    pub fn is_feature_constant(&self) -> bool {
        self.is_feature_constant
    }

    #[must_use]
    pub(crate) fn is_runtime_constant(&self) -> bool {
        self.is_runtime_constant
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

    /// The zooms of the stops of the expression's zoom curve, in order:
    /// between them, it moves only one way from one stop's value to the
    /// next's. Empty if it has no zoom curve.
    #[must_use]
    pub fn zoom_stops(&self) -> Vec<f64> {
        match self.zoom_curve() {
            None => Vec::new(),
            Some(ZoomCurve::Interpolate(curve)) => curve.stop_inputs().collect(),
            Some(ZoomCurve::Step(curve)) => curve.stop_inputs().collect(),
        }
    }

    #[must_use]
    pub fn expression(&self) -> &Expr {
        self.expression.as_ref()
    }

    /// The expression, as the `Arc` that values of the property share.
    #[must_use]
    pub fn shared_expression(&self) -> &Arc<Expr> {
        &self.expression
    }

    #[must_use]
    pub fn use_integer_zoom(&self) -> bool {
        self.use_integer_zoom
    }

    pub(crate) fn set_use_integer_zoom(&mut self, value: bool) {
        self.use_integer_zoom = value;
    }

    /// Capture a snapshot of the style's global state so that later
    /// evaluations (e.g. per-feature evaluation during tile layout or in
    /// paint property binders) can resolve `global-state` expressions without
    /// explicit plumbing. Only retained if the expression actually depends on
    /// it.
    pub fn capture_global_state(&mut self, global_state: Option<Arc<GlobalStateMap>>) {
        if self.expression.has(Dependency::GLOBAL_STATE) && !self.global_state_pinned {
            self.captured_global_state = global_state;
        }
    }

    /// Evaluate `global-state` with this snapshot even when the evaluation
    /// context carries a state of its own, so a value shown before a global
    /// state change keeps its look while it transitions out. The first pin
    /// wins: a value already showing an older state keeps showing it.
    pub(crate) fn pin_global_state(&mut self, global_state: Arc<GlobalStateMap>) {
        if self.global_state_pinned {
            return;
        }
        self.captured_global_state = Some(global_state);
        self.global_state_pinned = true;
    }

    #[must_use]
    pub(crate) fn captured_global_state(&self) -> Option<&Arc<GlobalStateMap>> {
        self.captured_global_state.as_ref()
    }

    /// None if the expression does not reference the global state.
    #[must_use]
    pub(crate) fn global_state_refs(&self) -> Option<&VecSet<String>> {
        self.global_state_refs.as_deref()
    }

    /// None if the expression does not call any host-dependent function.
    #[must_use]
    pub(crate) fn host_function_refs(&self) -> Option<&VecSet<String>> {
        self.host_function_refs.as_deref()
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.expression.dependencies()
    }

    /// The expression's zoom curve (found on demand for stop queries;
    /// [`Self::interpolation_factor`] reads the cached interpolator).
    #[must_use]
    pub(crate) fn zoom_curve(&self) -> Option<ZoomCurve<'_>> {
        find_zoom_curve_checked(self.expression.as_ref())
    }

    #[inline(never)]
    pub(crate) fn effective_context<'a>(&'a self, context: &EvaluationContext<'a>) -> EvaluationContext<'a> {
        match &self.captured_global_state {
            Some(captured) if self.global_state_pinned || context.global_state.is_none() => {
                context.with_global_state(Some(captured.as_ref()))
            }
            _ => *context,
        }
    }
}

/// Crosses as the expression (shared, see wire.rs)
/// and what was set on it; the flags and zoom interpolator are derived from
/// the expression again.
///
/// Not inlined: every `PropertyExpression<T>`, `PropertyValue<T>` and
/// `Evaluated<T>` reads and writes one, so inlined it would compile once per
/// value type.
impl mln_wire::Wire for PropertyExpressionBase {
    #[inline(never)]
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        shared::write::<SharedExpression>(&self.expression, w);
        self.captured_global_state.write(w);
        w.push(
            u8::from(self.use_integer_zoom)
                | u8::from(self.global_state_pinned) << 1
                | u8::from(self.experimental_style) << 2,
        );
    }

    #[inline(never)]
    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        let mut base = PropertyExpressionBase::new(shared::read::<SharedExpression>(r)?);
        base.captured_global_state = mln_wire::Wire::read(r)?;
        let flags = r.byte()?;
        if flags > 0b111 {
            return r.fail("invalid property expression flags");
        }
        base.use_integer_zoom = flags & 1 != 0;
        base.global_state_pinned = flags & 2 != 0;
        base.experimental_style = flags & 4 != 0;
        Some(base)
    }
}

/// Non-generic payload of [`PropertyExpression<T>`], so `Clone`, `PartialEq`,
/// `Debug`, `Wire`, and per-feature setup compile once rather than per value
/// type `T`.
#[derive(Debug)]
struct PropertyExpressionInner {
    base: PropertyExpressionBase,
    /// A legacy function's `default`, for values its expression can't
    /// convert to `T`, such as a string that names no enum value.
    default_value: Option<Value>,
}

impl PropertyExpressionInner {
    #[inline(never)]
    fn clone_inner(&self) -> Self {
        PropertyExpressionInner { base: self.base.clone(), default_value: self.default_value.clone() }
    }

    #[inline(never)]
    fn eq_expr(&self, other: &Self) -> bool {
        let same_global_state = match (&self.base.captured_global_state, &other.base.captured_global_state) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        self.base.experimental_style == other.base.experimental_style
            && self.base.use_integer_zoom == other.base.use_integer_zoom
            && self.base.global_state_pinned == other.base.global_state_pinned
            && same_global_state
            && self.default_value == other.default_value
            && (Arc::ptr_eq(&self.base.expression, &other.base.expression)
                || self.base.expression == other.base.expression)
    }

    #[inline(never)]
    fn same_for_layout(&self, other: &Self) -> bool {
        let same_global = match (&self.base.captured_global_state, &other.base.captured_global_state) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        Arc::ptr_eq(&self.base.expression, &other.base.expression)
            && same_global
            && self.base.use_integer_zoom == other.base.use_integer_zoom
            && self.base.global_state_pinned == other.base.global_state_pinned
            && self.base.experimental_style == other.base.experimental_style
            && self.default_value == other.default_value
    }

    #[inline(never)]
    fn prepare_per_feature(
        &self,
        parameters: &crate::property::evaluation::PropertyEvaluationParameters,
        integer_zoom: bool,
    ) -> Self {
        let mut cloned = self.clone_inner();
        cloned.base.set_use_integer_zoom(integer_zoom);
        cloned.base.capture_global_state(parameters.global_state.clone());
        cloned
    }
}

impl mln_wire::Wire for PropertyExpressionInner {
    #[inline(never)]
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        self.base.write(w);
        self.default_value.write(w);
    }

    #[inline(never)]
    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        let base = PropertyExpressionBase::read(r)?;
        let default_value = mln_wire::Wire::read(r)?;
        Some(PropertyExpressionInner { base, default_value })
    }
}

pub struct PropertyExpression<T> {
    inner: PropertyExpressionInner,
    output: std::marker::PhantomData<fn() -> T>,
}

impl<T> Clone for PropertyExpression<T> {
    fn clone(&self) -> Self {
        PropertyExpression { inner: self.inner.clone_inner(), output: std::marker::PhantomData }
    }
}

impl<T> std::fmt::Debug for PropertyExpression<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.inner, f)
    }
}

impl<T> mln_wire::Wire for PropertyExpression<T> {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        self.inner.write(w);
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        Some(PropertyExpression { inner: PropertyExpressionInner::read(r)?, output: std::marker::PhantomData })
    }
}

impl<T> std::ops::Deref for PropertyExpression<T> {
    type Target = PropertyExpressionBase;
    fn deref(&self) -> &PropertyExpressionBase {
        &self.inner.base
    }
}

impl<T> std::ops::DerefMut for PropertyExpression<T> {
    fn deref_mut(&mut self) -> &mut PropertyExpressionBase {
        &mut self.inner.base
    }
}

impl<T> PropertyExpression<T> {
    /// Whether `self` and `other` share the same expression and evaluation
    /// state, so a tile laid out with one matches the other.
    #[must_use]
    pub fn same_for_layout(&self, other: &Self) -> bool {
        self.inner.same_for_layout(&other.inner)
    }

    #[must_use]
    pub fn new(expression: Arc<Expr>) -> Self {
        PropertyExpression::from_parts(PropertyExpressionBase::new(expression), None)
    }

    #[must_use]
    pub fn from_expr(expression: Expr) -> Self {
        PropertyExpression::new(Arc::new(expression))
    }

    /// `base` evaluated as a `T`, with a `default_value` as in
    /// [`Self::with_default`].
    pub(crate) fn from_parts(base: PropertyExpressionBase, default_value: Option<Value>) -> Self {
        PropertyExpression { inner: PropertyExpressionInner { base, default_value }, output: std::marker::PhantomData }
    }

    /// Evaluates to `default_value` where the expression fails or its value
    /// doesn't convert to `T`, rather than to the property's default.
    #[must_use]
    pub fn with_default(mut self, default_value: Option<T>) -> Self
    where
        T: ValueConverter,
    {
        self.inner.default_value = default_value.map(|d| d.to_expression_value());
        self
    }

    pub(crate) fn prepare_per_feature(
        &self,
        parameters: &crate::property::evaluation::PropertyEvaluationParameters,
        integer_zoom: bool,
    ) -> Self {
        PropertyExpression {
            inner: self.inner.prepare_per_feature(parameters, integer_zoom),
            output: std::marker::PhantomData,
        }
    }
}

impl<T: Clone + ValueConverter> PropertyExpression<T> {
    /// Evaluates the expression at `context`, falling back to its legacy
    /// function default if it has one, or `None` when evaluation fails or
    /// produces a value that cannot convert to `T`.
    #[must_use]
    pub fn try_evaluate(&self, context: &EvaluationContext<'_>) -> Option<T> {
        let context = self.inner.base.effective_context(context);
        let allowed = |value: &T| self.experimental_style || value.experimental_fallback().is_none();
        T::evaluate(self.inner.base.expression(), &context)
            .filter(allowed)
            .or_else(|| self.inner.default_value.as_ref().and_then(T::from_expression_value).filter(allowed))
    }

    pub fn evaluate(&self, context: &EvaluationContext<'_>, final_default_value: T) -> T {
        self.try_evaluate(context).unwrap_or(final_default_value)
    }

    pub(crate) fn possible_outputs(&self) -> Vec<Option<T>> {
        from_expression_values::<T>(&self.inner.base.expression.possible_outputs())
    }
}

impl<T> PartialEq for PropertyExpression<T> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.eq_expr(&other.inner)
    }
}

#[cfg(test)]
#[path = "expression_test.rs"]
mod tests;
