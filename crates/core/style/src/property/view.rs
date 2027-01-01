//! Zero-cost `Copy` typed views over concrete [`EvalProp`] and [`PropValue`]
//! slots: [`DataDriven`], [`CrossFaded`], [`ColorRampRef`], [`PropMapView`],
//! and [`EnumVecView`].

use std::marker::PhantomData;
use std::sync::Arc;

use crate::collections::VecMap;
use crate::color::Color;
use crate::expression::value::from_expression_value;
use crate::expression::{CameraContext, Dependency, EvaluationContext, Expr, GlobalStateMap};
use crate::interpolate::Interpolate;
use crate::property::evaluated::{EvalProp, Faded};
use crate::property::expression::{PropertyExpressionInner, StyleExpr};
use crate::property::scalar::{Scalar, ScalarType, StyleEnum};
use crate::property::value::PropValue;

/// Zero-cost `Copy` typed view over a data-driven [`EvalProp`].
///
/// Hot paths check [`EvalProp::Constant`] inline without cloning or boxing,
/// and evaluate per-feature expressions directly into `T` via `ValueConverter`
/// without boxing into [`Scalar`] or eagerly cloning `default`.
pub struct DataDriven<'a, T> {
    prop: &'a EvalProp,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for DataDriven<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DataDriven<'_, T> {}

impl<T> std::fmt::Debug for DataDriven<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DataDriven").field(self.prop).finish()
    }
}

impl<'a, T> DataDriven<'a, T> {
    #[inline]
    #[must_use]
    pub const fn new(prop: &'a EvalProp) -> Self {
        Self { prop, _marker: PhantomData }
    }

    /// The underlying concrete [`EvalProp`] (for paint binders).
    #[inline]
    #[must_use]
    pub const fn raw(self) -> &'a EvalProp {
        self.prop
    }

    #[inline]
    #[must_use]
    pub fn is_constant(self) -> bool {
        self.prop.is_constant()
    }

    #[inline]
    #[must_use]
    pub fn transition_progress(self) -> Option<f32> {
        self.prop.transition_progress()
    }

    #[inline]
    #[must_use]
    pub fn expression(self) -> Option<&'a StyleExpr> {
        self.prop.expression()
    }

    #[inline]
    #[must_use]
    pub fn dependencies(self) -> Dependency {
        self.prop.dependencies()
    }

    #[inline]
    #[must_use]
    pub fn same_for_layout(self, other: Self) -> bool {
        self.prop.same_for_layout(other.prop)
    }
}

impl<'a, T: ScalarType> DataDriven<'a, T> {
    /// Borrows the constant value directly from [`EvalProp::Constant`] with
    /// zero cloning or boxing.
    #[inline]
    #[must_use]
    pub fn as_constant(self) -> Option<&'a T> {
        self.prop.as_constant_scalar().and_then(T::borrow_scalar)
    }

    /// Returns an owned clone of the constant value, if constant.
    #[inline]
    #[must_use]
    pub fn constant(self) -> Option<T> {
        self.as_constant().cloned()
    }

    /// Returns the constant value, or `default`.
    #[inline]
    #[must_use]
    pub fn constant_or(self, default: &T) -> T {
        self.as_constant().cloned().unwrap_or_else(|| default.clone())
    }

    /// Borrows the uniform value directly without cloning or boxing.
    #[inline]
    #[must_use]
    pub fn uniform(self) -> &'a T {
        self.prop.uniform_ref::<T>()
    }

    /// Evaluates the property for the feature in `context`.
    #[inline]
    #[must_use]
    pub fn evaluate(self, context: &EvaluationContext<'_>) -> T {
        match self.prop {
            EvalProp::Constant(scalar) => T::from_scalar(scalar).unwrap_or_default(),
            EvalProp::CrossFaded(faded) => T::from_scalar(&faded.to).unwrap_or_default(),
            EvalProp::PerFeature { expression, default } => evaluate_per_feature::<T>(expression, default, context),
            EvalProp::Transition(transition) => DataDriven::<T>::new(&transition.to).evaluate(context),
            EvalProp::Map(_) | EvalProp::ColorRamp(_) => T::default(),
        }
    }
}

impl<T: ScalarType + Interpolate> DataDriven<'_, T> {
    /// Evaluates a transition endpoint at its own zoom precision.
    #[inline]
    #[must_use]
    pub fn evaluate_endpoint(self, context: &EvaluationContext<'_>) -> T {
        if self.expression().is_some_and(|expr| expr.use_integer_zoom()) {
            self.evaluate(&EvaluationContext { zoom: context.zoom.map(f64::floor), ..*context })
        } else {
            self.evaluate(context)
        }
    }

    /// Evaluates the value as the draws show it, interpolating across an active
    /// per-feature transition.
    #[must_use]
    pub fn evaluate_shown(self, context: &EvaluationContext<'_>) -> T {
        match self.prop {
            EvalProp::Transition(transition) => {
                DataDriven::<T>::new(&transition.from).evaluate_shown(context).interpolate(
                    &DataDriven::<T>::new(&transition.to).evaluate_shown(context),
                    f64::from(transition.progress),
                )
            }
            _ => self.evaluate_endpoint(context),
        }
    }
}

#[inline]
fn evaluate_per_feature<T: ScalarType>(
    expression: &PropertyExpressionInner,
    default: &Scalar,
    context: &EvaluationContext<'_>,
) -> T {
    expression.try_evaluate(context).or_else(|| T::from_scalar(default)).unwrap_or_default()
}

/// Zero-cost `Copy` typed view over a cross-faded (or cross-faded data-driven)
/// [`EvalProp`].
pub struct CrossFaded<'a, T> {
    prop: &'a EvalProp,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for CrossFaded<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for CrossFaded<'_, T> {}

impl<T> std::fmt::Debug for CrossFaded<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("CrossFaded").field(self.prop).finish()
    }
}

impl<'a, T> CrossFaded<'a, T> {
    #[inline]
    #[must_use]
    pub const fn new(prop: &'a EvalProp) -> Self {
        Self { prop, _marker: PhantomData }
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> &'a EvalProp {
        self.prop
    }

    #[inline]
    #[must_use]
    pub fn is_constant(self) -> bool {
        self.prop.is_constant()
    }

    #[inline]
    #[must_use]
    pub fn expression(self) -> Option<&'a StyleExpr> {
        self.prop.expression()
    }

    #[inline]
    #[must_use]
    pub fn dependencies(self) -> Dependency {
        self.prop.dependencies()
    }
}

impl<'a, T: ScalarType> CrossFaded<'a, T> {
    #[inline]
    #[must_use]
    pub fn as_constant(self) -> Option<&'a T> {
        self.prop.as_constant_scalar().and_then(T::borrow_scalar)
    }

    #[inline]
    #[must_use]
    pub fn uniform(self) -> &'a T {
        self.prop.uniform_ref::<T>()
    }

    /// Borrows the cross-faded `(from, to)` pair with zero cloning.
    #[inline]
    #[must_use]
    pub fn faded(self) -> Faded<&'a T> {
        if let Some(Faded { from, to }) = self.prop.faded_scalars() {
            Faded {
                from: T::borrow_scalar(from).unwrap_or_else(|| T::default_ref()),
                to: T::borrow_scalar(to).unwrap_or_else(|| T::default_ref()),
            }
        } else {
            let d = T::default_ref();
            Faded { from: d, to: d }
        }
    }

    #[inline]
    #[must_use]
    pub fn evaluate(self, context: &EvaluationContext<'_>) -> T {
        DataDriven::<T>::new(self.prop).evaluate(context)
    }

    /// Evaluates the faded `(from, to)` pair for the feature in `context`.
    #[must_use]
    pub fn evaluate_faded(self, context: &EvaluationContext<'_>) -> Faded<T> {
        match self.prop {
            EvalProp::Constant(scalar) => {
                let value = T::from_scalar(scalar).unwrap_or_default();
                Faded { from: value.clone(), to: value }
            }
            EvalProp::CrossFaded(faded) => Faded {
                from: T::from_scalar(&faded.from).unwrap_or_default(),
                to: T::from_scalar(&faded.to).unwrap_or_default(),
            },
            EvalProp::PerFeature { expression, default } => {
                if expression.is_zoom_constant() {
                    let value = evaluate_per_feature::<T>(expression, default, context);
                    Faded { from: value.clone(), to: value }
                } else {
                    let zoom = context.zoom.unwrap_or_default().floor();
                    let from = evaluate_per_feature::<T>(
                        expression,
                        default,
                        &EvaluationContext { zoom: Some(zoom), ..*context },
                    );
                    let to = evaluate_per_feature::<T>(
                        expression,
                        default,
                        &EvaluationContext { zoom: Some(zoom + 1.0), ..*context },
                    );
                    Faded { from, to }
                }
            }
            EvalProp::Transition(transition) => CrossFaded::<T>::new(&transition.to).evaluate_faded(context),
            EvalProp::Map(_) | EvalProp::ColorRamp(_) => Faded { from: T::default(), to: T::default() },
        }
    }
}

/// Zero-cost `Copy` reference to a color-ramp expression (`heatmap-color`,
/// `color-relief-color`, `line-gradient`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ColorRampRef<'a> {
    expr: Option<&'a Arc<Expr>>,
}

impl<'a> ColorRampRef<'a> {
    #[inline]
    #[must_use]
    pub const fn new(expr: Option<&'a Arc<Expr>>) -> Self {
        Self { expr }
    }

    #[inline]
    #[must_use]
    pub fn from_prop(prop: &'a PropValue) -> Self {
        match prop {
            PropValue::ColorRamp(expr) => Self { expr: Some(expr) },
            _ => Self { expr: None },
        }
    }

    #[inline]
    #[must_use]
    pub fn from_eval(prop: &'a EvalProp) -> Self {
        match prop {
            EvalProp::ColorRamp(expr) => Self { expr: expr.as_ref() },
            _ => Self { expr: None },
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_undefined(self) -> bool {
        self.expr.is_none()
    }

    #[inline]
    #[must_use]
    pub fn expression(self) -> Option<&'a Expr> {
        self.expr.map(Arc::as_ref)
    }

    #[inline]
    #[must_use]
    pub const fn shared_expression(self) -> Option<&'a Arc<Expr>> {
        self.expr
    }

    #[must_use]
    pub fn dependencies(self) -> Dependency {
        self.expr.map_or(Dependency::NONE, |e| e.dependencies())
    }

    /// Evaluates the ramp color at `ramp_evaluation_parameter`, or
    /// [`Color::default`] when undefined or invalid.
    #[must_use]
    pub fn evaluate_ramp(self, ramp_evaluation_parameter: f64, global_state: Option<&GlobalStateMap>) -> Color {
        self.evaluate_ramp_with_camera(ramp_evaluation_parameter, global_state, None)
    }

    /// Like [`evaluate_ramp`](Self::evaluate_ramp), supplying optional camera
    /// state for expressions with `Dependency::CAMERA`.
    #[must_use]
    pub fn evaluate_ramp_with_camera(
        self,
        ramp_evaluation_parameter: f64,
        global_state: Option<&GlobalStateMap>,
        camera: Option<CameraContext>,
    ) -> Color {
        let Some(value) = self.expr else {
            return Color::default();
        };
        let result = value.evaluate(
            &EvaluationContext::with_color_ramp(None, None, Some(ramp_evaluation_parameter))
                .with_global_state(global_state)
                .with_camera(camera),
        );
        let Ok(result) = result else {
            return Color::default();
        };
        from_expression_value::<Color>(&result).unwrap_or_default()
    }
}

impl PartialEq for ColorRampRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self.expr, other.expr) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }
}

/// Zero-cost `Copy` typed view over an evaluated keyed map property
/// (`EvalProp::Map`).
pub struct PropMapView<'a, T> {
    prop: &'a EvalProp,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for PropMapView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for PropMapView<'_, T> {}

impl<T> std::fmt::Debug for PropMapView<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PropMapView").field(self.prop).finish()
    }
}

impl<'a, T> PropMapView<'a, T> {
    #[inline]
    #[must_use]
    pub const fn new(prop: &'a EvalProp) -> Self {
        Self { prop, _marker: PhantomData }
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> &'a EvalProp {
        self.prop
    }

    #[inline]
    fn entries(self) -> Option<&'a VecMap<String, EvalProp>> {
        self.prop.as_map()
    }

    #[inline]
    #[must_use]
    pub fn len(self) -> usize {
        self.entries().map_or(0, VecMap::len)
    }

    #[inline]
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[must_use]
    pub fn is_constant(self) -> bool {
        self.prop.is_constant()
    }

    #[inline]
    #[must_use]
    pub fn is_key_constant(self, key: &str) -> bool {
        self.entries().and_then(|m| m.get(key)).is_none_or(EvalProp::is_constant)
    }

    #[inline]
    #[must_use]
    pub fn get(self, key: &str) -> Option<DataDriven<'a, T>> {
        self.entries()?.get(key).map(DataDriven::new)
    }

    #[inline]
    #[must_use]
    pub fn get_index(self, index: usize) -> Option<(&'a str, DataDriven<'a, T>)> {
        let (k, v) = self.entries()?.get_index(index)?;
        Some((k.as_str(), DataDriven::new(v)))
    }

    pub fn iter(self) -> impl Iterator<Item = (&'a str, DataDriven<'a, T>)> + 'a {
        self.entries().into_iter().flat_map(VecMap::iter).map(|(k, v)| (k.as_str(), DataDriven::new(v)))
    }

    pub fn keys(self) -> impl Iterator<Item = &'a str> + 'a {
        self.entries().into_iter().flat_map(VecMap::keys).map(String::as_str)
    }
}

impl<T: ScalarType> PropMapView<'_, T> {
    #[inline]
    #[must_use]
    pub fn constant(self, key: &str) -> Option<T> {
        self.get(key).and_then(DataDriven::constant)
    }
}

/// Zero-cost `Copy` typed view over a constant `Vec<Enum>` stored as
/// `Scalar::EnumVec(Vec<u8>)` (used by `text-variable-anchor` and
/// `text-writing-mode`).
pub struct EnumVecView<'a, T> {
    bytes: &'a [u8],
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for EnumVecView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for EnumVecView<'_, T> {}

impl<T: StyleEnum + std::fmt::Debug> std::fmt::Debug for EnumVecView<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<'a, T: StyleEnum> EnumVecView<'a, T> {
    #[inline]
    #[must_use]
    pub fn new(prop: &'a EvalProp) -> Self {
        let bytes = prop.uniform_scalar().and_then(Scalar::as_enum_vec).unwrap_or(&[]);
        Self { bytes, _marker: PhantomData }
    }

    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.bytes.len()
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    pub fn iter(self) -> impl ExactSizeIterator<Item = T> + 'a {
        self.bytes.iter().map(|&b| T::from_u8(b).unwrap_or_default())
    }

    #[must_use]
    pub fn to_vec(self) -> Vec<T> {
        self.iter().collect()
    }
}
