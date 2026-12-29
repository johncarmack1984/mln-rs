//! A property's value for a frame: what is left of it once the zoom, the
//! global state and the time are known.

use crate::collections::VecSet;
use crate::expression::{Dependency, EvaluationContext, ValueConverter};
use crate::interpolate::Interpolate;
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::expression::{PropertyExpression, PropertyExpressionBase};
use crate::property::value::PropertyValue;

/// A value that fades from one image or dash array to the next while the
/// zoom crosses an integer.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct Faded<T> {
    pub from: T,
    pub to: T,
}

/// How a property's value evaluates for a frame, with a default for an
/// undefined value or an expression that gives no value: one of
/// [`Evaluated::plain`], [`Evaluated::integer_zoom`],
/// [`Evaluated::cross_faded`] and [`Evaluated::cross_faded_per_feature`].
///
/// A function rather than an enum, so that only the value types that cross-fade
/// compile the cross-fade code.
pub type Evaluation<T> = fn(&PropertyValue<T>, &PropertyEvaluationParameters, T) -> Evaluated<T>;

/// A property's value for a frame.
#[derive(Debug)]
pub enum Evaluated<T> {
    /// The same for every feature.
    Constant(T),
    /// The same for every feature, fading between two values.
    CrossFaded(Faded<T>),
    /// Different for each feature: the expression evaluates for each, with
    /// `default` where it gives no value.
    PerFeature { expression: PropertyExpression<T>, default: T },
    /// A per-feature transition whose endpoints are evaluated in each tile.
    Transition(Box<Transition<T>>),
}

/// A transition between two values of a property, at least one of which
/// differs by feature: the share of the way from `from` to `to`, eased.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub struct Transition<T> {
    pub from: Evaluated<T>,
    pub to: Evaluated<T>,
    pub progress: f32,
    /// Camera zoom at which feature expressions contribute to this frame.
    pub zoom: f64,
}

// Written out with `#[inline(never)]` so property sets don't duplicate the
// match across every field.
impl<T: Clone> Clone for Evaluated<T> {
    #[inline(never)]
    fn clone(&self) -> Self {
        match self {
            Evaluated::Transition(t) => Evaluated::Transition(t.clone()),
            Evaluated::Constant(v) => Evaluated::Constant(v.clone()),
            Evaluated::CrossFaded(f) => Evaluated::CrossFaded(f.clone()),
            Evaluated::PerFeature { expression, default } => {
                Evaluated::PerFeature { expression: expression.clone(), default: default.clone() }
            }
        }
    }
}

impl<T: PartialEq> PartialEq for Evaluated<T> {
    #[inline(never)]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Evaluated::Transition(a), Evaluated::Transition(b)) => a == b,
            (Evaluated::Constant(a), Evaluated::Constant(b)) => a == b,
            (Evaluated::CrossFaded(a), Evaluated::CrossFaded(b)) => a == b,
            (
                Evaluated::PerFeature { expression: ea, default: da },
                Evaluated::PerFeature { expression: eb, default: db },
            ) => ea == eb && da == db,
            _ => false,
        }
    }
}

impl<T: mln_wire::Wire> mln_wire::Wire for Evaluated<T> {
    #[inline(never)]
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        match self {
            Evaluated::Transition(t) => {
                mln_wire::write_tag(w, 3);
                t.write(w);
            }
            Evaluated::Constant(v) => {
                mln_wire::write_tag(w, 0);
                v.write(w);
            }
            Evaluated::CrossFaded(f) => {
                mln_wire::write_tag(w, 1);
                f.from.write(w);
                f.to.write(w);
            }
            Evaluated::PerFeature { expression, default } => {
                mln_wire::write_tag(w, 2);
                expression.write(w);
                default.write(w);
            }
        }
    }

    #[inline(never)]
    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        match r.tag()? {
            3 => Some(Evaluated::Transition(Box::new(Transition::read(r)?))),
            0 => Some(Evaluated::Constant(T::read(r)?)),
            1 => Some(Evaluated::CrossFaded(Faded { from: T::read(r)?, to: T::read(r)? })),
            2 => Some(Evaluated::PerFeature { expression: PropertyExpression::read(r)?, default: T::read(r)? }),
            _ => {
                let _ = r.fail_tag::<u8>();
                None
            }
        }
    }
}

#[inline(never)]
fn needs_per_feature(base: &PropertyExpressionBase, parameters: &PropertyEvaluationParameters) -> bool {
    let deps = base.dependencies();
    let needs_tile = deps.intersects(Dependency::TILE) && parameters.canonical.is_none();
    deps.intersects(Dependency::FEATURE | Dependency::IMAGE | Dependency::ELEVATION) || needs_tile
}

#[inline(never)]
fn uniform_context(parameters: &PropertyEvaluationParameters, integer_zoom: bool) -> EvaluationContext<'_> {
    let z = if integer_zoom { parameters.z.floor() } else { parameters.z };
    EvaluationContext::new(z)
        .with_global_state(parameters.global_state.as_deref())
        .with_camera(parameters.camera)
        .with_canonical_tile_id(parameters.canonical.as_ref())
}

impl<T: Default> Default for Evaluated<T> {
    fn default() -> Self {
        Evaluated::Constant(T::default())
    }
}

impl<T: Clone + Default + ValueConverter> Evaluated<T> {
    /// To one value for every feature, or for a data-driven property, to an
    /// expression for each feature when the value reads the feature or the
    /// elevation, which differs across each feature's extrusion.
    pub fn plain(value: &PropertyValue<T>, parameters: &PropertyEvaluationParameters, default: T) -> Self {
        Self::uniform_or_per_feature(value, parameters, default, false)
    }

    /// As [`Evaluated::plain`], at the integer zoom below.
    pub fn integer_zoom(value: &PropertyValue<T>, parameters: &PropertyEvaluationParameters, default: T) -> Self {
        Self::uniform_or_per_feature(value, parameters, default, true)
    }

    #[inline(never)]
    fn uniform_or_per_feature(
        value: &PropertyValue<T>,
        parameters: &PropertyEvaluationParameters,
        default: T,
        integer_zoom: bool,
    ) -> Self {
        let expression = match value {
            PropertyValue::Undefined => return Evaluated::Constant(default),
            PropertyValue::Constant(constant) => return Evaluated::Constant(constant.clone()),
            PropertyValue::Expression(expression) => expression,
        };
        if needs_per_feature(expression, parameters) {
            return Self::per_feature(expression, parameters, integer_zoom, default);
        }
        let context = uniform_context(parameters, integer_zoom);
        Evaluated::Constant(expression.evaluate(&context, default))
    }

    /// To the values at two zooms to fade between: `line-dasharray` and
    /// `background-pattern`.
    #[inline(never)]
    pub fn cross_faded(value: &PropertyValue<T>, parameters: &PropertyEvaluationParameters, default: T) -> Self {
        let expression = match value {
            PropertyValue::Undefined => return Self::cross_fade(parameters, default.clone(), default.clone(), default),
            PropertyValue::Constant(constant) => {
                return Self::cross_fade(parameters, constant.clone(), constant.clone(), constant.clone());
            }
            PropertyValue::Expression(expression) => expression,
        };
        let global_state = parameters.global_state.as_deref();
        let camera = parameters.camera;
        let canonical = parameters.canonical.as_ref();
        let at = |z: f64| {
            expression.evaluate(
                &EvaluationContext::new(z)
                    .with_global_state(global_state)
                    .with_camera(camera)
                    .with_canonical_tile_id(canonical),
                T::default(),
            )
        };
        let z = parameters.z;
        Self::cross_fade(parameters, at(z - 1.0), at(z), at(z + 1.0))
    }

    /// As [`Evaluated::cross_faded`], or to an expression for each feature when
    /// the value reads the feature or the images: the patterns.
    #[inline(never)]
    pub fn cross_faded_per_feature(
        value: &PropertyValue<T>,
        parameters: &PropertyEvaluationParameters,
        default: T,
    ) -> Self {
        let value = match value {
            PropertyValue::Undefined => default,
            PropertyValue::Constant(constant) => constant.clone(),
            PropertyValue::Expression(expression) => {
                if !expression.is_feature_constant() || !expression.is_runtime_constant() {
                    return Self::per_feature(expression, parameters, false, default);
                }
                expression.evaluate(
                    &EvaluationContext::new(parameters.z.floor())
                        .with_camera(parameters.camera)
                        .with_canonical_tile_id(parameters.canonical.as_ref()),
                    T::default(),
                )
            }
        };
        Self::cross_fade(parameters, value.clone(), value.clone(), value)
    }

    /// As [`Evaluated::cross_faded`], or to an expression for each feature
    /// when the value reads the feature: `line-dasharray`.
    pub fn cross_faded_or_per_feature(
        value: &PropertyValue<T>,
        parameters: &PropertyEvaluationParameters,
        default: T,
    ) -> Self {
        if let PropertyValue::Expression(expression) = value
            && (!expression.is_feature_constant()
                || (expression.dependencies().intersects(Dependency::TILE) && parameters.canonical.is_none()))
        {
            return Self::per_feature(expression, parameters, false, default);
        }
        Self::cross_faded(value, parameters, default)
    }

    /// Fades to `mid` from `min` when zooming in, or from `max` when zooming
    /// out.
    fn cross_fade(parameters: &PropertyEvaluationParameters, min: T, mid: T, max: T) -> Self {
        let from = if parameters.z > parameters.zoom_history.last_integer_zoom { min } else { max };
        Evaluated::CrossFaded(Faded { from, to: mid })
    }

    fn per_feature(
        expression: &PropertyExpression<T>,
        parameters: &PropertyEvaluationParameters,
        integer_zoom: bool,
        default: T,
    ) -> Self {
        Evaluated::PerFeature { expression: expression.prepare_per_feature(parameters, integer_zoom), default }
    }
}

impl<T> Evaluated<T> {
    #[inline]
    #[must_use]
    pub fn is_constant(&self) -> bool {
        !matches!(self, Evaluated::PerFeature { .. } | Evaluated::Transition(_))
    }

    /// Whether `self` and `other` lay out a tile identically when their style
    /// layer is unchanged, ignoring the value of a constant or cross-faded
    /// property.
    #[must_use]
    pub fn same_for_layout(&self, other: &Self) -> bool
    where
        T: PartialEq,
    {
        match (self, other) {
            (Evaluated::Constant(_), Evaluated::Constant(_)) | (Evaluated::CrossFaded(_), Evaluated::CrossFaded(_)) => {
                true
            }
            (
                Evaluated::PerFeature { expression: a, default: da },
                Evaluated::PerFeature { expression: b, default: db },
            ) => a.same_for_layout(b) && da == db,
            _ => false,
        }
    }

    /// Like [`same_for_layout`](Self::same_for_layout), but also requires
    /// constant and cross-faded values to match (for pattern properties whose
    /// constant names tile layout resolves into the atlas).
    #[must_use]
    pub fn same_for_pattern_layout(&self, other: &Self) -> bool
    where
        T: PartialEq,
    {
        match (self, other) {
            (Evaluated::Constant(a), Evaluated::Constant(b)) => a == b,
            (Evaluated::CrossFaded(a), Evaluated::CrossFaded(b)) => a == b,
            (
                Evaluated::PerFeature { expression: a, default: da },
                Evaluated::PerFeature { expression: b, default: db },
            ) => a.same_for_layout(b) && da == db,
            _ => false,
        }
    }

    /// The value, or of a transition, the value it goes to: for what can't
    /// mix each feature's values, such as plugin layers' draws.
    #[must_use]
    pub fn settled(self) -> Self {
        match self {
            Evaluated::Transition(transition) => transition.to,
            value => value,
        }
    }

    /// The share of the way a transition between values that differ by
    /// feature has come; `None` for any other value.
    #[inline]
    #[must_use]
    pub fn transition_progress(&self) -> Option<f32> {
        match self {
            Evaluated::Transition(transition) => Some(transition.progress),
            _ => None,
        }
    }

    /// The value for every feature: the constant, the faded-to value, or for
    /// a value that differs by feature, the default. A transition's is the
    /// value it comes from, which the draws of buckets laid out before it
    /// began show until their tiles are laid out again.
    #[inline]
    #[must_use]
    pub fn uniform(&self) -> &T {
        match self {
            Evaluated::Constant(value) => value,
            Evaluated::CrossFaded(faded) => &faded.to,
            Evaluated::PerFeature { default, .. } => default,
            Evaluated::Transition(transition) => transition.from.uniform_transition(),
        }
    }

    #[cold]
    #[inline(never)]
    fn uniform_transition(&self) -> &T {
        let mut current = self;
        loop {
            match current {
                Evaluated::Constant(value) => return value,
                Evaluated::CrossFaded(faded) => return &faded.to,
                Evaluated::PerFeature { default, .. } => return default,
                Evaluated::Transition(transition) => current = &transition.from,
            }
        }
    }

    /// The value, if it is the same for every feature and doesn't fade.
    #[inline]
    #[must_use]
    pub fn constant(&self) -> Option<T>
    where
        T: Clone,
    {
        match self {
            Evaluated::Constant(value) => Some(value.clone()),
            Evaluated::CrossFaded(_) | Evaluated::PerFeature { .. } | Evaluated::Transition(_) => None,
        }
    }

    /// The value if it is the same for every feature and doesn't fade, or
    /// `default`.
    #[inline]
    #[must_use]
    pub fn constant_or(&self, default: &T) -> T
    where
        T: Clone,
    {
        self.constant().unwrap_or_else(|| default.clone())
    }

    /// The values to fade between for every feature: the same value twice
    /// for a constant, or for a value that differs by feature, the default
    /// twice.
    #[inline]
    #[must_use]
    pub fn faded(&self) -> Faded<&T> {
        match self {
            Evaluated::Constant(value) | Evaluated::PerFeature { default: value, .. } => {
                Faded { from: value, to: value }
            }
            Evaluated::CrossFaded(faded) => Faded { from: &faded.from, to: &faded.to },
            Evaluated::Transition(transition) => transition.to.faded_transition(),
        }
    }

    #[cold]
    #[inline(never)]
    fn faded_transition(&self) -> Faded<&T> {
        let mut current = self;
        loop {
            match current {
                Evaluated::Constant(value) | Evaluated::PerFeature { default: value, .. } => {
                    return Faded { from: value, to: value };
                }
                Evaluated::CrossFaded(faded) => return Faded { from: &faded.from, to: &faded.to },
                Evaluated::Transition(transition) => current = &transition.to,
            }
        }
    }

    /// Collect the keys of both endpoints, including interrupted transitions.
    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        if let Self::Transition(t) = self {
            t.from.collect_global_state_refs(refs);
            t.to.collect_global_state_refs(refs);
        } else if let Some(keys) = self.global_state_refs() {
            refs.extend(keys.iter().cloned());
        }
    }

    /// Collect host dependencies for every endpoint still contributing.
    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        if let Self::Transition(t) = self {
            t.from.collect_host_function_refs(refs);
            t.to.collect_host_function_refs(refs);
        } else if let Some(names) = self.host_function_refs() {
            refs.extend(names.iter().cloned());
        }
    }

    /// The expression of a value that differs by feature; of a transition,
    /// the expression it goes to.
    #[must_use]
    pub fn expression(&self) -> Option<&PropertyExpression<T>> {
        match self {
            Evaluated::PerFeature { expression, .. } => Some(expression),
            Evaluated::Constant(_) | Evaluated::CrossFaded(_) => None,
            Evaluated::Transition(transition) => transition.to.expression(),
        }
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        match self {
            Evaluated::Transition(transition) => transition.from.dependencies() | transition.to.dependencies(),
            _ => self.expression().map_or(Dependency::NONE, |expression| expression.dependencies()),
        }
    }

    #[must_use]
    pub fn global_state_refs(&self) -> Option<&VecSet<String>> {
        let expression = self.expression()?;
        expression.global_state_refs()
    }

    #[must_use]
    pub fn host_function_refs(&self) -> Option<&VecSet<String>> {
        let expression = self.expression()?;
        expression.host_function_refs()
    }
}

impl<T: Clone + ValueConverter + Interpolate> Evaluated<T> {
    /// Evaluate a transition endpoint at its own zoom precision.
    pub fn evaluate_endpoint(&self, context: &EvaluationContext<'_>) -> T {
        if self.expression().is_some_and(|expr| expr.use_integer_zoom()) {
            self.evaluate(&EvaluationContext { zoom: context.zoom.map(f64::floor), ..*context })
        } else {
            self.evaluate(context)
        }
    }

    /// The value for the feature in `context` as the draws show it: of a
    /// transition, the way from its first end's to its second's that it has
    /// come.
    #[must_use]
    pub fn evaluate_shown(&self, context: &EvaluationContext<'_>) -> T {
        match self {
            Evaluated::Transition(transition) => transition
                .from
                .evaluate_shown(context)
                .interpolate(&transition.to.evaluate_shown(context), f64::from(transition.progress)),
            value => value.evaluate_endpoint(context),
        }
    }
}

impl<T: Clone + ValueConverter> Evaluated<T> {
    /// The value for the feature in `context`.
    #[must_use]
    pub fn evaluate(&self, context: &EvaluationContext<'_>) -> T {
        match self {
            Evaluated::Constant(value) => value.clone(),
            Evaluated::CrossFaded(faded) => faded.to.clone(),
            Evaluated::PerFeature { expression, default } => expression.evaluate(context, default.clone()),
            // What reads one value takes the value the transition goes to;
            // a query reads the one the draws show (`evaluate_shown`).
            Evaluated::Transition(transition) => transition.to.evaluate(context),
        }
    }

    /// The values to fade between for the feature in `context`: for an
    /// expression that reads the zoom, its values at the integer zooms
    /// around the context's.
    #[must_use]
    pub fn evaluate_faded(&self, context: &EvaluationContext<'_>) -> Faded<T> {
        match self {
            Evaluated::Constant(value) => Faded { from: value.clone(), to: value.clone() },
            Evaluated::CrossFaded(faded) => faded.clone(),
            Evaluated::PerFeature { expression, default } => {
                if expression.is_zoom_constant() {
                    let value = expression.evaluate(context, default.clone());
                    Faded { from: value.clone(), to: value }
                } else {
                    let zoom = context.zoom.unwrap_or_default().floor();
                    let from =
                        expression.evaluate(&EvaluationContext { zoom: Some(zoom), ..*context }, default.clone());
                    let to =
                        expression.evaluate(&EvaluationContext { zoom: Some(zoom + 1.0), ..*context }, default.clone());
                    Faded { from, to }
                }
            }
            Evaluated::Transition(transition) => transition.to.evaluate_faded(context),
        }
    }
}

/// Interpolates two constants. Anything else, including a cross-fade, keeps
/// the value transitioned from until the transition ends.
impl<T: Clone + Interpolate> Interpolate for Evaluated<T> {
    fn interpolate(&self, to: &Self, t: f64) -> Self {
        match (self, to) {
            (Evaluated::Constant(a), Evaluated::Constant(b)) => Evaluated::Constant(a.interpolate(b, t)),
            _ => self.clone(),
        }
    }
}

impl<T: Clone + Interpolate + PartialEq> Evaluated<T> {
    /// An interrupted transition contributes its current value until it ends.
    pub(crate) fn transition_to(self, to: Self, t: f64, zoom: f64) -> Self {
        match (&self, &to) {
            (Self::Constant(_), Self::Constant(_)) => self.interpolate(&to, t),
            (Self::CrossFaded(_), _) | (_, Self::CrossFaded(_)) => self,
            _ if self == to => to,
            (Self::Transition(previous), _) if previous.to == to => self,
            _ if T::FEATURE_TRANSITION
                && !(self.dependencies() | to.dependencies()).intersects(Dependency::ELEVATION) =>
            {
                Self::Transition(Box::new(Transition { from: self, to, progress: t as f32, zoom }))
            }
            (_, Self::PerFeature { .. }) => to,
            _ => self,
        }
    }
}
