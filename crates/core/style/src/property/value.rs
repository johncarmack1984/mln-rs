//! Concrete unevaluated style property values ([`PropValue`]) and
//! paint-property transition pairings ([`TransitionableProp`]).

use std::sync::Arc;

use crate::collections::{VecMap, VecSet};
use crate::conversion::to_value::make_transition_style_property;
use crate::expression::{
    Dependency, Expr, collect_global_state_refs, collect_host_function_refs, global_state_refs_intersect,
};
use crate::feature::{Value, ValueObject};
use crate::layer::dynamic::UrlOrigin;
use crate::property::expression::{PropertyExpressionInner, StyleExpr};
use crate::property::scalar::{EnumSpec, Scalar, ScalarType, ValueKind};
use crate::property::schema::{Kind, PropertySpec, StyleProperty};
use crate::property::transition::{GlobalStateChange, PropertyTransition};
use crate::property::view::ColorRampRef;
use crate::wire::shared_expression;

/// A style property's unevaluated value: undefined (uses schema default), a
/// constant [`Scalar`], an expression ([`StyleExpr`]), a keyed map, or a
/// color-ramp expression.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub enum PropValue {
    #[default]
    Undefined,
    Constant(Scalar),
    Expression(StyleExpr),
    Map(Box<VecMap<String, PropValue>>),
    ColorRamp(#[wire(with = "shared_expression")] Arc<Expr>),
}

const _: () = assert!(size_of::<PropValue>() <= 40);

impl PropValue {
    /// Constructs a constant property value from any [`ScalarType`].
    #[inline]
    #[must_use]
    pub fn constant<T: ScalarType>(value: T) -> Self {
        Self::Constant(value.into_scalar())
    }

    #[inline]
    #[must_use]
    pub const fn is_undefined(&self) -> bool {
        matches!(self, Self::Undefined)
    }

    #[inline]
    #[must_use]
    pub const fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }

    #[inline]
    #[must_use]
    pub const fn is_expression(&self) -> bool {
        matches!(self, Self::Expression(_))
    }

    #[inline]
    #[must_use]
    pub fn as_scalar(&self) -> Option<&Scalar> {
        match self {
            Self::Constant(s) => Some(s),
            _ => None,
        }
    }

    /// Borrows a typed constant value directly without cloning.
    #[inline]
    #[must_use]
    pub fn as_constant<T: ScalarType>(&self) -> Option<&T> {
        self.as_scalar().and_then(T::borrow_scalar)
    }

    #[inline]
    #[must_use]
    pub fn as_expression(&self) -> Option<&StyleExpr> {
        match self {
            Self::Expression(e) => Some(e),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_map(&self) -> Option<&VecMap<String, PropValue>> {
        match self {
            Self::Map(m) => Some(m),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_color_ramp(&self) -> ColorRampRef<'_> {
        ColorRampRef::from_prop(self)
    }

    /// Whether the value may differ by feature, or across a feature's
    /// extrusion by elevation: tile buckets lay out its values.
    #[must_use]
    pub fn is_data_driven(&self) -> bool {
        match self {
            Self::Undefined | Self::Constant(_) | Self::ColorRamp(_) => false,
            Self::Expression(expr) => {
                !expr.is_feature_constant() || expr.dependencies().intersects(Dependency::ELEVATION | Dependency::TILE)
            }
            Self::Map(map) => map.values().any(Self::is_data_driven),
        }
    }

    /// Whether the values differ and either may differ by feature. For maps,
    /// edits to constant entries do not count so they don't trigger relayout.
    #[must_use]
    pub fn has_data_driven_difference(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Map(a), Self::Map(b)) => {
                let da = a.iter().filter(|(_, v)| v.is_data_driven());
                let db = b.iter().filter(|(_, v)| v.is_data_driven());
                !da.eq(db)
            }
            (Self::Map(a), Self::Undefined) | (Self::Undefined, Self::Map(a)) => a.values().any(Self::is_data_driven),
            _ => (self.is_data_driven() || other.is_data_driven()) && self != other,
        }
    }

    /// Whether both values are constants and differ.
    #[must_use]
    pub fn constant_differs(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant(a), Self::Constant(b)) => a != b,
            _ => false,
        }
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        match self {
            Self::Undefined | Self::Constant(_) => Dependency::NONE,
            Self::Expression(expr) => expr.dependencies(),
            Self::ColorRamp(expr) => expr.dependencies(),
            Self::Map(map) => map.values().fold(Dependency::NONE, |acc, v| acc | v.dependencies()),
        }
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        match self {
            Self::Undefined | Self::Constant(_) => {}
            Self::Expression(expr) => {
                if let Some(keys) = expr.global_state_refs() {
                    refs.extend(keys.iter().cloned());
                }
            }
            Self::ColorRamp(expr) => {
                if expr.has(Dependency::GLOBAL_STATE) {
                    collect_global_state_refs(expr.as_ref(), refs);
                }
            }
            Self::Map(map) => {
                for v in map.values() {
                    v.collect_global_state_refs(refs);
                }
            }
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        match self {
            Self::Undefined | Self::Constant(_) => {}
            Self::Expression(expr) => {
                if let Some(names) = expr.host_function_refs() {
                    refs.extend(names.iter().cloned());
                }
            }
            Self::ColorRamp(expr) => {
                if expr.has(Dependency::HOST) {
                    collect_host_function_refs(expr.as_ref(), refs);
                }
            }
            Self::Map(map) => {
                for v in map.values() {
                    v.collect_host_function_refs(refs);
                }
            }
        }
    }

    /// Serializes this value as a [`StyleProperty`] using `enum_spec` for
    /// enum variant names.
    #[must_use]
    pub fn style_property(&self, enum_spec: Option<&EnumSpec>) -> StyleProperty {
        match self {
            Self::Undefined => StyleProperty::default(),
            Self::Constant(scalar) => StyleProperty::new(scalar.to_feature_value(enum_spec), Kind::Constant),
            Self::Expression(expr) => StyleProperty::new(expr.expression().serialize(), Kind::Expression),
            Self::ColorRamp(expr) => StyleProperty::new(expr.serialize(), Kind::Expression),
            Self::Map(map) => {
                let mut obj = ValueObject::new();
                let mut has_expression = false;
                for (key, value) in map.iter() {
                    let prop = value.style_property(enum_spec);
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
        }
    }

    /// Where a string resource property's evaluated URL can come from.
    #[must_use]
    pub fn url_origin(&self) -> UrlOrigin {
        let Self::Expression(expression) = self else {
            return UrlOrigin::Style;
        };
        if expression.is_feature_constant() {
            return UrlOrigin::Style;
        }
        if expression.possible_outputs::<String>().iter().any(Option::is_none) {
            UrlOrigin::TileData
        } else {
            UrlOrigin::Style
        }
    }

    /// Validates that this value matches `spec`'s expected shape and kind
    /// (used when reading from `mln_wire`).
    #[must_use]
    pub(crate) fn matches_spec(&self, spec: &PropertySpec) -> bool {
        match self {
            Self::Undefined => true,
            Self::Map(map) => spec.is_map() && map.values().all(|value| value.matches_value(spec)),
            value => !spec.is_map() && value.matches_value(spec),
        }
    }

    /// Whether this is a value of `spec`'s property, or an entry of its map.
    fn matches_value(&self, spec: &PropertySpec) -> bool {
        match self {
            Self::Undefined => true,
            Self::Constant(value) => value.matches_spec(spec),
            Self::Expression(expression) => expression.matches_spec(spec),
            Self::Map(_) => false,
            Self::ColorRamp(_) => spec.kind == ValueKind::ColorRamp,
        }
    }

    /// Whether a change of the keys in `changed_keys` transitions this value
    /// rather than snapping it. Images never interpolate so they never
    /// transition on global state changes.
    pub(crate) fn transitions_on_global_state_change(
        &self,
        spec: &PropertySpec,
        changed_keys: Option<&VecSet<String>>,
    ) -> bool {
        match self {
            Self::Expression(expr) if spec.kind != ValueKind::Image => {
                expr_transitions_on_global_state_change(expr, changed_keys)
            }
            _ => false,
        }
    }

    /// Pins the prior global state on this value if it transitions on `change`.
    pub(crate) fn retain_prior_global_state(&mut self, spec: &PropertySpec, change: &GlobalStateChange) {
        if spec.kind != ValueKind::Image
            && let Self::Expression(expr) = self
            && expr_transitions_on_global_state_change(expr, Some(&change.changed_keys))
        {
            Arc::make_mut(expr).pin_global_state(Arc::clone(&change.prior_state));
        }
    }
}

fn expr_transitions_on_global_state_change(
    expr: &PropertyExpressionInner,
    changed_keys: Option<&VecSet<String>>,
) -> bool {
    let deps = expr.dependencies();
    expr.is_feature_constant()
        && !deps.intersects(Dependency::ELEVATION | Dependency::TILE)
        && deps.intersects(Dependency::GLOBAL_STATE)
        && global_state_refs_intersect(expr.global_state_refs(), changed_keys)
}

/// One paint property's value as set in the style, paired with its optional
/// per-property transition timing (`<name>-transition`).
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct TransitionableProp {
    pub value: PropValue,
    pub transition: PropertyTransition,
}

impl TransitionableProp {
    #[must_use]
    pub const fn new(value: PropValue) -> Self {
        Self { value, transition: PropertyTransition { duration: None, delay: None } }
    }

    #[must_use]
    pub fn style_property(&self, enum_spec: Option<&EnumSpec>, transition: bool) -> StyleProperty {
        if transition { make_transition_style_property(&self.transition) } else { self.value.style_property(enum_spec) }
    }
}
