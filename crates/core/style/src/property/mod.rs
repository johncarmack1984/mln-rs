//! The style property system.
//!
//! All built-in layers, light, sky, and runtime-defined dynamic plugin layers
//! share one concrete, non-generic property representation:
//! - [`scalar`]: [`Scalar`], [`ValueKind`], [`EnumSpec`], [`ConstDefault`], [`ScalarType`].
//! - [`schema`]: [`PropertyFlags`], [`PropertySpec`], [`PropertySetSchema`], [`LayerSchema`], [`StyleProperty`].
//! - [`expression`]: [`StyleExpr`], [`PropertyExpressionInner`].
//! - [`value`]: [`PropValue`], [`TransitionableProp`].
//! - [`evaluated`]: [`EvalProp`], [`Faded`], [`FadedScalar`], [`EvalTransition`].
//! - [`set`]: [`TransitioningProp`], [`LayoutValues`], [`PaintValues`], [`TransitioningProperties`], [`EvaluatedProperties`].
//! - [`view`]: zero-cost `Copy` typed views ([`DataDriven`], [`CrossFaded`], [`ColorRampRef`], [`PropMapView`], [`EnumVecView`]).
//! - [`convert`] and [`function`]: style JSON and legacy function parsing.
//! - [`evaluation`] and [`transition`]: frame evaluation and transition parameters.

pub mod convert;
pub mod evaluated;
pub mod evaluation;
pub mod expression;
pub mod function;
pub mod scalar;
pub mod schema;
pub mod set;
pub mod transition;
pub mod value;
pub mod view;

pub use evaluated::{EvalProp, EvalTransition, Faded, FadedScalar};
pub use expression::{PropertyExpressionInner, StyleExpr};
pub use scalar::{ConstDefault, EnumSpec, Scalar, ScalarType, StyleEnum, ValueKind};
pub use schema::{
    Kind, LayerSchema, PropertyFlags, PropertySetSchema, PropertySpec, SchemaError, SetPropertyError, StyleProperty,
};
pub use set::{EvaluatedProperties, LayoutValues, PaintValues, TransitioningProp, TransitioningProperties};
pub use value::{PropValue, TransitionableProp};
pub use view::{ColorRampRef, CrossFaded, DataDriven, EnumVecView, PropMapView};
