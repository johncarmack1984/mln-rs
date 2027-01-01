//! Runtime-defined style layer types, properties, and values.
//!
//! Built-in and Rust extension layer types implement
//! [`StyleLayerType`](crate::layer::StyleLayerType) at compile time. A dynamic
//! layer type ([`DynamicStyleLayerType`]) implements
//! [`ErasedStyleLayerType`] directly from a validated runtime property schema
//! ([`DynamicLayerDesc`]), reusing [`PropertyValue`],
//! [`TransitionableValue`](crate::property::set::TransitionableValue),
//! [`TransitioningValue`], and [`Evaluated`] through [`DynamicValue<S>`] so
//! transitions, global state, and [`Wire`] serialization match static layer
//! types.

use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;

use mln_wire::{Reader, Wire, Writer};

use crate::collections::VecSet;
use crate::color::Color;
use crate::conversion::to_value::make_transition_style_property;
use crate::conversion::{Converter, Convertible, Error as ConversionError};
use crate::expression::{Dependency, EvaluationContext, Functions, ValueConverter};
use crate::feature::ValueObject;
use crate::geo::LatLng;
use crate::layer::{
    ErasedLayerStyle, ErasedStyleLayerType, FontStack, LayerBase, LayerTypeInfo, PropertyScope, SourceKind,
};
use crate::property::evaluated::Evaluated;
use crate::property::evaluation::PropertyEvaluationParameters;
use crate::property::map::PropertyMapValue;
use crate::property::set::TransitioningValue;
use crate::property::stage::{PossiblyEvaluated, Stage, Transitionable, Transitioning, Unevaluated};
use crate::property::table::{self, Kind, PropertyInfo, SetPropertyError, StyleProperty};
use crate::property::transition::{PropertyTransition, TransitionParameters};
use crate::property::value::{PropertyValue, StyleValue};
use crate::sort;
use crate::types::Rotation;

/// Maximum number of properties (paint + layout) in a dynamic layer type.
pub const MAX_DYNAMIC_PROPERTIES: usize = 256;

/// Maximum number of data-driven paint properties (`u64` `constants_mask`).
pub const MAX_DYNAMIC_DATA_DRIVEN_PAINT: usize = 64;

/// Matches a [`DynamicValue`] on its kind and evaluates `$body` with `$v`
/// bound to whichever variant's value it holds.
///
/// - `each_kind!(value, v => body)` passes through the body's result. `String`
///   and `Enum` hold the same type, so they share an arm.
/// - `each_kind!((a, b), (x, y) => body, _ => fallback)` matches `a` and `b`
///   (possibly at different stages) on the same kind, and evaluates `fallback`
///   when their kinds differ.
/// - `each_kind!(map value, v => body)` maps every variant to the same variant
///   of another stage.
macro_rules! each_kind {
    ($value:expr, $v:ident => $body:expr) => {
        each_kind!($value, $v => $body, map $v => $body)
    };
    ($value:expr, $v:ident => $scalar:expr, map $m:ident => $map:expr) => {
        match $value {
            DynamicValue::Float($v) => $scalar,
            DynamicValue::Bool($v) => $scalar,
            DynamicValue::Color($v) => $scalar,
            DynamicValue::Vec2($v) => $scalar,
            DynamicValue::LatLng($v) => $scalar,
            DynamicValue::Rotation($v) => $scalar,
            DynamicValue::String($v) | DynamicValue::Enum($v) => $scalar,
            DynamicValue::Map($m) => $map,
        }
    };
    (map $value:expr, $v:ident => $body:expr) => {
        each_kind!(map $value, $v => $body, map $v => $body)
    };
    (map $value:expr, $v:ident => $scalar:expr, map $m:ident => $map:expr) => {
        match $value {
            DynamicValue::Float($v) => DynamicValue::Float($scalar),
            DynamicValue::Bool($v) => DynamicValue::Bool($scalar),
            DynamicValue::Color($v) => DynamicValue::Color($scalar),
            DynamicValue::Vec2($v) => DynamicValue::Vec2($scalar),
            DynamicValue::LatLng($v) => DynamicValue::LatLng($scalar),
            DynamicValue::Rotation($v) => DynamicValue::Rotation($scalar),
            DynamicValue::String($v) => DynamicValue::String($scalar),
            DynamicValue::Enum($v) => DynamicValue::Enum($scalar),
            DynamicValue::Map($m) => DynamicValue::Map($map),
        }
    };
    (($lhs:expr, $rhs:expr), ($a:ident, $b:ident) => $body:expr, _ => $fallback:expr) => {
        each_kind!(($lhs, $rhs), ($a, $b) => $body, map ($a, $b) => $body, _ => $fallback)
    };
    (($lhs:expr, $rhs:expr), ($a:ident, $b:ident) => $scalar:expr, map ($ma:ident, $mb:ident) => $map:expr, _ => $fallback:expr) => {
        match ($lhs, $rhs) {
            (DynamicValue::Float($a), DynamicValue::Float($b)) => $scalar,
            (DynamicValue::Bool($a), DynamicValue::Bool($b)) => $scalar,
            (DynamicValue::Color($a), DynamicValue::Color($b)) => $scalar,
            (DynamicValue::Vec2($a), DynamicValue::Vec2($b)) => $scalar,
            (DynamicValue::LatLng($a), DynamicValue::LatLng($b)) => $scalar,
            (DynamicValue::Rotation($a), DynamicValue::Rotation($b)) => $scalar,
            (DynamicValue::String($a), DynamicValue::String($b)) | (DynamicValue::Enum($a), DynamicValue::Enum($b)) => {
                $scalar
            }
            (DynamicValue::Map($ma), DynamicValue::Map($mb)) => $map,
            _ => $fallback,
        }
    };
    (map ($lhs:expr, $rhs:expr), ($a:ident, $b:ident) => $body:expr, _ => $fallback:expr) => {
        match ($lhs, $rhs) {
            (DynamicValue::Float($a), DynamicValue::Float($b)) => DynamicValue::Float($body),
            (DynamicValue::Bool($a), DynamicValue::Bool($b)) => DynamicValue::Bool($body),
            (DynamicValue::Color($a), DynamicValue::Color($b)) => DynamicValue::Color($body),
            (DynamicValue::Vec2($a), DynamicValue::Vec2($b)) => DynamicValue::Vec2($body),
            (DynamicValue::LatLng($a), DynamicValue::LatLng($b)) => DynamicValue::LatLng($body),
            (DynamicValue::Rotation($a), DynamicValue::Rotation($b)) => DynamicValue::Rotation($body),
            (DynamicValue::String($a), DynamicValue::String($b)) => DynamicValue::String($body),
            (DynamicValue::Enum($a), DynamicValue::Enum($b)) => DynamicValue::Enum($body),
            (DynamicValue::Map($a), DynamicValue::Map($b)) => DynamicValue::Map($body),
            _ => $fallback,
        }
    };
}

macro_rules! each_map_kind {
    ($value:expr, $v:ident => $body:expr) => {
        match $value {
            DynamicMapValue::Float($v) => $body,
            DynamicMapValue::Bool($v) => $body,
            DynamicMapValue::Color($v) => $body,
            DynamicMapValue::Vec2($v) => $body,
            DynamicMapValue::LatLng($v) => $body,
            DynamicMapValue::Rotation($v) => $body,
            DynamicMapValue::String($v) | DynamicMapValue::Enum($v) => $body,
        }
    };
    (map $value:expr, $v:ident => $body:expr) => {
        match $value {
            DynamicMapValue::Float($v) => DynamicMapValue::Float($body),
            DynamicMapValue::Bool($v) => DynamicMapValue::Bool($body),
            DynamicMapValue::Color($v) => DynamicMapValue::Color($body),
            DynamicMapValue::Vec2($v) => DynamicMapValue::Vec2($body),
            DynamicMapValue::LatLng($v) => DynamicMapValue::LatLng($body),
            DynamicMapValue::Rotation($v) => DynamicMapValue::Rotation($body),
            DynamicMapValue::String($v) => DynamicMapValue::String($body),
            DynamicMapValue::Enum($v) => DynamicMapValue::Enum($body),
        }
    };
    (($lhs:expr, $rhs:expr), ($a:ident, $b:ident) => $body:expr, _ => $fallback:expr) => {
        match ($lhs, $rhs) {
            (DynamicMapValue::Float($a), DynamicMapValue::Float($b)) => $body,
            (DynamicMapValue::Bool($a), DynamicMapValue::Bool($b)) => $body,
            (DynamicMapValue::Color($a), DynamicMapValue::Color($b)) => $body,
            (DynamicMapValue::Vec2($a), DynamicMapValue::Vec2($b)) => $body,
            (DynamicMapValue::LatLng($a), DynamicMapValue::LatLng($b)) => $body,
            (DynamicMapValue::Rotation($a), DynamicMapValue::Rotation($b)) => $body,
            (DynamicMapValue::String($a), DynamicMapValue::String($b))
            | (DynamicMapValue::Enum($a), DynamicMapValue::Enum($b)) => $body,
            _ => $fallback,
        }
    };
    (map ($lhs:expr, $rhs:expr), ($a:ident, $b:ident) => $body:expr, _ => $fallback:expr) => {
        match ($lhs, $rhs) {
            (DynamicMapValue::Float($a), DynamicMapValue::Float($b)) => DynamicMapValue::Float($body),
            (DynamicMapValue::Bool($a), DynamicMapValue::Bool($b)) => DynamicMapValue::Bool($body),
            (DynamicMapValue::Color($a), DynamicMapValue::Color($b)) => DynamicMapValue::Color($body),
            (DynamicMapValue::Vec2($a), DynamicMapValue::Vec2($b)) => DynamicMapValue::Vec2($body),
            (DynamicMapValue::LatLng($a), DynamicMapValue::LatLng($b)) => DynamicMapValue::LatLng($body),
            (DynamicMapValue::Rotation($a), DynamicMapValue::Rotation($b)) => DynamicMapValue::Rotation($body),
            (DynamicMapValue::String($a), DynamicMapValue::String($b)) => DynamicMapValue::String($body),
            (DynamicMapValue::Enum($a), DynamicMapValue::Enum($b)) => DynamicMapValue::Enum($body),
            _ => $fallback,
        }
    };
}

/// A dynamic property's type and default value.
#[derive(Clone, Debug, PartialEq)]
pub enum DynamicDefault {
    Float(f32),
    Bool(bool),
    Color(Color),
    Vec2([f32; 2]),
    LatLng(LatLng),
    Rotation(Rotation),
    String(Cow<'static, str>),
    Enum {
        variants: Vec<Cow<'static, str>>,
        default: u32,
    },
    /// Keyed map from string names to values of a scalar [`DynamicDefault`]
    /// (default: empty map; the inner default sets the value type and per-entry
    /// fallback). Nested maps are rejected by [`DynamicStyleLayerType::new`].
    Map(Box<DynamicDefault>),
}

impl DynamicDefault {
    /// Whether values of this type interpolate between stops/transitions.
    #[must_use]
    pub fn is_interpolated(&self) -> bool {
        match self {
            DynamicDefault::Float(_) => f32::INTERPOLATED,
            DynamicDefault::Bool(_) => bool::INTERPOLATED,
            DynamicDefault::Color(_) => Color::INTERPOLATED,
            DynamicDefault::Vec2(_) => <[f32; 2]>::INTERPOLATED,
            DynamicDefault::LatLng(_) => LatLng::INTERPOLATED,
            DynamicDefault::Rotation(_) => Rotation::INTERPOLATED,
            DynamicDefault::String(_) | DynamicDefault::Enum { .. } => String::INTERPOLATED,
            DynamicDefault::Map(inner) => inner.is_interpolated(),
        }
    }

    /// Whether a paint property of this type can be bound as a vertex attribute
    /// in dynamic paint binders (`Float`, `Color`, `Vec2`, `Rotation`, `Enum`,
    /// `Bool`, or a `Map` of any of those).
    #[must_use]
    pub fn supports_paint_binder(&self) -> bool {
        match self {
            DynamicDefault::Float(_)
            | DynamicDefault::Color(_)
            | DynamicDefault::Vec2(_)
            | DynamicDefault::Rotation(_)
            | DynamicDefault::Enum { .. }
            | DynamicDefault::Bool(_) => true,
            DynamicDefault::String(_) | DynamicDefault::LatLng(_) => false,
            DynamicDefault::Map(inner) => inner.supports_paint_binder(),
        }
    }

    /// Whether a paint property of this type transitions by default.
    #[must_use]
    pub fn default_transitions(&self) -> bool {
        match self {
            DynamicDefault::Float(_)
            | DynamicDefault::Color(_)
            | DynamicDefault::Vec2(_)
            | DynamicDefault::LatLng(_)
            | DynamicDefault::Rotation(_) => true,
            DynamicDefault::Bool(_) | DynamicDefault::String(_) | DynamicDefault::Enum { .. } => false,
            DynamicDefault::Map(inner) => inner.default_transitions(),
        }
    }

    fn undefined_map<S: Stage>(&self) -> DynamicMapValue<S>
    where
        S::MapOf<f32>: Default,
        S::MapOf<bool>: Default,
        S::MapOf<Color>: Default,
        S::MapOf<[f32; 2]>: Default,
        S::MapOf<LatLng>: Default,
        S::MapOf<Rotation>: Default,
        S::MapOf<String>: Default,
    {
        match self {
            DynamicDefault::Float(_) => DynamicMapValue::Float(Default::default()),
            DynamicDefault::Bool(_) => DynamicMapValue::Bool(Default::default()),
            DynamicDefault::Color(_) => DynamicMapValue::Color(Default::default()),
            DynamicDefault::Vec2(_) => DynamicMapValue::Vec2(Default::default()),
            DynamicDefault::LatLng(_) => DynamicMapValue::LatLng(Default::default()),
            DynamicDefault::Rotation(_) => DynamicMapValue::Rotation(Default::default()),
            DynamicDefault::String(_) => DynamicMapValue::String(Default::default()),
            DynamicDefault::Enum { .. } => DynamicMapValue::Enum(Default::default()),
            DynamicDefault::Map(inner) => inner.undefined_map(),
        }
    }

    /// An undefined [`DynamicValue`] at stage `S` matching this default's type.
    fn undefined<S: Stage>(&self) -> DynamicValue<S>
    where
        S::Of<f32>: Default,
        S::Of<bool>: Default,
        S::Of<Color>: Default,
        S::Of<[f32; 2]>: Default,
        S::Of<LatLng>: Default,
        S::Of<Rotation>: Default,
        S::Of<String>: Default,
        S::MapOf<f32>: Default,
        S::MapOf<bool>: Default,
        S::MapOf<Color>: Default,
        S::MapOf<[f32; 2]>: Default,
        S::MapOf<LatLng>: Default,
        S::MapOf<Rotation>: Default,
        S::MapOf<String>: Default,
    {
        match self {
            DynamicDefault::Float(_) => DynamicValue::Float(Default::default()),
            DynamicDefault::Bool(_) => DynamicValue::Bool(Default::default()),
            DynamicDefault::Color(_) => DynamicValue::Color(Default::default()),
            DynamicDefault::Vec2(_) => DynamicValue::Vec2(Default::default()),
            DynamicDefault::LatLng(_) => DynamicValue::LatLng(Default::default()),
            DynamicDefault::Rotation(_) => DynamicValue::Rotation(Default::default()),
            DynamicDefault::String(_) => DynamicValue::String(Default::default()),
            DynamicDefault::Enum { .. } => DynamicValue::Enum(Default::default()),
            DynamicDefault::Map(inner) => DynamicValue::Map(inner.undefined_map()),
        }
    }

    /// An undefined [`DynamicPropertyValue`] matching this default's type.
    #[must_use]
    pub fn undefined_value(&self) -> DynamicPropertyValue {
        self.undefined()
    }

    /// An undefined [`DynamicTransitionable`] matching this default's type.
    #[must_use]
    pub fn undefined_transitionable(&self) -> DynamicTransitionable {
        self.undefined()
    }

    /// A default constant [`DynamicEvaluated`] matching this default's value.
    #[must_use]
    pub fn default_evaluated(&self) -> DynamicEvaluated {
        match self {
            DynamicDefault::Float(v) => DynamicEvaluated::Float(Evaluated::Constant(*v)),
            DynamicDefault::Bool(v) => DynamicEvaluated::Bool(Evaluated::Constant(*v)),
            DynamicDefault::Color(v) => DynamicEvaluated::Color(Evaluated::Constant(*v)),
            DynamicDefault::Vec2(v) => DynamicEvaluated::Vec2(Evaluated::Constant(*v)),
            DynamicDefault::LatLng(v) => DynamicEvaluated::LatLng(Evaluated::Constant(*v)),
            DynamicDefault::Rotation(v) => DynamicEvaluated::Rotation(Evaluated::Constant(*v)),
            DynamicDefault::String(v) => DynamicEvaluated::String(Evaluated::Constant(v.as_ref().to_owned())),
            DynamicDefault::Enum { variants, default } => {
                let s = variants.get(*default as usize).map_or("", AsRef::as_ref);
                DynamicEvaluated::Enum(Evaluated::Constant(s.to_owned()))
            }
            DynamicDefault::Map(inner) => DynamicEvaluated::Map(inner.undefined_map()),
        }
    }

    fn matches_map<S: Stage>(&self, value: &DynamicMapValue<S>) -> bool {
        matches!(
            (self, value),
            (DynamicDefault::Float(_), DynamicMapValue::Float(_))
                | (DynamicDefault::Bool(_), DynamicMapValue::Bool(_))
                | (DynamicDefault::Color(_), DynamicMapValue::Color(_))
                | (DynamicDefault::Vec2(_), DynamicMapValue::Vec2(_))
                | (DynamicDefault::LatLng(_), DynamicMapValue::LatLng(_))
                | (DynamicDefault::Rotation(_), DynamicMapValue::Rotation(_))
                | (DynamicDefault::String(_), DynamicMapValue::String(_))
                | (DynamicDefault::Enum { .. }, DynamicMapValue::Enum(_))
        )
    }

    fn matches<S: Stage>(&self, value: &DynamicValue<S>) -> bool {
        match (self, value) {
            (DynamicDefault::Float(_), DynamicValue::Float(_))
            | (DynamicDefault::Bool(_), DynamicValue::Bool(_))
            | (DynamicDefault::Color(_), DynamicValue::Color(_))
            | (DynamicDefault::Vec2(_), DynamicValue::Vec2(_))
            | (DynamicDefault::LatLng(_), DynamicValue::LatLng(_))
            | (DynamicDefault::Rotation(_), DynamicValue::Rotation(_))
            | (DynamicDefault::String(_), DynamicValue::String(_))
            | (DynamicDefault::Enum { .. }, DynamicValue::Enum(_)) => true,
            (DynamicDefault::Map(inner), DynamicValue::Map(map)) => inner.matches_map(map),
            _ => false,
        }
    }
}

/// Which stages of a dynamic layer read the file a resource property's URL
/// names ([`DynamicPropertyDesc::resource`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResourceUse(u32);

impl ResourceUse {
    pub const NONE: Self = Self(0);
    /// Drawing reads the file: a tile lays out without waiting for it, and
    /// its features draw once it has loaded.
    pub const DRAW: Self = Self(1 << 0);
    /// The tile's layout reads the file, so the tile waits for it, as for
    /// its glyphs and images.
    pub const LAYOUT: Self = Self(1 << 1);
    pub const ALL: Self = Self(Self::DRAW.0 | Self::LAYOUT.0);

    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !Self::ALL.0 == 0 { Some(Self(bits)) } else { None }
    }

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether drawing reads the file.
    #[must_use]
    pub const fn draws(self) -> bool {
        self.contains(Self::DRAW)
    }

    /// Whether the tile's layout reads the file.
    #[must_use]
    pub const fn lays_out(self) -> bool {
        self.contains(Self::LAYOUT)
    }
}

impl core::ops::BitOr for ResourceUse {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl core::ops::BitOrAssign for ResourceUse {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// How a dynamic layer uses the file named by a resource property.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceSpec {
    pub usage: ResourceUse,
    /// Plugin-defined format tag passed to `decode_resource` and included in
    /// the resource cache key.
    pub kind: u32,
}

/// Description of one property on a [`DynamicStyleLayerType`].
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicPropertyDesc {
    /// Style-spec property name (kebab-case).
    pub name: Cow<'static, str>,
    pub scope: PropertyScope,
    /// Whether the property accepts feature-dependent expressions.
    pub data_driven: bool,
    pub default: DynamicDefault,
    /// Shader vertex attribute name for dynamic paint binders; valid on
    /// `Paint` + `data_driven` + (`Float` | `Color` | `Vec2` | `Rotation` |
    /// `Enum` | `Bool`).
    pub attribute: Option<&'static str>,
    /// Whether any change to this paint property requires tile relayout.
    pub paint_lays_out: bool,
    /// Set when the property's value is the URL of a file the layer loads: a
    /// `String` layout property of a geometry layer whose empty value names
    /// no file.
    pub resource: Option<ResourceSpec>,
    /// Whether this paint property interpolates across style transitions.
    pub transitions: bool,
}

impl DynamicPropertyDesc {
    fn property_info(&self) -> PropertyInfo {
        // `PropertyValue::convert` reads only the flags and scope of `PropertyInfo`,
        // never `name`.
        let info = match self.scope {
            PropertyScope::Paint => PropertyInfo::paint(""),
            PropertyScope::Layout => PropertyInfo::layout(""),
        };
        let info = if self.data_driven { info.data_driven() } else { info };
        if self.default.is_interpolated() { info.interpolated() } else { info }
    }
}

/// Schema of a runtime-defined style layer type.
#[derive(Clone, Debug)]
pub struct DynamicLayerDesc {
    pub info: LayerTypeInfo,
    pub properties: Vec<DynamicPropertyDesc>,
    /// Whether tile buckets for this layer report content elevation for
    /// high-pitch tile cover and LOD horizons.
    pub reports_content_elevation: bool,
}

/// Why a [`DynamicLayerDesc`] failed validation.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DynamicLayerError {
    #[error("dynamic layer type name must not be empty")]
    EmptyLayerName,
    #[error("dynamic layer type has {0} properties, exceeding the limit of {MAX_DYNAMIC_PROPERTIES}")]
    TooManyProperties(usize),
    #[error(
        "dynamic layer type has {0} data-driven paint properties, exceeding the limit of {MAX_DYNAMIC_DATA_DRIVEN_PAINT}"
    )]
    TooManyDataDrivenPaintProperties(usize),
    #[error("dynamic property name must not be empty")]
    EmptyPropertyName,
    #[error("duplicate dynamic property name '{0}'")]
    DuplicatePropertyName(String),
    #[error("property '{0}' collides with a paint property transition name")]
    TransitionNameCollision(String),
    #[error("enum property '{0}' must declare at least one variant")]
    EmptyEnumVariants(String),
    #[error("enum property '{property}' has duplicate variant '{variant}'")]
    DuplicateEnumVariant { property: String, variant: String },
    #[error("enum property '{property}' default {default} is out of range for {count} variants")]
    InvalidEnumDefault { property: String, default: u32, count: usize },
    #[error("invalid attribute on property '{property}': {reason}")]
    InvalidAttribute { property: String, reason: &'static str },
    #[error("duplicate paint attribute name '{0}'")]
    DuplicateAttributeName(String),
    #[error("invalid resource property '{property}': {reason}")]
    InvalidResource { property: String, reason: &'static str },
    #[error("invalid layout property '{property}': {reason}")]
    InvalidLayoutProperty { property: String, reason: &'static str },
    #[error("invalid map property '{property}': {reason}")]
    InvalidMapProperty { property: String, reason: &'static str },
}

/// Validates `desc`.
pub fn validate_dynamic_layer_desc(desc: &DynamicLayerDesc) -> Result<(), DynamicLayerError> {
    if desc.info.name.is_empty() {
        return Err(DynamicLayerError::EmptyLayerName);
    }
    if desc.properties.len() > MAX_DYNAMIC_PROPERTIES {
        return Err(DynamicLayerError::TooManyProperties(desc.properties.len()));
    }

    let mut names = VecSet::<&str>::new();
    let mut paint_names = VecSet::<&str>::new();
    let mut attributes = VecSet::<&str>::new();
    let mut data_driven_paint = 0usize;

    for prop in &desc.properties {
        let prop_name: &str = &prop.name;
        if prop_name.is_empty() {
            return Err(DynamicLayerError::EmptyPropertyName);
        }
        if !names.insert(prop_name) {
            return Err(DynamicLayerError::DuplicatePropertyName(prop_name.to_owned()));
        }
        if prop.scope == PropertyScope::Paint {
            paint_names.insert(prop_name);
            if prop.data_driven {
                data_driven_paint += 1;
            }
        }
        if let DynamicDefault::Enum { variants, default } = &prop.default {
            validate_enum(prop_name, variants, *default)?;
        }
        if let DynamicDefault::Map(inner) = &prop.default {
            if matches!(inner.as_ref(), DynamicDefault::Map(_)) {
                return Err(DynamicLayerError::InvalidMapProperty {
                    property: prop_name.to_owned(),
                    reason: "nested map properties are not supported",
                });
            }
            if prop.scope != PropertyScope::Paint {
                return Err(DynamicLayerError::InvalidMapProperty {
                    property: prop_name.to_owned(),
                    reason: "map properties are only supported in paint",
                });
            }
            if prop.paint_lays_out {
                return Err(DynamicLayerError::InvalidMapProperty {
                    property: prop_name.to_owned(),
                    reason: "map properties cannot set paint_lays_out",
                });
            }
            if let DynamicDefault::Enum { variants, default } = inner.as_ref() {
                validate_enum(prop_name, variants, *default)?;
            }
        }
        if prop.scope == PropertyScope::Layout {
            if prop.transitions {
                return Err(DynamicLayerError::InvalidLayoutProperty {
                    property: prop_name.to_owned(),
                    reason: "layout properties do not support transitions",
                });
            }
            if prop.paint_lays_out {
                return Err(DynamicLayerError::InvalidLayoutProperty {
                    property: prop_name.to_owned(),
                    reason: "layout properties cannot set paint_lays_out",
                });
            }
        }
        if prop.resource.is_some() {
            validate_resource(desc, prop)?;
        }
        if let Some(attr) = prop.attribute {
            if attr.is_empty() {
                return Err(DynamicLayerError::InvalidAttribute {
                    property: prop_name.to_owned(),
                    reason: "attribute name must not be empty",
                });
            }
            if prop.scope != PropertyScope::Paint {
                return Err(DynamicLayerError::InvalidAttribute {
                    property: prop_name.to_owned(),
                    reason: "attributes are only supported on paint properties",
                });
            }
            if !prop.data_driven {
                return Err(DynamicLayerError::InvalidAttribute {
                    property: prop_name.to_owned(),
                    reason: "attributes require a data-driven paint property",
                });
            }
            if !prop.default.supports_paint_binder() {
                return Err(DynamicLayerError::InvalidAttribute {
                    property: prop_name.to_owned(),
                    reason: "attributes are not supported on String or LatLng paint properties",
                });
            }
            if !attributes.insert(attr) {
                return Err(DynamicLayerError::DuplicateAttributeName(attr.to_owned()));
            }
        }
    }

    if data_driven_paint > MAX_DYNAMIC_DATA_DRIVEN_PAINT {
        return Err(DynamicLayerError::TooManyDataDrivenPaintProperties(data_driven_paint));
    }

    // Reject any property named `<paint>-transition` where `<paint>` is also a
    // paint property of this layer type.
    for prop in &desc.properties {
        if let Some(base) = prop.name.strip_suffix("-transition")
            && paint_names.contains(base)
        {
            return Err(DynamicLayerError::TransitionNameCollision(prop.name.as_ref().to_owned()));
        }
    }

    Ok(())
}

fn validate_enum(prop_name: &str, variants: &[Cow<'static, str>], default: u32) -> Result<(), DynamicLayerError> {
    if variants.is_empty() {
        return Err(DynamicLayerError::EmptyEnumVariants(prop_name.to_owned()));
    }
    if (default as usize) >= variants.len() {
        return Err(DynamicLayerError::InvalidEnumDefault {
            property: prop_name.to_owned(),
            default,
            count: variants.len(),
        });
    }
    let mut seen_variants = VecSet::<&str>::new();
    for variant in variants {
        let variant: &str = variant;
        if !seen_variants.insert(variant) {
            return Err(DynamicLayerError::DuplicateEnumVariant {
                property: prop_name.to_owned(),
                variant: variant.to_owned(),
            });
        }
    }
    Ok(())
}

fn validate_resource(desc: &DynamicLayerDesc, prop: &DynamicPropertyDesc) -> Result<(), DynamicLayerError> {
    let Some(spec) = prop.resource else {
        return Ok(());
    };
    let paint = prop.scope == PropertyScope::Paint;
    let reason = if spec.usage.is_empty() {
        "resource properties must name at least one stage"
    } else if !matches!(prop.default, DynamicDefault::String(_)) {
        "resource properties hold a URL string"
    } else if paint && spec.usage != ResourceUse::DRAW {
        "only drawing reads a paint resource property"
    } else if paint && prop.data_driven {
        "paint resource properties name one file for the layer"
    } else if !paint && desc.info.source != SourceKind::Geometry {
        "layout resource properties need a geometry layer"
    } else if prop.attribute.is_some() || prop.paint_lays_out {
        "resource properties take no attribute and don't lay out paint"
    } else if prop.transitions {
        "resource properties do not support transitions"
    } else {
        return Ok(());
    };
    Err(DynamicLayerError::InvalidResource { property: prop.name.as_ref().to_owned(), reason })
}

#[derive(Debug)]
struct DynamicStyleLayerInner {
    info: LayerTypeInfo,
    paint_properties: Vec<DynamicPropertyDesc>,
    layout_properties: Vec<DynamicPropertyDesc>,
    /// `(scope, scope_slot)` sorted by the property's name.
    by_name: Vec<(PropertyScope, usize)>,
    reports_content_elevation: bool,
}

impl DynamicStyleLayerInner {
    fn property_name(&self, scope: PropertyScope, slot: usize) -> &str {
        match scope {
            PropertyScope::Paint => &self.paint_properties[slot].name,
            PropertyScope::Layout => &self.layout_properties[slot].name,
        }
    }
}

/// A validated, reference-counted runtime-defined style layer type.
#[derive(Clone, Debug)]
pub struct DynamicStyleLayerType(Arc<DynamicStyleLayerInner>);

impl DynamicStyleLayerType {
    /// Validates `desc` and constructs a [`DynamicStyleLayerType`].
    pub fn new(desc: DynamicLayerDesc) -> Result<Self, DynamicLayerError> {
        validate_dynamic_layer_desc(&desc)?;

        let mut paint_properties = Vec::new();
        let mut layout_properties = Vec::new();
        let mut by_name = Vec::with_capacity(desc.properties.len());

        for prop in desc.properties {
            match prop.scope {
                PropertyScope::Paint => {
                    let slot = paint_properties.len();
                    paint_properties.push(prop);
                    by_name.push((PropertyScope::Paint, slot));
                }
                PropertyScope::Layout => {
                    let slot = layout_properties.len();
                    layout_properties.push(prop);
                    by_name.push((PropertyScope::Layout, slot));
                }
            }
        }
        sort::sort_by(&mut by_name, |&(a_scope, a_slot), &(b_scope, b_slot)| {
            let name_of = |scope: PropertyScope, slot: usize| -> &str {
                match scope {
                    PropertyScope::Paint => &paint_properties[slot].name,
                    PropertyScope::Layout => &layout_properties[slot].name,
                }
            };
            name_of(a_scope, a_slot).cmp(name_of(b_scope, b_slot))
        });

        Ok(DynamicStyleLayerType(Arc::new(DynamicStyleLayerInner {
            info: desc.info,
            paint_properties,
            layout_properties,
            by_name,
            reports_content_elevation: desc.reports_content_elevation,
        })))
    }

    /// Whether `a` and `b` refer to the same registered dynamic layer type.
    #[must_use]
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    /// Whether the layout of the type's tiles reads files
    /// ([`ResourceUse::lays_out`]).
    #[must_use]
    pub fn lays_out_resources(&self) -> bool {
        self.0.layout_properties.iter().any(|prop| prop.resource.is_some_and(|spec| spec.usage.lays_out()))
    }

    #[must_use]
    pub fn info(&self) -> &LayerTypeInfo {
        &self.0.info
    }

    #[must_use]
    pub fn name(&self) -> &str {
        self.0.info.name()
    }

    /// Paint properties in 0-based declaration order.
    #[must_use]
    pub fn paint_properties(&self) -> &[DynamicPropertyDesc] {
        &self.0.paint_properties
    }

    /// Layout properties in 0-based declaration order.
    #[must_use]
    pub fn layout_properties(&self) -> &[DynamicPropertyDesc] {
        &self.0.layout_properties
    }

    #[must_use]
    pub fn paint_property(&self, slot: usize) -> Option<&DynamicPropertyDesc> {
        self.0.paint_properties.get(slot)
    }

    #[must_use]
    pub fn layout_property(&self, slot: usize) -> Option<&DynamicPropertyDesc> {
        self.0.layout_properties.get(slot)
    }

    /// Looks up a property by style-spec name, returning its scope and 0-based
    /// index within that scope.
    #[must_use]
    pub fn find_property(&self, name: &str) -> Option<(PropertyScope, usize)> {
        let idx = self.0.by_name.binary_search_by(|&(scope, slot)| self.0.property_name(scope, slot).cmp(name)).ok()?;
        Some(self.0.by_name[idx])
    }

    /// Resolves `name` to `(scope, slot, is_transition)`.
    fn resolve(&self, name: &str) -> Option<(PropertyScope, usize, bool)> {
        if let Some((scope, slot)) = self.find_property(name) {
            return Some((scope, slot, false));
        }
        let base = name.strip_suffix("-transition")?;
        let (scope, slot) = self.find_property(base)?;
        (scope == PropertyScope::Paint).then_some((scope, slot, true))
    }

    #[must_use]
    pub fn default_paint(&self) -> Vec<DynamicTransitionable> {
        self.0.paint_properties.iter().map(|prop| prop.default.undefined_transitionable()).collect()
    }

    #[must_use]
    pub fn default_layout(&self) -> Vec<DynamicPropertyValue> {
        self.0.layout_properties.iter().map(|prop| prop.default.undefined_value()).collect()
    }

    #[must_use]
    pub fn default_evaluated_paint(&self) -> DynamicEvaluatedPaint {
        DynamicEvaluatedPaint {
            values: self.0.paint_properties.iter().map(|prop| prop.default.default_evaluated()).collect(),
        }
    }
}

/// Where a plugin resource URL comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, mln_wire::Wire)]
pub enum UrlOrigin {
    /// Written in the style, so it may name a local file.
    Style,
    /// Can come from tile feature data, so it can't name a local file.
    TileData,
}

/// One dynamic keyed map property's value at stage `S`, parameterized by its
/// scalar value type.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
#[wire(
    bound = "S::MapOf<f32>: Wire, S::MapOf<bool>: Wire, S::MapOf<Color>: Wire, S::MapOf<[f32; 2]>: Wire, S::MapOf<LatLng>: Wire, S::MapOf<Rotation>: Wire, S::MapOf<String>: Wire"
)]
pub enum DynamicMapValue<S: Stage> {
    Float(S::MapOf<f32>),
    Bool(S::MapOf<bool>),
    Color(S::MapOf<Color>),
    Vec2(S::MapOf<[f32; 2]>),
    LatLng(S::MapOf<LatLng>),
    Rotation(S::MapOf<Rotation>),
    String(S::MapOf<String>),
    Enum(S::MapOf<String>),
}

/// One dynamic property's value at stage `S`.
#[derive(mln_wire::Wire)]
#[wire(
    bound = "S::Of<f32>: Wire, S::Of<bool>: Wire, S::Of<Color>: Wire, S::Of<[f32; 2]>: Wire, S::Of<LatLng>: Wire, S::Of<Rotation>: Wire, S::Of<String>: Wire, DynamicMapValue<S>: Wire"
)]
pub enum DynamicValue<S: Stage> {
    Float(S::Of<f32>),
    Bool(S::Of<bool>),
    Color(S::Of<Color>),
    Vec2(S::Of<[f32; 2]>),
    LatLng(S::Of<LatLng>),
    Rotation(S::Of<Rotation>),
    String(S::Of<String>),
    Enum(S::Of<String>),
    Map(DynamicMapValue<S>),
}

impl<S: Stage> Clone for DynamicValue<S>
where
    S::Of<f32>: Clone,
    S::Of<bool>: Clone,
    S::Of<Color>: Clone,
    S::Of<[f32; 2]>: Clone,
    S::Of<LatLng>: Clone,
    S::Of<Rotation>: Clone,
    S::Of<String>: Clone,
    DynamicMapValue<S>: Clone,
{
    fn clone(&self) -> Self {
        each_kind!(map self, v => v.clone())
    }
}

impl<S: Stage> std::fmt::Debug for DynamicValue<S>
where
    S::Of<f32>: std::fmt::Debug,
    S::Of<bool>: std::fmt::Debug,
    S::Of<Color>: std::fmt::Debug,
    S::Of<[f32; 2]>: std::fmt::Debug,
    S::Of<LatLng>: std::fmt::Debug,
    S::Of<Rotation>: std::fmt::Debug,
    S::Of<String>: std::fmt::Debug,
    DynamicMapValue<S>: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Float(v) => f.debug_tuple("Float").field(v).finish(),
            Self::Bool(v) => f.debug_tuple("Bool").field(v).finish(),
            Self::Color(v) => f.debug_tuple("Color").field(v).finish(),
            Self::Vec2(v) => f.debug_tuple("Vec2").field(v).finish(),
            Self::LatLng(v) => f.debug_tuple("LatLng").field(v).finish(),
            Self::Rotation(v) => f.debug_tuple("Rotation").field(v).finish(),
            Self::String(v) => f.debug_tuple("String").field(v).finish(),
            Self::Enum(v) => f.debug_tuple("Enum").field(v).finish(),
            Self::Map(v) => f.debug_tuple("Map").field(v).finish(),
        }
    }
}

impl<S: Stage> PartialEq for DynamicValue<S>
where
    S::Of<f32>: PartialEq,
    S::Of<bool>: PartialEq,
    S::Of<Color>: PartialEq,
    S::Of<[f32; 2]>: PartialEq,
    S::Of<LatLng>: PartialEq,
    S::Of<Rotation>: PartialEq,
    S::Of<String>: PartialEq,
    DynamicMapValue<S>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        each_kind!((self, other), (a, b) => a == b, _ => false)
    }
}

/// One dynamic property's style value (undefined, constant, or expression).
pub type DynamicPropertyValue = DynamicValue<Unevaluated>;

/// One dynamic paint property's value and transition options.
pub type DynamicTransitionable = DynamicValue<Transitionable>;

/// One dynamic paint property in transition.
pub type DynamicTransitioning = DynamicValue<Transitioning>;

/// One dynamic paint property evaluated for a frame.
pub type DynamicEvaluated = DynamicValue<PossiblyEvaluated>;

impl DynamicMapValue<Unevaluated> {
    fn convert(
        prop_name: &str,
        inner: &DynamicDefault,
        value: &Convertible<'_>,
        info: &PropertyInfo,
        functions: &Arc<Functions>,
    ) -> Result<Self, ConversionError> {
        match inner {
            DynamicDefault::Float(_) => PropertyMapValue::<f32>::convert(value, info, functions).map(Self::Float),
            DynamicDefault::Bool(_) => PropertyMapValue::<bool>::convert(value, info, functions).map(Self::Bool),
            DynamicDefault::Color(_) => PropertyMapValue::<Color>::convert(value, info, functions).map(Self::Color),
            DynamicDefault::Vec2(_) => PropertyMapValue::<[f32; 2]>::convert(value, info, functions).map(Self::Vec2),
            DynamicDefault::LatLng(_) => PropertyMapValue::<LatLng>::convert(value, info, functions).map(Self::LatLng),
            DynamicDefault::Rotation(_) => {
                PropertyMapValue::<Rotation>::convert(value, info, functions).map(Self::Rotation)
            }
            DynamicDefault::String(_) => PropertyMapValue::<String>::convert(value, info, functions).map(Self::String),
            DynamicDefault::Enum { variants, .. } => {
                let converted = PropertyMapValue::<String>::convert(value, info, functions)?;
                if let Some(entries) = converted.entries() {
                    for (key, entry) in entries {
                        if let PropertyValue::Constant(s) = entry
                            && !variants.iter().any(|v| v == s)
                        {
                            return Err(ConversionError::new(format!(
                                "invalid value '{s}' for enum map property '{prop_name}' key '{key}'"
                            )));
                        }
                    }
                }
                Ok(Self::Enum(converted))
            }
            DynamicDefault::Map(_) => Err(ConversionError::new("nested map properties are not supported")),
        }
    }

    #[must_use]
    pub fn style_property(&self) -> StyleProperty {
        each_map_kind!(self, v => v.style_property())
    }

    #[must_use]
    pub fn is_undefined(&self) -> bool {
        each_map_kind!(self, v => v.is_undefined())
    }

    #[must_use]
    pub fn is_data_driven(&self) -> bool {
        each_map_kind!(self, v => v.is_data_driven())
    }

    #[must_use]
    pub fn has_data_driven_property_difference(&self, other: &Self) -> bool {
        each_map_kind!((self, other), (a, b) => a.has_data_driven_property_difference(b), _ => true)
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        each_map_kind!(self, v => v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        each_map_kind!(self, v => v.collect_global_state_refs(refs));
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        each_map_kind!(self, v => v.collect_host_function_refs(refs));
    }
}

impl DynamicMapValue<Transitionable> {
    fn style_property(&self) -> StyleProperty {
        each_map_kind!(self, v => v.value.style_property())
    }

    fn options(&self) -> &PropertyTransition {
        each_map_kind!(self, v => &v.options)
    }

    fn set_options(&mut self, options: PropertyTransition) {
        each_map_kind!(self, v => v.options = options);
    }

    fn value_eq(&self, value: &DynamicMapValue<Unevaluated>) -> bool {
        each_map_kind!((self, value), (a, b) => a.value == *b, _ => false)
    }

    fn set_value(&mut self, value: DynamicMapValue<Unevaluated>) {
        each_map_kind!((self, value), (a, b) => a.value = b, _ => {});
    }

    fn has_data_driven_property_difference(&self, other: &Self) -> bool {
        each_map_kind!((self, other), (a, b) => a.value.has_data_driven_property_difference(&b.value), _ => true)
    }

    fn value_differs(&self, other: &Self) -> bool {
        each_map_kind!((self, other), (a, b) => a.value != b.value, _ => true)
    }

    fn dependencies(&self) -> Dependency {
        each_map_kind!(self, v => v.value.dependencies())
    }

    fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        each_map_kind!(self, v => v.value.collect_global_state_refs(refs));
    }

    fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        each_map_kind!(self, v => v.value.collect_host_function_refs(refs));
    }

    fn untransitioned(&self) -> DynamicMapValue<Transitioning> {
        each_map_kind!(map self, v => v.untransitioned())
    }

    fn transition(
        &self,
        parameters: &TransitionParameters,
        prior: DynamicMapValue<Transitioning>,
    ) -> DynamicMapValue<Transitioning> {
        each_map_kind!(map (self, prior), (v, p) => v.transition(parameters, p), _ => self.untransitioned())
    }
}

impl DynamicMapValue<Transitioning> {
    fn has_transition(&self) -> bool {
        each_map_kind!(self, v => v.has_transition())
    }

    fn dependencies(&self) -> Dependency {
        each_map_kind!(self, v => v.dependencies())
    }

    fn evaluate_with_previous(
        &mut self,
        inner: &DynamicDefault,
        parameters: &PropertyEvaluationParameters,
        previous: &DynamicMapValue<PossiblyEvaluated>,
    ) -> DynamicMapValue<PossiblyEvaluated> {
        match (self, inner, previous) {
            (Self::Float(u), DynamicDefault::Float(d), DynamicMapValue::Float(p)) => {
                DynamicMapValue::Float(u.evaluate_with_previous(Evaluated::plain, parameters, d, false, p))
            }
            (Self::Bool(u), DynamicDefault::Bool(d), DynamicMapValue::Bool(p)) => {
                DynamicMapValue::Bool(u.evaluate_with_previous(Evaluated::plain, parameters, d, false, p))
            }
            (Self::Color(u), DynamicDefault::Color(d), DynamicMapValue::Color(p)) => {
                let omit_default = *d == Color::NONE;
                DynamicMapValue::Color(u.evaluate_with_previous(Evaluated::plain, parameters, d, omit_default, p))
            }
            (Self::Vec2(u), DynamicDefault::Vec2(d), DynamicMapValue::Vec2(p)) => {
                DynamicMapValue::Vec2(u.evaluate_with_previous(Evaluated::plain, parameters, d, false, p))
            }
            (Self::LatLng(u), DynamicDefault::LatLng(d), DynamicMapValue::LatLng(p)) => {
                DynamicMapValue::LatLng(u.evaluate_with_previous(Evaluated::plain, parameters, d, false, p))
            }
            (Self::Rotation(u), DynamicDefault::Rotation(d), DynamicMapValue::Rotation(p)) => {
                DynamicMapValue::Rotation(u.evaluate_with_previous(Evaluated::plain, parameters, d, false, p))
            }
            (Self::String(u), DynamicDefault::String(d), DynamicMapValue::String(p)) => {
                let def = d.as_ref().to_owned();
                DynamicMapValue::String(u.evaluate_with_previous(Evaluated::plain, parameters, &def, false, p))
            }
            (Self::Enum(u), DynamicDefault::Enum { variants, default: idx }, DynamicMapValue::Enum(p)) => {
                let def = variants.get(*idx as usize).map_or("", AsRef::as_ref).to_owned();
                let mut eval = u.evaluate_with_previous(Evaluated::plain, parameters, &def, false, p);
                for entry in eval.entries.values_mut() {
                    if let Evaluated::Constant(s) = entry
                        && !variants.iter().any(|v| v == s)
                    {
                        *s = def.clone();
                    }
                }
                DynamicMapValue::Enum(eval)
            }
            _ => inner.undefined_map(),
        }
    }
}

impl DynamicMapValue<PossiblyEvaluated> {
    #[must_use]
    pub fn is_constant(&self) -> bool {
        each_map_kind!(self, v => v.is_constant())
    }

    #[must_use]
    pub fn is_key_constant(&self, key: &str) -> bool {
        each_map_kind!(self, v => v.is_key_constant(key))
    }

    #[must_use]
    pub fn non_constant_keys_eq(&self, other: &Self) -> bool {
        each_map_kind!((self, other), (a, b) => a.non_constant_keys_eq(b), _ => false)
    }

    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        each_map_kind!(self, v => v.keys())
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        each_map_kind!(self, v => v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        each_map_kind!(self, v => v.collect_global_state_refs(refs));
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        each_map_kind!(self, v => v.collect_host_function_refs(refs));
    }

    #[must_use]
    pub fn constant_float(&self, key: &str) -> Option<f32> {
        match self {
            Self::Float(map) => map.constant(key),
            _ => None,
        }
    }

    #[must_use]
    pub fn constant_color(&self, key: &str) -> Option<Color> {
        match self {
            Self::Color(map) => map.constant(key).filter(|c| *c != Color::NONE),
            _ => None,
        }
    }

    #[must_use]
    pub fn constant_str(&self, key: &str) -> Option<&str> {
        let (Self::String(map) | Self::Enum(map)) = self else {
            return None;
        };
        let Evaluated::Constant(s) = map.get(key)? else {
            return None;
        };
        Some(s.as_str())
    }
}

impl DynamicPropertyValue {
    /// Converts a style JSON value for `desc`.
    pub fn convert(
        desc: &DynamicPropertyDesc,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Result<Self, ConversionError> {
        let info = desc.property_info();
        let converted = match &desc.default {
            DynamicDefault::Float(_) => PropertyValue::<f32>::convert(value, &info, functions).map(Self::Float),
            DynamicDefault::Bool(_) => PropertyValue::<bool>::convert(value, &info, functions).map(Self::Bool),
            DynamicDefault::Color(_) => PropertyValue::<Color>::convert(value, &info, functions).map(Self::Color),
            DynamicDefault::Vec2(_) => PropertyValue::<[f32; 2]>::convert(value, &info, functions).map(Self::Vec2),
            DynamicDefault::LatLng(_) => PropertyValue::<LatLng>::convert(value, &info, functions).map(Self::LatLng),
            DynamicDefault::Rotation(_) => {
                PropertyValue::<Rotation>::convert(value, &info, functions).map(Self::Rotation)
            }
            DynamicDefault::String(_) => PropertyValue::<String>::convert(value, &info, functions).map(Self::String),
            DynamicDefault::Enum { variants, .. } => {
                let converted = PropertyValue::<String>::convert(value, &info, functions)?;
                if let PropertyValue::Constant(ref s) = converted
                    && !variants.iter().any(|v| v == s)
                {
                    return Err(ConversionError::new(format!("invalid value '{s}' for enum property '{}'", desc.name)));
                }
                Ok(Self::Enum(converted))
            }
            DynamicDefault::Map(inner) => {
                DynamicMapValue::<Unevaluated>::convert(desc.name.as_ref(), inner, value, &info, functions)
                    .map(Self::Map)
            }
        }?;
        if desc.paint_lays_out && converted.dependencies().intersects(Dependency::CAMERA) {
            return Err(ConversionError::new(
                "camera expressions are only supported in non-data-driven paint properties",
            ));
        }
        if desc.resource.is_some() && converted.dependencies().intersects(Dependency::CAMERA) {
            // A URL that followed the camera would load files as it moves.
            return Err(ConversionError::new("a resource property's URL can't depend on the camera"));
        }
        Ok(converted)
    }

    /// Where a string resource property's evaluated URL can come from.
    ///
    /// A style expression that branches on feature properties (such as `match`
    /// or `case`) is still [`UrlOrigin::Style`] when every possible output is
    /// a style-authored literal.
    #[must_use]
    pub fn url_origin(&self) -> UrlOrigin {
        let Self::String(PropertyValue::Expression(expression)) = self else {
            return UrlOrigin::Style;
        };
        if expression.is_feature_constant() {
            return UrlOrigin::Style;
        }
        if expression.possible_outputs().iter().any(Option::is_none) { UrlOrigin::TileData } else { UrlOrigin::Style }
    }

    #[must_use]
    pub fn style_property(&self) -> StyleProperty {
        each_kind!(self, v => v.style_property())
    }

    #[must_use]
    pub fn is_undefined(&self) -> bool {
        each_kind!(self, v => v.is_undefined())
    }

    #[must_use]
    pub fn is_data_driven(&self) -> bool {
        each_kind!(self, v => v.is_data_driven())
    }

    #[must_use]
    pub fn has_data_driven_property_difference(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Map(a), Self::Map(b)) => a.has_data_driven_property_difference(b),
            _ => (self.is_data_driven() || other.is_data_driven()) && self != other,
        }
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        each_kind!(self, v => v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        each_kind!(
            self,
            v => {
                if let Some(prop_refs) = v.global_state_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            },
            map m => m.collect_global_state_refs(refs)
        );
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        each_kind!(
            self,
            v => {
                if let Some(prop_refs) = v.host_function_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            },
            map m => m.collect_host_function_refs(refs)
        );
    }
}

impl DynamicTransitionable {
    #[must_use]
    pub fn style_property(&self, transition: bool) -> StyleProperty {
        if transition {
            return make_transition_style_property(self.options());
        }
        each_kind!(self, v => v.value.style_property(), map m => m.style_property())
    }

    #[must_use]
    pub(crate) fn options(&self) -> &PropertyTransition {
        each_kind!(self, v => &v.options, map m => m.options())
    }

    fn set_options(&mut self, options: PropertyTransition) {
        each_kind!(self, v => v.options = options, map m => m.set_options(options));
    }

    fn value_eq(&self, value: &DynamicPropertyValue) -> bool {
        each_kind!((self, value), (a, b) => a.value == *b, map (a, b) => a.value_eq(b), _ => false)
    }

    fn set_value(&mut self, value: DynamicPropertyValue) {
        each_kind!((self, value), (a, b) => a.value = b, map (a, b) => a.set_value(b), _ => {});
    }

    #[must_use]
    pub fn has_data_driven_property_difference(&self, other: &Self) -> bool {
        each_kind!(
            (self, other),
            (a, b) => a.value.has_data_driven_property_difference(&b.value),
            map (a, b) => a.has_data_driven_property_difference(b),
            _ => true
        )
    }

    #[must_use]
    pub fn value_differs(&self, other: &Self) -> bool {
        each_kind!((self, other), (a, b) => a.value != b.value, map (a, b) => a.value_differs(b), _ => true)
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        each_kind!(self, v => v.value.dependencies(), map m => m.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        each_kind!(
            self,
            v => {
                if let Some(prop_refs) = v.value.global_state_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            },
            map m => m.collect_global_state_refs(refs)
        );
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        each_kind!(
            self,
            v => {
                if let Some(prop_refs) = v.value.host_function_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            },
            map m => m.collect_host_function_refs(refs)
        );
    }

    #[must_use]
    pub fn untransitioned(&self) -> DynamicTransitioning {
        each_kind!(map self, v => TransitioningValue::new(v.value.clone()), map m => m.untransitioned())
    }

    #[must_use]
    pub fn transitioned(&self, parameters: &TransitionParameters, prior: DynamicTransitioning) -> DynamicTransitioning {
        each_kind!(map (self, prior), (v, p) => v.transition(parameters, p), _ => self.untransitioned())
    }
}

impl DynamicTransitioning {
    #[must_use]
    pub fn has_transition(&self) -> bool {
        each_kind!(self, v => v.has_transition())
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        each_kind!(self, v => v.value().dependencies(), map m => m.dependencies())
    }

    pub fn evaluate_with_previous(
        &mut self,
        default: &DynamicDefault,
        parameters: &PropertyEvaluationParameters,
        previous: &DynamicEvaluated,
    ) -> DynamicEvaluated {
        match (self, default, previous) {
            (Self::Float(u), DynamicDefault::Float(d), DynamicEvaluated::Float(p)) => {
                DynamicEvaluated::Float(u.evaluate_with_previous(Evaluated::plain, parameters, *d, p).settled())
            }
            (Self::Bool(u), DynamicDefault::Bool(d), DynamicEvaluated::Bool(p)) => {
                DynamicEvaluated::Bool(u.evaluate_with_previous(Evaluated::plain, parameters, *d, p))
            }
            (Self::Color(u), DynamicDefault::Color(d), DynamicEvaluated::Color(p)) => {
                DynamicEvaluated::Color(u.evaluate_with_previous(Evaluated::plain, parameters, *d, p).settled())
            }
            (Self::Vec2(u), DynamicDefault::Vec2(d), DynamicEvaluated::Vec2(p)) => {
                DynamicEvaluated::Vec2(u.evaluate_with_previous(Evaluated::plain, parameters, *d, p))
            }
            (Self::LatLng(u), DynamicDefault::LatLng(d), DynamicEvaluated::LatLng(p)) => {
                DynamicEvaluated::LatLng(u.evaluate_with_previous(Evaluated::plain, parameters, *d, p))
            }
            (Self::Rotation(u), DynamicDefault::Rotation(d), DynamicEvaluated::Rotation(p)) => {
                DynamicEvaluated::Rotation(u.evaluate_with_previous(Evaluated::plain, parameters, *d, p))
            }
            (Self::String(u), DynamicDefault::String(d), DynamicEvaluated::String(p)) => DynamicEvaluated::String(
                u.evaluate_with_previous(Evaluated::plain, parameters, d.as_ref().to_owned(), p),
            ),
            (Self::Enum(u), DynamicDefault::Enum { variants, default: idx }, DynamicEvaluated::Enum(p)) => {
                let def = variants.get(*idx as usize).map_or("", AsRef::as_ref).to_owned();
                let mut eval = u.evaluate_with_previous(Evaluated::plain, parameters, def.clone(), p);
                if let Evaluated::Constant(ref mut s) = eval
                    && !variants.iter().any(|v| v == s)
                {
                    *s = def;
                }
                DynamicEvaluated::Enum(eval)
            }
            (Self::Map(u), DynamicDefault::Map(inner), DynamicEvaluated::Map(p)) => {
                DynamicEvaluated::Map(u.evaluate_with_previous(inner, parameters, p))
            }
            _ => default.default_evaluated(),
        }
    }
}

macro_rules! evaluated_getters {
    ($(($as_fn:ident, $uniform_fn:ident, $eval_fn:ident, $variant:ident, $ty:ty)),* $(,)?) => {
        $(
            #[must_use]
            pub fn $as_fn(&self) -> Option<&Evaluated<$ty>> {
                match self {
                    Self::$variant(v) => Some(v),
                    _ => None,
                }
            }

            #[must_use]
            pub fn $uniform_fn(&self) -> Option<$ty> {
                self.$as_fn().map(|v| *v.uniform())
            }

            #[must_use]
            pub fn $eval_fn(&self, context: &EvaluationContext<'_>) -> Option<$ty> {
                self.$as_fn().map(|v| v.evaluate(context))
            }
        )*
    };
}

impl DynamicEvaluated {
    #[must_use]
    pub fn is_constant(&self) -> bool {
        each_kind!(self, v => v.is_constant())
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        each_kind!(self, v => v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        each_kind!(
            self,
            v => {
                if let Some(prop_refs) = v.global_state_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            },
            map m => m.collect_global_state_refs(refs)
        );
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        each_kind!(
            self,
            v => {
                if let Some(prop_refs) = v.host_function_refs() {
                    refs.extend(prop_refs.iter().cloned());
                }
            },
            map m => m.collect_host_function_refs(refs)
        );
    }

    #[must_use]
    pub fn as_map(&self) -> Option<&DynamicMapValue<PossiblyEvaluated>> {
        match self {
            Self::Map(map) => Some(map),
            _ => None,
        }
    }

    #[must_use]
    pub fn map_is_constant(&self, key: &str) -> bool {
        self.as_map().is_none_or(|map| map.is_key_constant(key))
    }

    evaluated_getters!(
        (as_float, uniform_float, evaluate_float, Float, f32),
        (as_bool, uniform_bool, evaluate_bool, Bool, bool),
        (as_color, uniform_color, evaluate_color, Color, Color),
        (as_vec2, uniform_vec2, evaluate_vec2, Vec2, [f32; 2]),
        (as_lat_lng, uniform_lat_lng, evaluate_lat_lng, LatLng, LatLng),
        (as_rotation, uniform_rotation, evaluate_rotation, Rotation, Rotation),
    );

    #[must_use]
    pub fn as_string(&self) -> Option<&Evaluated<String>> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_enum(&self) -> Option<&Evaluated<String>> {
        match self {
            Self::Enum(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn uniform_str(&self) -> Option<&str> {
        match self {
            Self::String(v) | Self::Enum(v) => Some(v.uniform().as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn constant_float(&self) -> Option<f32> {
        self.as_float().and_then(Evaluated::constant)
    }

    #[must_use]
    pub fn constant_color(&self) -> Option<Color> {
        self.as_color().and_then(Evaluated::constant)
    }

    #[must_use]
    pub fn constant_or_float(&self, default: f32) -> f32 {
        self.constant_float().unwrap_or(default)
    }

    #[must_use]
    pub fn constant_or_color(&self, default: Color) -> Color {
        self.constant_color().unwrap_or(default)
    }

    /// Resolves a uniform enum value against `variants`, falling back to
    /// `default` when not found. Returns `None` if this value is not `Enum`.
    #[must_use]
    pub fn enum_index<S: AsRef<str>>(&self, variants: &[S], default: u32) -> Option<u32> {
        let s = self.as_enum()?.uniform().as_str();
        Some(variants.iter().position(|v| v.as_ref() == s).map_or(default, |idx| idx as u32))
    }

    /// Evaluates a string property against a feature context (for `hit()`).
    #[must_use]
    pub fn evaluate_string(&self, context: &EvaluationContext<'_>) -> Option<String> {
        match self {
            Self::String(v) | Self::Enum(v) => Some(v.evaluate(context)),
            _ => None,
        }
    }

    /// Evaluates an enum property against a feature context, returning the
    /// variant index (or `default` if the evaluated string is not in `variants`).
    #[must_use]
    pub fn evaluate_enum_index<S: AsRef<str>>(
        &self,
        context: &EvaluationContext<'_>,
        variants: &[S],
        default: u32,
    ) -> Option<u32> {
        let s = self.as_enum()?.evaluate(context);
        Some(variants.iter().position(|v| v.as_ref() == s).map_or(default, |idx| idx as u32))
    }
}

/// The transitioning paint values of a [`DynamicLayerStyle`], indexed by
/// 0-based paint slot.
#[derive(Clone, Debug, Default)]
pub struct DynamicTransitioningPaint {
    pub values: Vec<DynamicTransitioning>,
}

impl DynamicTransitioningPaint {
    #[must_use]
    pub fn has_transition(&self) -> bool {
        self.values.iter().any(DynamicTransitioning::has_transition)
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.values.iter().fold(Dependency::NONE, |acc, v| acc | v.dependencies())
    }

    #[must_use]
    pub fn evaluate_with_previous(
        &mut self,
        layer_type: &DynamicStyleLayerType,
        parameters: &PropertyEvaluationParameters,
        previous: &DynamicEvaluatedPaint,
    ) -> DynamicEvaluatedPaint {
        let values = self
            .values
            .iter_mut()
            .zip(layer_type.paint_properties())
            .enumerate()
            .map(|(slot, (uneval, desc))| {
                if let Some(prev) = previous.values.get(slot) {
                    uneval.evaluate_with_previous(&desc.default, parameters, prev)
                } else {
                    let fallback = desc.default.default_evaluated();
                    uneval.evaluate_with_previous(&desc.default, parameters, &fallback)
                }
            })
            .collect();
        DynamicEvaluatedPaint { values }
    }
}

/// The evaluated paint values of a [`DynamicLayerStyle`] for one frame,
/// indexed by 0-based paint slot.
#[derive(Clone, Debug, Default, PartialEq, mln_wire::Wire)]
pub struct DynamicEvaluatedPaint {
    pub values: Vec<DynamicEvaluated>,
}

impl DynamicEvaluatedPaint {
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&DynamicEvaluated> {
        self.values.get(slot)
    }

    /// Bit `i` is set when the `i`-th data-driven paint property is constant.
    #[must_use]
    pub fn constants_mask(&self, layer_type: &DynamicStyleLayerType) -> u64 {
        let mut mask = 0u64;
        let mut dd_index = 0u32;
        for (prop, value) in layer_type.paint_properties().iter().zip(&self.values) {
            if prop.data_driven {
                if value.is_constant() {
                    mask |= 1u64 << dd_index;
                }
                dd_index += 1;
            }
        }
        mask
    }

    /// Whether `self` and `other` agree on constant vs. per-feature evaluation
    /// for every paint property, including per-key constancy inside map
    /// properties.
    #[must_use]
    pub fn has_same_constants(&self, layer_type: &DynamicStyleLayerType, other: &Self) -> bool {
        if self.constants_mask(layer_type) != other.constants_mask(layer_type)
            || self.values.len() != other.values.len()
        {
            return false;
        }
        for (a, b) in self.values.iter().zip(&other.values) {
            if let (DynamicEvaluated::Map(ma), DynamicEvaluated::Map(mb)) = (a, b)
                && !ma.non_constant_keys_eq(mb)
            {
                return false;
            }
        }
        true
    }

    #[must_use]
    pub fn dependencies(&self) -> Dependency {
        self.values.iter().fold(Dependency::NONE, |acc, v| acc | v.dependencies())
    }

    pub fn collect_global_state_refs(&self, refs: &mut VecSet<String>) {
        for value in &self.values {
            value.collect_global_state_refs(refs);
        }
    }

    pub fn collect_host_function_refs(&self, refs: &mut VecSet<String>) {
        for value in &self.values {
            value.collect_host_function_refs(refs);
        }
    }
}

/// The style data of a layer whose type is a [`DynamicStyleLayerType`].
#[derive(Clone)]
pub struct DynamicLayerStyle {
    pub(crate) base: LayerBase,
    /// Layout properties in 0-based declaration order.
    pub layout: Vec<DynamicPropertyValue>,
    /// Paint properties in 0-based declaration order.
    pub paint: Vec<DynamicTransitionable>,
    layer_type: DynamicStyleLayerType,
}

impl std::fmt::Debug for DynamicLayerStyle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicLayerStyle")
            .field("type", &self.layer_type.info().name())
            .field("base", &self.base)
            .field("layout", &self.layout)
            .field("paint", &self.paint)
            .finish()
    }
}

impl DynamicLayerStyle {
    #[must_use]
    pub fn new(layer_type: DynamicStyleLayerType, layer_id: String, source_id: String) -> Self {
        let layout = layer_type.default_layout();
        let paint = layer_type.default_paint();
        DynamicLayerStyle { base: LayerBase::new(layer_id, source_id), layout, paint, layer_type }
    }

    #[must_use]
    pub fn dynamic_type(&self) -> &DynamicStyleLayerType {
        &self.layer_type
    }

    #[must_use]
    pub fn recover(style: &Arc<dyn ErasedLayerStyle>) -> Option<Arc<Self>> {
        let any: Arc<dyn Any + Send + Sync> = Arc::<dyn ErasedLayerStyle>::clone(style);
        any.downcast().ok()
    }

    #[must_use]
    pub fn recover_ref(style: &dyn ErasedLayerStyle) -> Option<&Self> {
        let any: &dyn Any = style;
        any.downcast_ref()
    }

    #[must_use]
    pub fn untransitioned_paint(&self) -> DynamicTransitioningPaint {
        DynamicTransitioningPaint { values: self.paint.iter().map(DynamicTransitionable::untransitioned).collect() }
    }

    #[must_use]
    pub fn transitioned_paint(
        &self,
        parameters: &TransitionParameters,
        prior: DynamicTransitioningPaint,
    ) -> DynamicTransitioningPaint {
        let mut prior_iter = prior.values.into_iter();
        let values = self
            .paint
            .iter()
            .zip(self.layer_type.paint_properties())
            .map(|(prop, desc)| match prior_iter.next() {
                Some(p) if desc.transitions => prop.transitioned(parameters, p),
                _ => prop.untransitioned(),
            })
            .collect();
        DynamicTransitioningPaint { values }
    }
}

impl std::ops::Deref for DynamicLayerStyle {
    type Target = LayerBase;
    fn deref(&self) -> &LayerBase {
        &self.base
    }
}

impl std::ops::DerefMut for DynamicLayerStyle {
    fn deref_mut(&mut self) -> &mut LayerBase {
        &mut self.base
    }
}

impl ErasedLayerStyle for DynamicLayerStyle {
    fn base(&self) -> &LayerBase {
        &self.base
    }

    fn info(&self) -> LayerTypeInfo {
        self.layer_type.info().clone()
    }

    fn type_name(&self) -> &str {
        self.layer_type.info().name()
    }

    fn layout_difference(&self, other: &dyn ErasedLayerStyle) -> bool {
        let Some(other) = DynamicLayerStyle::recover_ref(other) else {
            return true;
        };
        if !DynamicStyleLayerType::ptr_eq(&self.layer_type, &other.layer_type) {
            return true;
        }
        if self.layer_type.info().source != SourceKind::Geometry {
            return false;
        }
        if self.base.source != other.base.source
            || self.base.source_layer != other.base.source_layer
            || self.base.filter != other.base.filter
            || self.base.visibility != other.base.visibility
        {
            return true;
        }
        if self.layout != other.layout {
            return true;
        }
        self.layer_type.paint_properties().iter().enumerate().any(|(slot, desc)| {
            let (Some(a), Some(b)) = (self.paint.get(slot), other.paint.get(slot)) else {
                return true;
            };
            (desc.data_driven && a.has_data_driven_property_difference(b))
                || (desc.paint_lays_out && a.value_differs(b))
        })
    }

    fn layout_dependencies(&self) -> Dependency {
        let mut deps = self.base.filter_dependencies();
        for value in &self.layout {
            deps |= value.dependencies();
        }
        for (desc, value) in self.layer_type.paint_properties().iter().zip(&self.paint) {
            if desc.paint_lays_out {
                deps |= value.dependencies();
            }
        }
        deps
    }

    fn collect_layout_global_state_refs(&self, refs: &mut VecSet<String>) {
        self.base.collect_filter_global_state_refs(refs);
        for value in &self.layout {
            value.collect_global_state_refs(refs);
        }
        for (desc, value) in self.layer_type.paint_properties().iter().zip(&self.paint) {
            if desc.paint_lays_out {
                value.collect_global_state_refs(refs);
            }
        }
    }

    fn collect_layout_host_function_refs(&self, refs: &mut VecSet<String>) {
        self.base.collect_filter_host_function_refs(refs);
        for value in &self.layout {
            value.collect_host_function_refs(refs);
        }
        for (desc, value) in self.layer_type.paint_properties().iter().zip(&self.paint) {
            if desc.paint_lays_out {
                value.collect_host_function_refs(refs);
            }
        }
    }

    fn populate_font_stack(&self, _out: &mut VecSet<FontStack>) {}

    fn populate_resource_urls(&self, out: &mut VecSet<String>) {
        let layer_type = self.dynamic_type();
        let paint = layer_type.paint_properties().iter().zip(&self.paint).map(|(desc, value)| match value {
            DynamicTransitionable::String(value) => (desc, Some(&value.value)),
            _ => (desc, None),
        });
        let layout = layer_type.layout_properties().iter().zip(&self.layout).map(|(desc, value)| match value {
            DynamicPropertyValue::String(value) => (desc, Some(value)),
            _ => (desc, None),
        });
        for (desc, value) in paint.chain(layout) {
            let (Some(_), Some(value), DynamicDefault::String(default)) = (desc.resource, value, &desc.default) else {
                continue;
            };
            let urls = match value {
                PropertyValue::Undefined => vec![Some(default.as_ref().to_owned())],
                PropertyValue::Constant(url) => vec![Some(url.clone())],
                PropertyValue::Expression(expression) => {
                    let mut outputs = expression.possible_outputs();
                    if !default.is_empty() {
                        outputs.push(Some(default.as_ref().to_owned()));
                    }
                    outputs
                }
            };
            out.extend(urls.into_iter().flatten().filter(|url| !url.is_empty()));
        }
    }

    fn content_elevation(&self) -> Option<&PropertyValue<f32>> {
        None
    }

    fn reports_bucket_elevation(&self) -> bool {
        self.layer_type.0.reports_content_elevation
    }

    fn layer_type(&self) -> Arc<dyn ErasedStyleLayerType> {
        Arc::new(self.layer_type.clone())
    }

    fn property(&self, name: &str) -> StyleProperty {
        let Some((scope, slot, transition)) = self.layer_type.resolve(name) else {
            return StyleProperty::default();
        };
        match scope {
            PropertyScope::Paint => {
                self.paint.get(slot).map_or_else(StyleProperty::default, |p| p.style_property(transition))
            }
            PropertyScope::Layout => {
                self.layout.get(slot).map_or_else(StyleProperty::default, DynamicPropertyValue::style_property)
            }
        }
    }

    fn serialize_properties(&self, out: &mut ValueObject) {
        let paint_values = self.layer_type.paint_properties().iter().zip(&self.paint).filter_map(|(desc, prop)| {
            let value = prop.style_property(false);
            (value.kind() != Kind::Undefined).then(|| (desc.name.as_ref().to_owned(), PropertyScope::Paint, value))
        });
        let paint_transitions =
            self.layer_type.paint_properties().iter().zip(&self.paint).filter_map(|(desc, prop)| {
                let value = prop.style_property(true);
                (value.kind() != Kind::Undefined)
                    .then(|| (format!("{}-transition", desc.name), PropertyScope::Paint, value))
            });
        let layout_values = self.layer_type.layout_properties().iter().zip(&self.layout).filter_map(|(desc, prop)| {
            let value = prop.style_property();
            (value.kind() != Kind::Undefined).then(|| (desc.name.as_ref().to_owned(), PropertyScope::Layout, value))
        });
        let defined = paint_values.chain(paint_transitions).chain(layout_values).collect();
        table::insert_properties(defined, out);
    }

    fn write(&self, w: &mut Writer<'_>) {
        self.base.write(w);
        self.layout.write(w);
        self.paint.write(w);
    }
}

fn make_dynamic_mut(style: &mut Arc<dyn ErasedLayerStyle>) -> Option<&mut DynamicLayerStyle> {
    if Arc::get_mut(style).is_none() {
        let copy = DynamicLayerStyle::recover_ref(&**style)?.clone();
        *style = Arc::new(copy);
    }
    let style_mut: &mut dyn ErasedLayerStyle = Arc::get_mut(style)?;
    let any: &mut dyn Any = style_mut;
    any.downcast_mut()
}

impl ErasedStyleLayerType for DynamicStyleLayerType {
    fn info(&self) -> LayerTypeInfo {
        self.0.info.clone()
    }

    fn name(&self) -> &str {
        self.0.info.name()
    }

    fn create(&self, id: &str, source: &str) -> Arc<dyn ErasedLayerStyle> {
        Arc::new(DynamicLayerStyle::new(self.clone(), id.to_owned(), source.to_owned()))
    }

    fn set_property(
        &self,
        style: &mut Arc<dyn ErasedLayerStyle>,
        name: &str,
        scope: Option<PropertyScope>,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Result<(), SetPropertyError> {
        let Some(current) = DynamicLayerStyle::recover_ref(&**style) else {
            return Err(SetPropertyError::Unknown);
        };
        if !DynamicStyleLayerType::ptr_eq(&current.layer_type, self) {
            return Err(SetPropertyError::Unknown);
        }
        let Some((prop_scope, slot, transition)) = self.resolve(name) else {
            return Err(SetPropertyError::Unknown);
        };
        if scope.is_some_and(|expected| expected != prop_scope) {
            return Err(SetPropertyError::Unknown);
        }

        match prop_scope {
            PropertyScope::Paint => {
                let Some(desc) = self.paint_property(slot) else {
                    return Err(SetPropertyError::Unknown);
                };
                let Some(cur) = current.paint.get(slot) else {
                    return Err(SetPropertyError::Unknown);
                };
                if transition {
                    let mut error = ConversionError::default();
                    let Some(options) = <PropertyTransition as Converter>::convert(value, &mut error) else {
                        return Err(SetPropertyError::Invalid(error));
                    };
                    if *cur.options() != options
                        && let Some(style_mut) = make_dynamic_mut(style)
                        && let Some(slot_mut) = style_mut.paint.get_mut(slot)
                    {
                        slot_mut.set_options(options);
                    }
                } else {
                    let converted =
                        DynamicPropertyValue::convert(desc, value, functions).map_err(SetPropertyError::Invalid)?;
                    if !cur.value_eq(&converted)
                        && let Some(style_mut) = make_dynamic_mut(style)
                        && let Some(slot_mut) = style_mut.paint.get_mut(slot)
                    {
                        slot_mut.set_value(converted);
                    }
                }
                Ok(())
            }
            PropertyScope::Layout => {
                let Some(desc) = self.layout_property(slot) else {
                    return Err(SetPropertyError::Unknown);
                };
                let Some(cur) = current.layout.get(slot) else {
                    return Err(SetPropertyError::Unknown);
                };
                let converted =
                    DynamicPropertyValue::convert(desc, value, functions).map_err(SetPropertyError::Invalid)?;
                if *cur != converted
                    && let Some(style_mut) = make_dynamic_mut(style)
                    && let Some(slot_mut) = style_mut.layout.get_mut(slot)
                {
                    *slot_mut = converted;
                }
                Ok(())
            }
        }
    }

    fn mutate_base(&self, style: &mut Arc<dyn ErasedLayerStyle>, f: &mut dyn FnMut(&mut LayerBase)) {
        if let Some(style_mut) = make_dynamic_mut(style)
            && DynamicStyleLayerType::ptr_eq(&style_mut.layer_type, self)
        {
            f(&mut style_mut.base);
        }
    }

    fn read_style(&self, r: &mut Reader<'_>) -> Option<Arc<dyn ErasedLayerStyle>> {
        let base = LayerBase::read(r)?;
        let layout = Vec::<DynamicPropertyValue>::read(r)?;
        let paint = Vec::<DynamicTransitionable>::read(r)?;
        if layout.len() != self.0.layout_properties.len() || paint.len() != self.0.paint_properties.len() {
            return r.fail("dynamic layer style property count mismatch");
        }
        if !self.0.layout_properties.iter().zip(&layout).all(|(d, v)| d.default.matches(v))
            || !self.0.paint_properties.iter().zip(&paint).all(|(d, v)| d.default.matches(v))
        {
            return r.fail("dynamic layer style property type mismatch");
        }
        Some(Arc::new(DynamicLayerStyle { base, layout, paint, layer_type: self.clone() }))
    }
}

#[cfg(test)]
#[path = "dynamic_test.rs"]
mod tests;
