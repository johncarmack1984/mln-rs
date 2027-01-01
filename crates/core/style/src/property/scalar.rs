//! Concrete, non-generic style property value representation ([`Scalar`]),
//! its type tag ([`ValueKind`]), enum metadata ([`EnumSpec`]), `const`
//! defaults ([`ConstDefault`]), and the [`ScalarType`] bridge for zero-cost
//! typed views.

use std::borrow::Cow;

use crate::color::Color;
use crate::conversion::to_value::ValueFactory;
use crate::conversion::{Convertible, Error, convert};
use crate::expression::value::{Value as ExprValue, from_expression_value};
use crate::expression::{EvaluationContext, Expr, Formatted, Image, Type, ValueConverter};
use crate::feature::Value as FeatureValue;
use crate::geo::LatLng;
use crate::interpolate::Interpolate;
use crate::padding::Padding;
use crate::property::schema::{PropertyFlags, PropertySpec};
use crate::types::{ColorArray, NumberArray, Position, Rotation, VariableAnchorOffsetCollection};

/// One-byte discriminant matching every [`Scalar`] variant plus [`ValueKind::ColorRamp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, mln_wire::Wire)]
#[repr(u8)]
pub enum ValueKind {
    Bool,
    Float,
    Double,
    Color,
    Vec2,
    Vec4,
    Position,
    Rotation,
    LatLng,
    Padding,
    String,
    Enum,
    FloatVec,
    StringVec,
    EnumVec,
    NumberArray,
    ColorArray,
    Formatted,
    Image,
    VariableAnchorOffsetCollection,
    ColorRamp,
}

impl ValueKind {
    /// The style-spec expression [`Type`] for values of this kind.
    #[must_use]
    pub fn expression_type(self) -> Type {
        match self {
            Self::Bool => Type::Boolean,
            Self::Float | Self::Double | Self::Rotation => Type::Number,
            Self::Color | Self::ColorRamp => Type::Color,
            Self::Vec2 | Self::LatLng => Type::array_n(Type::Number, 2),
            Self::Vec4 => Type::array_n(Type::Number, 4),
            Self::Position => Type::array_n(Type::Number, 3),
            Self::Padding => Type::Padding,
            Self::String | Self::Enum => Type::String,
            Self::FloatVec => Type::array(Type::Number),
            Self::StringVec | Self::EnumVec => Type::array(Type::String),
            Self::NumberArray => Type::NumberArray,
            Self::ColorArray => Type::ColorArray,
            Self::Formatted => Type::Formatted,
            Self::Image => Type::Image,
            Self::VariableAnchorOffsetCollection => Type::VariableAnchorOffsetCollection,
        }
    }

    /// Whether values of this kind interpolate between stops by default.
    #[must_use]
    pub const fn is_interpolated_default(self) -> bool {
        matches!(
            self,
            Self::Float
                | Self::Double
                | Self::Color
                | Self::Vec2
                | Self::Vec4
                | Self::Position
                | Self::Rotation
                | Self::LatLng
                | Self::Padding
                | Self::NumberArray
                | Self::ColorArray
                | Self::VariableAnchorOffsetCollection
        )
    }

    /// Whether indexed paint rows can interpolate this kind per feature.
    #[must_use]
    pub const fn supports_feature_transition(self) -> bool {
        matches!(self, Self::Float | Self::Color)
    }

    /// Whether a dynamic paint property of this kind transitions by default.
    #[must_use]
    pub const fn default_transitions(self) -> bool {
        matches!(self, Self::Float | Self::Color | Self::Vec2 | Self::LatLng | Self::Rotation)
    }

    /// Whether a paint property of this kind can be bound as a vertex
    /// attribute in dynamic paint binders.
    #[must_use]
    pub const fn supports_paint_binder(self) -> bool {
        matches!(self, Self::Float | Self::Color | Self::Vec2 | Self::Rotation | Self::Enum | Self::Bool)
    }
}

/// Allowed string variant names for an enum or enum-vec property.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnumSpec {
    Static(&'static [&'static str]),
    Dynamic(Vec<Cow<'static, str>>),
}

impl EnumSpec {
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Static(names) => names.len(),
            Self::Dynamic(names) => names.len(),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn is_dynamic(&self) -> bool {
        matches!(self, Self::Dynamic(_))
    }

    #[must_use]
    pub fn name(&self, index: u16) -> Option<&str> {
        let idx = usize::from(index);
        match self {
            Self::Static(names) => names.get(idx).copied(),
            Self::Dynamic(names) => names.get(idx).map(AsRef::as_ref),
        }
    }

    #[must_use]
    pub fn index_of(&self, value: &str) -> Option<u16> {
        let pos = match self {
            Self::Static(names) => names.iter().position(|&n| n == value),
            Self::Dynamic(names) => names.iter().position(|n| n.as_ref() == value),
        }?;
        u16::try_from(pos).ok()
    }

    /// The index of the variant that `expr` names at `context`.
    pub(crate) fn evaluate(&self, expr: &Expr, context: &EvaluationContext<'_>) -> Option<u16> {
        if expr.has_type(&Type::String) {
            self.index_of(&expr.eval_str(context).ok()?)
        } else {
            self.index_of(expr.evaluate(context).ok()?.as_str()?)
        }
    }
}

/// Writes the names, which read back as [`EnumSpec::Dynamic`].
impl mln_wire::Wire for EnumSpec {
    fn write(&self, w: &mut mln_wire::Writer<'_>) {
        mln_wire::write_varint(w, self.len() as u64);
        match self {
            Self::Static(names) => names.iter().for_each(|name| mln_wire::write_str(w, name)),
            Self::Dynamic(names) => names.iter().for_each(|name| mln_wire::write_str(w, name)),
        }
    }

    fn read(r: &mut mln_wire::Reader<'_>) -> Option<Self> {
        let len = r.length()?;
        if len > crate::layer::dynamic::MAX_ENUM_VARIANTS {
            return r.fail("too many enum variants");
        }
        let mut names = Vec::with_capacity(len);
        for _ in 0..len {
            names.push(Cow::Owned(mln_wire::read_str(r)?.to_owned()));
        }
        Some(Self::Dynamic(names))
    }
}

/// `const`-constructible default value for any built-in or dynamic property:
/// a [`Scalar`], or what makes one that a `const` can't hold.
#[derive(Clone, Debug, PartialEq)]
pub enum ConstDefault {
    Value(Scalar),
    Str(Cow<'static, str>),
    StringSlice(&'static [&'static str]),
    /// Radial, azimuthal and polar coordinates.
    Position([f32; 3]),
    NumberArray(&'static [f32]),
    ColorArray(&'static [Color]),
    /// No ramp: a color ramp's default isn't a value of the property.
    ColorRamp,
}

impl ConstDefault {
    #[must_use]
    pub const fn str(value: &'static str) -> Self {
        Self::Str(Cow::Borrowed(value))
    }

    #[must_use]
    pub const fn kind(&self) -> ValueKind {
        match self {
            Self::Value(value) => value.kind(),
            Self::Str(_) => ValueKind::String,
            Self::StringSlice(_) => ValueKind::StringVec,
            Self::Position(_) => ValueKind::Position,
            Self::NumberArray(_) => ValueKind::NumberArray,
            Self::ColorArray(_) => ValueKind::ColorArray,
            Self::ColorRamp => ValueKind::ColorRamp,
        }
    }

    /// The default as a `T`, or `None` if it's of another type.
    #[must_use]
    pub fn value<T: ScalarType>(&self) -> Option<T> {
        match self {
            Self::Value(value) => T::from_scalar(value),
            _ => T::from_scalar(&self.to_scalar()),
        }
    }

    /// Materializes this default as a concrete [`Scalar`].
    #[must_use]
    pub fn to_scalar(&self) -> Scalar {
        match self {
            Self::Value(value) => value.clone(),
            Self::Str(v) => Scalar::String(v.as_ref().to_owned()),
            Self::StringSlice(slice) => Scalar::StringVec(slice.iter().map(|s| (*s).to_owned()).collect()),
            Self::Position(v) => Scalar::Position(Position::new(*v)),
            Self::NumberArray(slice) => Scalar::NumberArray(NumberArray::new(slice.to_vec())),
            Self::ColorArray(slice) => Scalar::ColorArray(ColorArray::new(slice.to_vec())),
            Self::ColorRamp => Scalar::Color(Color::default()),
        }
    }
}

/// Concrete style property value covering every built-in and dynamic type.
#[derive(Clone, Debug, PartialEq, mln_wire::Wire)]
pub enum Scalar {
    Bool(bool),
    Float(f32),
    Double(f64),
    Color(Color),
    Vec2([f32; 2]),
    Vec4([f32; 4]),
    Position(Position),
    Rotation(Rotation),
    LatLng(LatLng),
    Padding(Padding),
    String(String),
    Enum(u16),
    FloatVec(Vec<f32>),
    StringVec(Vec<String>),
    EnumVec(Vec<u8>),
    NumberArray(NumberArray),
    ColorArray(ColorArray),
    Formatted(Formatted),
    Image(Image),
    VariableAnchorOffsetCollection(VariableAnchorOffsetCollection),
}

const _: () = assert!(size_of::<Scalar>() <= 32);

impl Scalar {
    #[must_use]
    pub const fn kind(&self) -> ValueKind {
        match self {
            Self::Bool(_) => ValueKind::Bool,
            Self::Float(_) => ValueKind::Float,
            Self::Double(_) => ValueKind::Double,
            Self::Color(_) => ValueKind::Color,
            Self::Vec2(_) => ValueKind::Vec2,
            Self::Vec4(_) => ValueKind::Vec4,
            Self::Position(_) => ValueKind::Position,
            Self::Rotation(_) => ValueKind::Rotation,
            Self::LatLng(_) => ValueKind::LatLng,
            Self::Padding(_) => ValueKind::Padding,
            Self::String(_) => ValueKind::String,
            Self::Enum(_) => ValueKind::Enum,
            Self::FloatVec(_) => ValueKind::FloatVec,
            Self::StringVec(_) => ValueKind::StringVec,
            Self::EnumVec(_) => ValueKind::EnumVec,
            Self::NumberArray(_) => ValueKind::NumberArray,
            Self::ColorArray(_) => ValueKind::ColorArray,
            Self::Formatted(_) => ValueKind::Formatted,
            Self::Image(_) => ValueKind::Image,
            Self::VariableAnchorOffsetCollection(_) => ValueKind::VariableAnchorOffsetCollection,
        }
    }

    #[must_use]
    pub fn interpolate(&self, to: &Self, t: f64) -> Self {
        match (self, to) {
            (Self::Float(a), Self::Float(b)) => Self::Float(a.interpolate(b, t)),
            (Self::Double(a), Self::Double(b)) => Self::Double(a.interpolate(b, t)),
            (Self::Color(a), Self::Color(b)) => Self::Color(a.interpolate(b, t)),
            (Self::Vec2(a), Self::Vec2(b)) => Self::Vec2(a.interpolate(b, t)),
            (Self::Vec4(a), Self::Vec4(b)) => Self::Vec4(a.interpolate(b, t)),
            (Self::Position(a), Self::Position(b)) => Self::Position(a.interpolate(b, t)),
            (Self::Rotation(a), Self::Rotation(b)) => Self::Rotation(a.interpolate(b, t)),
            (Self::LatLng(a), Self::LatLng(b)) => Self::LatLng(a.interpolate(b, t)),
            (Self::Padding(a), Self::Padding(b)) => Self::Padding(a.interpolate(b, t)),
            (Self::NumberArray(a), Self::NumberArray(b)) => Self::NumberArray(a.interpolate(b, t)),
            (Self::ColorArray(a), Self::ColorArray(b)) => Self::ColorArray(a.interpolate(b, t)),
            _ => self.clone(),
        }
    }

    /// Serializes this scalar as a style JSON [`FeatureValue`].
    #[must_use]
    pub fn to_feature_value(&self, enum_spec: Option<&EnumSpec>) -> FeatureValue {
        match self {
            Self::Bool(v) => v.make_value(),
            Self::Float(v) => v.make_value(),
            Self::Double(v) => v.make_value(),
            Self::Color(v) => v.make_value(),
            Self::Vec2(v) => v.make_value(),
            Self::Vec4(v) => v.make_value(),
            Self::Position(v) => v.make_value(),
            Self::Rotation(v) => v.make_value(),
            Self::LatLng(v) => v.make_value(),
            Self::Padding(v) => v.make_value(),
            Self::String(v) => v.make_value(),
            Self::Enum(idx) => {
                let name = enum_spec.and_then(|spec| spec.name(*idx)).unwrap_or("");
                FeatureValue::String(name.to_owned())
            }
            Self::FloatVec(v) => v.make_value(),
            Self::StringVec(v) => v.make_value(),
            Self::EnumVec(indices) => FeatureValue::Array(
                indices
                    .iter()
                    .map(|&idx| {
                        let name = enum_spec.and_then(|spec| spec.name(u16::from(idx))).unwrap_or("");
                        FeatureValue::String(name.to_owned())
                    })
                    .collect(),
            ),
            Self::NumberArray(v) => v.make_value(),
            Self::ColorArray(v) => v.make_value(),
            Self::Formatted(v) => v.make_value(),
            Self::Image(v) => v.make_value(),
            Self::VariableAnchorOffsetCollection(v) => v.make_value(),
        }
    }

    /// Converts this scalar to an expression [`ExprValue`].
    #[must_use]
    pub fn to_expression_value(&self, enum_spec: Option<&EnumSpec>) -> ExprValue {
        match self {
            Self::Bool(v) => v.to_expression_value(),
            Self::Float(v) => v.to_expression_value(),
            Self::Double(v) => v.to_expression_value(),
            Self::Color(v) => v.to_expression_value(),
            Self::Vec2(v) => v.to_expression_value(),
            Self::Vec4(v) => v.to_expression_value(),
            Self::Position(v) => v.to_expression_value(),
            Self::Rotation(v) => v.to_expression_value(),
            Self::LatLng(v) => v.to_expression_value(),
            Self::Padding(v) => v.to_expression_value(),
            Self::String(v) => v.to_expression_value(),
            Self::Enum(idx) => {
                let name = enum_spec.and_then(|spec| spec.name(*idx)).unwrap_or("");
                ExprValue::String(name.to_owned())
            }
            Self::FloatVec(v) => v.to_expression_value(),
            Self::StringVec(v) => v.to_expression_value(),
            Self::EnumVec(indices) => ExprValue::Array(
                indices
                    .iter()
                    .map(|&idx| {
                        let name = enum_spec.and_then(|spec| spec.name(u16::from(idx))).unwrap_or("");
                        ExprValue::String(name.to_owned())
                    })
                    .collect(),
            ),
            Self::NumberArray(v) => v.to_expression_value(),
            Self::ColorArray(v) => v.to_expression_value(),
            Self::Formatted(v) => v.to_expression_value(),
            Self::Image(v) => v.to_expression_value(),
            Self::VariableAnchorOffsetCollection(v) => v.to_expression_value(),
        }
    }

    /// Converts a style JSON constant `value` according to `spec`.
    pub(crate) fn from_convertible(
        spec: &PropertySpec,
        value: &Convertible<'_>,
        experimental_style: bool,
        error: &mut Error,
    ) -> Option<Self> {
        match spec.kind {
            ValueKind::Bool => convert::<bool>(value, error).map(Self::Bool),
            ValueKind::Float => convert::<f32>(value, error).map(Self::Float),
            ValueKind::Double => convert::<f64>(value, error).map(Self::Double),
            ValueKind::Color => convert::<Color>(value, error).map(Self::Color),
            ValueKind::Vec2 => convert::<[f32; 2]>(value, error).map(Self::Vec2),
            ValueKind::Vec4 => convert::<[f32; 4]>(value, error).map(Self::Vec4),
            ValueKind::Position => convert::<Position>(value, error).map(Self::Position),
            ValueKind::Rotation => convert::<Rotation>(value, error).map(Self::Rotation),
            ValueKind::LatLng => convert::<LatLng>(value, error).map(Self::LatLng),
            ValueKind::Padding => convert::<Padding>(value, error).map(Self::Padding),
            ValueKind::String => convert::<String>(value, error).map(Self::String),
            ValueKind::Enum => convert_enum(spec, value, experimental_style, error).map(Self::Enum),
            ValueKind::FloatVec => convert::<Vec<f32>>(value, error).map(Self::FloatVec),
            ValueKind::StringVec => convert::<Vec<String>>(value, error).map(Self::StringVec),
            ValueKind::EnumVec => convert_enum_vec(spec, value, error).map(Self::EnumVec),
            ValueKind::NumberArray => convert::<NumberArray>(value, error).map(Self::NumberArray),
            ValueKind::ColorArray => convert::<ColorArray>(value, error).map(Self::ColorArray),
            ValueKind::Formatted => convert::<Formatted>(value, error).map(Self::Formatted),
            ValueKind::Image => convert::<Image>(value, error).map(Self::Image),
            ValueKind::VariableAnchorOffsetCollection => {
                convert::<VariableAnchorOffsetCollection>(value, error).map(Self::VariableAnchorOffsetCollection)
            }
            ValueKind::ColorRamp => {
                error.message = "color ramp must be an expression".to_owned();
                None
            }
        }
    }

    /// Converts an evaluated expression [`ExprValue`] to a [`Scalar`]
    /// according to `spec`. When `fold_experimental` is true (constant
    /// folding at parse time), disallowed experimental enum variants fall back
    /// to variant `0`; when false (expression evaluation), they return `None`
    /// so the caller falls back to the expression/property default.
    #[must_use]
    pub(crate) fn from_expression_value(
        spec: &PropertySpec,
        value: &ExprValue,
        experimental_style: bool,
        fold_experimental: bool,
    ) -> Option<Self> {
        match spec.kind {
            ValueKind::Bool => from_expression_value::<bool>(value).map(Self::Bool),
            ValueKind::Float => from_expression_value::<f32>(value).map(Self::Float),
            ValueKind::Double => from_expression_value::<f64>(value).map(Self::Double),
            ValueKind::Color => from_expression_value::<Color>(value).map(Self::Color),
            ValueKind::Vec2 => from_expression_value::<[f32; 2]>(value).map(Self::Vec2),
            ValueKind::Vec4 => from_expression_value::<[f32; 4]>(value).map(Self::Vec4),
            ValueKind::Position => from_expression_value::<Position>(value).map(Self::Position),
            ValueKind::Rotation => from_expression_value::<Rotation>(value).map(Self::Rotation),
            ValueKind::LatLng => from_expression_value::<LatLng>(value).map(Self::LatLng),
            ValueKind::Padding => from_expression_value::<Padding>(value).map(Self::Padding),
            ValueKind::String => from_expression_value::<String>(value).map(Self::String),
            ValueKind::Enum => {
                let s = value.as_str()?;
                let idx = spec.enum_spec.as_ref()?.index_of(s)?;
                check_experimental_enum(spec, idx, experimental_style, fold_experimental).map(Self::Enum)
            }
            ValueKind::FloatVec => from_expression_value::<Vec<f32>>(value).map(Self::FloatVec),
            ValueKind::StringVec => from_expression_value::<Vec<String>>(value).map(Self::StringVec),
            ValueKind::EnumVec => {
                let ExprValue::Array(items) = value else {
                    return None;
                };
                let enum_spec = spec.enum_spec.as_ref()?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item.as_str()?;
                    let idx = enum_spec.index_of(s)?;
                    out.push(u8::try_from(idx).ok()?);
                }
                Some(Self::EnumVec(out))
            }
            ValueKind::NumberArray => from_expression_value::<NumberArray>(value).map(Self::NumberArray),
            ValueKind::ColorArray => from_expression_value::<ColorArray>(value).map(Self::ColorArray),
            ValueKind::Formatted => from_expression_value::<Formatted>(value).map(Self::Formatted),
            ValueKind::Image => from_expression_value::<Image>(value).map(Self::Image),
            ValueKind::VariableAnchorOffsetCollection => {
                from_expression_value::<VariableAnchorOffsetCollection>(value).map(Self::VariableAnchorOffsetCollection)
            }
            ValueKind::ColorRamp => None,
        }
    }

    /// Evaluates `expr` directly into a [`Scalar`] using typed evaluation
    /// paths where available to avoid intermediate `ExprValue` allocations.
    #[must_use]
    pub(crate) fn evaluate_expr(
        spec: &PropertySpec,
        expr: &Expr,
        context: &EvaluationContext<'_>,
        experimental_style: bool,
    ) -> Option<Self> {
        match spec.kind {
            ValueKind::Bool => bool::evaluate(expr, context).map(Self::Bool),
            ValueKind::Float => f32::evaluate(expr, context).map(Self::Float),
            ValueKind::Double => f64::evaluate(expr, context).map(Self::Double),
            ValueKind::Color => Color::evaluate(expr, context).map(Self::Color),
            ValueKind::Rotation => Rotation::evaluate(expr, context).map(Self::Rotation),
            ValueKind::String => String::evaluate(expr, context).map(Self::String),
            ValueKind::Enum => {
                let idx = spec.enum_spec.as_ref()?.evaluate(expr, context)?;
                check_experimental_enum(spec, idx, experimental_style, false).map(Self::Enum)
            }
            _ => {
                let val = expr.evaluate(context).ok()?;
                Self::from_expression_value(spec, &val, experimental_style, false)
            }
        }
    }

    /// Whether this is a value of `spec`'s property: of its kind, and where
    /// that is an enum, of its variants.
    #[must_use]
    pub(crate) fn matches_spec(&self, spec: &PropertySpec) -> bool {
        let variants = spec.enum_spec.as_ref().map_or(0, EnumSpec::len);
        self.kind() == spec.kind
            && match self {
                Self::Enum(index) => usize::from(*index) < variants,
                Self::EnumVec(indices) => indices.iter().all(|&index| usize::from(index) < variants),
                _ => true,
            }
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v.as_str()),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_enum_index(&self) -> Option<u16> {
        match self {
            Self::Enum(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_enum_vec(&self) -> Option<&[u8]> {
        match self {
            Self::EnumVec(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

fn check_experimental_enum(
    spec: &PropertySpec,
    idx: u16,
    experimental_style: bool,
    fold_experimental: bool,
) -> Option<u16> {
    if !experimental_style && spec.is_experimental_variant(idx) {
        return fold_experimental.then_some(0);
    }
    Some(idx)
}

/// What's wrong with `name`, which names no variant of `spec`'s enum.
pub(crate) fn unknown_variant_message(spec: &PropertySpec, name: &str) -> String {
    if spec.enum_spec.as_ref().is_some_and(EnumSpec::is_dynamic) {
        format!("invalid value '{name}' for enum property '{}'", spec.name)
    } else {
        "value must be a valid enumeration value".to_owned()
    }
}

fn convert_enum(
    spec: &PropertySpec,
    value: &Convertible<'_>,
    experimental_style: bool,
    error: &mut Error,
) -> Option<u16> {
    let Some(name) = value.as_str() else {
        error.message = "value must be a string".to_owned();
        return None;
    };
    if let Some(index) = spec.enum_spec.as_ref().and_then(|variants| variants.index_of(name)) {
        return check_experimental_enum(spec, index, experimental_style, true);
    }
    if spec.flags.contains(PropertyFlags::UNKNOWN_ENUM_FALLBACK) {
        return Some(0);
    }
    error.message = unknown_variant_message(spec, name);
    None
}

fn convert_enum_vec(spec: &PropertySpec, value: &Convertible<'_>, error: &mut Error) -> Option<Vec<u8>> {
    if !value.is_array() {
        error.message = "value must be an array".to_owned();
        return None;
    }
    let len = value.array_length();
    let mut result = Vec::with_capacity(len);
    for i in 0..len {
        let member = value.array_member(i);
        let Some(name) = member.as_str() else {
            error.message = "value must be a string".to_owned();
            return None;
        };
        let index = spec.enum_spec.as_ref().and_then(|variants| variants.index_of(name));
        let Some(index) = index.and_then(|index| u8::try_from(index).ok()) else {
            error.message = unknown_variant_message(spec, name);
            return None;
        };
        result.push(index);
    }
    Some(result)
}

/// Bridge between a concrete Rust style value type and [`Scalar`], enabling
/// zero-copy borrowing and direct expression evaluation in typed views.
pub trait ScalarType: Sized + Clone + Default + ValueConverter + 'static {
    const KIND: ValueKind;

    /// Borrows `Self` directly from `scalar` without cloning or boxing.
    fn borrow_scalar(scalar: &Scalar) -> Option<&Self>;

    /// Clones `Self` out of `scalar`.
    #[inline]
    #[must_use]
    fn from_scalar(scalar: &Scalar) -> Option<Self> {
        Self::borrow_scalar(scalar).cloned()
    }

    /// Wraps `self` into a [`Scalar`].
    fn into_scalar(self) -> Scalar;

    /// Static fallback reference used only if a view reads a mismatched slot.
    fn default_ref() -> &'static Self;
}

/// Marker trait for `#[repr(u8)]` style enums stored inside `Scalar::EnumVec`.
pub trait StyleEnum: Copy + Default + 'static {
    fn from_u8(index: u8) -> Option<Self>;
}

macro_rules! impl_scalar_type {
    ($($ty:ty, $variant:ident, $default:expr;)*) => {$(
        impl ScalarType for $ty {
            const KIND: ValueKind = ValueKind::$variant;

            #[inline]
            fn borrow_scalar(scalar: &Scalar) -> Option<&Self> {
                match scalar {
                    Scalar::$variant(v) => Some(v),
                    _ => None,
                }
            }

            #[inline]
            fn into_scalar(self) -> Scalar {
                Scalar::$variant(self)
            }

            #[inline]
            fn default_ref() -> &'static Self {
                static DEFAULT: $ty = $default;
                &DEFAULT
            }
        }
    )*};
}

impl_scalar_type! {
    bool, Bool, false;
    f32, Float, 0.0;
    f64, Double, 0.0;
    Color, Color, Color::rgba(0.0, 0.0, 0.0, 0.0);
    [f32; 2], Vec2, [0.0; 2];
    [f32; 4], Vec4, [0.0; 4];
    Position, Position, Position::ZERO;
    Rotation, Rotation, Rotation::ZERO;
    LatLng, LatLng, LatLng::ZERO;
    Padding, Padding, Padding::uniform(0.0);
    String, String, String::new();
    Vec<f32>, FloatVec, Vec::new();
    Vec<String>, StringVec, Vec::new();
    NumberArray, NumberArray, NumberArray::empty();
    ColorArray, ColorArray, ColorArray::empty();
    Formatted, Formatted, Formatted::empty();
    Image, Image, Image::empty();
    VariableAnchorOffsetCollection, VariableAnchorOffsetCollection, VariableAnchorOffsetCollection::empty();
}
