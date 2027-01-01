//! Runtime-defined style layer types ([`DynamicStyleLayerType`]) validated from
//! [`DynamicLayerDesc`] and backed by the exact same [`LayerSchema`],
//! [`LayerStyle`](crate::layer::LayerStyle), [`PropValue`](crate::property::PropValue),
//! and [`EvaluatedProperties`](crate::property::EvaluatedProperties) as
//! built-in layers.

use std::borrow::Cow;
use std::sync::Arc;

use crate::collections::VecSet;
use crate::color::Color;
use crate::geo::LatLng;
use crate::hash::HashSet;
use crate::layer::{LayerTypeInfo, PropertyScope, SourceKind, StyleLayerType};
use crate::property::scalar::{ConstDefault, EnumSpec, Scalar, ValueKind};
use crate::property::schema::{
    LayerSchema, MAX_DATA_DRIVEN_PROPERTIES, MAX_PROPERTIES, PropertyFlags, PropertySpec, SchemaError,
};
use crate::types::Rotation;

/// Maximum number of properties (paint + layout) in a dynamic layer type.
pub const MAX_DYNAMIC_PROPERTIES: usize = MAX_PROPERTIES;

/// Maximum number of data-driven paint properties.
pub const MAX_DYNAMIC_DATA_DRIVEN_PAINT: usize = MAX_DATA_DRIVEN_PROPERTIES;

/// Maximum number of variants of an enum property, whose values are `u16`
/// indices.
pub const MAX_ENUM_VARIANTS: usize = u16::MAX as usize + 1;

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
    #[must_use]
    pub fn value_kind(&self) -> ValueKind {
        match self {
            Self::Float(_) => ValueKind::Float,
            Self::Bool(_) => ValueKind::Bool,
            Self::Color(_) => ValueKind::Color,
            Self::Vec2(_) => ValueKind::Vec2,
            Self::LatLng(_) => ValueKind::LatLng,
            Self::Rotation(_) => ValueKind::Rotation,
            Self::String(_) => ValueKind::String,
            Self::Enum { .. } => ValueKind::Enum,
            Self::Map(inner) => inner.value_kind(),
        }
    }

    /// Whether values of this type interpolate between stops/transitions.
    #[must_use]
    pub fn is_interpolated(&self) -> bool {
        self.value_kind().is_interpolated_default()
    }

    /// Whether a paint property of this type can be bound as a vertex attribute
    /// in dynamic paint binders (`Float`, `Color`, `Vec2`, `Rotation`, `Enum`,
    /// `Bool`, or a `Map` of any of those).
    #[must_use]
    pub fn supports_paint_binder(&self) -> bool {
        self.value_kind().supports_paint_binder()
    }

    /// Whether a paint property of this type transitions by default.
    #[must_use]
    pub fn default_transitions(&self) -> bool {
        self.value_kind().default_transitions()
    }

    /// The default of `property` and its enum's variants, or for a map, those
    /// of its entries.
    fn to_const_default(&self, property: &str) -> Result<(ConstDefault, Option<EnumSpec>), DynamicLayerError> {
        let value = match self {
            Self::Float(v) => Scalar::Float(*v),
            Self::Bool(v) => Scalar::Bool(*v),
            Self::Color(v) => Scalar::Color(*v),
            Self::Vec2(v) => Scalar::Vec2(*v),
            Self::LatLng(v) => Scalar::LatLng(*v),
            Self::Rotation(v) => Scalar::Rotation(*v),
            Self::String(v) => return Ok((ConstDefault::Str(v.clone()), None)),
            Self::Enum { variants, default } => {
                let index = u16::try_from(*default).map_err(|_| DynamicLayerError::InvalidEnumDefault {
                    property: property.to_owned(),
                    default: *default,
                    count: variants.len(),
                })?;
                let variants = EnumSpec::Dynamic(variants.clone());
                return Ok((ConstDefault::Value(Scalar::Enum(index)), Some(variants)));
            }
            Self::Map(inner) => return inner.to_const_default(property),
        };
        Ok((ConstDefault::Value(value), None))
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

/// Where a plugin resource URL comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, mln_wire::Wire)]
pub enum UrlOrigin {
    /// Written in the style, so it may name a local file.
    Style,
    /// Can come from tile feature data, so it can't name a local file.
    TileData,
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
    /// Set when the property's value is the URL of a file the layer loads.
    pub resource: Option<ResourceSpec>,
    /// Whether this paint property interpolates across style transitions.
    pub transitions: bool,
}

impl DynamicPropertyDesc {
    fn to_spec(&self) -> Result<PropertySpec, DynamicLayerError> {
        let is_map = matches!(self.default, DynamicDefault::Map(_));
        let (default, enum_spec) = self.default.to_const_default(&self.name)?;
        let mut flags = PropertyFlags::SETTLE_FEATURE_TRANSITIONS;
        if self.data_driven {
            flags |= PropertyFlags::DATA_DRIVEN;
        }
        if self.default.is_interpolated() {
            flags |= PropertyFlags::INTERPOLATED;
        }
        if self.transitions {
            flags |= PropertyFlags::TRANSITIONS;
        }
        if is_map {
            flags |= PropertyFlags::IS_MAP;
        }
        if self.paint_lays_out {
            flags |= PropertyFlags::PAINT_LAYS_OUT;
        }
        Ok(PropertySpec {
            name: self.name.clone(),
            scope: self.scope,
            kind: self.default.value_kind(),
            flags,
            derived_from: None,
            experimental_enum_from: None,
            default,
            enum_spec,
            attribute: self.attribute,
            resource: self.resource,
        })
    }
}

/// Schema description of a runtime-defined style layer type.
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
    #[error("enum property '{property}' has {count} variants, exceeding the limit of {MAX_ENUM_VARIANTS}")]
    TooManyEnumVariants { property: String, count: usize },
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
    #[error(transparent)]
    InvalidSchema(#[from] SchemaError),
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
    if variants.len() > MAX_ENUM_VARIANTS {
        return Err(DynamicLayerError::TooManyEnumVariants { property: prop_name.to_owned(), count: variants.len() });
    }
    if (default as usize) >= variants.len() {
        return Err(DynamicLayerError::InvalidEnumDefault {
            property: prop_name.to_owned(),
            default,
            count: variants.len(),
        });
    }
    let mut seen_variants = HashSet::<&str>::default();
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

/// A validated, reference-counted runtime-defined style layer type that
/// implements [`StyleLayerType`] via [`LayerSchema`].
#[derive(Clone, Debug)]
pub struct DynamicStyleLayerType(Arc<LayerSchema>);

impl DynamicStyleLayerType {
    /// Validates `desc` and constructs a [`DynamicStyleLayerType`].
    pub fn new(desc: DynamicLayerDesc) -> Result<Self, DynamicLayerError> {
        validate_dynamic_layer_desc(&desc)?;

        let mut paint_specs = Vec::new();
        let mut layout_specs = Vec::new();
        for prop in &desc.properties {
            let spec = prop.to_spec()?;
            match prop.scope {
                PropertyScope::Paint => paint_specs.push(spec),
                PropertyScope::Layout => layout_specs.push(spec),
            }
        }
        let mut schema = LayerSchema::dynamic(desc.info, paint_specs, layout_specs)?;
        schema.reports_bucket_elevation = desc.reports_content_elevation;
        Ok(Self(Arc::new(schema)))
    }

    #[must_use]
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    /// Whether the layout of the type's tiles reads files
    /// ([`ResourceUse::lays_out`]).
    #[must_use]
    pub fn lays_out_resources(&self) -> bool {
        self.0.layout.properties().iter().any(|prop| prop.resource.is_some_and(|spec| spec.usage.lays_out()))
    }

    #[must_use]
    pub fn info(&self) -> &LayerTypeInfo {
        &self.0.info
    }

    #[must_use]
    pub fn name(&self) -> &str {
        self.0.info.name()
    }

    #[must_use]
    pub fn paint_properties(&self) -> &[PropertySpec] {
        self.0.paint.properties()
    }

    #[must_use]
    pub fn layout_properties(&self) -> &[PropertySpec] {
        self.0.layout.properties()
    }

    #[must_use]
    pub fn paint_property(&self, slot: usize) -> Option<&PropertySpec> {
        self.0.paint.get(slot)
    }

    #[must_use]
    pub fn find_property(&self, name: &str) -> Option<(PropertyScope, usize)> {
        self.0.find(name, None)
    }
}

impl StyleLayerType for DynamicStyleLayerType {
    fn schema(&self) -> &LayerSchema {
        &self.0
    }
}

#[cfg(test)]
#[path = "dynamic_test.rs"]
mod tests;
