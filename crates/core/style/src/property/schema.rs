//! Unified property schemas ([`PropertyFlags`], [`PropertySpec`],
//! [`PropertySetSchema`], [`LayerSchema`]) shared by built-in layers, light,
//! sky, and runtime-defined dynamic plugin layers.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

use crate::conversion::Error;
use crate::feature::{Value, ValueObject};
use crate::layer::dynamic::{MAX_ENUM_VARIANTS, ResourceSpec};
use crate::layer::{LayerTypeInfo, PropertyScope, SourceKind};
use crate::property::scalar::{ConstDefault, EnumSpec, Scalar, ScalarType, ValueKind};
use crate::sort;

/// Behavioral flags describing how a property parses, lays out, transitions,
/// and evaluates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PropertyFlags(u16);

impl PropertyFlags {
    pub const NONE: Self = Self(0);
    /// Feature-dependent expressions allowed.
    pub const DATA_DRIVEN: Self = Self(1 << 0);
    /// String constants containing `{token}` are converted to expressions.
    pub const TOKENS: Self = Self(1 << 1);
    /// Formatted text sections can override this paint property.
    pub const OVERRIDABLE: Self = Self(1 << 2);
    /// Cross-fades across integer zooms (`cross-faded` or `cross-faded-data-driven`).
    pub const CROSS_FADED: Self = Self(1 << 3);
    /// Cross-fades when feature-constant, else evaluates per feature (`line-dasharray`).
    pub const CROSS_FADED_OR_DATA_DRIVEN: Self = Self(1 << 4);
    /// Legacy functions may interpolate between stops.
    pub const INTERPOLATED: Self = Self(1 << 5);
    /// Expressions may read `["elevation"]`.
    pub const ELEVATION: Self = Self(1 << 6);
    /// Paint property participates in style transitions.
    pub const TRANSITIONS: Self = Self(1 << 7);
    /// Keyed map property (`{ "<key>": <value>, ... }`).
    pub const IS_MAP: Self = Self(1 << 8);
    /// Layout property read only from unevaluated style, never evaluated into buckets.
    pub const UNEVALUATED: Self = Self(1 << 9);
    /// Evaluated at integer zoom (`parameters.z.floor()`), e.g. `line-floor-width`.
    pub const INTEGER_ZOOM: Self = Self(1 << 10);
    /// Any change to this paint property requires tile relayout (dynamic plugins).
    pub const PAINT_LAYS_OUT: Self = Self(1 << 11);
    /// Unknown enum strings fall back to variant `0` instead of failing conversion.
    pub const UNKNOWN_ENUM_FALLBACK: Self = Self(1 << 12);
    /// Keyed map uses paint-row semantics (preserves per-feature transitions,
    /// missing rows have no default, e.g. `text-override-colors`).
    pub const PAINT_ROWS_MAP: Self = Self(1 << 13);
    /// Per-feature transitions settle immediately (dynamic plugin layers).
    pub const SETTLE_FEATURE_TRANSITIONS: Self = Self(1 << 14);

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether this property is `cross-faded-data-driven` in the style spec:
    /// its values (patterns and dash arrays) are dependencies of tile layout,
    /// so any change lays the layer out again and camera/feature-state
    /// expressions are disallowed.
    #[inline]
    #[must_use]
    pub const fn is_cross_faded_data_driven(self) -> bool {
        (self.contains(Self::CROSS_FADED) && self.contains(Self::DATA_DRIVEN))
            || self.contains(Self::CROSS_FADED_OR_DATA_DRIVEN)
    }
}

impl std::ops::BitOr for PropertyFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for PropertyFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Complete specification of a single style property. Single source of truth
/// for parsing, layout diffing, transitions, evaluation, wire validation, and
/// dynamic paint binders.
#[derive(Clone, Debug, PartialEq)]
pub struct PropertySpec {
    pub name: Cow<'static, str>,
    pub scope: PropertyScope,
    pub kind: ValueKind,
    pub flags: PropertyFlags,
    /// For derived paint properties (e.g. `line-floor-width`), the source
    /// paint slot whose value and transition options it mirrors.
    pub derived_from: Option<u8>,
    /// For enums with trailing experimental variants (e.g.
    /// `fill-extrusion-roof-shape`), the first experimental variant index.
    pub experimental_enum_from: Option<u8>,
    pub default: ConstDefault,
    pub enum_spec: Option<EnumSpec>,
    /// Shader vertex attribute name for dynamic paint binders.
    pub attribute: Option<&'static str>,
    /// Resource loading specification for URL-valued plugin properties.
    pub resource: Option<ResourceSpec>,
}

impl PropertySpec {
    const fn new(
        name: &'static str,
        scope: PropertyScope,
        kind: ValueKind,
        default: ConstDefault,
        enum_spec: Option<EnumSpec>,
    ) -> Self {
        Self {
            name: Cow::Borrowed(name),
            scope,
            kind,
            flags: PropertyFlags::NONE,
            derived_from: None,
            experimental_enum_from: None,
            default,
            enum_spec,
            attribute: None,
            resource: None,
        }
    }

    #[must_use]
    pub const fn paint(name: &'static str, kind: ValueKind, default: ConstDefault) -> Self {
        Self::new(name, PropertyScope::Paint, kind, default, None)
    }

    #[must_use]
    pub const fn layout(name: &'static str, kind: ValueKind, default: ConstDefault) -> Self {
        Self::new(name, PropertyScope::Layout, kind, default, None)
    }

    #[must_use]
    pub const fn paint_enum(name: &'static str, default: u16, variants: EnumSpec) -> Self {
        let default = ConstDefault::Value(Scalar::Enum(default));
        Self::new(name, PropertyScope::Paint, ValueKind::Enum, default, Some(variants))
    }

    #[must_use]
    pub const fn layout_enum(name: &'static str, default: u16, variants: EnumSpec) -> Self {
        let default = ConstDefault::Value(Scalar::Enum(default));
        Self::new(name, PropertyScope::Layout, ValueKind::Enum, default, Some(variants))
    }

    #[must_use]
    pub const fn layout_enum_vec(name: &'static str, variants: EnumSpec) -> Self {
        let default = ConstDefault::Value(Scalar::EnumVec(Vec::new()));
        Self::new(name, PropertyScope::Layout, ValueKind::EnumVec, default, Some(variants))
    }

    #[must_use]
    pub const fn with_flags(mut self, flags: PropertyFlags) -> Self {
        self.flags = flags;
        self
    }

    #[must_use]
    pub const fn with_experimental_enum_from(mut self, from: u8) -> Self {
        self.experimental_enum_from = Some(from);
        self
    }

    #[must_use]
    pub const fn with_derived_from(mut self, slot: u8) -> Self {
        self.derived_from = Some(slot);
        self
    }

    #[inline]
    #[must_use]
    pub const fn name(&self) -> &str {
        match &self.name {
            Cow::Borrowed(name) => name,
            Cow::Owned(name) => name.as_str(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_derived(&self) -> bool {
        self.derived_from.is_some()
    }

    /// Whether `index` is an enum variant that only an experimental style
    /// accepts.
    #[inline]
    #[must_use]
    pub(crate) fn is_experimental_variant(&self, index: u16) -> bool {
        self.experimental_enum_from.is_some_and(|from| index >= u16::from(from))
    }

    #[inline]
    #[must_use]
    pub const fn is_data_driven(&self) -> bool {
        self.flags.contains(PropertyFlags::DATA_DRIVEN)
    }

    #[inline]
    #[must_use]
    pub const fn is_map(&self) -> bool {
        self.flags.contains(PropertyFlags::IS_MAP)
    }

    #[inline]
    #[must_use]
    pub const fn resource_kind(&self) -> Option<u32> {
        match self.resource {
            Some(spec) => Some(spec.kind),
            None => None,
        }
    }
}

/// The most properties a [`PropertySetSchema`] holds: `by_name` and
/// `derived_from` index them with a `u8`.
pub const MAX_PROPERTIES: usize = 256;

/// The most data-driven paint properties a [`PropertySetSchema`] holds: a
/// `u64` has a bit for each
/// ([`constants_mask`](crate::property::EvaluatedProperties::constants_mask)).
pub const MAX_DATA_DRIVEN_PROPERTIES: usize = 64;

/// Why the properties of a [`PropertySetSchema`] or a [`LayerSchema`] don't
/// make one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchemaError {
    /// More than [`MAX_PROPERTIES`].
    TooManyProperties,
    /// More than [`MAX_DATA_DRIVEN_PROPERTIES`] of them paint properties.
    TooManyDataDrivenProperties,
    /// A derived property comes before a styled one.
    DerivedBeforeStyled,
    /// A derived property's source isn't a styled property of its kind.
    InvalidDerivedSource,
    /// A property's default is of another kind than the property.
    InvalidDefault,
    /// An enum property has no variants, or more than [`MAX_ENUM_VARIANTS`].
    InvalidEnumVariants,
    /// An enum property's default isn't one of its variants.
    InvalidEnumDefault,
    /// The name index doesn't list each styled property once, in name order.
    InvalidNameIndex,
    /// Two properties have the same name.
    DuplicateName,
    /// A layout property in a paint schema, a paint property in a layout
    /// schema, or a derived layout property.
    WrongScope,
    /// A property has the name of a paint property's `-transition`.
    TransitionNameCollision,
}

impl SchemaError {
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::TooManyProperties => "a schema has more than 256 properties",
            Self::TooManyDataDrivenProperties => "a schema has more than 64 data-driven paint properties",
            Self::DerivedBeforeStyled => "a schema's derived properties must follow its styled ones",
            Self::InvalidDerivedSource => "a derived property's source must be a styled property of the same kind",
            Self::InvalidDefault => "a property's default is of another kind than the property",
            Self::InvalidEnumVariants => "an enum property must have between 1 and 65536 variants",
            Self::InvalidEnumDefault => "an enum property's default must be one of its variants",
            Self::InvalidNameIndex => "a schema's name index must list each styled property once, in name order",
            Self::DuplicateName => "two properties have the same name",
            Self::WrongScope => "a property is in the schema of the other scope",
            Self::TransitionNameCollision => "a property has the name of a paint property's transition",
        }
    }
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for SchemaError {}

/// Ordered schema of one property set (paint or layout, or light/sky).
/// `const`-constructible for static built-ins and `Vec`-backed for dynamic
/// plugins.
///
/// Derived properties (where `derived_from.is_some()`) follow all styled
/// properties, mirror one of them, and can't be found by name. Each
/// constructor checks this and the limits of [`SchemaError`].
#[derive(Clone, Debug, PartialEq)]
pub struct PropertySetSchema {
    properties: Cow<'static, [PropertySpec]>,
    /// Slot indices of styled properties (excluding derived), sorted by name.
    by_name: Cow<'static, [u8]>,
}

impl PropertySetSchema {
    pub const EMPTY: Self = Self { properties: Cow::Borrowed(&[]), by_name: Cow::Borrowed(&[]) };

    /// Constructs a schema of static properties. `by_name` indexes the styled
    /// ones in name order, as [`sorted_by_name`](Self::sorted_by_name) does.
    /// [`static_property_set_schema!`](crate::static_property_set_schema)
    /// makes an invalid one fail to compile.
    pub const fn try_static_new(
        properties: &'static [PropertySpec],
        by_name: &'static [u8],
    ) -> Result<Self, SchemaError> {
        match validate_properties(properties, by_name) {
            Ok(()) => Ok(Self { properties: Cow::Borrowed(properties), by_name: Cow::Borrowed(by_name) }),
            Err(error) => Err(error),
        }
    }

    /// The same schema, borrowing this one's properties.
    #[must_use]
    pub const fn borrowed(&'static self) -> Self {
        let by_name = match &self.by_name {
            Cow::Borrowed(by_name) => by_name,
            Cow::Owned(by_name) => by_name.as_slice(),
        };
        Self { properties: Cow::Borrowed(self.properties()), by_name: Cow::Borrowed(by_name) }
    }

    /// The slots of `properties`, none of them derived, in name order.
    #[must_use]
    pub const fn sorted_by_name<const N: usize>(properties: &[PropertySpec; N]) -> [u8; N] {
        const { assert!(N <= MAX_PROPERTIES, "a schema has more than 256 properties") };
        let mut slots = [0; N];
        let mut count = 0;
        while count < N {
            let mut at = count;
            while at > 0
                && matches!(
                    const_cmp(properties[count].name(), properties[slots[at - 1] as usize].name()),
                    Ordering::Less
                )
            {
                slots[at] = slots[at - 1];
                at -= 1;
            }
            slots[at] = count as u8;
            count += 1;
        }
        slots
    }

    /// Constructs a schema from runtime-registered properties, computing
    /// `by_name`.
    pub fn dynamic(properties: Vec<PropertySpec>) -> Result<Self, SchemaError> {
        let mut by_name: Vec<u8> = properties
            .iter()
            .enumerate()
            .filter(|(_, spec)| !spec.is_derived())
            .filter_map(|(i, _)| u8::try_from(i).ok())
            .collect();
        sort::sort_by(&mut by_name, |&a, &b| properties[usize::from(a)].name.cmp(&properties[usize::from(b)].name));
        validate_properties(&properties, &by_name)?;
        Ok(Self { properties: Cow::Owned(properties), by_name: Cow::Owned(by_name) })
    }

    /// Total number of properties, including derived properties.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.properties().len()
    }

    /// Number of style-settable properties (excluding derived properties).
    #[inline]
    #[must_use]
    pub const fn styled_len(&self) -> usize {
        match &self.by_name {
            Cow::Borrowed(by_name) => by_name.len(),
            Cow::Owned(by_name) => by_name.len(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.properties().is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn properties(&self) -> &[PropertySpec] {
        match &self.properties {
            Cow::Borrowed(properties) => properties,
            Cow::Owned(properties) => properties.as_slice(),
        }
    }

    /// Slice of style-settable properties (all derived properties sit at the end).
    #[inline]
    #[must_use]
    pub const fn styled_properties(&self) -> &[PropertySpec] {
        self.properties().split_at(self.styled_len()).0
    }

    #[inline]
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&PropertySpec> {
        self.properties.get(slot)
    }

    /// The default of the property at `slot`, or `T`'s own default where the
    /// slot holds no `T`.
    #[must_use]
    pub fn default_value<T: ScalarType>(&self, slot: usize) -> T {
        self.get(slot).and_then(|spec| spec.default.value()).unwrap_or_default()
    }

    /// Binary search for a styled property slot by its style-spec name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<usize> {
        let by_name = self.by_name.as_ref();
        let (&first, &last) = (by_name.first()?, by_name.last()?);
        let name_of = |slot: u8| self.properties[usize::from(slot)].name.as_ref();
        if name < name_of(first) || name > name_of(last) {
            return None;
        }
        let index = by_name.binary_search_by(|&slot| name_of(slot).cmp(name)).ok()?;
        Some(usize::from(by_name[index]))
    }

    /// Resolves `name` to `(slot, is_transition)` for a paint set.
    #[must_use]
    pub fn resolve_paint(&self, name: &str) -> Option<(usize, bool)> {
        if let Some(slot) = self.find(name) {
            return Some((slot, false));
        }
        let base = name.strip_suffix(TRANSITION_SUFFIX)?;
        let slot = self.find(base)?;
        Some((slot, true))
    }

    /// Every accepted name for this paint set: each styled property followed
    /// by its `<name>-transition`.
    pub fn paint_names(&self) -> impl Iterator<Item = String> + '_ {
        self.styled_properties()
            .iter()
            .flat_map(|spec| [spec.name.as_ref().to_owned(), format!("{}{TRANSITION_SUFFIX}", spec.name)])
    }
}

/// Complete schema of a style layer type (built-in or dynamic plugin). Each
/// constructor checks that a property name, or a paint property's
/// `-transition`, names one thing.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LayerSchema {
    pub info: LayerTypeInfo,
    pub paint: PropertySetSchema,
    pub layout: PropertySetSchema,
    /// Whether buckets can rebuild data-driven paint from indexed features.
    pub repaint_rows: bool,
    /// Whether the layer's filters may read the camera.
    pub filter_reads_camera: bool,
    /// Whether tile buckets report content elevation even without a built-in
    /// elevation property.
    pub reports_bucket_elevation: bool,
}

impl LayerSchema {
    /// Constructs the schema of a layer type named `name`
    /// ([`LayerTypeInfo`]) from static properties and their name indices
    /// ([`PropertySetSchema::try_static_new`]).
    /// [`static_layer_schema!`](crate::static_layer_schema) makes an invalid
    /// one fail to compile.
    pub const fn try_static_new(
        name: &'static str,
        source: SourceKind,
        from_json: bool,
        paint: &'static [PropertySpec],
        paint_by_name: &'static [u8],
        layout: &'static [PropertySpec],
        layout_by_name: &'static [u8],
    ) -> Result<Self, SchemaError> {
        if let Err(error) = validate_properties(paint, paint_by_name) {
            return Err(error);
        }
        if let Err(error) = validate_properties(layout, layout_by_name) {
            return Err(error);
        }
        if let Err(error) = validate_layer(paint, layout) {
            return Err(error);
        }
        Ok(Self::unchecked(
            LayerTypeInfo::borrowed(name, source, from_json),
            PropertySetSchema { properties: Cow::Borrowed(paint), by_name: Cow::Borrowed(paint_by_name) },
            PropertySetSchema { properties: Cow::Borrowed(layout), by_name: Cow::Borrowed(layout_by_name) },
        ))
    }

    /// The same schema, borrowing this one's name and properties.
    #[must_use]
    pub const fn borrowed(&'static self) -> Self {
        let name = match &self.info.name {
            Cow::Borrowed(name) => name,
            Cow::Owned(name) => name.as_str(),
        };
        Self {
            info: LayerTypeInfo::borrowed(name, self.info.source, self.info.from_json),
            paint: self.paint.borrowed(),
            layout: self.layout.borrowed(),
            repaint_rows: self.repaint_rows,
            filter_reads_camera: self.filter_reads_camera,
            reports_bucket_elevation: self.reports_bucket_elevation,
        }
    }

    /// Constructs a schema from the schemas of its two scopes.
    pub fn try_new(
        info: LayerTypeInfo,
        paint: PropertySetSchema,
        layout: PropertySetSchema,
    ) -> Result<Self, SchemaError> {
        validate_layer(paint.properties(), layout.properties())?;
        Ok(Self::unchecked(info, paint, layout))
    }

    /// Constructs a schema from runtime-registered properties.
    pub fn dynamic(
        info: LayerTypeInfo,
        paint: Vec<PropertySpec>,
        layout: Vec<PropertySpec>,
    ) -> Result<Self, SchemaError> {
        Self::try_new(info, PropertySetSchema::dynamic(paint)?, PropertySetSchema::dynamic(layout)?)
    }

    const fn unchecked(info: LayerTypeInfo, paint: PropertySetSchema, layout: PropertySetSchema) -> Self {
        Self { info, paint, layout, repaint_rows: false, filter_reads_camera: false, reports_bucket_elevation: false }
    }

    /// Sets [`repaint_rows`](Self::repaint_rows).
    #[must_use]
    pub const fn with_repaint_rows(mut self) -> Self {
        self.repaint_rows = true;
        self
    }

    /// Sets [`filter_reads_camera`](Self::filter_reads_camera).
    #[must_use]
    pub const fn with_filter_reading_camera(mut self) -> Self {
        self.filter_reads_camera = true;
        self
    }

    /// Whether `self` and `other` are the schema of one layer type, so that
    /// the values of a layer of one can be read by the slots of the other. A
    /// shared type name alone doesn't make them so.
    #[must_use]
    pub fn same_schema(&self, other: &Self) -> bool {
        std::ptr::eq(self, other) || self == other
    }

    /// Resolves `name` (optionally restricted to `scope`) to
    /// `(scope, slot, is_transition)`.
    #[must_use]
    pub fn resolve(&self, name: &str, scope: Option<PropertyScope>) -> Option<(PropertyScope, usize, bool)> {
        if scope != Some(PropertyScope::Layout)
            && let Some(slot) = self.paint.find(name)
        {
            return Some((PropertyScope::Paint, slot, false));
        }
        if scope != Some(PropertyScope::Paint)
            && let Some(slot) = self.layout.find(name)
        {
            return Some((PropertyScope::Layout, slot, false));
        }
        if scope != Some(PropertyScope::Layout)
            && let Some(base) = name.strip_suffix(TRANSITION_SUFFIX)
            && let Some(slot) = self.paint.find(base)
        {
            return Some((PropertyScope::Paint, slot, true));
        }
        None
    }

    /// Finds a styled property by `name` (optionally restricted to `scope`).
    #[must_use]
    pub fn find(&self, name: &str, scope: Option<PropertyScope>) -> Option<(PropertyScope, usize)> {
        if scope != Some(PropertyScope::Layout)
            && let Some(slot) = self.paint.find(name)
        {
            return Some((PropertyScope::Paint, slot));
        }
        if scope != Some(PropertyScope::Paint)
            && let Some(slot) = self.layout.find(name)
        {
            return Some((PropertyScope::Layout, slot));
        }
        None
    }

    /// Every styled property in spec order: paint properties, then layout
    /// properties.
    pub fn styled_properties(&self) -> impl Iterator<Item = &PropertySpec> {
        self.paint.styled_properties().iter().chain(self.layout.styled_properties())
    }
}

/// What a paint property's name ends in where it names the transition.
const TRANSITION_SUFFIX: &str = "-transition";

/// The [`PropertySetSchema`] that
/// [`PropertySetSchema::try_static_new`](crate::property::PropertySetSchema::try_static_new)
/// makes of its arguments, which are constants: an invalid one fails to
/// compile.
#[macro_export]
macro_rules! static_property_set_schema {
    ($($arg:expr),* $(,)?) => {
        const {
            // A `const` can't move the schema out of the `Result`, whose
            // destructor it can't run.
            static SCHEMA: Result<$crate::property::PropertySetSchema, $crate::property::SchemaError> =
                $crate::property::PropertySetSchema::try_static_new($($arg),*);
            match &SCHEMA {
                Ok(schema) => schema.borrowed(),
                Err(error) => panic!("{}", error.message()),
            }
        }
    };
}

/// The [`LayerSchema`] that
/// [`LayerSchema::try_static_new`](crate::property::LayerSchema::try_static_new)
/// makes of its arguments, which are constants: an invalid one fails to
/// compile.
#[macro_export]
macro_rules! static_layer_schema {
    ($($arg:expr),* $(,)?) => {
        const {
            // A `const` can't move the schema out of the `Result`, whose
            // destructor it can't run.
            static SCHEMA: Result<$crate::property::LayerSchema, $crate::property::SchemaError> =
                $crate::property::LayerSchema::try_static_new($($arg),*);
            match &SCHEMA {
                Ok(schema) => schema.borrowed(),
                Err(error) => panic!("{}", error.message()),
            }
        }
    };
}

/// Whether `properties`, whose styled ones `by_name` lists, make a
/// [`PropertySetSchema`].
const fn validate_properties(properties: &[PropertySpec], by_name: &[u8]) -> Result<(), SchemaError> {
    if properties.len() > MAX_PROPERTIES {
        return Err(SchemaError::TooManyProperties);
    }
    let mut styled = 0;
    while styled < properties.len() && !properties[styled].is_derived() {
        styled += 1;
    }
    let mut data_driven = 0;
    let mut slot = 0;
    while slot < properties.len() {
        let spec = &properties[slot];
        if matches!(spec.scope, PropertyScope::Paint) && spec.is_data_driven() {
            data_driven += 1;
        }
        if spec.default.kind() as u8 != spec.kind as u8 {
            return Err(SchemaError::InvalidDefault);
        }
        if let Err(error) = validate_enum(spec) {
            return Err(error);
        }
        if slot >= styled {
            let Some(source) = spec.derived_from else {
                return Err(SchemaError::DerivedBeforeStyled);
            };
            if source as usize >= styled || properties[source as usize].kind as u8 != spec.kind as u8 {
                return Err(SchemaError::InvalidDerivedSource);
            }
        }
        slot += 1;
    }
    if data_driven > MAX_DATA_DRIVEN_PROPERTIES {
        return Err(SchemaError::TooManyDataDrivenProperties);
    }
    if by_name.len() != styled {
        return Err(SchemaError::InvalidNameIndex);
    }
    let mut i = 0;
    while i < by_name.len() {
        if by_name[i] as usize >= styled {
            return Err(SchemaError::InvalidNameIndex);
        }
        if i > 0 {
            match const_cmp(properties[by_name[i - 1] as usize].name(), properties[by_name[i] as usize].name()) {
                Ordering::Less => {}
                // The same slot twice, or two slots of one name.
                Ordering::Equal if by_name[i - 1] != by_name[i] => return Err(SchemaError::DuplicateName),
                Ordering::Equal | Ordering::Greater => return Err(SchemaError::InvalidNameIndex),
            }
        }
        i += 1;
    }
    Ok(())
}

/// Whether the paint and layout properties make a [`LayerSchema`].
const fn validate_layer(paint: &[PropertySpec], layout: &[PropertySpec]) -> Result<(), SchemaError> {
    let mut i = 0;
    while i < layout.len() {
        if !matches!(layout[i].scope, PropertyScope::Layout) || layout[i].is_derived() {
            return Err(SchemaError::WrongScope);
        }
        i += 1;
    }
    let mut i = 0;
    while i < paint.len() {
        let spec = &paint[i];
        if !matches!(spec.scope, PropertyScope::Paint) {
            return Err(SchemaError::WrongScope);
        }
        if !spec.is_derived() {
            if has_name(layout, spec.name(), "") {
                return Err(SchemaError::DuplicateName);
            }
            if has_name(layout, spec.name(), TRANSITION_SUFFIX) || has_name(paint, spec.name(), TRANSITION_SUFFIX) {
                return Err(SchemaError::TransitionNameCollision);
            }
        }
        i += 1;
    }
    Ok(())
}

/// Whether an enum property has variants that its values can index, and its
/// default is among them.
const fn validate_enum(spec: &PropertySpec) -> Result<(), SchemaError> {
    if !matches!(spec.kind, ValueKind::Enum | ValueKind::EnumVec) {
        return Ok(());
    }
    let variants = match &spec.enum_spec {
        Some(variants) => variants.len(),
        None => 0,
    };
    if variants == 0 || variants > MAX_ENUM_VARIANTS {
        return Err(SchemaError::InvalidEnumVariants);
    }
    match &spec.default {
        ConstDefault::Value(Scalar::Enum(index)) if *index as usize >= variants => Err(SchemaError::InvalidEnumDefault),
        ConstDefault::Value(Scalar::EnumVec(indices)) => {
            let mut i = 0;
            while i < indices.len() {
                if indices.as_slice()[i] as usize >= variants {
                    return Err(SchemaError::InvalidEnumDefault);
                }
                i += 1;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Whether one of the styled `properties` is named `base` followed by
/// `suffix`.
const fn has_name(properties: &[PropertySpec], base: &str, suffix: &str) -> bool {
    let mut i = 0;
    while i < properties.len() {
        if !properties[i].is_derived()
            && let Some((start, end)) = properties[i].name().as_bytes().split_at_checked(base.len())
            && matches!(const_cmp_bytes(start, base.as_bytes()), Ordering::Equal)
            && matches!(const_cmp_bytes(end, suffix.as_bytes()), Ordering::Equal)
        {
            return true;
        }
        i += 1;
    }
    false
}

const fn const_cmp(a: &str, b: &str) -> Ordering {
    const_cmp_bytes(a.as_bytes(), b.as_bytes())
}

const fn const_cmp_bytes(a: &[u8], b: &[u8]) -> Ordering {
    let mut i = 0;
    while i < a.len() && i < b.len() {
        if a[i] != b[i] {
            return if a[i] < b[i] { Ordering::Less } else { Ordering::Greater };
        }
        i += 1;
    }
    if a.len() < b.len() {
        Ordering::Less
    } else if a.len() > b.len() {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Why setting a property by name failed.
#[derive(Debug)]
pub enum SetPropertyError {
    /// The schema has no property of that name in the requested scope.
    Unknown,
    /// The value did not convert for that property.
    Invalid(Error),
}

/// Classification of a serialized [`StyleProperty`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    #[default]
    Undefined,
    Constant,
    Expression,
    Transition,
}

/// Generic JSON-like representation of a style property read back from a layer,
/// light, sky, or projection.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StyleProperty {
    value: Value,
    kind: Kind,
}

impl StyleProperty {
    #[must_use]
    pub(crate) fn new(value: Value, kind: Kind) -> Self {
        StyleProperty { value, kind }
    }

    #[must_use]
    pub fn value(&self) -> &Value {
        &self.value
    }

    #[must_use]
    pub fn kind(&self) -> Kind {
        self.kind
    }
}

/// Inserts defined properties under `"paint"` and `"layout"` in `out`,
/// preserving any keys already present.
pub(crate) fn insert_properties(defined: Vec<(String, PropertyScope, StyleProperty)>, out: &mut ValueObject) {
    for (name, scope, property) in defined {
        let key = match scope {
            PropertyScope::Paint => "paint",
            PropertyScope::Layout => "layout",
        };
        if let Some(Value::Object(existing)) = out.get_mut(key) {
            existing.entry(name).or_insert_with(|| property.value().clone());
        } else {
            let mut inner = ValueObject::new();
            inner.insert(name, property.value().clone());
            out.insert(key.to_owned(), Value::Object(inner));
        }
    }
}

#[cfg(test)]
#[path = "schema_test.rs"]
mod tests;
