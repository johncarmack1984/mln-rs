//! Cold-path JSON descriptor schemas for plugin registration
//! (`HOST_OP_REGISTER_*`).
//!
//! Fields carry sensible defaults so hand-written JSON in C plugins and tests
//! stays concise (for example, `{"name":"test.lend-a","input":"frame"}`).

use mln_wire::json::{Object, Value};

use crate::AbiError;

/// Earth's mean radius in meters (IUGG), default for [`DistanceMetricJson`].
pub const MEAN_EARTH_RADIUS_M: f64 = 6_371_008.8;

/// Direct zero-`serde` JSON conversion for cold-path plugin registration
/// descriptors.
pub trait AbiJson: Sized {
    fn to_json_value(&self) -> Value;
    fn from_json_value(value: &Value) -> Result<Self, AbiError>;
}

fn json_err(message: impl Into<String>) -> AbiError {
    AbiError::Json(message.into())
}

fn expect_object<'a>(value: &'a Value, ctx: &str) -> Result<&'a Object, AbiError> {
    value.as_object().ok_or_else(|| json_err(format!("{ctx}: expected JSON object")))
}

fn expect_str<'a>(value: &'a Value, ctx: &str) -> Result<&'a str, AbiError> {
    value.as_str().ok_or_else(|| json_err(format!("{ctx}: expected string")))
}

fn expect_bool(value: &Value, ctx: &str) -> Result<bool, AbiError> {
    value.as_bool().ok_or_else(|| json_err(format!("{ctx}: expected boolean")))
}

fn expect_f64(value: &Value, ctx: &str) -> Result<f64, AbiError> {
    value.as_f64().ok_or_else(|| json_err(format!("{ctx}: expected number")))
}

fn expect_f32(value: &Value, ctx: &str) -> Result<f32, AbiError> {
    expect_f64(value, ctx).map(|v| v as f32)
}

fn expect_u32(value: &Value, ctx: &str) -> Result<u32, AbiError> {
    let n = value.as_u64().ok_or_else(|| json_err(format!("{ctx}: expected non-negative integer")))?;
    u32::try_from(n).map_err(|_| json_err(format!("{ctx}: integer out of u32 range")))
}

fn req_field<'a>(obj: &'a Object, key: &str, ctx: &str) -> Result<&'a Value, AbiError> {
    obj.get(key).ok_or_else(|| json_err(format!("{ctx}: missing required field `{key}`")))
}

fn opt_bool(obj: &Object, key: &str, default: bool, ctx: &str) -> Result<bool, AbiError> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => expect_bool(v, &format!("{ctx}.{key}")),
    }
}

fn opt_string(obj: &Object, key: &str, ctx: &str) -> Result<String, AbiError> {
    match obj.get(key) {
        None => Ok(String::new()),
        Some(v) => expect_str(v, &format!("{ctx}.{key}")).map(str::to_owned),
    }
}

fn opt_f32(obj: &Object, key: &str, default: f32, ctx: &str) -> Result<f32, AbiError> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => expect_f32(v, &format!("{ctx}.{key}")),
    }
}

fn opt_f64(obj: &Object, key: &str, default: f64, ctx: &str) -> Result<f64, AbiError> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => expect_f64(v, &format!("{ctx}.{key}")),
    }
}

fn opt_u32(obj: &Object, key: &str, default: u32, ctx: &str) -> Result<u32, AbiError> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => expect_u32(v, &format!("{ctx}.{key}")),
    }
}

fn opt_vec<T>(
    obj: &Object,
    key: &str,
    ctx: &str,
    parse: impl Fn(&Value) -> Result<T, AbiError>,
) -> Result<Vec<T>, AbiError> {
    let Some(v) = obj.get(key) else {
        return Ok(Vec::new());
    };
    let arr = v.as_array().ok_or_else(|| json_err(format!("{ctx}.{key}: expected array")))?;
    arr.iter().map(parse).collect()
}

macro_rules! str_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident ($label:literal) {
            $($(#[$vmeta:meta])* $variant:ident => $str:literal),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        pub enum $name {
            $($(#[$vmeta])* $variant,)+
        }

        impl $name {
            const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $str,)+
                }
            }

            fn parse(s: &str) -> Result<Self, AbiError> {
                match s {
                    $($str => Ok(Self::$variant),)+
                    _ => Err(json_err(format!(concat!("unknown ", $label, " `{}`"), s))),
                }
            }
        }
    };
}

// Layer registration (`HOST_OP_REGISTER_LAYER`)

str_enum! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum LayerInputJson ("layer input") {
        #[default]
        Frame => "frame",
        ViewportTiles => "viewport_tiles",
        GeometryTiles => "geometry_tiles",
        GeometryData => "geometry_data",
        RasterTiles => "raster_tiles",
        RasterDemTiles => "raster_dem_tiles",
        SourceTiles => "source_tiles",
    }
}

str_enum! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum TileOrderJson ("tile_order") {
        #[default]
        ById => "by_id",
        ByY => "by_y",
    }
}

str_enum! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum TerrainModeJson ("terrain_mode") {
        #[default]
        Flat => "flat",
        Stands => "stands",
        StandsHidingBehindGround => "stands_hiding_behind_ground",
        Drapes => "drapes",
    }
}

str_enum! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PropertyScopeJson ("property scope") {
        Paint => "paint",
        Layout => "layout",
    }
}

str_enum! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum ResourceUseFlagJson ("resource usage flag") {
        Draw => "draw",
        Layout => "layout",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PropertyDefaultJson {
    Float {
        value: f32,
    },
    Bool {
        value: bool,
    },
    Color {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
        /// When `true`, encodes `Color::NONE` (absent color sentinel).
        none: bool,
    },
    Vec2 {
        x: f32,
        y: f32,
    },
    LatLng {
        latitude: f64,
        longitude: f64,
    },
    RotationDegrees {
        value: f32,
    },
    String {
        value: String,
    },
    Enum {
        variants: Vec<String>,
        default_index: u32,
    },
    Resource {
        default_url: String,
        usage: Vec<ResourceUseFlagJson>,
        kind: u32,
    },
    Map {
        value: Box<PropertyDefaultJson>,
    },
}

impl PropertyDefaultJson {
    /// Whether paint properties with this default transition by default.
    #[must_use]
    pub fn default_transitions(&self) -> bool {
        match self {
            Self::Float { .. }
            | Self::Color { .. }
            | Self::Vec2 { .. }
            | Self::LatLng { .. }
            | Self::RotationDegrees { .. } => true,
            Self::Bool { .. } | Self::String { .. } | Self::Enum { .. } | Self::Resource { .. } => false,
            Self::Map { value } => value.default_transitions(),
        }
    }
}

impl AbiJson for PropertyDefaultJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        match self {
            Self::Float { value } => {
                o.insert("type".to_owned(), "float".into());
                o.insert("value".to_owned(), (*value).into());
            }
            Self::Bool { value } => {
                o.insert("type".to_owned(), "bool".into());
                o.insert("value".to_owned(), (*value).into());
            }
            Self::Color { r, g, b, a, none } => {
                o.insert("type".to_owned(), "color".into());
                o.insert("r".to_owned(), (*r).into());
                o.insert("g".to_owned(), (*g).into());
                o.insert("b".to_owned(), (*b).into());
                o.insert("a".to_owned(), (*a).into());
                if *none {
                    o.insert("none".to_owned(), true.into());
                }
            }
            Self::Vec2 { x, y } => {
                o.insert("type".to_owned(), "vec2".into());
                o.insert("x".to_owned(), (*x).into());
                o.insert("y".to_owned(), (*y).into());
            }
            Self::LatLng { latitude, longitude } => {
                o.insert("type".to_owned(), "lat_lng".into());
                o.insert("latitude".to_owned(), (*latitude).into());
                o.insert("longitude".to_owned(), (*longitude).into());
            }
            Self::RotationDegrees { value } => {
                o.insert("type".to_owned(), "rotation_degrees".into());
                o.insert("value".to_owned(), (*value).into());
            }
            Self::String { value } => {
                o.insert("type".to_owned(), "string".into());
                o.insert("value".to_owned(), value.clone().into());
            }
            Self::Enum { variants, default_index } => {
                o.insert("type".to_owned(), "enum".into());
                o.insert("variants".to_owned(), variants.clone().into());
                o.insert("default_index".to_owned(), (*default_index).into());
            }
            Self::Resource { default_url, usage, kind } => {
                o.insert("type".to_owned(), "resource".into());
                o.insert("default_url".to_owned(), default_url.clone().into());
                o.insert("usage".to_owned(), Value::Array(usage.iter().map(|u| u.as_str().into()).collect()));
                o.insert("kind".to_owned(), (*kind).into());
            }
            Self::Map { value } => {
                o.insert("type".to_owned(), "map".into());
                o.insert("value".to_owned(), value.to_json_value());
            }
        }
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "property.default")?;
        let tag = expect_str(req_field(obj, "type", "property.default")?, "property.default.type")?;
        match tag {
            "float" => Ok(Self::Float { value: opt_f32(obj, "value", 0.0, "property.default")? }),
            "bool" => Ok(Self::Bool { value: opt_bool(obj, "value", false, "property.default")? }),
            "color" => Ok(Self::Color {
                r: opt_f32(obj, "r", 0.0, "property.default")?,
                g: opt_f32(obj, "g", 0.0, "property.default")?,
                b: opt_f32(obj, "b", 0.0, "property.default")?,
                a: opt_f32(obj, "a", 1.0, "property.default")?,
                none: opt_bool(obj, "none", false, "property.default")?,
            }),
            "vec2" => Ok(Self::Vec2 {
                x: opt_f32(obj, "x", 0.0, "property.default")?,
                y: opt_f32(obj, "y", 0.0, "property.default")?,
            }),
            "lat_lng" => Ok(Self::LatLng {
                latitude: opt_f64(obj, "latitude", 0.0, "property.default")?,
                longitude: opt_f64(obj, "longitude", 0.0, "property.default")?,
            }),
            "rotation_degrees" => Ok(Self::RotationDegrees { value: opt_f32(obj, "value", 0.0, "property.default")? }),
            "string" => Ok(Self::String { value: opt_string(obj, "value", "property.default")? }),
            "enum" => {
                let raw_variants = req_field(obj, "variants", "property.default")?
                    .as_array()
                    .ok_or_else(|| json_err("property.default.variants: expected array"))?;
                let variants = raw_variants
                    .iter()
                    .map(|v| expect_str(v, "property.default.variants[]").map(str::to_owned))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Self::Enum { variants, default_index: opt_u32(obj, "default_index", 0, "property.default")? })
            }
            "resource" => Ok(Self::Resource {
                default_url: opt_string(obj, "default_url", "property.default")?,
                usage: opt_vec(obj, "usage", "property.default", |v| {
                    ResourceUseFlagJson::parse(expect_str(v, "property.default.usage[]")?)
                })?,
                kind: opt_u32(obj, "kind", 0, "property.default")?,
            }),
            "map" => {
                Ok(Self::Map { value: Box::new(Self::from_json_value(req_field(obj, "value", "property.default")?)?) })
            }
            _ => Err(json_err(format!("unknown property default type `{tag}`"))),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PropertyDescJson {
    pub name: String,
    pub scope: PropertyScopeJson,
    pub data_driven: bool,
    pub paint_lays_out: bool,
    pub attribute_name: String,
    pub default: PropertyDefaultJson,
    /// When `None`, defaults to `default.default_transitions()` for paint
    /// properties and `false` for layout properties.
    pub transitions: Option<bool>,
}

impl PropertyDescJson {
    #[must_use]
    pub fn effective_transitions(&self) -> bool {
        match self.transitions {
            Some(v) => v,
            None => matches!(self.scope, PropertyScopeJson::Paint) && self.default.default_transitions(),
        }
    }
}

impl AbiJson for PropertyDescJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("name".to_owned(), self.name.clone().into());
        o.insert("scope".to_owned(), self.scope.as_str().into());
        o.insert("data_driven".to_owned(), self.data_driven.into());
        o.insert("paint_lays_out".to_owned(), self.paint_lays_out.into());
        o.insert("attribute_name".to_owned(), self.attribute_name.clone().into());
        o.insert("default".to_owned(), self.default.to_json_value());
        if let Some(t) = self.transitions {
            o.insert("transitions".to_owned(), t.into());
        }
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "property")?;
        let name = expect_str(req_field(obj, "name", "property")?, "property.name")?.to_owned();
        let scope = PropertyScopeJson::parse(expect_str(req_field(obj, "scope", "property")?, "property.scope")?)?;
        let default = PropertyDefaultJson::from_json_value(req_field(obj, "default", "property")?)?;
        let transitions = match obj.get("transitions") {
            None | Some(Value::Null) => None,
            Some(v) => Some(expect_bool(v, "property.transitions")?),
        };
        Ok(Self {
            name,
            scope,
            data_driven: opt_bool(obj, "data_driven", false, "property")?,
            paint_lays_out: opt_bool(obj, "paint_lays_out", false, "property")?,
            attribute_name: opt_string(obj, "attribute_name", "property")?,
            default,
            transitions,
        })
    }
}

/// Static descriptor for `HOST_OP_REGISTER_LAYER`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerDescJson {
    pub name: String,
    pub input: LayerInputJson,
    pub tile_order: TileOrderJson,
    pub terrain_mode: TerrainModeJson,
    pub is_volume: bool,
    pub properties: Vec<PropertyDescJson>,
    pub reports_content_elevation: bool,
    pub reads_style_images: bool,
    pub participates_in_placement: bool,
}

impl AbiJson for LayerDescJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("name".to_owned(), self.name.clone().into());
        o.insert("input".to_owned(), self.input.as_str().into());
        o.insert("tile_order".to_owned(), self.tile_order.as_str().into());
        o.insert("terrain_mode".to_owned(), self.terrain_mode.as_str().into());
        o.insert("is_volume".to_owned(), self.is_volume.into());
        o.insert("properties".to_owned(), Value::Array(self.properties.iter().map(AbiJson::to_json_value).collect()));
        o.insert("reports_content_elevation".to_owned(), self.reports_content_elevation.into());
        o.insert("reads_style_images".to_owned(), self.reads_style_images.into());
        o.insert("participates_in_placement".to_owned(), self.participates_in_placement.into());
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "layer")?;
        let name = expect_str(req_field(obj, "name", "layer")?, "layer.name")?.to_owned();
        let input = match obj.get("input") {
            None => LayerInputJson::default(),
            Some(v) => LayerInputJson::parse(expect_str(v, "layer.input")?)?,
        };
        let tile_order = match obj.get("tile_order") {
            None => TileOrderJson::default(),
            Some(v) => TileOrderJson::parse(expect_str(v, "layer.tile_order")?)?,
        };
        let terrain_mode = match obj.get("terrain_mode") {
            None => TerrainModeJson::default(),
            Some(v) => TerrainModeJson::parse(expect_str(v, "layer.terrain_mode")?)?,
        };
        Ok(Self {
            name,
            input,
            tile_order,
            terrain_mode,
            is_volume: opt_bool(obj, "is_volume", false, "layer")?,
            properties: opt_vec(obj, "properties", "layer", PropertyDescJson::from_json_value)?,
            reports_content_elevation: opt_bool(obj, "reports_content_elevation", false, "layer")?,
            reads_style_images: opt_bool(obj, "reads_style_images", false, "layer")?,
            participates_in_placement: opt_bool(obj, "participates_in_placement", false, "layer")?,
        })
    }
}

// Expression function registration (`HOST_OP_REGISTER_EXPRESSION`)

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExprCapabilityJson {
    Camera,
    Host,
    Tile,
    Feature,
}

impl ExprCapabilityJson {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Host => "host",
            Self::Tile => "tile",
            Self::Feature => "feature",
        }
    }

    fn parse(s: &str) -> Result<Self, AbiError> {
        match s {
            "camera" => Ok(Self::Camera),
            "host" => Ok(Self::Host),
            "tile" => Ok(Self::Tile),
            "feature" => Ok(Self::Feature),
            _ => Err(json_err(format!("unknown expression capability `{s}`"))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExprTypeJson {
    Null,
    Boolean,
    Number,
    String,
    Color,
    Object,
    Value,
    Array { item: Box<ExprTypeJson>, len: Option<u32> },
}

impl AbiJson for ExprTypeJson {
    fn to_json_value(&self) -> Value {
        match self {
            Self::Null => "null".into(),
            Self::Boolean => "boolean".into(),
            Self::Number => "number".into(),
            Self::String => "string".into(),
            Self::Color => "color".into(),
            Self::Object => "object".into(),
            Self::Value => "value".into(),
            Self::Array { item, len } => {
                let mut inner = Object::new();
                inner.insert("item".to_owned(), item.to_json_value());
                if let Some(len) = len {
                    inner.insert("len".to_owned(), (*len).into());
                }
                let mut outer = Object::new();
                outer.insert("array".to_owned(), Value::Object(inner));
                Value::Object(outer)
            }
        }
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        if let Some(s) = value.as_str() {
            return match s {
                "null" => Ok(Self::Null),
                "boolean" => Ok(Self::Boolean),
                "number" => Ok(Self::Number),
                "string" => Ok(Self::String),
                "color" => Ok(Self::Color),
                "object" => Ok(Self::Object),
                "value" => Ok(Self::Value),
                _ => Err(json_err(format!("unknown expression type `{s}`"))),
            };
        }
        let obj = expect_object(value, "expr_type")?;
        let array = expect_object(req_field(obj, "array", "expr_type")?, "expr_type.array")?;
        let item = Box::new(Self::from_json_value(req_field(array, "item", "expr_type.array")?)?);
        let len = match array.get("len") {
            None | Some(Value::Null) => None,
            Some(v) => Some(expect_u32(v, "expr_type.array.len")?),
        };
        Ok(Self::Array { item, len })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExprParamsJson {
    Fixed(Vec<ExprTypeJson>),
    Varargs(ExprTypeJson),
}

impl AbiJson for ExprParamsJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        match self {
            Self::Fixed(types) => {
                o.insert("fixed".to_owned(), Value::Array(types.iter().map(AbiJson::to_json_value).collect()));
            }
            Self::Varargs(item) => {
                o.insert("varargs".to_owned(), item.to_json_value());
            }
        }
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "expr.params")?;
        if let Some(fixed) = obj.get("fixed") {
            let arr = fixed.as_array().ok_or_else(|| json_err("expr.params.fixed: expected array"))?;
            let items = arr.iter().map(ExprTypeJson::from_json_value).collect::<Result<Vec<_>, _>>()?;
            return Ok(Self::Fixed(items));
        }
        if let Some(varargs) = obj.get("varargs") {
            return Ok(Self::Varargs(ExprTypeJson::from_json_value(varargs)?));
        }
        Err(json_err("expr.params: expected `fixed` or `varargs`"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExprOverloadDescJson {
    pub params: ExprParamsJson,
    pub result: ExprTypeJson,
    pub capabilities: Vec<ExprCapabilityJson>,
}

impl AbiJson for ExprOverloadDescJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("params".to_owned(), self.params.to_json_value());
        o.insert("result".to_owned(), self.result.to_json_value());
        o.insert(
            "capabilities".to_owned(),
            Value::Array(self.capabilities.iter().map(|c| c.as_str().into()).collect()),
        );
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "expr.overload")?;
        Ok(Self {
            params: ExprParamsJson::from_json_value(req_field(obj, "params", "expr.overload")?)?,
            result: ExprTypeJson::from_json_value(req_field(obj, "result", "expr.overload")?)?,
            capabilities: opt_vec(obj, "capabilities", "expr.overload", |v| {
                ExprCapabilityJson::parse(expect_str(v, "expr.overload.capabilities[]")?)
            })?,
        })
    }
}

/// Descriptor for `HOST_OP_REGISTER_EXPRESSION`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExprFunctionDescJson {
    pub name: String,
    pub overloads: Vec<ExprOverloadDescJson>,
}

impl AbiJson for ExprFunctionDescJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("name".to_owned(), self.name.clone().into());
        o.insert("overloads".to_owned(), Value::Array(self.overloads.iter().map(AbiJson::to_json_value).collect()));
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "expression")?;
        let name = expect_str(req_field(obj, "name", "expression")?, "expression.name")?.to_owned();
        let raw_overloads = req_field(obj, "overloads", "expression")?
            .as_array()
            .ok_or_else(|| json_err("expression.overloads: expected array"))?;
        let overloads =
            raw_overloads.iter().map(ExprOverloadDescJson::from_json_value).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { name, overloads })
    }
}

// Projection registration (`HOST_OP_REGISTER_PROJECTION`)

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrsPointJson {
    pub x: f64,
    pub y: f64,
}

impl AbiJson for CrsPointJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("x".to_owned(), self.x.into());
        o.insert("y".to_owned(), self.y.into());
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "crs_point")?;
        Ok(Self {
            x: expect_f64(req_field(obj, "x", "crs_point")?, "crs_point.x")?,
            y: expect_f64(req_field(obj, "y", "crs_point")?, "crs_point.y")?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrsBoundsJson {
    pub min: CrsPointJson,
    pub max: CrsPointJson,
}

impl AbiJson for CrsBoundsJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("min".to_owned(), self.min.to_json_value());
        o.insert("max".to_owned(), self.max.to_json_value());
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "crs_bounds")?;
        Ok(Self {
            min: CrsPointJson::from_json_value(req_field(obj, "min", "crs_bounds")?)?,
            max: CrsPointJson::from_json_value(req_field(obj, "max", "crs_bounds")?)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileMatrixSetJson {
    pub origin: CrsPointJson,
    pub extent_at_zoom0: f64,
}

impl TileMatrixSetJson {
    #[must_use]
    pub fn full_bounds(self) -> CrsBoundsJson {
        CrsBoundsJson {
            min: CrsPointJson { x: self.origin.x, y: self.origin.y - self.extent_at_zoom0 },
            max: CrsPointJson { x: self.origin.x + self.extent_at_zoom0, y: self.origin.y },
        }
    }
}

impl AbiJson for TileMatrixSetJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("origin".to_owned(), self.origin.to_json_value());
        o.insert("extent_at_zoom0".to_owned(), self.extent_at_zoom0.into());
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "tile_matrix_set")?;
        Ok(Self {
            origin: CrsPointJson::from_json_value(req_field(obj, "origin", "tile_matrix_set")?)?,
            extent_at_zoom0: expect_f64(
                req_field(obj, "extent_at_zoom0", "tile_matrix_set")?,
                "tile_matrix_set.extent_at_zoom0",
            )?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DistanceMetricJson {
    Spherical { radius_m: f64 },
    Planar,
}

impl Default for DistanceMetricJson {
    fn default() -> Self {
        Self::Spherical { radius_m: MEAN_EARTH_RADIUS_M }
    }
}

impl AbiJson for DistanceMetricJson {
    fn to_json_value(&self) -> Value {
        match *self {
            Self::Planar => "planar".into(),
            Self::Spherical { radius_m } => {
                let mut inner = Object::new();
                inner.insert("radius_m".to_owned(), radius_m.into());
                let mut outer = Object::new();
                outer.insert("spherical".to_owned(), Value::Object(inner));
                Value::Object(outer)
            }
        }
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        if let Some(s) = value.as_str() {
            return match s {
                "planar" => Ok(Self::Planar),
                _ => Err(json_err(format!("unknown distance_metric `{s}`"))),
            };
        }
        let obj = expect_object(value, "distance_metric")?;
        let spherical = expect_object(req_field(obj, "spherical", "distance_metric")?, "distance_metric.spherical")?;
        let radius_m = opt_f64(spherical, "radius_m", MEAN_EARTH_RADIUS_M, "distance_metric.spherical")?;
        Ok(Self::Spherical { radius_m })
    }
}

/// Descriptor for `HOST_OP_REGISTER_PROJECTION`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionDescJson {
    pub name: String,
    pub tile_matrix_set: TileMatrixSetJson,
    /// When `None`, defaults to `tile_matrix_set.full_bounds()`.
    pub valid_bounds: Option<CrsBoundsJson>,
    pub latitude_range: [f64; 2],
    pub meters_per_unit: f64,
    pub wraps: bool,
    pub distance_metric: DistanceMetricJson,
}

impl AbiJson for ProjectionDescJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("name".to_owned(), self.name.clone().into());
        o.insert("tile_matrix_set".to_owned(), self.tile_matrix_set.to_json_value());
        if let Some(bounds) = self.valid_bounds {
            o.insert("valid_bounds".to_owned(), bounds.to_json_value());
        }
        o.insert("latitude_range".to_owned(), self.latitude_range.into());
        o.insert("meters_per_unit".to_owned(), self.meters_per_unit.into());
        o.insert("wraps".to_owned(), self.wraps.into());
        o.insert("distance_metric".to_owned(), self.distance_metric.to_json_value());
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "projection")?;
        let name = expect_str(req_field(obj, "name", "projection")?, "projection.name")?.to_owned();
        let tile_matrix_set = TileMatrixSetJson::from_json_value(req_field(obj, "tile_matrix_set", "projection")?)?;
        let valid_bounds = match obj.get("valid_bounds") {
            None | Some(Value::Null) => None,
            Some(v) => Some(CrsBoundsJson::from_json_value(v)?),
        };
        let raw_lat = req_field(obj, "latitude_range", "projection")?
            .as_array()
            .ok_or_else(|| json_err("projection.latitude_range: expected array of 2 numbers"))?;
        let [lat_min, lat_max] = raw_lat else {
            return Err(json_err("projection.latitude_range: expected array of 2 numbers"));
        };
        let latitude_range = [
            expect_f64(lat_min, "projection.latitude_range[0]")?,
            expect_f64(lat_max, "projection.latitude_range[1]")?,
        ];
        let distance_metric = match obj.get("distance_metric") {
            None => DistanceMetricJson::default(),
            Some(v) => DistanceMetricJson::from_json_value(v)?,
        };
        Ok(Self {
            name,
            tile_matrix_set,
            valid_bounds,
            latitude_range,
            meters_per_unit: opt_f64(obj, "meters_per_unit", 1.0, "projection")?,
            wraps: opt_bool(obj, "wraps", false, "projection")?,
            distance_metric,
        })
    }
}

// Style extension member registration

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberPlaceJson {
    Root,
    Layer,
}

impl MemberPlaceJson {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Root => "root",
            Self::Layer => "layer",
        }
    }

    fn parse(s: &str) -> Result<Self, AbiError> {
        match s {
            "root" => Ok(Self::Root),
            "layer" => Ok(Self::Layer),
            _ => Err(json_err(format!("unknown member place `{s}`"))),
        }
    }
}

/// Descriptor for `HOST_OP_REGISTER_MEMBER`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberDescJson {
    pub name: String,
    pub place: MemberPlaceJson,
}

impl AbiJson for MemberDescJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("name".to_owned(), self.name.clone().into());
        o.insert("place".to_owned(), self.place.as_str().into());
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "member")?;
        Ok(Self {
            name: expect_str(req_field(obj, "name", "member")?, "member.name")?.to_owned(),
            place: MemberPlaceJson::parse(expect_str(req_field(obj, "place", "member")?, "member.place")?)?,
        })
    }
}

/// Descriptor for `HOST_OP_REGISTER_FEATURE_TRANSFORM`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureTransformDescJson {
    pub name: String,
}

impl AbiJson for FeatureTransformDescJson {
    fn to_json_value(&self) -> Value {
        let mut o = Object::new();
        o.insert("name".to_owned(), self.name.clone().into());
        Value::Object(o)
    }

    fn from_json_value(value: &Value) -> Result<Self, AbiError> {
        let obj = expect_object(value, "feature_transform")?;
        Ok(Self {
            name: expect_str(req_field(obj, "name", "feature_transform")?, "feature_transform.name")?.to_owned(),
        })
    }
}
