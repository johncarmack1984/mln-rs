//! Layer descriptor schema validation and [`DynamicLayerType`] construction.

use std::borrow::Cow;
use std::sync::Arc;

use mln_plugin::{
    Error as PluginError, LayerInput, PropertyDefault, PropertyScope, Result as PluginResult, TerrainMode,
    TileOrder as PluginTileOrder,
};
use mln_style::color::Color;
use mln_style::geo::LatLng;
use mln_style::hash::HashSet;
use mln_style::layer::dynamic::{
    DynamicDefault, DynamicLayerDesc, DynamicPropertyDesc, DynamicStyleLayerType, MAX_DYNAMIC_DATA_DRIVEN_PAINT,
    MAX_DYNAMIC_PROPERTIES, MAX_ENUM_VARIANTS, ResourceSpec, ResourceUse as StyleResourceUse,
};
use mln_style::layer::{LayerTypeInfo, PropertyScope as StylePropertyScope, SourceKind};
use mln_style::types::Rotation;

use super::convert::{to_color, to_lat_lng};
use crate::layer::dynamic::{DynamicLayerConfig, DynamicLayerHandler, DynamicLayerType};
use crate::layer::render_layer::{GroundDepth, OnTerrain};
use crate::plugin::program::intern_str;
use crate::source::render_source::TileOrder;

// Schema validation & layer type builder

pub(super) enum ValidatedDefault {
    Float(f32),
    Bool(bool),
    Color(Color),
    Vec2([f32; 2]),
    LatLng(LatLng),
    Rotation(Rotation),
    String(String),
    Enum { variants: Vec<String>, default: u32 },
    Map(Box<ValidatedDefault>),
}

impl ValidatedDefault {
    pub(super) fn supports_paint_binder(&self) -> bool {
        match self {
            Self::Float(_) | Self::Color(_) | Self::Vec2(_) | Self::Rotation(_) | Self::Enum { .. } | Self::Bool(_) => {
                true
            }
            Self::String(_) | Self::LatLng(_) => false,
            Self::Map(inner) => inner.supports_paint_binder(),
        }
    }

    fn into_dynamic_default(self) -> DynamicDefault {
        match self {
            Self::Float(v) => DynamicDefault::Float(v),
            Self::Bool(v) => DynamicDefault::Bool(v),
            Self::Color(v) => DynamicDefault::Color(v),
            Self::Vec2(v) => DynamicDefault::Vec2(v),
            Self::LatLng(v) => DynamicDefault::LatLng(v),
            Self::Rotation(v) => DynamicDefault::Rotation(v),
            Self::String(v) => DynamicDefault::String(Cow::Owned(v)),
            Self::Enum { variants, default } => {
                DynamicDefault::Enum { variants: variants.into_iter().map(Cow::Owned).collect(), default }
            }
            Self::Map(inner) => DynamicDefault::Map(Box::new(inner.into_dynamic_default())),
        }
    }
}

fn validate_scalar_default(prop_name: &str, default: PropertyDefault<'_>) -> PluginResult<ValidatedDefault> {
    match default {
        PropertyDefault::Float(v) => {
            if !v.is_finite() {
                return Err(PluginError::invalid_argument(format!(
                    "property '{prop_name}' default float must be finite"
                )));
            }
            Ok(ValidatedDefault::Float(v))
        }
        PropertyDefault::Bool(v) => Ok(ValidatedDefault::Bool(v)),
        PropertyDefault::Color(c) => {
            if !c.r.is_finite() || !c.g.is_finite() || !c.b.is_finite() || !c.a.is_finite() {
                return Err(PluginError::invalid_argument(format!(
                    "property '{prop_name}' default color components must be finite"
                )));
            }
            if !(0.0..=1.0).contains(&c.a) {
                return Err(PluginError::invalid_argument(format!(
                    "property '{prop_name}' default color alpha {} must be in 0.0..=1.0",
                    mln_wire::json::DisplayF32(c.a)
                )));
            }
            Ok(ValidatedDefault::Color(to_color(c)))
        }
        PropertyDefault::Vec2(v) => {
            if !v.x.is_finite() || !v.y.is_finite() {
                return Err(PluginError::invalid_argument(format!(
                    "property '{prop_name}' default vec2 must be finite"
                )));
            }
            Ok(ValidatedDefault::Vec2([v.x, v.y]))
        }
        PropertyDefault::LatLng(ll) => Ok(ValidatedDefault::LatLng(to_lat_lng(ll)?)),
        PropertyDefault::RotationDegrees(deg) => {
            if !deg.is_finite() {
                return Err(PluginError::invalid_argument(format!(
                    "property '{prop_name}' default rotation_degrees must be finite"
                )));
            }
            Ok(ValidatedDefault::Rotation(Rotation::new(f64::from(deg))))
        }
        PropertyDefault::String(s) => Ok(ValidatedDefault::String(s.to_owned())),
        PropertyDefault::Enum { variants, default_index } => {
            if variants.is_empty() {
                return Err(PluginError::invalid_argument(format!(
                    "enum property '{prop_name}' must declare at least one variant"
                )));
            }
            if variants.len() > MAX_ENUM_VARIANTS {
                return Err(PluginError::invalid_argument(format!(
                    "enum property '{prop_name}' has {} variants, exceeding maximum ({MAX_ENUM_VARIANTS})",
                    variants.len()
                )));
            }
            if (default_index as usize) >= variants.len() {
                return Err(PluginError::invalid_argument(format!(
                    "enum property '{prop_name}' default index {default_index} is out of range for {} variants",
                    variants.len()
                )));
            }
            let mut seen = HashSet::default();
            let mut owned = Vec::with_capacity(variants.len());
            for &v in variants {
                if !seen.insert(v.to_owned()) {
                    return Err(PluginError::invalid_argument(format!(
                        "enum property '{prop_name}' has duplicate variant '{v}'"
                    )));
                }
                owned.push(v.to_owned());
            }
            Ok(ValidatedDefault::Enum { variants: owned, default: default_index })
        }
        PropertyDefault::Resource { .. } => Err(PluginError::invalid_argument(format!(
            "property '{prop_name}': resource values are not supported inside map properties"
        ))),
        PropertyDefault::Map(_) => Err(PluginError::invalid_argument(format!(
            "property '{prop_name}': nested map properties are not supported"
        ))),
    }
}

pub(super) struct ValidatedProperty {
    pub(super) name: String,
    pub(super) scope: StylePropertyScope,
    pub(super) data_driven: bool,
    pub(super) paint_lays_out: bool,
    pub(super) transitions: bool,
    pub(super) attribute: Option<String>,
    pub(super) default: ValidatedDefault,
    pub(super) resource: Option<ResourceSpec>,
}

/// A validated [`mln_plugin::LayerDesc`] ready to build a [`DynamicLayerType`].
pub struct ValidatedLayerDesc {
    name: String,
    source_kind: SourceKind,
    picks_tiles: bool,
    data_only: bool,
    tile_order: TileOrder,
    terrain: OnTerrain,
    is_volume: bool,
    reports_content_elevation: bool,
    reads_style_images: bool,
    participates_in_placement: bool,
    properties: Vec<ValidatedProperty>,
}

impl ValidatedLayerDesc {
    /// The validated layer type name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Builds a [`DynamicLayerType`] from the validated descriptor, wired to
    /// the handler returned by `make_handler`.
    pub fn build(
        self,
        make_handler: impl FnOnce(Arc<str>) -> Arc<dyn DynamicLayerHandler>,
    ) -> PluginResult<DynamicLayerType> {
        let name: Arc<str> = Arc::from(self.name.as_str());
        let dyn_properties: Vec<DynamicPropertyDesc> = self
            .properties
            .into_iter()
            .map(|p| {
                let default = p.default.into_dynamic_default();
                DynamicPropertyDesc {
                    name: Cow::Owned(p.name),
                    scope: p.scope,
                    data_driven: p.data_driven,
                    default,
                    attribute: p.attribute.map(intern_str),
                    paint_lays_out: p.paint_lays_out,
                    resource: p.resource,
                    transitions: p.transitions,
                }
            })
            .collect();

        let style_type = DynamicStyleLayerType::new(DynamicLayerDesc {
            info: LayerTypeInfo { name: Cow::Owned(self.name), source: self.source_kind, from_json: true },
            properties: dyn_properties,
            reports_content_elevation: self.reports_content_elevation,
        })
        .map_err(|e| PluginError::invalid_argument(e.to_string()))?;

        let config = DynamicLayerConfig {
            style: style_type,
            tile_order: self.tile_order,
            terrain: self.terrain,
            volume: self.is_volume,
            picks_tiles: self.picks_tiles,
            data_only: self.data_only,
            reads_style_images: self.reads_style_images,
            participates_in_placement: self.participates_in_placement,
        };

        let handler = make_handler(name);
        Ok(DynamicLayerType::new(config, handler))
    }
}

/// Validates a [`mln_plugin::LayerDesc`] without leaking any memory.
pub fn validate_layer_desc(desc: &mln_plugin::LayerDesc<'_>) -> PluginResult<ValidatedLayerDesc> {
    if desc.name.is_empty() {
        return Err(PluginError::invalid_argument("layer.name must not be empty"));
    }

    let (source_kind, picks_tiles, data_only) = match desc.input {
        LayerInput::Frame => (SourceKind::None, false, false),
        LayerInput::ViewportTiles => (SourceKind::None, true, false),
        LayerInput::GeometryTiles => (SourceKind::Geometry, false, false),
        LayerInput::GeometryData => (SourceKind::Geometry, false, true),
        LayerInput::RasterTiles => (SourceKind::Raster, false, false),
        LayerInput::RasterDemTiles => (SourceKind::RasterDem, false, false),
        LayerInput::SourceTiles => (SourceKind::Any, false, false),
    };
    let tile_order = match desc.tile_order {
        PluginTileOrder::ById => TileOrder::ById,
        PluginTileOrder::ByY => TileOrder::ByY,
    };
    let terrain = match desc.terrain_mode {
        TerrainMode::Flat => OnTerrain::Flat,
        TerrainMode::Stands => OnTerrain::Stands(GroundDepth::None),
        TerrainMode::StandsHidingBehindGround => OnTerrain::Stands(GroundDepth::Occlusion),
        TerrainMode::Drapes => OnTerrain::Drapes,
    };

    if desc.properties.len() > MAX_DYNAMIC_PROPERTIES {
        return Err(PluginError::invalid_argument(format!(
            "layer '{}' declares {} properties, exceeding maximum ({MAX_DYNAMIC_PROPERTIES})",
            desc.name,
            desc.properties.len()
        )));
    }

    let mut properties = Vec::with_capacity(desc.properties.len());
    let mut names = HashSet::default();
    let mut paint_names = HashSet::default();
    let mut attributes = HashSet::default();
    let mut data_driven_paint = 0usize;

    for p in desc.properties {
        if p.name.is_empty() {
            return Err(PluginError::invalid_argument(format!(
                "layer '{}' has a property with an empty name",
                desc.name
            )));
        }
        if !names.insert(p.name.to_owned()) {
            return Err(PluginError::invalid_argument(format!(
                "layer '{}' has duplicate property '{}'",
                desc.name, p.name
            )));
        }
        let scope = match p.scope {
            PropertyScope::Paint => StylePropertyScope::Paint,
            PropertyScope::Layout => StylePropertyScope::Layout,
        };
        if scope == StylePropertyScope::Paint {
            paint_names.insert(p.name.to_owned());
            if p.data_driven {
                data_driven_paint += 1;
            }
        }

        let mut resource = None;
        let default = match p.default {
            PropertyDefault::Resource { default_url, usage, kind } => {
                let style_usage = StyleResourceUse::from_bits(usage.bits()).ok_or_else(|| {
                    PluginError::invalid_argument(format!(
                        "property '{}': unknown resource usage bits {:#x}",
                        p.name,
                        usage.bits()
                    ))
                })?;
                if style_usage.is_empty() {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}': resource usage must not be empty",
                        p.name
                    )));
                }
                resource = Some(ResourceSpec { usage: style_usage, kind });
                ValidatedDefault::String(default_url.to_owned())
            }
            PropertyDefault::Map(inner) => {
                if scope != StylePropertyScope::Paint {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}': map properties are only supported in paint",
                        p.name
                    )));
                }
                if p.paint_lays_out {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}': map properties cannot set paint_lays_out",
                        p.name
                    )));
                }
                ValidatedDefault::Map(Box::new(validate_scalar_default(p.name, *inner)?))
            }
            scalar => validate_scalar_default(p.name, scalar)?,
        };

        if scope == StylePropertyScope::Layout {
            if p.transitions {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': layout properties do not support transitions",
                    p.name
                )));
            }
            if p.paint_lays_out {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': layout properties cannot set paint_lays_out",
                    p.name
                )));
            }
        }

        let attribute = if p.attribute_name.is_empty() {
            None
        } else {
            let attr = p.attribute_name;
            if scope != StylePropertyScope::Paint {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': attribute_name is only supported on paint properties",
                    p.name
                )));
            }
            if !p.data_driven {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': attribute_name requires data_driven",
                    p.name
                )));
            }
            if !default.supports_paint_binder() {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': attribute_name is only supported on Float, Color, Vec2, RotationDegrees, Enum, and Bool paint properties",
                    p.name
                )));
            }
            if !attributes.insert(attr.to_owned()) {
                return Err(PluginError::invalid_argument(format!(
                    "layer '{}' has duplicate attribute '{attr}'",
                    desc.name
                )));
            }
            Some(attr.to_owned())
        };

        if let Some(spec) = resource {
            let paint = scope == StylePropertyScope::Paint;
            if paint && spec.usage != StyleResourceUse::DRAW {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': only drawing reads a paint resource property",
                    p.name
                )));
            }
            if paint && p.data_driven {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': paint resource properties name one file for the layer",
                    p.name
                )));
            }
            if !paint && source_kind != SourceKind::Geometry {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': layout resource properties need a geometry layer",
                    p.name
                )));
            }
            if attribute.is_some() || p.paint_lays_out {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': resource properties take no attribute and don't lay out paint",
                    p.name
                )));
            }
            if p.transitions {
                return Err(PluginError::invalid_argument(format!(
                    "property '{}': resource properties do not support transitions",
                    p.name
                )));
            }
        }

        properties.push(ValidatedProperty {
            name: p.name.to_owned(),
            scope,
            data_driven: p.data_driven,
            paint_lays_out: p.paint_lays_out,
            transitions: p.transitions,
            attribute,
            default,
            resource,
        });
    }

    if data_driven_paint > MAX_DYNAMIC_DATA_DRIVEN_PAINT {
        return Err(PluginError::invalid_argument(format!(
            "layer '{}' has {data_driven_paint} data-driven paint properties, exceeding maximum ({MAX_DYNAMIC_DATA_DRIVEN_PAINT})",
            desc.name
        )));
    }

    for prop in &properties {
        if let Some(base) = prop.name.strip_suffix("-transition")
            && paint_names.contains(base)
        {
            return Err(PluginError::invalid_argument(format!(
                "property '{}' collides with paint transition property for '{base}'",
                prop.name
            )));
        }
    }

    Ok(ValidatedLayerDesc {
        name: desc.name.to_owned(),
        source_kind,
        picks_tiles,
        data_only,
        tile_order,
        terrain,
        is_volume: desc.is_volume,
        reports_content_elevation: desc.reports_content_elevation,
        reads_style_images: desc.reads_style_images,
        participates_in_placement: desc.participates_in_placement,
        properties,
    })
}
