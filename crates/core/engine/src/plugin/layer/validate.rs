//! Layer descriptor schema validation and static `DynamicLayerType` construction.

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
    MAX_DYNAMIC_PROPERTIES, ResourceSpec, ResourceUse as StyleResourceUse,
};
use mln_style::layer::{LayerTypeInfo, PropertyScope as StylePropertyScope, SourceKind};
use mln_style::types::Rotation;

use super::convert::{to_color, to_lat_lng};
use crate::layer::dynamic::{DynamicLayerConfig, DynamicLayerHandler, DynamicLayerType};
use crate::layer::render_layer::OnTerrain;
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
}

impl ValidatedDefault {
    pub(super) fn supports_paint_binder(&self) -> bool {
        matches!(
            self,
            Self::Float(_) | Self::Color(_) | Self::Vec2(_) | Self::Rotation(_) | Self::Enum { .. } | Self::Bool(_)
        )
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

pub(super) fn leak_str(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// A validated [`mln_plugin::LayerDesc`] ready to be committed and leaked into a
/// `&'static DynamicLayerType`.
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

    /// Leaks the validated descriptor into a `&'static DynamicLayerType` wired
    /// to the handler returned by `make_handler`.
    pub fn leak(
        self,
        make_handler: impl FnOnce(&'static str) -> Arc<dyn DynamicLayerHandler>,
    ) -> PluginResult<&'static DynamicLayerType> {
        let name = leak_str(self.name);
        let dyn_properties: Vec<DynamicPropertyDesc> = self
            .properties
            .into_iter()
            .map(|p| {
                let default = match p.default {
                    ValidatedDefault::Float(v) => DynamicDefault::Float(v),
                    ValidatedDefault::Bool(v) => DynamicDefault::Bool(v),
                    ValidatedDefault::Color(v) => DynamicDefault::Color(v),
                    ValidatedDefault::Vec2(v) => DynamicDefault::Vec2(v),
                    ValidatedDefault::LatLng(v) => DynamicDefault::LatLng(v),
                    ValidatedDefault::Rotation(v) => DynamicDefault::Rotation(v),
                    ValidatedDefault::String(v) => DynamicDefault::String(leak_str(v)),
                    ValidatedDefault::Enum { variants, default } => {
                        let leaked_variants: Vec<&'static str> = variants.into_iter().map(leak_str).collect();
                        DynamicDefault::Enum { variants: Box::leak(leaked_variants.into_boxed_slice()), default }
                    }
                };
                DynamicPropertyDesc {
                    name: leak_str(p.name),
                    scope: p.scope,
                    data_driven: p.data_driven,
                    default,
                    attribute: p.attribute.map(leak_str),
                    paint_lays_out: p.paint_lays_out,
                    resource: p.resource,
                    transitions: p.transitions,
                }
            })
            .collect();

        let style_type = DynamicStyleLayerType::leak(DynamicLayerDesc {
            info: LayerTypeInfo { name, source: self.source_kind, from_json: true },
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
        Ok(DynamicLayerType::leak(config, handler))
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
        TerrainMode::Stands => OnTerrain::Stands { hides_behind_ground: false },
        TerrainMode::StandsHidingBehindGround => OnTerrain::Stands { hides_behind_ground: true },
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
            PropertyDefault::Float(v) => {
                if !v.is_finite() {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}' default float must be finite",
                        p.name
                    )));
                }
                ValidatedDefault::Float(v)
            }
            PropertyDefault::Bool(v) => ValidatedDefault::Bool(v),
            PropertyDefault::Color(c) => {
                if !c.r.is_finite() || !c.g.is_finite() || !c.b.is_finite() || !c.a.is_finite() {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}' default color components must be finite",
                        p.name
                    )));
                }
                if !(0.0..=1.0).contains(&c.a) {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}' default color alpha {} must be in 0.0..=1.0",
                        p.name, c.a
                    )));
                }
                ValidatedDefault::Color(to_color(c))
            }
            PropertyDefault::Vec2(v) => {
                if !v.x.is_finite() || !v.y.is_finite() {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}' default vec2 must be finite",
                        p.name
                    )));
                }
                ValidatedDefault::Vec2([v.x, v.y])
            }
            PropertyDefault::LatLng(ll) => ValidatedDefault::LatLng(to_lat_lng(ll)?),
            PropertyDefault::RotationDegrees(deg) => {
                if !deg.is_finite() {
                    return Err(PluginError::invalid_argument(format!(
                        "property '{}' default rotation_degrees must be finite",
                        p.name
                    )));
                }
                ValidatedDefault::Rotation(Rotation::new(f64::from(deg)))
            }
            PropertyDefault::String(s) => ValidatedDefault::String(s.to_owned()),
            PropertyDefault::Enum { variants, default_index } => {
                if variants.is_empty() {
                    return Err(PluginError::invalid_argument(format!(
                        "enum property '{}' must declare at least one variant",
                        p.name
                    )));
                }
                if (default_index as usize) >= variants.len() {
                    return Err(PluginError::invalid_argument(format!(
                        "enum property '{}' default index {default_index} is out of range for {} variants",
                        p.name,
                        variants.len()
                    )));
                }
                let mut seen = HashSet::default();
                let mut owned = Vec::with_capacity(variants.len());
                for &v in variants {
                    if !seen.insert(v.to_owned()) {
                        return Err(PluginError::invalid_argument(format!(
                            "enum property '{}' has duplicate variant '{v}'",
                            p.name
                        )));
                    }
                    owned.push(v.to_owned());
                }
                ValidatedDefault::Enum { variants: owned, default: default_index }
            }
        };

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
