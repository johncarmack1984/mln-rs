//! Style extension members and data-only layer type for `org.maplibre.mlnrs.plugin.clip`.

use std::any::Any;

use mln_plugin::{
    Error, EvaluateCx, EvaluatedLayer, Evaluation, ExprCompileCx, LayerDesc, LayerInput, LayerInstance, LayerPlugin,
    MemberPlace, Result, StyleMember,
};

/// Style layer type name (`"type": "org.maplibre.mlnrs.plugin.clip"`).
pub const LAYER_TYPE: &str = "org.maplibre.mlnrs.plugin.clip";

/// Layer extension member listing the target layer IDs to clip.
pub const CLIP_LAYERS_MEMBER: &str = "org.maplibre.mlnrs.plugin:clip-layers";

/// Optional layer extension member selecting `"exclude"` (default) or
/// `"include"` clipping mode.
pub const CLIP_MODE_MEMBER: &str = "org.maplibre.mlnrs.plugin:clip-mode";

/// Parsed value of `org.maplibre.mlnrs.plugin:clip-layers`: target layer IDs in style order
/// with duplicates removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipLayers(pub Vec<String>);

/// Parsed value of `org.maplibre.mlnrs.plugin:clip-mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ClipMode {
    /// Remove portions of target features inside the clip geometry (default).
    #[default]
    Exclude = 0,
    /// Keep only portions of target features inside the clip geometry.
    Include = 1,
}

impl ClipMode {
    #[must_use]
    pub(crate) fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Exclude),
            1 => Some(Self::Include),
            _ => None,
        }
    }
}

pub(crate) struct ClipLayersMember;

impl StyleMember for ClipLayersMember {
    fn name(&self) -> &'static str {
        CLIP_LAYERS_MEMBER
    }

    fn place(&self) -> MemberPlace {
        MemberPlace::Layer
    }

    fn parse(&self, json: &str, _cx: &mut ExprCompileCx<'_>) -> Result<Box<dyn Any + Send + Sync>> {
        let value: serde_json::Value =
            serde_json::from_str(json).map_err(|err| Error::invalid_argument(format!("invalid JSON: {err}")))?;
        let Some(items) = value.as_array() else {
            return Err(Error::invalid_argument(format!(
                "'{CLIP_LAYERS_MEMBER}' must be a non-empty array of layer IDs"
            )));
        };
        if items.is_empty() {
            return Err(Error::invalid_argument(format!(
                "'{CLIP_LAYERS_MEMBER}' must contain at least one target layer ID"
            )));
        }
        let mut layers = Vec::with_capacity(items.len());
        for item in items {
            let Some(id) = item.as_str() else {
                return Err(Error::invalid_argument(format!("'{CLIP_LAYERS_MEMBER}' entries must be strings")));
            };
            if id.is_empty() {
                return Err(Error::invalid_argument(format!("'{CLIP_LAYERS_MEMBER}' entries must not be empty")));
            }
            if !layers.iter().any(|existing: &String| existing == id) {
                layers.push(id.to_owned());
            }
        }
        Ok(Box::new(ClipLayers(layers)))
    }
}

pub(crate) struct ClipModeMember;

impl StyleMember for ClipModeMember {
    fn name(&self) -> &'static str {
        CLIP_MODE_MEMBER
    }

    fn place(&self) -> MemberPlace {
        MemberPlace::Layer
    }

    fn parse(&self, json: &str, _cx: &mut ExprCompileCx<'_>) -> Result<Box<dyn Any + Send + Sync>> {
        let value: serde_json::Value =
            serde_json::from_str(json).map_err(|err| Error::invalid_argument(format!("invalid JSON: {err}")))?;
        let mode = match value.as_str() {
            Some("exclude") => ClipMode::Exclude,
            Some("include") => ClipMode::Include,
            _ => {
                return Err(Error::invalid_argument(format!(
                    "'{CLIP_MODE_MEMBER}' must be \"exclude\" or \"include\""
                )));
            }
        };
        Ok(Box::new(mode))
    }
}

/// Data-only geometry layer plugin for `org.maplibre.mlnrs.plugin.clip`.
///
/// Draws nothing of its own; its `source`, `source-layer`, `filter`,
/// `minzoom`/`maxzoom`, and `visibility` define the clipping geometry consumed
/// by [`crate::ClipTransform`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ClipLayerPlugin;

pub struct ClipLayerInstance;

impl LayerInstance for ClipLayerInstance {
    type TileResources = ();

    fn evaluate(&mut self, _cx: EvaluateCx<'_>) -> Evaluation {
        Evaluation::default()
    }
}

impl LayerPlugin for ClipLayerPlugin {
    type Instance = ClipLayerInstance;

    fn desc(&self) -> LayerDesc<'_> {
        LayerDesc::new(LAYER_TYPE, LayerInput::GeometryData)
    }

    fn create_instance(&self, _evaluated: EvaluatedLayer<'_>) -> Result<Self::Instance> {
        Ok(ClipLayerInstance)
    }
}
