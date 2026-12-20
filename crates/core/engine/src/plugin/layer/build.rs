//! Plugin tile-worker build and geometry builder adapters.

use std::borrow::Cow;
use std::sync::Arc;

use mln_plugin::backend::{TileBuildCxBackend, TileGeometryBuilderBackend};
use mln_plugin::{
    CollisionItem, Color as PluginColor, DrawRange as PluginDrawRange, Error as PluginError, EvaluatedLayer,
    GroundFrame as PluginGroundFrame, IndexStreamId, LatLng as PluginLatLng, LayoutResource as PluginLayoutResource,
    LoadedFeatureInfo, MapMode as PluginMapMode, PointI16, ResourceId, Result as PluginResult, TileId,
    Vec2 as PluginVec2, VertexStreamId,
};
use mln_style::PropertyEvaluationParameters;
use mln_style::crs::WorldMapping;
use mln_style::expression::{EvaluationContext, ValueConverter};
use mln_style::feature::{GeometryCollection, GeometryTileFeature};
use mln_style::layer::dynamic::{DynamicDefault, DynamicPropertyValue};
use mln_style::property::evaluated::Evaluated;
use mln_style::property::value::PropertyValue;
use mln_style::tile_id::CanonicalTileID;

use super::convert::{
    EngineArcEvaluatedLayer, from_color, from_feature_type, from_identifier, from_lat_lng, from_map_mode,
    from_overscaled_tile_id, to_draw_range, to_ground_frame, validate_vertex_bytes,
};
use crate::layer::dynamic::{DynamicBucket, DynamicBuildCx, DynamicCollisionItem, DynamicEvaluatedLayer};
use crate::layer::layer_resource::DrawResourceRef;
use crate::map::MapMode;
use crate::tile::{OverscaledTileID, TileLayer};

// Tile-worker build backends

pub(super) struct LoadedFeature<'a> {
    pub(super) feature_index: usize,
    pub(super) feature: crate::tile::Feature<'a>,
    pub(super) geometry: GeometryCollection,
}

pub struct EngineTileBuildCx<'r, 'a> {
    tile: OverscaledTileID,
    canonical: CanonicalTileID,
    world: &'a WorldMapping,
    zoom: f64,
    params: PropertyEvaluationParameters,
    mode: MapMode,
    pixel_ratio: f32,
    first_load: bool,
    selected_features: &'a [usize],
    source_layer: &'r TileLayer<'a>,
    layers: Vec<EngineArcEvaluatedLayer>,
    cx: &'r mut DynamicBuildCx<'a>,
    current: Option<LoadedFeature<'r>>,
    layout_text: String,
    /// The files the features draw with, for the bucket.
    draw_resources: DynamicBucket,
}

impl<'r, 'a> EngineTileBuildCx<'r, 'a> {
    pub fn new(cx: &'r mut DynamicBuildCx<'a>, source_layer: &'r TileLayer<'a>) -> Self {
        let tile = cx.tile();
        let canonical = *cx.canonical();
        let world = cx.world();
        let zoom = cx.zoom();
        let params = cx.parameters();
        let mode = cx.mode();
        let pixel_ratio = cx.pixel_ratio();
        let first_load = cx.first_load();
        let selected_features = cx.selected_features();
        let layers = cx.layers().iter().map(|l| EngineArcEvaluatedLayer { inner: Arc::clone(l) }).collect();
        Self {
            tile,
            canonical,
            world,
            zoom,
            params,
            mode,
            pixel_ratio,
            first_load,
            selected_features,
            source_layer,
            layers,
            cx,
            current: None,
            layout_text: String::new(),
            draw_resources: DynamicBucket::default(),
        }
    }

    #[must_use]
    pub fn layer_ref(&self, index: usize) -> Option<&DynamicEvaluatedLayer> {
        self.layers.get(index).map(|l| l.inner.as_ref())
    }

    #[must_use]
    pub fn has_loaded_feature(&self) -> bool {
        self.current.is_some()
    }

    #[must_use]
    pub fn raw_feature_ring(&self, ring_index: usize) -> Option<&[mln_style::geometry::Point<i16>]> {
        self.current.as_ref()?.geometry.get(ring_index).map(Vec::as_slice)
    }

    pub fn take_draw_resources(&mut self) -> Vec<DrawResourceRef> {
        std::mem::take(&mut self.draw_resources.draw_resources)
    }

    #[must_use]
    pub fn raw_ground_frames(&self, points: &[[i16; 2]]) -> Vec<Option<[f32; 4]>> {
        self.world
            .tile_ground_frames(&self.canonical, points)
            .into_iter()
            .map(|frame| frame.map(|f| [f.east[0] as f32, f.east[1] as f32, f.north[0] as f32, f.north[1] as f32]))
            .collect()
    }

    pub(super) fn eval_layout_value<T>(
        &self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
        extract: impl for<'p> FnOnce(&'p DynamicPropertyValue, &'p DynamicDefault) -> Option<(&'p PropertyValue<T>, T)>,
    ) -> PluginResult<T>
    where
        T: Clone + Default + std::fmt::Debug + ValueConverter + 'static,
    {
        let layer = self
            .layers
            .get(layer_index)
            .ok_or_else(|| PluginError::not_found(format!("layer_index {layer_index} out of range")))?;
        let slot = layout_slot as usize;
        let style = &layer.inner.style;
        let prop = style
            .layout
            .get(slot)
            .ok_or_else(|| PluginError::invalid_argument(format!("layout slot {layout_slot} out of range")))?;
        let desc = style
            .dynamic_type()
            .layout_property(slot)
            .ok_or_else(|| PluginError::invalid_argument(format!("layout slot {layout_slot} out of range")))?;
        let (pv, default) = extract(prop, &desc.default).ok_or_else(|| {
            PluginError::invalid_argument(format!("layout slot {layout_slot} has mismatched property type"))
        })?;
        let evaluated = Evaluated::plain(pv, &self.params, default);
        if let Some(val) = evaluated.constant() {
            return Ok(val);
        }
        if for_current_feature {
            let loaded = self
                .current
                .as_ref()
                .ok_or_else(|| PluginError::invalid_state("no feature loaded; call load_feature first"))?;
            let ctx = EvaluationContext::with_zoom_feature(self.zoom, Some(&loaded.feature))
                .with_global_state(self.params.global_state.as_deref())
                .with_canonical_tile_id(Some(&self.canonical))
                .with_world(Some(self.world))
                .with_available_images(self.cx.available_images())
                .with_unavailable_images(self.cx.unavailable_images());
            Ok(evaluated.evaluate(&ctx))
        } else {
            let ctx = EvaluationContext::new(self.zoom)
                .with_global_state(self.params.global_state.as_deref())
                .with_canonical_tile_id(Some(&self.canonical))
                .with_world(Some(self.world))
                .with_available_images(self.cx.available_images())
                .with_unavailable_images(self.cx.unavailable_images());
            Ok(evaluated.evaluate(&ctx))
        }
    }
}

impl TileBuildCxBackend for EngineTileBuildCx<'_, '_> {
    fn tile_id(&self) -> TileId {
        from_overscaled_tile_id(self.tile)
    }

    fn zoom(&self) -> f64 {
        self.zoom
    }

    fn mode(&self) -> PluginMapMode {
        from_map_mode(self.mode)
    }

    fn pixel_ratio(&self) -> f32 {
        self.pixel_ratio
    }

    fn first_load(&self) -> bool {
        self.first_load
    }

    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn layer(&self, index: usize) -> Option<EvaluatedLayer<'_>> {
        self.layers.get(index).map(|l| EvaluatedLayer::from_backend(l))
    }

    fn eval_layout_f32(&self, layer_index: usize, layout_slot: u32, for_current_feature: bool) -> PluginResult<f32> {
        self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
            (DynamicPropertyValue::Float(pv), DynamicDefault::Float(d)) => Some((pv, *d)),
            _ => None,
        })
    }

    fn eval_layout_bool(&self, layer_index: usize, layout_slot: u32, for_current_feature: bool) -> PluginResult<bool> {
        self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
            (DynamicPropertyValue::Bool(pv), DynamicDefault::Bool(d)) => Some((pv, *d)),
            _ => None,
        })
    }

    fn eval_layout_color(
        &self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
    ) -> PluginResult<PluginColor> {
        self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
            (DynamicPropertyValue::Color(pv), DynamicDefault::Color(d)) => Some((pv, *d)),
            _ => None,
        })
        .map(from_color)
    }

    fn eval_layout_vec2(
        &self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
    ) -> PluginResult<PluginVec2> {
        self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
            (DynamicPropertyValue::Vec2(pv), DynamicDefault::Vec2(d)) => Some((pv, *d)),
            _ => None,
        })
        .map(|[x, y]| PluginVec2::new(x, y))
    }

    fn eval_layout_lat_lng(
        &self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
    ) -> PluginResult<PluginLatLng> {
        self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
            (DynamicPropertyValue::LatLng(pv), DynamicDefault::LatLng(d)) => Some((pv, *d)),
            _ => None,
        })
        .map(from_lat_lng)
    }

    fn eval_layout_rotation_degrees(
        &self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
    ) -> PluginResult<f32> {
        self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
            (DynamicPropertyValue::Rotation(pv), DynamicDefault::Rotation(d)) => Some((pv, *d)),
            _ => None,
        })
        .map(|r| r.angle() as f32)
    }

    fn eval_layout_str(
        &mut self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
    ) -> PluginResult<&str> {
        let val =
            self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
                (DynamicPropertyValue::String(pv), DynamicDefault::String(d)) => Some((pv, d.as_ref().to_owned())),
                _ => None,
            })?;
        self.layout_text = val;
        Ok(self.layout_text.as_str())
    }

    fn eval_draw_resource(
        &mut self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
    ) -> PluginResult<Option<u32>> {
        let layer = self
            .layers
            .get(layer_index)
            .ok_or_else(|| PluginError::not_found(format!("layer_index {layer_index} out of range")))?;
        let slot = layout_slot as usize;
        let style = &layer.inner.style;
        let desc = style.dynamic_type().layout_property(slot);
        let (Some(prop), Some(desc)) = (style.layout.get(slot), desc) else {
            return Err(PluginError::invalid_argument(format!("layout slot {layout_slot} is not a resource property")));
        };
        let Some(spec) = desc.resource else {
            return Err(PluginError::invalid_argument(format!(
                "layout slot {layout_slot} is not a draw resource property"
            )));
        };
        if !spec.usage.draws() {
            return Err(PluginError::invalid_argument(format!(
                "layout slot {layout_slot} is not a draw resource property"
            )));
        }
        let origin = prop.url_origin();
        let kind = spec.kind;
        let url = self.eval_layout_str(layer_index, layout_slot, for_current_feature)?;
        if url.is_empty() {
            return Ok(None);
        }
        let url = url.to_owned();
        let index = self.draw_resources.add_draw_resource(kind, &url, origin);
        u32::try_from(index).map(Some).map_err(|_| PluginError::invalid_state("too many draw resources"))
    }

    fn eval_layout_resource(
        &mut self,
        layer_index: usize,
        layout_slot: u32,
        for_current_feature: bool,
    ) -> PluginResult<Option<PluginLayoutResource<'_>>> {
        let layer = self
            .layers
            .get(layer_index)
            .ok_or_else(|| PluginError::not_found(format!("layer_index {layer_index} out of range")))?;
        let slot = layout_slot as usize;
        let style = &layer.inner.style;
        let desc = style.dynamic_type().layout_property(slot);
        let (Some(prop), Some(desc)) = (style.layout.get(slot), desc) else {
            return Err(PluginError::invalid_argument(format!("layout slot {layout_slot} is not a resource property")));
        };
        let Some(spec) = desc.resource else {
            return Err(PluginError::invalid_argument(format!(
                "layout slot {layout_slot} is not a layout resource property"
            )));
        };
        if !spec.usage.lays_out() {
            return Err(PluginError::invalid_argument(format!(
                "layout slot {layout_slot} is not a layout resource property"
            )));
        }
        if !for_current_feature
            && matches!(prop, DynamicPropertyValue::String(PropertyValue::Expression(expr)) if !expr.is_feature_constant())
        {
            return Err(PluginError::invalid_state(
                "feature-dependent layout resource requires for_current_feature = true",
            ));
        }
        let kind = spec.kind;
        let origin = prop.url_origin();
        let url = self.eval_layout_str(layer_index, layout_slot, for_current_feature)?.to_owned();
        if url.is_empty() {
            return Ok(None);
        }
        Ok(self
            .cx
            .layer_resource(kind, &url, origin)
            .map(|r| PluginLayoutResource { id: ResourceId(r.id), bytes: &r.bytes }))
    }

    fn eval_layout_enum(&self, layer_index: usize, layout_slot: u32, for_current_feature: bool) -> PluginResult<u32> {
        let layer = self
            .layers
            .get(layer_index)
            .ok_or_else(|| PluginError::not_found(format!("layer_index {layer_index} out of range")))?;
        let slot = layout_slot as usize;
        let desc = layer
            .inner
            .style
            .dynamic_type()
            .layout_property(slot)
            .ok_or_else(|| PluginError::invalid_argument(format!("layout slot {layout_slot} out of range")))?;
        let DynamicDefault::Enum { variants, default } = &desc.default else {
            return Err(PluginError::invalid_argument(format!("layout slot {layout_slot} is not an enum property")));
        };
        let val =
            self.eval_layout_value(layer_index, layout_slot, for_current_feature, |prop, def| match (prop, def) {
                (DynamicPropertyValue::Enum(pv), DynamicDefault::Enum { variants, default }) => {
                    let s = variants.get(*default as usize).map(AsRef::as_ref).unwrap_or_default();
                    Some((pv, s.to_owned()))
                }
                _ => None,
            })?;
        Ok(variants.iter().position(|v| v.as_ref() == val.as_str()).map_or(*default, |i| i as u32))
    }

    fn feature_count(&self) -> usize {
        self.selected_features.len()
    }

    fn load_feature(&mut self, selected_index: usize) -> PluginResult<LoadedFeatureInfo> {
        let &feature_index = self
            .selected_features
            .get(selected_index)
            .ok_or_else(|| PluginError::not_found("selected_index out of range"))?;
        let feature = self
            .source_layer
            .feature(feature_index)
            .map_err(|e| PluginError::native(format!("failed to decode feature {feature_index}: {e}")))?;
        let feature_type = from_feature_type(feature.feature_type());
        let id = from_identifier(feature.id());
        let geometry = feature
            .geometry()
            .map_err(|e| PluginError::native(format!("failed to decode feature {feature_index} geometry: {e}")))?
            .into_owned();
        let ring_count = geometry.len();
        self.current = Some(LoadedFeature { feature_index, feature, geometry });
        Ok(LoadedFeatureInfo { feature_index, feature_type, ring_count, id })
    }

    fn feature_ring(&self, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        self.current
            .as_ref()?
            .geometry
            .get(ring_index)
            .map(|ring| Cow::Owned(ring.iter().map(|p| PointI16::new(p.x, p.y)).collect()))
    }

    fn ground_frames(&self, points: &[PointI16]) -> PluginResult<Vec<Option<PluginGroundFrame>>> {
        let points: Vec<[i16; 2]> = points.iter().map(|p| [p.x, p.y]).collect();
        Ok(self
            .world
            .tile_ground_frames(&self.canonical, &points)
            .into_iter()
            .map(|f| f.and_then(to_ground_frame))
            .collect())
    }

    fn populate_binders(&mut self, vertex_count: usize) -> PluginResult<()> {
        let loaded = self
            .current
            .as_ref()
            .ok_or_else(|| PluginError::invalid_state("no feature loaded; call load_feature first"))?;
        self.cx.populate_binders(loaded.feature_index, &loaded.feature, vertex_count);
        Ok(())
    }

    fn index_current_feature(&mut self) -> PluginResult<()> {
        let loaded = self
            .current
            .as_ref()
            .ok_or_else(|| PluginError::invalid_state("no feature loaded; call load_feature first"))?;
        self.cx.index_feature(loaded.feature_index, &loaded.geometry);
        Ok(())
    }

    fn depend_on_image(&mut self, name: &str) -> PluginResult<()> {
        self.cx.depend_on_image(name);
        Ok(())
    }
}

pub(super) struct EngineTileGeometryBuilder {
    pub(super) bucket: DynamicBucket,
}

impl EngineTileGeometryBuilder {
    pub(super) fn new() -> Self {
        Self { bucket: DynamicBucket::default() }
    }
}

impl TileGeometryBuilderBackend for EngineTileGeometryBuilder {
    fn add_vertices(&mut self, bytes: &[u8], vertex_count: usize, stride: u32) -> PluginResult<VertexStreamId> {
        validate_vertex_bytes(bytes, vertex_count, stride)?;
        let index = u32::try_from(self.bucket.vertices.len())
            .map_err(|_| PluginError::invalid_argument("too many vertex streams"))?;
        self.bucket.add_vertices(bytes.to_vec(), vertex_count, stride);
        Ok(VertexStreamId::new(index))
    }

    fn add_indexes(&mut self, indexes: &[u16]) -> PluginResult<IndexStreamId> {
        let index = u32::try_from(self.bucket.indexes.len())
            .map_err(|_| PluginError::invalid_argument("too many index streams"))?;
        self.bucket.add_indexes(indexes.to_vec());
        Ok(IndexStreamId::new(index))
    }

    fn add_draw_range(&mut self, range: PluginDrawRange) -> PluginResult<()> {
        self.bucket.ranges.push(to_draw_range(range));
        Ok(())
    }

    fn set_metadata(&mut self, bytes: &[u8]) -> PluginResult<()> {
        self.bucket.metadata = bytes.to_vec();
        Ok(())
    }

    fn set_max_elevation(&mut self, max_elevation: f32) -> PluginResult<()> {
        self.bucket.max_elevation = max_elevation;
        Ok(())
    }

    fn add_collision_item(&mut self, item: CollisionItem) -> PluginResult<()> {
        self.bucket.collision_items.push(DynamicCollisionItem {
            anchor: item.anchor,
            elevation: item.elevation,
            base_box_px: item.base_box_px,
            sort_key: item.sort_key,
            cross_tile_key: item.cross_tile_key,
            feature_index: item.feature_index,
        });
        Ok(())
    }
}
