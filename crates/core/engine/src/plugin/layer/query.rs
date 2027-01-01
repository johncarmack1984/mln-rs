//! Plugin rendered-feature hit and frame-query adapters.

use std::borrow::Cow;
use std::sync::Arc;

use glam::Vec2 as GlamVec2;
use mln_plugin::backend::{FrameQueryCxMutBackend, FrameQueryCxReadBackend, HitCxBackend};
use mln_plugin::{
    Alignment, Color as PluginColor, Error as PluginError, EvaluatedLayer, HitInfo, LatLng as PluginLatLng, PointI16,
    Result as PluginResult, ScreenPoint, TileId, Vec2 as PluginVec2, View as PluginView,
};
use mln_style::color::Color;
use mln_style::expression::EvaluationContext;
use mln_style::feature::{FeatureState, GeometryCoordinate, GeometryRef, GeometryTileFeature};
use mln_style::geometry::Point;
use mln_style::property::{EvalProp, PropValue, PropertySpec, Scalar, ScalarType, ValueKind};
use mln_style::types::Rotation;

use super::convert::{
    EngineArcEvaluatedLayer, from_color, from_unwrapped_tile_id, to_alignment_type, to_lat_lng, to_pitch_scale_type,
    to_translate_anchor, unwrapped_tile_id,
};
use super::frame::EngineView;
use crate::camera::View;
use crate::layer::layer_type::EvaluatedLayer as LayerEvaluation;
use crate::layer::render_layer::{FrameQuery, LayerValues};
use crate::query::feature_index::QueryRegion;
use crate::query::translate_query_geometry;
use crate::tile::UnwrappedTileID;
use crate::tile::feature::Feature;

// Hit & frame query backends

pub struct EngineHitCx<'a> {
    evaluated: EngineArcEvaluatedLayer,
    view: EngineView<'a>,
    region: &'a QueryRegion<'a>,
    feature: &'a dyn GeometryTileFeature,
    feature_state: &'a FeatureState,
    query_geometry: Vec<PointI16>,
    screen_geometry: Vec<ScreenPoint>,
    feature_rings: Vec<Vec<PointI16>>,
}

impl<'a> EngineHitCx<'a> {
    pub fn new(
        values: &'a LayerValues,
        region: &'a QueryRegion<'a>,
        feature: &'a dyn GeometryTileFeature,
        geometry: GeometryRef<'_>,
        feature_state: &'a FeatureState,
    ) -> Self {
        let query_geometry = region.geometry.iter().map(|p| PointI16::new(p.x, p.y)).collect();
        let screen_geometry = region.screen.iter().map(|p| ScreenPoint { x: p.x, y: p.y }).collect();
        let feature_rings =
            geometry.iter().map(|ring| ring.iter().map(|p| PointI16::new(p.x, p.y)).collect()).collect();
        Self {
            evaluated: EngineArcEvaluatedLayer { inner: Arc::clone(&values.evaluated) },
            view: EngineView { inner: region.view },
            region,
            feature,
            feature_state,
            query_geometry,
            screen_geometry,
            feature_rings,
        }
    }

    #[must_use]
    pub fn evaluated_layer(&self) -> &LayerEvaluation {
        self.evaluated.inner.as_ref()
    }

    #[must_use]
    pub fn raw_view(&self) -> &View {
        self.region.view
    }

    pub(super) fn eval_context(&self) -> EvaluationContext<'_> {
        self.eval_context_at(self.region.view.zoom())
    }

    pub(super) fn eval_context_at(&self, zoom: f64) -> EvaluationContext<'_> {
        EvaluationContext::with_zoom_feature_state(zoom, Some(self.feature), Some(self.feature_state))
            .with_global_state(self.region.global_state)
            .with_canonical_tile_id(Some(&self.region.projector.tile_id().canonical))
            .with_world(Some(self.region.view.world()))
    }

    /// The layout property at `slot`, a property of `kind`, evaluated for
    /// the feature at the zoom of its tile's layout.
    fn eval_layout_scalar(&self, slot: u32, kind: ValueKind) -> PluginResult<Scalar> {
        let idx = slot as usize;
        let style = &self.evaluated.inner.style;
        let (Some(spec), Some(prop)) = (style.schema().layout.get(idx), style.layout().get(idx)) else {
            return Err(PluginError::invalid_argument(format!("layout slot {slot} out of range")));
        };
        if spec.kind != kind {
            let mismatch =
                if kind == ValueKind::Enum { "is not an enum property" } else { "has mismatched property type" };
            return Err(PluginError::invalid_argument(format!("layout slot {slot} {mismatch}")));
        }
        Ok(match prop {
            PropValue::Constant(value) => value.clone(),
            PropValue::Expression(expression) => {
                // Layout properties were evaluated at the tile's overscaled_z during build.
                let eval_cx = self.eval_context_at(f64::from(self.region.tile_id.overscaled_z));
                let value =
                    EvalProp::PerFeature { expression: Arc::clone(expression), default: spec.default.to_scalar() };
                value.evaluate_scalar(spec, &eval_cx)
            }
            PropValue::Undefined | PropValue::Map(_) | PropValue::ColorRamp(_) => spec.default.to_scalar(),
        })
    }

    /// [`eval_layout_scalar`](Self::eval_layout_scalar) of a property of `T`.
    fn eval_layout_value<T: ScalarType>(&self, slot: u32) -> PluginResult<T> {
        T::from_scalar(&self.eval_layout_scalar(slot, T::KIND)?)
            .ok_or_else(|| PluginError::invalid_argument(format!("layout slot {slot} has mismatched property type")))
    }

    /// The paint property at `slot`, a property of one of `kinds` and not a
    /// map, evaluated for the feature, with its spec.
    fn eval_paint_scalar(&self, slot: u32, kinds: &[ValueKind]) -> Option<(&PropertySpec, Scalar)> {
        let layer = &*self.evaluated.inner;
        let idx = slot as usize;
        let spec = layer.style.schema().paint.get(idx).filter(|spec| kinds.contains(&spec.kind) && !spec.is_map())?;
        Some((spec, layer.paint.get(idx)?.evaluate_scalar(spec, &self.eval_context())))
    }

    /// [`eval_paint_scalar`](Self::eval_paint_scalar) of a property of `T`.
    fn eval_paint_value<T: ScalarType>(&self, slot: u32) -> Option<T> {
        let (_, value) = self.eval_paint_scalar(slot, &[T::KIND])?;
        T::from_scalar(&value)
    }
}

impl HitCxBackend for EngineHitCx<'_> {
    fn info(&self) -> HitInfo<'_> {
        HitInfo {
            tile_id: from_unwrapped_tile_id(*self.region.projector.tile_id()),
            pixels_to_tile_units: self.region.pixels_to_tile_units,
            has_ground: self.region.ground.is_some(),
            query_geometry: Cow::Borrowed(&self.query_geometry),
            screen_geometry: Cow::Borrowed(&self.screen_geometry),
            feature_ring_count: self.feature_rings.len(),
        }
    }

    fn evaluated(&self) -> EvaluatedLayer<'_> {
        EvaluatedLayer::from_backend(&self.evaluated)
    }

    fn view(&self) -> PluginView<'_> {
        PluginView::from_backend(&self.view)
    }

    fn feature_ring(&self, index: usize) -> Option<Cow<'_, [PointI16]>> {
        self.feature_rings.get(index).map(|r| Cow::Borrowed(r.as_slice()))
    }

    fn eval_paint_f32(&self, slot: u32) -> PluginResult<f32> {
        self.eval_paint_value(slot)
            .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a float property")))
    }

    fn eval_paint_bool(&self, slot: u32) -> PluginResult<bool> {
        self.eval_paint_value(slot)
            .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a bool property")))
    }

    fn eval_paint_color(&self, slot: u32) -> PluginResult<PluginColor> {
        self.eval_paint_value::<Color>(slot)
            .map(from_color)
            .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a color property")))
    }

    fn eval_paint_vec2(&self, slot: u32) -> PluginResult<PluginVec2> {
        let [x, y] = self
            .eval_paint_value::<[f32; 2]>(slot)
            .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a vec2 property")))?;
        Ok(PluginVec2::new(x, y))
    }

    fn eval_paint_enum(&self, slot: u32) -> PluginResult<u32> {
        if self.evaluated.inner.style.schema().paint.get(slot as usize).is_none() {
            return Err(PluginError::invalid_argument(format!("paint slot {slot} out of range")));
        }
        self.eval_paint_scalar(slot, &[ValueKind::Enum])
            .and_then(|(_, value)| value.as_enum_index())
            .map(u32::from)
            .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not an enum property")))
    }

    fn eval_paint_rotation_degrees(&self, slot: u32) -> PluginResult<f32> {
        self.eval_paint_value::<Rotation>(slot)
            .map(|r| r.angle() as f32)
            .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a rotation property")))
    }

    fn eval_paint_string(&self, slot: u32) -> PluginResult<String> {
        self.eval_paint_scalar(slot, &[ValueKind::String, ValueKind::Enum])
            .and_then(|(spec, value)| match spec.kind {
                ValueKind::Enum => spec.enum_spec.as_ref()?.name(value.as_enum_index()?).map(str::to_owned),
                _ => value.as_str().map(str::to_owned),
            })
            .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a string/enum property")))
    }

    fn eval_layout_f32(&self, slot: u32) -> PluginResult<f32> {
        self.eval_layout_value::<f32>(slot)
    }

    fn eval_layout_bool(&self, slot: u32) -> PluginResult<bool> {
        self.eval_layout_value::<bool>(slot)
    }

    fn eval_layout_color(&self, slot: u32) -> PluginResult<PluginColor> {
        self.eval_layout_value::<Color>(slot).map(from_color)
    }

    fn eval_layout_vec2(&self, slot: u32) -> PluginResult<PluginVec2> {
        self.eval_layout_value::<[f32; 2]>(slot).map(|[x, y]| PluginVec2::new(x, y))
    }

    fn eval_layout_rotation_degrees(&self, slot: u32) -> PluginResult<f32> {
        self.eval_layout_value::<Rotation>(slot).map(|r| r.angle() as f32)
    }

    fn eval_layout_enum(&self, slot: u32) -> PluginResult<u32> {
        self.eval_layout_scalar(slot, ValueKind::Enum)?
            .as_enum_index()
            .map(u32::from)
            .ok_or_else(|| PluginError::invalid_argument(format!("layout slot {slot} is not an enum property")))
    }

    fn eval_layout_string(&self, slot: u32) -> PluginResult<String> {
        self.eval_layout_value::<String>(slot)
    }

    fn ground_height(&self, point: PointI16) -> f64 {
        self.region.ground_height(GeometryCoordinate::new(point.x, point.y))
    }

    fn translated_query_geometry(&self, translate: PluginVec2, anchor: Alignment) -> PluginResult<Vec<PointI16>> {
        let bearing = -self.region.view.bearing_rad() as f32;
        let translated = translate_query_geometry(
            self.region.geometry,
            [translate.x, translate.y],
            to_translate_anchor(anchor),
            bearing,
            self.region.pixels_to_tile_units,
        );
        let src = translated.as_deref().unwrap_or(self.region.geometry);
        Ok(src.iter().map(|p| PointI16::new(p.x, p.y)).collect())
    }

    fn plane_geometry(
        &self,
        elevation_m: f64,
        translate: PluginVec2,
        anchor: Alignment,
    ) -> PluginResult<Vec<PointI16>> {
        let plane = self.region.plane_geometry(elevation_m, [translate.x, translate.y], to_translate_anchor(anchor));
        Ok(plane.iter().map(|p| PointI16::new(p.x, p.y)).collect())
    }

    fn viewport_point(&self, x: f64, y: f64, elevation_m: f64) -> Option<PluginVec2> {
        let p = self.region.viewport_point(Point::new(x, y), elevation_m);
        Some(PluginVec2::new(p.x, p.y))
    }

    fn map_aligned_scale_at(&self, x: f64, y: f64) -> f64 {
        self.region.projector.map_aligned_scale_at(&Point::new(x, y))
    }

    fn pitch_scaled_size(
        &self,
        size: f32,
        point: PointI16,
        elevation_m: f64,
        pitch_scale: Alignment,
        pitch_alignment: Alignment,
    ) -> f32 {
        self.region.pitch_scaled_size(
            size,
            GeometryCoordinate::new(point.x, point.y),
            elevation_m,
            to_pitch_scale_type(pitch_scale),
            to_alignment_type(pitch_alignment),
        )
    }

    fn shows(&self, x: f64, y: f64, elevation_m: f64) -> bool {
        self.region.shows(Point::new(x, y), elevation_m)
    }
}

pub(super) struct EngineFrameQueryCxRo<'a> {
    pub(super) evaluated: EngineArcEvaluatedLayer,
    pub(super) view: EngineView<'a>,
    pub(super) query: &'a FrameQuery<'a>,
    pub(super) screen_geometry: Vec<ScreenPoint>,
}

impl<'a> EngineFrameQueryCxRo<'a> {
    pub(super) fn new(query: &'a FrameQuery<'a>) -> Self {
        let screen_geometry = query.geometry().iter().map(|p| ScreenPoint { x: p.x, y: p.y }).collect();
        Self {
            evaluated: EngineArcEvaluatedLayer { inner: Arc::clone(&query.values().evaluated) },
            view: EngineView { inner: query.view() },
            query,
            screen_geometry,
        }
    }
}

impl FrameQueryCxReadBackend for EngineFrameQueryCxRo<'_> {
    fn evaluated(&self) -> EvaluatedLayer<'_> {
        EvaluatedLayer::from_backend(&self.evaluated)
    }

    fn view(&self) -> PluginView<'_> {
        PluginView::from_backend(&self.view)
    }

    fn geometry(&self) -> Cow<'_, [ScreenPoint]> {
        Cow::Borrowed(&self.screen_geometry)
    }

    fn has_ground(&self) -> bool {
        self.query.ground(UnwrappedTileID::new(0, 0, 0)).is_some()
    }

    fn ground_height(&self, tile_id: TileId, x: f32, y: f32) -> f32 {
        let Ok(tile) = unwrapped_tile_id(tile_id) else {
            return 0.0;
        };
        self.query.ground(tile).map_or(0.0, |g| g.height(GlamVec2::new(x, y)))
    }

    fn ground_visibility(&self, tile_id: TileId, x: f64, y: f64, elevation_m: f64) -> f64 {
        let Ok(tile) = unwrapped_tile_id(tile_id) else {
            return 1.0;
        };
        self.query.ground(tile).map_or(1.0, |g| g.visibility(self.query.view(), Point::new(x, y), elevation_m))
    }
}

pub(super) struct EngineFrameQueryCxRw<'a> {
    pub(super) hits: &'a mut Vec<Feature>,
}

/// Parses a GeoJSON Feature object and appends it to `hits`.
pub fn push_geojson_feature(hits: &mut Vec<Feature>, geojson_feature: &str) -> PluginResult<()> {
    let parsed = mln_style::feature::geojson::parse_str(geojson_feature)
        .map_err(|e| PluginError::invalid_argument(format!("invalid GeoJSON: {e}")))?;
    let mln_style::feature::geojson::GeoJson::Feature { feature, .. } = parsed else {
        return Err(PluginError::invalid_argument("geojson_feature must be a GeoJSON Feature object"));
    };
    hits.push(Feature::from(feature));
    Ok(())
}

impl FrameQueryCxMutBackend for EngineFrameQueryCxRw<'_> {
    fn push_feature_json(&mut self, geojson_feature: &str) -> PluginResult<()> {
        push_geojson_feature(self.hits, geojson_feature)
    }

    fn push_point_feature(&mut self, position: PluginLatLng) -> PluginResult<()> {
        let ll = to_lat_lng(position)?;
        let point = geo_types::Point::new(ll.longitude(), ll.latitude());
        self.hits.push(Feature { geometry: Some(point.into()), ..Feature::default() });
        Ok(())
    }
}
