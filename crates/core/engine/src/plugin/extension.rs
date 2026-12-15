//! In-process host adapter for [`mln_plugin::StyleMember`],
//! [`mln_plugin::CompiledExpr`], and [`mln_plugin::TargetRouter`].

use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;

use mln_gfx::types::TextureChannelDataType;
use mln_plugin::backend::{
    CompiledExprHandle, ExprCompileCxBackend, FeatureTransformBuilderBackend, FeatureTransformCxBackend, RoutesBackend,
    StyleViewBackend, TransformPlanBackend,
};
use mln_plugin::{
    Color as PluginColor, CompiledExpr, EmptyAux, Error as PluginError, ExprCompileCx, FeatureId, FeatureTransform,
    FeatureTransformBuilder, FeatureTransformCx, FeatureType as PluginFeatureType, MemberPlace, PointI16,
    Result as PluginResult, Routes as PluginRoutes, StyleMember, StyleView, TargetRouter, TextureChannelType,
    TileId as PluginTileId, TransformAux, TransformFeatureInfo, TransformPlan, Vec2 as PluginVec2,
};
use mln_style::color::Color;
use mln_style::conversion::{Convertible, Error as ConversionError, value_to_json};
use mln_style::error::Error as StyleError;
use mln_style::expression::{Dependency, EvaluationContext, Functions, ValueConverter};
use mln_style::feature::{GeometryCollection, Identifier};
use mln_style::geometry::{FeatureType, Point};
use mln_style::member::{ErasedMember, Place, is_extension_member};
use mln_style::property::convert::{ParseOptions, convert_property_value};
use mln_style::property::value::PropertyValue;
use mln_style::types::VisibilityType;
use mln_style::{PropertyEvaluationParameters, Style};

use crate::layer::feature_transform::{
    AuxRef, EmptyAuxBehavior, FeatureTransformer, TransformContext, TransformEdits, TransformPlanner,
};
use crate::render::shared_targets::{Router, Routes};

// Compiled expressions

#[derive(Debug)]
pub(crate) enum EngineCompiledExpr {
    F32(PropertyValue<f32>),
    Color(PropertyValue<Color>),
    Vec2(PropertyValue<[f32; 2]>),
}

impl CompiledExprHandle for EngineCompiledExpr {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(crate) fn compile_property_value<T>(
    json: &str,
    functions: &Arc<Functions>,
) -> PluginResult<(PropertyValue<T>, Dependency)>
where
    T: mln_style::conversion::Converter + ValueConverter + Clone,
{
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|err| PluginError::invalid_argument(format!("invalid JSON: {err}")))?;
    let convertible = Convertible::from(&value);
    let mut error = ConversionError::default();
    let Some(prop) = convert_property_value::<T>(
        &convertible,
        &mut error,
        ParseOptions { allow_data_expressions: false, convert_tokens: false, interpolated: T::INTERPOLATED },
        functions,
    ) else {
        return Err(PluginError::invalid_argument(error.message));
    };
    let deps = match &prop {
        PropertyValue::Expression(expr) => expr.dependencies(),
        PropertyValue::Undefined | PropertyValue::Constant(_) => Dependency::NONE,
    };
    Ok((prop, deps))
}

pub(crate) fn eval_property_value<T: Clone + ValueConverter>(
    prop: &PropertyValue<T>,
    parameters: &PropertyEvaluationParameters,
    fallback: T,
) -> T {
    match prop {
        PropertyValue::Undefined => fallback,
        PropertyValue::Constant(value) => value.clone(),
        PropertyValue::Expression(expr) => {
            let context = EvaluationContext::new(parameters.zoom())
                .with_global_state(parameters.global_state.as_deref())
                .with_camera(parameters.camera)
                .with_canonical_tile_id(parameters.canonical.as_ref());
            expr.evaluate(&context, fallback)
        }
    }
}

pub(crate) fn eval_compiled_f32(
    expr: &CompiledExpr<f32>,
    parameters: &PropertyEvaluationParameters,
    fallback: f32,
) -> f32 {
    if let Some(&value) = expr.constant_value() {
        return value;
    }
    let Some(handle) = expr.handle() else {
        return fallback;
    };
    let Some(EngineCompiledExpr::F32(prop)) = handle.as_any().downcast_ref::<EngineCompiledExpr>() else {
        return fallback;
    };
    eval_property_value(prop, parameters, fallback)
}

pub(crate) fn eval_compiled_color(
    expr: &CompiledExpr<PluginColor>,
    parameters: &PropertyEvaluationParameters,
    fallback: PluginColor,
) -> PluginColor {
    if let Some(&value) = expr.constant_value() {
        return value;
    }
    let Some(handle) = expr.handle() else {
        return fallback;
    };
    let Some(EngineCompiledExpr::Color(prop)) = handle.as_any().downcast_ref::<EngineCompiledExpr>() else {
        return fallback;
    };
    let c = eval_property_value(
        prop,
        parameters,
        Color::rgba(fallback.r, fallback.g, fallback.b, fallback.a.clamp(0.0, 1.0)),
    );
    let [r, g, b, a] = c.straight_rgba();
    PluginColor::rgba(r, g, b, a)
}

pub(crate) fn eval_compiled_vec2(
    expr: &CompiledExpr<PluginVec2>,
    parameters: &PropertyEvaluationParameters,
    fallback: PluginVec2,
) -> PluginVec2 {
    if let Some(&value) = expr.constant_value() {
        return value;
    }
    let Some(handle) = expr.handle() else {
        return fallback;
    };
    let Some(EngineCompiledExpr::Vec2(prop)) = handle.as_any().downcast_ref::<EngineCompiledExpr>() else {
        return fallback;
    };
    let [x, y] = eval_property_value(prop, parameters, [fallback.x, fallback.y]);
    PluginVec2::new(x, y)
}

struct EngineExprCompileCx<'a> {
    functions: &'a Arc<Functions>,
    dependencies: Dependency,
}

impl ExprCompileCxBackend for EngineExprCompileCx<'_> {
    fn compile_f32(&mut self, json: &str) -> PluginResult<CompiledExpr<f32>> {
        let (prop, deps) = compile_property_value::<f32>(json, self.functions)?;
        self.dependencies |= deps;
        match prop {
            PropertyValue::Constant(value) => Ok(CompiledExpr::constant(value)),
            other => Ok(CompiledExpr::from_handle(Box::new(EngineCompiledExpr::F32(other)))),
        }
    }

    fn compile_color(&mut self, json: &str) -> PluginResult<CompiledExpr<PluginColor>> {
        let (prop, deps) = compile_property_value::<Color>(json, self.functions)?;
        self.dependencies |= deps;
        match prop {
            PropertyValue::Constant(c) => {
                let [r, g, b, a] = c.straight_rgba();
                Ok(CompiledExpr::constant(PluginColor::rgba(r, g, b, a)))
            }
            other => Ok(CompiledExpr::from_handle(Box::new(EngineCompiledExpr::Color(other)))),
        }
    }

    fn compile_vec2(&mut self, json: &str) -> PluginResult<CompiledExpr<PluginVec2>> {
        let (prop, deps) = compile_property_value::<[f32; 2]>(json, self.functions)?;
        self.dependencies |= deps;
        match prop {
            PropertyValue::Constant([x, y]) => Ok(CompiledExpr::constant(PluginVec2::new(x, y))),
            other => Ok(CompiledExpr::from_handle(Box::new(EngineCompiledExpr::Vec2(other)))),
        }
    }
}

// Style extension member adapter

struct EngineStyleMember<M: StyleMember> {
    name: Box<str>,
    place: Place,
    member: M,
}

impl<M: StyleMember> ErasedMember for EngineStyleMember<M> {
    fn name(&self) -> &str {
        &self.name
    }

    fn place(&self) -> Place {
        self.place
    }

    fn parse(
        &self,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Result<Arc<dyn Any + Send + Sync>, ConversionError> {
        self.parse_with_dependencies(value, functions).map(|(parsed, _)| parsed)
    }

    fn parse_with_dependencies(
        &self,
        value: &Convertible<'_>,
        functions: &Arc<Functions>,
    ) -> Result<(Arc<dyn Any + Send + Sync>, Dependency), ConversionError> {
        let style_val = mln_style::member::to_value(value);
        let json = serde_json::to_string(&value_to_json(&style_val))
            .map_err(|err| ConversionError::new(format!("failed to serialize member JSON: {err}")))?;
        let mut backend = EngineExprCompileCx { functions, dependencies: Dependency::NONE };
        let mut cx = ExprCompileCx::from_backend(&mut backend);
        let parsed = self.member.parse(&json, &mut cx).map_err(|err| ConversionError::new(err.message))?;
        Ok((Arc::from(parsed), backend.dependencies))
    }
}

pub(crate) fn build_member_plugin<M: StyleMember>(member: M) -> PluginResult<Arc<dyn ErasedMember>> {
    let name = member.name();
    if !is_extension_member(name) {
        return Err(PluginError::invalid_argument(format!(
            "extension member name '{name}' must have the form `<namespace>:<name>`"
        )));
    }
    let place = match member.place() {
        MemberPlace::Root => Place::Root,
        MemberPlace::Layer => Place::Layer,
    };
    Ok(Arc::new(EngineStyleMember { name: Box::from(name), place, member }))
}

// Shared-target router adapter

struct EngineStyleView<'a> {
    style: &'a Style,
}

impl StyleViewBackend for EngineStyleView<'_> {
    fn root_member_any(&self, name: &str) -> Option<&(dyn Any + Send + Sync)> {
        self.style.members().parsed(name)
    }

    fn layer_count(&self) -> usize {
        self.style.layers().len()
    }

    fn layer_id(&self, index: usize) -> Option<&str> {
        self.style.layers().nth(index).map(mln_style::Layer::id)
    }

    fn layer_type(&self, index: usize) -> Option<&str> {
        Some(self.style.layers().nth(index)?.style().type_name())
    }

    fn layer_source(&self, index: usize) -> Option<&str> {
        let source = self.style.layers().nth(index)?.style().base().source.as_str();
        (!source.is_empty()).then_some(source)
    }

    fn layer_source_layer(&self, index: usize) -> Option<&str> {
        let source_layer = self.style.layers().nth(index)?.style().base().source_layer.as_str();
        (!source_layer.is_empty()).then_some(source_layer)
    }

    fn layer_visible(&self, index: usize) -> bool {
        self.style.layers().nth(index).is_some_and(|layer| layer.style().base().visibility != VisibilityType::None)
    }

    fn layer_zoom_range(&self, index: usize) -> Option<(f32, f32)> {
        let base = self.style.layers().nth(index)?.style().base();
        Some((base.min_zoom as f32, base.max_zoom as f32))
    }

    fn layer_member_any(&self, index: usize, name: &str) -> Option<&(dyn Any + Send + Sync)> {
        self.style.layers().nth(index)?.members().parsed(name)
    }
}

struct EngineRoutes<'a> {
    routes: &'a mut Routes,
}

fn to_channel_kind(channel_type: TextureChannelType) -> TextureChannelDataType {
    match channel_type {
        TextureChannelType::UnsignedByte => TextureChannelDataType::UnsignedByte,
        TextureChannelType::HalfFloat => TextureChannelDataType::HalfFloat,
        TextureChannelType::Float => TextureChannelDataType::Float,
    }
}

impl RoutesBackend for EngineRoutes<'_> {
    fn target(&mut self, name: &str, channel_type: TextureChannelType) -> PluginResult<()> {
        self.routes.target(name, to_channel_kind(channel_type));
        Ok(())
    }

    fn target_with_max_scale(
        &mut self,
        name: &str,
        channel_type: TextureChannelType,
        max_scale: Option<f32>,
    ) -> PluginResult<()> {
        self.routes.target_with_max_scale(name, to_channel_kind(channel_type), max_scale);
        Ok(())
    }

    fn route(&mut self, layer_id: &str, target_name: &str) -> PluginResult<()> {
        self.routes.route(layer_id, target_name);
        Ok(())
    }
}

struct EngineTargetRouter<R: TargetRouter> {
    router: R,
}

impl<R: TargetRouter> Router for EngineTargetRouter<R> {
    fn route(&self, style: &Style, routes: &mut Routes) {
        let style_backend = EngineStyleView { style };
        let style_view = StyleView::from_backend(&style_backend);
        let mut routes_backend = EngineRoutes { routes };
        let mut plugin_routes = PluginRoutes::from_backend(&mut routes_backend);
        self.router.route(&style_view, &mut plugin_routes);
    }
}

pub(crate) fn build_router_plugin<R: TargetRouter>(router: R) -> Arc<dyn Router> {
    Arc::new(EngineTargetRouter { router })
}

// Feature transform adapter

fn to_empty_aux_behavior(empty_aux: EmptyAux) -> EmptyAuxBehavior {
    match empty_aux {
        EmptyAux::PassThrough => EmptyAuxBehavior::PassThrough,
        EmptyAux::Run => EmptyAuxBehavior::Run,
    }
}

fn from_feature_type(ft: FeatureType) -> PluginFeatureType {
    match ft {
        FeatureType::Unknown => PluginFeatureType::Unknown,
        FeatureType::Point => PluginFeatureType::Point,
        FeatureType::LineString => PluginFeatureType::LineString,
        FeatureType::Polygon => PluginFeatureType::Polygon,
    }
}

fn to_feature_type(ft: PluginFeatureType) -> FeatureType {
    match ft {
        PluginFeatureType::Unknown => FeatureType::Unknown,
        PluginFeatureType::Point => FeatureType::Point,
        PluginFeatureType::LineString => FeatureType::LineString,
        PluginFeatureType::Polygon => FeatureType::Polygon,
    }
}

fn from_identifier(id: Identifier) -> Option<FeatureId> {
    match id {
        Identifier::Null => None,
        Identifier::Uint(u) => Some(FeatureId::U64(u)),
        Identifier::Int(i) => Some(FeatureId::I64(i)),
        Identifier::Double(d) => {
            const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;
            if d.is_finite() && d.fract() == 0.0 && (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(&d) {
                if d >= 0.0 { Some(FeatureId::U64(d as u64)) } else { Some(FeatureId::I64(d as i64)) }
            } else {
                Some(FeatureId::String(d.to_string()))
            }
        }
        Identifier::String(s) => Some(FeatureId::String(s)),
    }
}

struct EngineTransformPlan<'a> {
    plan: &'a mut TransformPlanner,
}

impl TransformPlanBackend for EngineTransformPlan<'_> {
    fn attach(
        &mut self,
        target_layer: &str,
        aux: TransformAux<'_>,
        config: &[u8],
        empty_aux: EmptyAux,
    ) -> PluginResult<()> {
        let aux = match aux {
            TransformAux::None => AuxRef::None,
            TransformAux::Layer(id) => AuxRef::Layer(id),
            TransformAux::Source { source, source_layer } => AuxRef::Source { source, source_layer },
        };
        self.plan.attach(target_layer, aux, config, to_empty_aux_behavior(empty_aux));
        Ok(())
    }
}

struct EngineTransformCx<'a, 'b> {
    cx: &'a mut TransformContext<'b>,
}

impl FeatureTransformCxBackend for EngineTransformCx<'_, '_> {
    fn tile_id(&self) -> PluginTileId {
        let id = self.cx.tile_id();
        PluginTileId {
            overscaled_z: u32::from(id.overscaled_z),
            canonical_z: u32::from(id.canonical.z),
            canonical_x: id.canonical.x,
            canonical_y: id.canonical.y,
            wrap: i32::from(id.wrap),
        }
    }

    fn zoom(&self) -> f64 {
        self.cx.zoom()
    }

    fn config(&self) -> &[u8] {
        self.cx.config()
    }

    fn feature_count(&self) -> usize {
        self.cx.feature_count()
    }

    fn load_feature(&mut self, index: usize) -> PluginResult<TransformFeatureInfo> {
        let meta = self.cx.load_feature(index).map_err(|err| PluginError::invalid_argument(err.to_string()))?;
        Ok(TransformFeatureInfo {
            feature_index: meta.feature_index,
            feature_type: from_feature_type(meta.feature_type),
            ring_count: meta.ring_count,
            id: from_identifier(meta.id),
            bounds: meta.bounds,
        })
    }

    fn feature_ring(&self, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        let ring = self.cx.feature_ring(ring_index)?;
        Some(Cow::Owned(ring.iter().map(|p| PointI16::new(p.x, p.y)).collect()))
    }

    fn aux_feature_count(&self) -> usize {
        self.cx.aux_feature_count()
    }

    fn load_aux_feature(&mut self, index: usize) -> PluginResult<TransformFeatureInfo> {
        let meta = self.cx.load_aux_feature(index).map_err(|err| PluginError::invalid_argument(err.to_string()))?;
        Ok(TransformFeatureInfo {
            feature_index: meta.feature_index,
            feature_type: from_feature_type(meta.feature_type),
            ring_count: meta.ring_count,
            id: from_identifier(meta.id),
            bounds: meta.bounds,
        })
    }

    fn aux_feature_ring(&self, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        let ring = self.cx.aux_feature_ring(ring_index)?;
        Some(Cow::Owned(ring.iter().map(|p| PointI16::new(p.x, p.y)).collect()))
    }
}

struct EngineTransformBuilder<'a> {
    out: &'a mut TransformEdits,
}

impl FeatureTransformBuilderBackend for EngineTransformBuilder<'_> {
    fn drop_feature(&mut self, index: usize) -> PluginResult<()> {
        self.out.drop_feature(index).map_err(|err| PluginError::invalid_argument(err.to_string()))
    }

    fn replace_geometry(
        &mut self,
        index: usize,
        feature_type: PluginFeatureType,
        rings: &[&[PointI16]],
    ) -> PluginResult<()> {
        let geom: Vec<Vec<Point<i16>>> =
            rings.iter().map(|ring| ring.iter().map(|p| Point::new(p.x, p.y)).collect()).collect();
        self.out
            .replace_geometry(index, to_feature_type(feature_type), GeometryCollection::from(geom))
            .map_err(|err| PluginError::invalid_argument(err.to_string()))
    }
}

struct EngineFeatureTransform<T: FeatureTransform> {
    name: Box<str>,
    transform: T,
}

impl<T: FeatureTransform> FeatureTransformer for EngineFeatureTransform<T> {
    fn name(&self) -> &str {
        &self.name
    }

    fn plan(&self, style: &Style, plan: &mut TransformPlanner) {
        let style_backend = EngineStyleView { style };
        let style_view = StyleView::from_backend(&style_backend);
        let mut plan_backend = EngineTransformPlan { plan };
        let mut plugin_plan = TransformPlan::from_backend(&mut plan_backend);
        self.transform.plan(&style_view, &mut plugin_plan);
    }

    fn transform(&self, cx: &mut TransformContext<'_>, out: &mut TransformEdits) -> Result<(), StyleError> {
        let mut cx_backend = EngineTransformCx { cx };
        let mut plugin_cx = FeatureTransformCx::from_backend(&mut cx_backend);
        let mut out_backend = EngineTransformBuilder { out };
        let mut plugin_out = FeatureTransformBuilder::from_backend(&mut out_backend);
        self.transform.transform(&mut plugin_cx, &mut plugin_out).map_err(|err| StyleError::failed(err.message))
    }
}

pub(crate) fn build_feature_transform_plugin<T: FeatureTransform>(
    transform: T,
) -> PluginResult<Arc<dyn FeatureTransformer>> {
    let name = transform.name();
    if name.is_empty() {
        return Err(PluginError::invalid_argument("feature transform name must not be empty"));
    }
    Ok(Arc::new(EngineFeatureTransform { name: Box::from(name), transform }))
}
