//! Style extension members, compiled camera/zoom expressions, and shared-target
//! routers (`HOST_OP_REGISTER_MEMBER`, `HOST_OP_REGISTER_ROUTER`,
//! `HOST_OP_EXPR_COMPILE`, `HOST_OP_STYLE_VIEW_*`, `HOST_OP_ROUTES_*`).

use std::any::Any;
use std::sync::Arc;

use mln_engine::layer::{
    AuxRef, EmptyAuxBehavior, FeatureTransformer, Router, Routes, TransformContext, TransformEdits, TransformPlanner,
};
use mln_plugin_abi::json::{FeatureTransformDescJson, MemberDescJson, MemberPlaceJson, RouterDescJson};
use mln_plugin_abi::pod::{
    FeatureTransformPlanReqPod, FeatureTransformRunReqPod, MemberParseReqPod, RouterRouteReqPod,
};
use mln_plugin_abi::wire::{
    CompiledExprKind, CompiledExprValue, EvalCompiledExprReq, ExprCompileReq, MemberValueRef, NameReq,
    OptionalMemberValueReply, RoutesRouteReq, RoutesTargetReq, StyleViewLayerInfo, StyleViewLayerMemberReq,
    TransformBuilderReplaceGeometryReq, TransformCxInfoReply, TransformPlanAttachReq, U32Req, WireEmptyAux,
    WireFeatureId, WireFeatureType, WireTransformAux, WireTransformFeatureInfo, WireVec2,
};
use mln_plugin_abi::{GuestOp, decode_json, decode_json_or_default, decode_wire, pod};
use mln_style::color::Color;
use mln_style::conversion::{Convertible, Error as ConversionError, value_to_json};
use mln_style::error::{Error as StyleError, ErrorKind};
use mln_style::expression::{Dependency, EvaluationContext, Functions, ValueConverter};
use mln_style::feature::{GeometryCollection, Identifier};
use mln_style::geometry::{FeatureType, Point};
use mln_style::layer::ErasedLayerStyle;
use mln_style::member::{ErasedMember, Place, is_extension_member};
use mln_style::property::convert::{ParseOptions, convert_property_value};
use mln_style::property::value::PropertyValue;
use mln_style::types::VisibilityType;
use mln_style::{PropertyEvaluationParameters, Style};

use crate::error::Error;
use crate::plugin_host::context::{borrow_evaluate_cx, borrow_evaluated_layer};
use crate::plugin_host::resources::to_channel_type;
use crate::plugin_host::{
    BorrowedEntry, CallScope, GLOBAL_HANDLES, GuestTarget, HandleOwner, HostReply, abi_error, from_color,
    from_overscaled_tile_id, lookup_borrowed, next_handle, parse_registration_target, to_color, with_registration,
};
use crate::process_exit;

// Compiled expressions

pub(crate) enum HostCompiledExpr {
    F32(PropertyValue<f32>),
    Color(PropertyValue<Color>),
    Vec2(PropertyValue<[f32; 2]>),
}

pub(crate) struct HostExprCompileCx<'a> {
    functions: &'a Arc<Functions>,
    dependencies: Dependency,
}

fn compile_prop<T>(json: &str, functions: &Arc<Functions>) -> Result<(PropertyValue<T>, Dependency), Error>
where
    T: mln_style::conversion::Converter + ValueConverter + Clone,
{
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|err| Error::invalid_argument(format!("invalid JSON: {err}")))?;
    let convertible = Convertible::from(&value);
    let mut error = ConversionError::default();
    let Some(prop) = convert_property_value::<T>(
        &convertible,
        &mut error,
        ParseOptions { allow_data_expressions: false, convert_tokens: false, interpolated: T::INTERPOLATED },
        functions,
    ) else {
        return Err(Error::invalid_argument(error.message));
    };
    let deps = match &prop {
        PropertyValue::Expression(expr) => expr.dependencies(),
        PropertyValue::Undefined | PropertyValue::Constant(_) => Dependency::NONE,
    };
    Ok((prop, deps))
}

fn eval_prop<T: Clone + ValueConverter>(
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

fn borrow_compile_cx<'a>(handle: u64) -> Result<&'a mut HostExprCompileCx<'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `MemberParse` call.
        Some(BorrowedEntry::ExprCompileCx(ptr)) => Ok(unsafe { &mut *ptr.cast::<HostExprCompileCx<'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid expr_compile_cx handle {handle}"))),
    }
}

pub(crate) fn expr_compile(owner: HandleOwner, handle: u64, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_compile_cx(handle)?;
    let ExprCompileReq { kind } = decode_wire(req).map_err(abi_error)?;
    let json_str =
        core::str::from_utf8(payload).map_err(|_| Error::invalid_argument("expression JSON must be valid UTF-8"))?;
    let (compiled, deps) = match kind {
        CompiledExprKind::F32 => {
            let (prop, deps) = compile_prop::<f32>(json_str, cx.functions)?;
            (HostCompiledExpr::F32(prop), deps)
        }
        CompiledExprKind::Color => {
            let (prop, deps) = compile_prop::<Color>(json_str, cx.functions)?;
            (HostCompiledExpr::Color(prop), deps)
        }
        CompiledExprKind::Vec2 => {
            let (prop, deps) = compile_prop::<[f32; 2]>(json_str, cx.functions)?;
            (HostCompiledExpr::Vec2(prop), deps)
        }
    };
    cx.dependencies |= deps;
    let id = next_handle();
    GLOBAL_HANDLES.lock().compiled_exprs.insert(owner, id, Arc::new(compiled));
    Ok(HostReply::reply(pod::encode_u64(id).to_vec()))
}

pub(crate) fn compiled_expr_release(owner: HandleOwner, handle: u64) -> HostReply {
    if handle != 0 {
        // Drop the removed expression outside the `GLOBAL_HANDLES` lock so any
        // plugin evaluator destructor cannot deadlock if it releases handles.
        let removed = GLOBAL_HANDLES.lock().compiled_exprs.remove(owner, handle);
        drop(removed);
    }
    HostReply::empty()
}

pub(crate) fn evaluate_cx_eval_expr(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_evaluate_cx(handle)?;
    let EvalCompiledExprReq { expr_handle, fallback } = decode_wire(req).map_err(abi_error)?;
    let expr = GLOBAL_HANDLES.lock().compiled_exprs.get(owner, expr_handle).cloned();
    let result = match (expr.as_deref(), fallback) {
        (Some(HostCompiledExpr::F32(prop)), CompiledExprValue::F32(fb)) => {
            CompiledExprValue::F32(eval_prop(prop, cx.parameters, fb))
        }
        (Some(HostCompiledExpr::Color(prop)), CompiledExprValue::Color(fb)) => {
            let fallback_color = to_color(fb)?;
            CompiledExprValue::Color(from_color(eval_prop(prop, cx.parameters, fallback_color)))
        }
        (Some(HostCompiledExpr::Vec2(prop)), CompiledExprValue::Vec2(fb)) => {
            let [x, y] = eval_prop(prop, cx.parameters, [fb.x, fb.y]);
            CompiledExprValue::Vec2(WireVec2 { x, y })
        }
        _ => fallback,
    };
    HostReply::wire(&result)
}

// Style extension members

pub(crate) struct HostMemberValue {
    pub(crate) registration_id: u64,
    pub(crate) value_handle: u64,
    target: Arc<GuestTarget>,
}

impl Drop for HostMemberValue {
    fn drop(&mut self) {
        if process_exit::exiting() || self.value_handle == 0 {
            return;
        }
        crate::export::catch_and_log(|| {
            let _ = self.target.invoke_isolated(GuestOp::MemberDestroyValue, self.value_handle, &[], &[]);
        });
    }
}

struct PluginStyleMember {
    registration_id: u64,
    name: Box<str>,
    place: Place,
    target: Arc<GuestTarget>,
}

impl ErasedMember for PluginStyleMember {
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
        let mut cx = HostExprCompileCx { functions, dependencies: Dependency::NONE };
        let scope = CallScope::enter();
        let compile_cx = scope.register(BorrowedEntry::ExprCompileCx(core::ptr::from_mut(&mut cx).cast()));
        let req = MemberParseReqPod { compile_cx }.to_bytes();
        let reply = self
            .target
            .invoke_scoped(&scope, GuestOp::MemberParse, self.registration_id, &req, json.as_bytes())
            .map_err(|err| ConversionError::new(err.message().to_owned()))?;
        drop(scope);
        let value_handle = pod::decode_u64(&reply.reply)
            .map_err(|err| ConversionError::new(format!("invalid member handle: {err}")))?;
        let parsed: Arc<dyn Any + Send + Sync> = Arc::new(HostMemberValue {
            registration_id: self.registration_id,
            value_handle,
            target: Arc::clone(&self.target),
        });
        Ok((parsed, cx.dependencies))
    }
}

pub(crate) fn register_member(owner: HandleOwner, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let desc: MemberDescJson = decode_json(req).map_err(abi_error)?;
    if !is_extension_member(&desc.name) {
        return Err(Error::invalid_argument(format!(
            "extension member name '{}' must have the form `<namespace>:<name>`",
            desc.name
        )));
    }
    let place = match desc.place {
        MemberPlaceJson::Root => Place::Root,
        MemberPlaceJson::Layer => Place::Layer,
    };
    let registration_id = next_handle();
    let target = parse_registration_target(owner, payload, registration_id, true)?;
    let name_box: Box<str> = Box::from(desc.name);

    let place_str = match place {
        Place::Root => "root",
        Place::Layer => "layer",
    };
    with_registration(|builder, staged| {
        if builder.has_member(place, &name_box) || staged.has_member(place, &name_box) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                format!("{place_str} member {name_box} is already registered"),
            ));
        }
        Ok(())
    })?;

    Ok(HostReply::reply(pod::encode_u64(registration_id).to_vec()).with_on_commit(move || {
        with_registration(|builder, staged| {
            if builder.has_member(place, &name_box) || staged.has_member(place, &name_box) {
                return Err(Error::new(
                    ErrorKind::AlreadyExists,
                    format!("{place_str} member {name_box} is already registered"),
                ));
            }
            let member =
                Arc::new(PluginStyleMember { registration_id, name: name_box, place, target: Arc::clone(&target) });
            target.accept();
            staged.stage_member(member, target);
            Ok(())
        })
    }))
}

pub(crate) fn evaluated_layer_member(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let layer = borrow_evaluated_layer(handle)?;
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    let value = layer
        .style
        .base()
        .members()
        .get_by_name::<HostMemberValue>(&name)
        .map(|v| MemberValueRef { registration_id: v.registration_id, value_handle: v.value_handle });
    HostReply::wire(&OptionalMemberValueReply { value })
}

// Shared-target routers

struct PluginTargetRouter {
    registration_id: u64,
    target: Arc<GuestTarget>,
}

impl Router for PluginTargetRouter {
    fn route(&self, style: &Style, routes: &mut Routes) {
        let scope = CallScope::enter();
        let style_view = scope.register(BorrowedEntry::StyleView(core::ptr::from_ref(style)));
        let routes_handle = scope.register(BorrowedEntry::Routes(core::ptr::from_mut(routes)));
        let req = RouterRouteReqPod { style_view, routes: routes_handle }.to_bytes();
        let _ = self.target.invoke_scoped(&scope, GuestOp::RouterRoute, self.registration_id, &req, &[]);
        drop(scope);
    }
}

pub(crate) fn register_router(owner: HandleOwner, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let _desc: RouterDescJson = decode_json_or_default(req).map_err(abi_error)?;
    let registration_id = next_handle();
    let target = parse_registration_target(owner, payload, registration_id, true)?;
    with_registration(|_, _| Ok(()))?;
    Ok(HostReply::reply(pod::encode_u64(registration_id).to_vec()).with_on_commit(move || {
        with_registration(|_, staged| {
            let router = Arc::new(PluginTargetRouter { registration_id, target: Arc::clone(&target) });
            target.accept();
            staged.stage_router(router, target);
            Ok(())
        })
    }))
}

fn borrow_style_view<'a>(handle: u64) -> Result<&'a Style, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `RouterRoute` call.
        Some(BorrowedEntry::StyleView(ptr)) => Ok(unsafe { &*ptr }),
        _ => Err(Error::invalid_argument(format!("invalid style_view handle {handle}"))),
    }
}

fn borrow_routes<'a>(handle: u64) -> Result<&'a mut Routes, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `RouterRoute` call.
        Some(BorrowedEntry::Routes(ptr)) => Ok(unsafe { &mut *ptr }),
        _ => Err(Error::invalid_argument(format!("invalid routes handle {handle}"))),
    }
}

pub(crate) fn style_view_layers(handle: u64) -> Result<HostReply, Error> {
    let style = borrow_style_view(handle)?;
    let ids: Vec<String> = style.layers().map(|layer| layer.id().to_owned()).collect();
    HostReply::wire(&ids)
}

pub(crate) fn style_view_layer_infos(handle: u64) -> Result<HostReply, Error> {
    let style = borrow_style_view(handle)?;
    let infos: Vec<StyleViewLayerInfo> = style
        .layers()
        .map(|layer| {
            let style = layer.style();
            let base = style.base();
            StyleViewLayerInfo {
                id: layer.id().to_owned(),
                layer_type: style.type_name().to_owned(),
                source: (!base.source.is_empty()).then(|| base.source.clone()),
                source_layer: (!base.source_layer.is_empty()).then(|| base.source_layer.clone()),
                visible: base.visibility != VisibilityType::None,
                min_zoom: base.min_zoom as f32,
                max_zoom: base.max_zoom as f32,
            }
        })
        .collect();
    HostReply::wire(&infos)
}

pub(crate) fn style_view_root_member(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let style = borrow_style_view(handle)?;
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    let value = style
        .members()
        .get_by_name::<HostMemberValue>(&name)
        .map(|v| MemberValueRef { registration_id: v.registration_id, value_handle: v.value_handle });
    HostReply::wire(&OptionalMemberValueReply { value })
}

pub(crate) fn style_view_layer_member(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let style = borrow_style_view(handle)?;
    let StyleViewLayerMemberReq { layer_index, name } = decode_wire(req).map_err(abi_error)?;
    let value = style
        .layers()
        .nth(layer_index as usize)
        .and_then(|layer| layer.members().get_by_name::<HostMemberValue>(&name))
        .map(|v| MemberValueRef { registration_id: v.registration_id, value_handle: v.value_handle });
    HostReply::wire(&OptionalMemberValueReply { value })
}

pub(crate) fn routes_target(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let routes = borrow_routes(handle)?;
    let RoutesTargetReq { name, channel_type, max_scale } = decode_wire(req).map_err(abi_error)?;
    let kind = to_channel_type(channel_type);
    if let Some(scale) = max_scale {
        if !scale.is_finite() {
            return Err(Error::invalid_argument("max_scale must be finite"));
        }
        let scale = if scale <= 0.0 { None } else { Some(scale) };
        routes.target_with_max_scale(&name, kind, scale);
    } else {
        routes.target(&name, kind);
    }
    Ok(HostReply::empty())
}

pub(crate) fn routes_route(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let routes = borrow_routes(handle)?;
    let RoutesRouteReq { layer_id, target_name } = decode_wire(req).map_err(abi_error)?;
    routes.route(&layer_id, &target_name);
    Ok(HostReply::empty())
}

// Feature transforms

struct PluginFeatureTransform {
    registration_id: u64,
    name: Box<str>,
    target: Arc<GuestTarget>,
}

impl FeatureTransformer for PluginFeatureTransform {
    fn name(&self) -> &str {
        &self.name
    }

    fn plan(&self, style: &Style, plan: &mut TransformPlanner) {
        let scope = CallScope::enter();
        let style_view = scope.register(BorrowedEntry::StyleView(core::ptr::from_ref(style)));
        let plan_handle = scope.register(BorrowedEntry::TransformPlanner(core::ptr::from_mut(plan)));
        let req = FeatureTransformPlanReqPod { style_view, plan: plan_handle }.to_bytes();
        let _ = self.target.invoke_scoped(&scope, GuestOp::FeatureTransformPlan, self.registration_id, &req, &[]);
        drop(scope);
    }

    fn transform(&self, cx: &mut TransformContext<'_>, out: &mut TransformEdits) -> Result<(), StyleError> {
        let scope = CallScope::enter();
        let cx_handle = scope.register(BorrowedEntry::TransformContext(core::ptr::from_mut(cx).cast()));
        let builder_handle = scope.register(BorrowedEntry::TransformEdits(core::ptr::from_mut(out)));
        let req = FeatureTransformRunReqPod { cx: cx_handle, builder: builder_handle }.to_bytes();
        let res = self.target.invoke_scoped(&scope, GuestOp::FeatureTransformRun, self.registration_id, &req, &[]);
        drop(scope);
        res.map(|_| ()).map_err(|err| StyleError::failed(err.message().to_owned()))
    }
}

pub(crate) fn register_feature_transform(owner: HandleOwner, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let desc: FeatureTransformDescJson = decode_json(req).map_err(abi_error)?;
    if desc.name.is_empty() {
        return Err(Error::invalid_argument("feature transform name must not be empty"));
    }
    let registration_id = next_handle();
    let target = parse_registration_target(owner, payload, registration_id, true)?;
    let name_box: Box<str> = Box::from(desc.name);

    with_registration(|builder, staged| {
        if builder.has_feature_transform(&name_box) || staged.has_feature_transform(&name_box) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                format!("feature transform '{name_box}' is already registered"),
            ));
        }
        Ok(())
    })?;

    Ok(HostReply::reply(pod::encode_u64(registration_id).to_vec()).with_on_commit(move || {
        with_registration(|builder, staged| {
            if builder.has_feature_transform(&name_box) || staged.has_feature_transform(&name_box) {
                return Err(Error::new(
                    ErrorKind::AlreadyExists,
                    format!("feature transform '{name_box}' is already registered"),
                ));
            }
            let transform =
                Arc::new(PluginFeatureTransform { registration_id, name: name_box, target: Arc::clone(&target) });
            target.accept();
            staged.stage_feature_transform(transform, target);
            Ok(())
        })
    }))
}

fn borrow_transform_planner<'a>(handle: u64) -> Result<&'a mut TransformPlanner, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `FeatureTransformPlan` call.
        Some(BorrowedEntry::TransformPlanner(ptr)) => Ok(unsafe { &mut *ptr }),
        _ => Err(Error::invalid_argument(format!("invalid transform_plan handle {handle}"))),
    }
}

fn borrow_transform_cx<'a>(handle: u64) -> Result<&'a mut TransformContext<'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `FeatureTransformRun` call.
        Some(BorrowedEntry::TransformContext(ptr)) => Ok(unsafe { &mut *ptr.cast::<TransformContext<'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid transform_cx handle {handle}"))),
    }
}

fn borrow_transform_edits<'a>(handle: u64) -> Result<&'a mut TransformEdits, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `FeatureTransformRun` call.
        Some(BorrowedEntry::TransformEdits(ptr)) => Ok(unsafe { &mut *ptr }),
        _ => Err(Error::invalid_argument(format!("invalid transform_builder handle {handle}"))),
    }
}

pub(crate) fn transform_plan_attach(handle: u64, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let plan = borrow_transform_planner(handle)?;
    let TransformPlanAttachReq { target_layer, aux, empty_aux } = decode_wire(req).map_err(abi_error)?;
    let aux_ref = match &aux {
        WireTransformAux::None => AuxRef::None,
        WireTransformAux::Layer(id) => AuxRef::Layer(id.as_str()),
        WireTransformAux::Source { source, source_layer } => {
            AuxRef::Source { source: source.as_str(), source_layer: source_layer.as_str() }
        }
    };
    let empty_aux = match empty_aux {
        WireEmptyAux::PassThrough => EmptyAuxBehavior::PassThrough,
        WireEmptyAux::Run => EmptyAuxBehavior::Run,
    };
    plan.attach(&target_layer, aux_ref, payload, empty_aux);
    Ok(HostReply::empty())
}

fn wire_feature_type(ft: FeatureType) -> WireFeatureType {
    match ft {
        FeatureType::Unknown => WireFeatureType::Unknown,
        FeatureType::Point => WireFeatureType::Point,
        FeatureType::LineString => WireFeatureType::LineString,
        FeatureType::Polygon => WireFeatureType::Polygon,
    }
}

fn from_wire_feature_type(ft: WireFeatureType) -> FeatureType {
    match ft {
        WireFeatureType::Unknown => FeatureType::Unknown,
        WireFeatureType::Point => FeatureType::Point,
        WireFeatureType::LineString => FeatureType::LineString,
        WireFeatureType::Polygon => FeatureType::Polygon,
    }
}

fn wire_identifier(id: Identifier) -> Option<WireFeatureId> {
    match id {
        Identifier::Null => None,
        Identifier::Uint(u) => Some(WireFeatureId::U64(u)),
        Identifier::Int(i) => Some(WireFeatureId::I64(i)),
        Identifier::Double(d) => {
            const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;
            if d.is_finite() && d.fract() == 0.0 && (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(&d) {
                if d >= 0.0 { Some(WireFeatureId::U64(d as u64)) } else { Some(WireFeatureId::I64(d as i64)) }
            } else {
                Some(WireFeatureId::String(d.to_string()))
            }
        }
        Identifier::String(s) => Some(WireFeatureId::String(s)),
    }
}

pub(crate) fn transform_cx_info(handle: u64) -> Result<HostReply, Error> {
    let cx = borrow_transform_cx(handle)?;
    let reply = TransformCxInfoReply {
        tile_id: from_overscaled_tile_id(cx.tile_id()),
        zoom: cx.zoom(),
        feature_count: u32::try_from(cx.feature_count()).unwrap_or(u32::MAX),
        aux_feature_count: u32::try_from(cx.aux_feature_count()).unwrap_or(u32::MAX),
    };
    HostReply::wire_with_payload(&reply, cx.config().to_vec())
}

pub(crate) fn transform_cx_load_feature(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_transform_cx(handle)?;
    let U32Req { value } = decode_wire(req).map_err(abi_error)?;
    let meta = cx.load_feature(value as usize).map_err(|err| Error::invalid_argument(err.to_string()))?;
    let reply = WireTransformFeatureInfo {
        feature_index: u32::try_from(meta.feature_index).unwrap_or(u32::MAX),
        feature_type: wire_feature_type(meta.feature_type),
        ring_count: u32::try_from(meta.ring_count).unwrap_or(u32::MAX),
        id: wire_identifier(meta.id),
        bounds: meta.bounds,
    };
    HostReply::wire(&reply)
}

pub(crate) fn transform_cx_feature_ring(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_transform_cx(handle)?;
    let U32Req { value } = decode_wire(req).map_err(abi_error)?;
    let Some(ring) = cx.feature_ring(value as usize) else {
        return Err(Error::new(ErrorKind::NotFound, format!("feature ring {value} out of range")));
    };
    let pairs: Vec<[i16; 2]> = ring.iter().map(|p| [p.x, p.y]).collect();
    Ok(HostReply::payload(pod::encode_i16_pairs(&pairs)))
}

pub(crate) fn transform_cx_load_aux_feature(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_transform_cx(handle)?;
    let U32Req { value } = decode_wire(req).map_err(abi_error)?;
    let meta = cx.load_aux_feature(value as usize).map_err(|err| Error::invalid_argument(err.to_string()))?;
    let reply = WireTransformFeatureInfo {
        feature_index: u32::try_from(meta.feature_index).unwrap_or(u32::MAX),
        feature_type: wire_feature_type(meta.feature_type),
        ring_count: u32::try_from(meta.ring_count).unwrap_or(u32::MAX),
        id: wire_identifier(meta.id),
        bounds: meta.bounds,
    };
    HostReply::wire(&reply)
}

pub(crate) fn transform_cx_aux_feature_ring(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_transform_cx(handle)?;
    let U32Req { value } = decode_wire(req).map_err(abi_error)?;
    let Some(ring) = cx.aux_feature_ring(value as usize) else {
        return Err(Error::new(ErrorKind::NotFound, format!("aux feature ring {value} out of range")));
    };
    let pairs: Vec<[i16; 2]> = ring.iter().map(|p| [p.x, p.y]).collect();
    Ok(HostReply::payload(pod::encode_i16_pairs(&pairs)))
}

pub(crate) fn transform_builder_drop_feature(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let out = borrow_transform_edits(handle)?;
    let U32Req { value } = decode_wire(req).map_err(abi_error)?;
    out.drop_feature(value as usize).map_err(|err| Error::invalid_argument(err.to_string()))?;
    Ok(HostReply::empty())
}

pub(crate) fn transform_builder_replace_geometry(handle: u64, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let out = borrow_transform_edits(handle)?;
    let TransformBuilderReplaceGeometryReq { feature_index, feature_type, ring_lengths } =
        decode_wire(req).map_err(abi_error)?;
    let pairs = pod::decode_i16_pairs(payload).map_err(abi_error)?;
    let mut rings = Vec::with_capacity(ring_lengths.len());
    let mut offset = 0usize;
    for len in ring_lengths {
        let len = len as usize;
        let end = offset.checked_add(len).ok_or_else(|| Error::invalid_argument("ring point count overflow"))?;
        let slice = pairs
            .get(offset..end)
            .ok_or_else(|| Error::invalid_argument("replace_geometry payload shorter than ring_lengths"))?;
        rings.push(slice.iter().map(|&[x, y]| Point::new(x, y)).collect());
        offset = end;
    }
    if offset != pairs.len() {
        return Err(Error::invalid_argument("replace_geometry payload has trailing points"));
    }
    out.replace_geometry(feature_index as usize, from_wire_feature_type(feature_type), GeometryCollection::from(rings))
        .map_err(|err| Error::invalid_argument(err.to_string()))?;
    Ok(HostReply::empty())
}
