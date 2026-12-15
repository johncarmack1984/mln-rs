//! Memory-isolated Plugin ABI adapter for [`mln_plugin::StyleMember`],
//! [`mln_plugin::CompiledExpr`], and [`mln_plugin::TargetRouter`].

use core::any::Any;
use core::cell::UnsafeCell;
use std::borrow::Cow;
#[expect(clippy::disallowed_types, reason = "mln-rs-plugin-c intentionally avoids mln-rs-style dependency")]
use std::collections::HashMap;
#[expect(clippy::disallowed_types, reason = "mln-rs-plugin-c intentionally avoids parking_lot dependency")]
use std::sync::{Arc, LazyLock, RwLock};

use mln_plugin::backend::{
    CompiledExprHandle, ExprCompileCxBackend, FeatureTransformBuilderBackend, FeatureTransformCxBackend, RoutesBackend,
    StyleViewBackend, TransformPlanBackend,
};
use mln_plugin::{
    Color, CompiledExpr, EmptyAux, Error, ExprCompileCx, FeatureTransform, FeatureTransformBuilder, FeatureTransformCx,
    FeatureType, PointI16, Result, Routes, StyleMember, StyleView, TargetRouter, TextureChannelType, TileId,
    TransformAux, TransformFeatureInfo, TransformPlan, Vec2,
};
use mln_plugin_abi::json::{FeatureTransformDescJson, MemberDescJson, RouterDescJson};
use mln_plugin_abi::pod::{
    self, FeatureTransformPlanReqPod, FeatureTransformRunReqPod, MemberParseReqPod, RouterRouteReqPod,
};
use mln_plugin_abi::wire::{
    CompiledExprKind, ExprCompileReq, MemberValueRef, NameReq, OptionalMemberValueReply, RoutesRouteReq,
    RoutesTargetReq, StyleViewLayerInfo, StyleViewLayerMemberReq, TransformBuilderReplaceGeometryReq,
    TransformCxInfoReply, TransformPlanAttachReq, U32Req, WireEmptyAux, WireTransformAux, WireTransformFeatureInfo,
};
use mln_plugin_abi::{GuestOp, HostOp};

use crate::convert::{
    abi_err, feature_id_from_wire, feature_type_from_wire, feature_type_to_wire, member_place_to_json,
    texture_channel_type_to_wire, tile_id_from_wire,
};
use crate::transport::{GuestRegistration, GuestReply, HostClient, next_guest_handle};

type SharedMemberValue = Arc<Box<dyn Any + Send + Sync>>;

struct StoredMemberValue {
    registration_id: u64,
    value: SharedMemberValue,
}

#[expect(
    clippy::disallowed_types,
    reason = "mln-rs-plugin-c intentionally avoids parking_lot and mln-rs-style dependencies"
)]
static MEMBER_VALUES: LazyLock<RwLock<HashMap<u64, StoredMemberValue>>> = LazyLock::new(|| RwLock::new(HashMap::new()));

fn insert_member_value(registration_id: u64, boxed: Box<dyn Any + Send + Sync>) -> Result<u64> {
    let handle = next_guest_handle();
    let mut table = MEMBER_VALUES.write().map_err(|_| Error::invalid_state("member value table poisoned"))?;
    table.insert(handle, StoredMemberValue { registration_id, value: Arc::new(boxed) });
    Ok(handle)
}

pub(crate) fn lookup_member_value(value_ref: MemberValueRef) -> Option<SharedMemberValue> {
    if value_ref.registration_id == 0 || value_ref.value_handle == 0 {
        return None;
    }
    let table = MEMBER_VALUES.read().ok()?;
    let entry = table.get(&value_ref.value_handle)?;
    // Verify the host-assigned globally unique `registration_id` matches so a
    // colliding guest-local `value_handle` from another plugin module never
    // resolves to an unrelated value in this module.
    (entry.registration_id == value_ref.registration_id).then(|| Arc::clone(&entry.value))
}

fn remove_member_value(handle: u64) {
    if handle != 0
        && let Ok(mut table) = MEMBER_VALUES.write()
    {
        table.remove(&handle);
    }
}

/// Append-only per-context cache that pins cloned `Arc` member values for the
/// lifetime of `&self` so `EvaluatedLayer::member_any` and
/// `StyleView::{root,layer}_member_any` can safely return `&(dyn Any + Send + Sync)`.
///
/// `!Sync` by construction (`UnsafeCell`), and moving `Arc` when the inner
/// `Vec` reallocates preserves shared provenance of the heap allocation.
pub(crate) struct MemberBorrowCache {
    values: UnsafeCell<Vec<SharedMemberValue>>,
}

impl MemberBorrowCache {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { values: UnsafeCell::new(Vec::new()) }
    }

    pub(crate) fn pin_and_borrow(&self, value: SharedMemberValue) -> &(dyn Any + Send + Sync) {
        let raw_ptr: *const (dyn Any + Send + Sync) = &**value;
        // SAFETY: `MemberBorrowCache` is `!Sync`; we never hold a `&mut Vec`
        // across any user callback, and we only ever push to the `Vec` until
        // `Drop`, so `value`'s heap allocation stays alive for all of `&self`.
        unsafe {
            (*self.values.get()).push(value);
            &*raw_ptr
        }
    }
}

// Compiled expressions

#[derive(Debug)]
pub(crate) struct AbiCompiledExpr {
    host: HostClient,
    handle: u64,
}

impl Drop for AbiCompiledExpr {
    fn drop(&mut self) {
        self.host.release_handle(HostOp::CompiledExprRelease, self.handle);
    }
}

impl CompiledExprHandle for AbiCompiledExpr {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[must_use]
pub(crate) fn downcast_compiled_expr<T>(expr: &CompiledExpr<T>) -> u64 {
    expr.handle().and_then(|h| h.as_any().downcast_ref::<AbiCompiledExpr>()).map_or(0, |e| e.handle)
}

struct AbiExprCompileCx {
    host: HostClient,
    handle: u64,
}

impl AbiExprCompileCx {
    fn compile(&self, kind: CompiledExprKind, json: &str) -> Result<u64> {
        let req = ExprCompileReq { kind };
        self.host.call_wire_u64(HostOp::ExprCompile, self.handle, &req, json.as_bytes())
    }
}

impl ExprCompileCxBackend for AbiExprCompileCx {
    fn compile_f32(&mut self, json: &str) -> Result<CompiledExpr<f32>> {
        let handle = self.compile(CompiledExprKind::F32, json)?;
        Ok(CompiledExpr::from_handle(Box::new(AbiCompiledExpr { host: self.host, handle })))
    }

    fn compile_color(&mut self, json: &str) -> Result<CompiledExpr<Color>> {
        let handle = self.compile(CompiledExprKind::Color, json)?;
        Ok(CompiledExpr::from_handle(Box::new(AbiCompiledExpr { host: self.host, handle })))
    }

    fn compile_vec2(&mut self, json: &str) -> Result<CompiledExpr<Vec2>> {
        let handle = self.compile(CompiledExprKind::Vec2, json)?;
        Ok(CompiledExpr::from_handle(Box::new(AbiCompiledExpr { host: self.host, handle })))
    }
}

// Style extension members

struct MemberReg<M: StyleMember> {
    member: M,
}

impl<M: StyleMember> GuestRegistration for MemberReg<M> {
    fn invoke(&self, host: HostClient, op: GuestOp, handle: u64, request: &[u8], payload: &[u8]) -> Result<GuestReply> {
        match op {
            GuestOp::MemberParse => {
                let req = MemberParseReqPod::from_bytes(request).map_err(abi_err)?;
                let json = core::str::from_utf8(payload)
                    .map_err(|_| Error::invalid_argument("member JSON is not valid UTF-8"))?;
                let mut backend = AbiExprCompileCx { host, handle: req.compile_cx };
                let mut compile_cx = ExprCompileCx::from_backend(&mut backend);
                let parsed = self.member.parse(json, &mut compile_cx)?;
                let value_handle = insert_member_value(handle, parsed)?;
                Ok(GuestReply::reply(pod::encode_u64(value_handle).to_vec()))
            }
            GuestOp::MemberDestroyValue => {
                remove_member_value(handle);
                Ok(GuestReply::empty())
            }
            _ => Err(Error::unsupported("unsupported guest opcode for StyleMember")),
        }
    }
}

pub(crate) fn register_member<M: StyleMember>(host: HostClient, member: M) -> Result<()> {
    let desc = MemberDescJson { name: member.name().to_owned(), place: member_place_to_json(member.place()) };
    let desc_json = mln_plugin_abi::encode_json(&desc).map_err(abi_err)?;
    host.register(HostOp::RegisterMember, &desc_json, Arc::new(MemberReg { member }))?;
    Ok(())
}

// Shared-target routers

struct AbiStyleView {
    host: HostClient,
    handle: u64,
    layers: Vec<StyleViewLayerInfo>,
    members: MemberBorrowCache,
}

impl AbiStyleView {
    fn new(host: HostClient, handle: u64) -> Self {
        let layers = match host.call_wire_no_req::<Vec<StyleViewLayerInfo>>(HostOp::StyleViewLayerInfos, handle) {
            Ok((v, _)) => v,
            Err(_) => host
                .call_wire_no_req::<Vec<String>>(HostOp::StyleViewLayers, handle)
                .map(|(ids, _)| {
                    ids.into_iter()
                        .map(|id| StyleViewLayerInfo {
                            id,
                            layer_type: String::new(),
                            source: None,
                            source_layer: None,
                            visible: true,
                            min_zoom: 0.0,
                            max_zoom: 24.0,
                        })
                        .collect()
                })
                .unwrap_or_default(),
        };
        Self { host, handle, layers, members: MemberBorrowCache::new() }
    }
}

impl StyleViewBackend for AbiStyleView {
    fn root_member_any(&self, name: &str) -> Option<&(dyn Any + Send + Sync)> {
        let req = NameReq { name: name.to_owned() };
        let (reply, _): (OptionalMemberValueReply, _) =
            self.host.call_wire(HostOp::StyleViewRootMember, self.handle, &req, &[]).ok()?;
        let val = lookup_member_value(reply.value?)?;
        Some(self.members.pin_and_borrow(val))
    }

    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn layer_id(&self, index: usize) -> Option<&str> {
        self.layers.get(index).map(|layer| layer.id.as_str())
    }

    fn layer_type(&self, index: usize) -> Option<&str> {
        self.layers.get(index).map(|layer| layer.layer_type.as_str())
    }

    fn layer_source(&self, index: usize) -> Option<&str> {
        self.layers.get(index)?.source.as_deref()
    }

    fn layer_source_layer(&self, index: usize) -> Option<&str> {
        self.layers.get(index)?.source_layer.as_deref()
    }

    fn layer_visible(&self, index: usize) -> bool {
        self.layers.get(index).is_some_and(|layer| layer.visible)
    }

    fn layer_zoom_range(&self, index: usize) -> Option<(f32, f32)> {
        let layer = self.layers.get(index)?;
        Some((layer.min_zoom, layer.max_zoom))
    }

    fn layer_member_any(&self, index: usize, name: &str) -> Option<&(dyn Any + Send + Sync)> {
        let layer_index = u32::try_from(index).ok()?;
        let req = StyleViewLayerMemberReq { layer_index, name: name.to_owned() };
        let (reply, _): (OptionalMemberValueReply, _) =
            self.host.call_wire(HostOp::StyleViewLayerMember, self.handle, &req, &[]).ok()?;
        let val = lookup_member_value(reply.value?)?;
        Some(self.members.pin_and_borrow(val))
    }
}

struct AbiRoutes {
    host: HostClient,
    handle: u64,
}

impl RoutesBackend for AbiRoutes {
    fn target(&mut self, name: &str, channel_type: TextureChannelType) -> Result<()> {
        self.target_with_max_scale(name, channel_type, None)
    }

    fn target_with_max_scale(
        &mut self,
        name: &str,
        channel_type: TextureChannelType,
        max_scale: Option<f32>,
    ) -> Result<()> {
        let req = RoutesTargetReq {
            name: name.to_owned(),
            channel_type: texture_channel_type_to_wire(channel_type),
            max_scale,
        };
        let _ = self.host.call_wire_no_reply(HostOp::RoutesTarget, self.handle, &req, &[])?;
        Ok(())
    }

    fn route(&mut self, layer_id: &str, target_name: &str) -> Result<()> {
        let req = RoutesRouteReq { layer_id: layer_id.to_owned(), target_name: target_name.to_owned() };
        let _ = self.host.call_wire_no_reply(HostOp::RoutesRoute, self.handle, &req, &[])?;
        Ok(())
    }
}

struct RouterReg<R: TargetRouter> {
    router: R,
}

impl<R: TargetRouter> GuestRegistration for RouterReg<R> {
    fn invoke(
        &self,
        host: HostClient,
        op: GuestOp,
        _handle: u64,
        request: &[u8],
        _payload: &[u8],
    ) -> Result<GuestReply> {
        if op != GuestOp::RouterRoute {
            return Err(Error::unsupported("unsupported guest opcode for TargetRouter"));
        }
        let req = RouterRouteReqPod::from_bytes(request).map_err(abi_err)?;
        let style_backend = AbiStyleView::new(host, req.style_view);
        let style_view = StyleView::from_backend(&style_backend);
        let mut routes_backend = AbiRoutes { host, handle: req.routes };
        let mut routes = Routes::from_backend(&mut routes_backend);
        self.router.route(&style_view, &mut routes);
        Ok(GuestReply::empty())
    }
}

pub(crate) fn register_router<R: TargetRouter>(host: HostClient, router: R) -> Result<()> {
    let desc_json = mln_plugin_abi::encode_json(&RouterDescJson::default()).map_err(abi_err)?;
    host.register(HostOp::RegisterRouter, &desc_json, Arc::new(RouterReg { router }))?;
    Ok(())
}

// Feature transforms

struct AbiTransformPlan {
    host: HostClient,
    handle: u64,
}

impl TransformPlanBackend for AbiTransformPlan {
    fn attach(&mut self, target_layer: &str, aux: TransformAux<'_>, config: &[u8], empty_aux: EmptyAux) -> Result<()> {
        let aux = match aux {
            TransformAux::None => WireTransformAux::None,
            TransformAux::Layer(id) => WireTransformAux::Layer(id.to_owned()),
            TransformAux::Source { source, source_layer } => {
                WireTransformAux::Source { source: source.to_owned(), source_layer: source_layer.to_owned() }
            }
        };
        let empty_aux = match empty_aux {
            EmptyAux::PassThrough => WireEmptyAux::PassThrough,
            EmptyAux::Run => WireEmptyAux::Run,
        };
        let req = TransformPlanAttachReq { target_layer: target_layer.to_owned(), aux, empty_aux };
        let _ = self.host.call_wire_no_reply(HostOp::TransformPlanAttach, self.handle, &req, config)?;
        Ok(())
    }
}

fn transform_feature_info_from_wire(info: WireTransformFeatureInfo) -> TransformFeatureInfo {
    TransformFeatureInfo {
        feature_index: info.feature_index as usize,
        feature_type: feature_type_from_wire(info.feature_type),
        ring_count: info.ring_count as usize,
        id: info.id.map(feature_id_from_wire),
        bounds: info.bounds,
    }
}

struct AbiTransformCx {
    host: HostClient,
    handle: u64,
    tile_id: TileId,
    zoom: f64,
    feature_count: usize,
    aux_feature_count: usize,
    config: Vec<u8>,
}

impl AbiTransformCx {
    fn new(host: HostClient, handle: u64) -> Result<Self> {
        let (info, config): (TransformCxInfoReply, Vec<u8>) = host.call_wire_no_req(HostOp::TransformCxInfo, handle)?;
        Ok(Self {
            host,
            handle,
            tile_id: tile_id_from_wire(info.tile_id),
            zoom: info.zoom,
            feature_count: info.feature_count as usize,
            aux_feature_count: info.aux_feature_count as usize,
            config,
        })
    }

    fn read_ring(&self, op: HostOp, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        let value = u32::try_from(ring_index).ok()?;
        let payload = self.host.call_wire_no_reply(op, self.handle, &U32Req { value }, &[]).ok()?;
        let pairs = pod::decode_i16_pairs(&payload).ok()?;
        Some(Cow::Owned(pairs.into_iter().map(|[x, y]| PointI16::new(x, y)).collect()))
    }
}

impl FeatureTransformCxBackend for AbiTransformCx {
    fn tile_id(&self) -> TileId {
        self.tile_id
    }

    fn zoom(&self) -> f64 {
        self.zoom
    }

    fn config(&self) -> &[u8] {
        &self.config
    }

    fn feature_count(&self) -> usize {
        self.feature_count
    }

    fn load_feature(&mut self, index: usize) -> Result<TransformFeatureInfo> {
        let value = u32::try_from(index).map_err(|_| Error::invalid_argument("feature index exceeds u32::MAX"))?;
        let (info, _): (WireTransformFeatureInfo, _) =
            self.host.call_wire(HostOp::TransformCxLoadFeature, self.handle, &U32Req { value }, &[])?;
        Ok(transform_feature_info_from_wire(info))
    }

    fn feature_ring(&self, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        self.read_ring(HostOp::TransformCxFeatureRing, ring_index)
    }

    fn aux_feature_count(&self) -> usize {
        self.aux_feature_count
    }

    fn load_aux_feature(&mut self, index: usize) -> Result<TransformFeatureInfo> {
        let value = u32::try_from(index).map_err(|_| Error::invalid_argument("aux feature index exceeds u32::MAX"))?;
        let (info, _): (WireTransformFeatureInfo, _) =
            self.host.call_wire(HostOp::TransformCxLoadAuxFeature, self.handle, &U32Req { value }, &[])?;
        Ok(transform_feature_info_from_wire(info))
    }

    fn aux_feature_ring(&self, ring_index: usize) -> Option<Cow<'_, [PointI16]>> {
        self.read_ring(HostOp::TransformCxAuxFeatureRing, ring_index)
    }
}

struct AbiTransformBuilder {
    host: HostClient,
    handle: u64,
}

impl FeatureTransformBuilderBackend for AbiTransformBuilder {
    fn drop_feature(&mut self, index: usize) -> Result<()> {
        let value = u32::try_from(index).map_err(|_| Error::invalid_argument("feature index exceeds u32::MAX"))?;
        let _ =
            self.host.call_wire_no_reply(HostOp::TransformBuilderDropFeature, self.handle, &U32Req { value }, &[])?;
        Ok(())
    }

    fn replace_geometry(&mut self, index: usize, feature_type: FeatureType, rings: &[&[PointI16]]) -> Result<()> {
        let feature_index =
            u32::try_from(index).map_err(|_| Error::invalid_argument("feature index exceeds u32::MAX"))?;
        let mut ring_lengths = Vec::with_capacity(rings.len());
        let mut total_points = 0usize;
        for ring in rings {
            let len = u32::try_from(ring.len()).map_err(|_| Error::invalid_argument("ring length exceeds u32::MAX"))?;
            ring_lengths.push(len);
            total_points = total_points.saturating_add(ring.len());
        }
        let mut pairs = Vec::with_capacity(total_points);
        for ring in rings {
            pairs.extend(ring.iter().map(|p| [p.x, p.y]));
        }
        let payload = pod::encode_i16_pairs(&pairs);
        let req = TransformBuilderReplaceGeometryReq {
            feature_index,
            feature_type: feature_type_to_wire(feature_type),
            ring_lengths,
        };
        let _ = self.host.call_wire_no_reply(HostOp::TransformBuilderReplaceGeometry, self.handle, &req, &payload)?;
        Ok(())
    }
}

struct FeatureTransformReg<T: FeatureTransform> {
    transform: T,
}

impl<T: FeatureTransform> GuestRegistration for FeatureTransformReg<T> {
    fn invoke(
        &self,
        host: HostClient,
        op: GuestOp,
        _handle: u64,
        request: &[u8],
        _payload: &[u8],
    ) -> Result<GuestReply> {
        match op {
            GuestOp::FeatureTransformPlan => {
                let req = FeatureTransformPlanReqPod::from_bytes(request).map_err(abi_err)?;
                let style_backend = AbiStyleView::new(host, req.style_view);
                let style_view = StyleView::from_backend(&style_backend);
                let mut plan_backend = AbiTransformPlan { host, handle: req.plan };
                let mut plan = TransformPlan::from_backend(&mut plan_backend);
                self.transform.plan(&style_view, &mut plan);
                Ok(GuestReply::empty())
            }
            GuestOp::FeatureTransformRun => {
                let req = FeatureTransformRunReqPod::from_bytes(request).map_err(abi_err)?;
                let mut cx_backend = AbiTransformCx::new(host, req.cx)?;
                let mut cx = FeatureTransformCx::from_backend(&mut cx_backend);
                let mut builder_backend = AbiTransformBuilder { host, handle: req.builder };
                let mut builder = FeatureTransformBuilder::from_backend(&mut builder_backend);
                self.transform.transform(&mut cx, &mut builder)?;
                Ok(GuestReply::empty())
            }
            _ => Err(Error::unsupported("unsupported guest opcode for FeatureTransform")),
        }
    }
}

pub(crate) fn register_feature_transform<T: FeatureTransform>(host: HostClient, transform: T) -> Result<()> {
    let name = transform.name();
    if name.is_empty() {
        return Err(Error::invalid_argument("feature transform name must not be empty"));
    }
    let desc = FeatureTransformDescJson { name: name.to_owned() };
    let desc_json = mln_plugin_abi::encode_json(&desc).map_err(abi_err)?;
    host.register(HostOp::RegisterFeatureTransform, &desc_json, Arc::new(FeatureTransformReg { transform }))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn member_value_lookup_rejects_mismatched_registration_id() {
        let handle = insert_member_value(42, Box::new(123u32)).expect("insert member value");
        let matched = lookup_member_value(MemberValueRef { registration_id: 42, value_handle: handle });
        assert_eq!(matched.as_deref().and_then(|v| v.downcast_ref::<u32>()), Some(&123));

        let mismatched = lookup_member_value(MemberValueRef { registration_id: 99, value_handle: handle });
        assert!(mismatched.is_none(), "colliding handle from another registration must not resolve");

        remove_member_value(handle);
        assert!(lookup_member_value(MemberValueRef { registration_id: 42, value_handle: handle }).is_none());
    }
}
