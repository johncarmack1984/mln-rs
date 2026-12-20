//! Layer type validation, registration, and `DynamicLayerHandler` /
//! `DynamicLayerInstance` RPC bridge over `mln_plugin_abi`.

use std::any::Any;
use std::sync::{Arc, Weak};
use std::time::Duration;

use mln_engine::Repaint;
use mln_engine::draw::{Draws, LendAt, Lent, Pass};
use mln_engine::layer::dynamic::{
    DynamicBucket, DynamicBuildCx, DynamicEvaluateCx, DynamicEvaluatedLayer, DynamicFrameQuery, DynamicFrameTile,
    DynamicLayerHandler, DynamicLayerInstance, DynamicLayerType, DynamicLayerValues, DynamicPrepareCx, DynamicTileCx,
    DynamicUpdateCx,
};
use mln_engine::layer::layer_resource::ResourceDecodeBuilder;
use mln_engine::layer::{DynamicPlacementParams, Evaluation, Hit, QueryRegion};
use mln_engine::placement::Overlap;
use mln_engine::plugin::host::{EngineHitCx, EngineTileBuildCx};
use mln_engine::plugin::{ValidatedLayerDesc, validate_layer_desc};
use mln_engine::tile::feature::Feature;
use mln_gfx::gpu::ClipDepthRange;
use mln_plugin::{
    Color as SdkColor, LatLng as SdkLatLng, LayerDesc as SdkLayerDesc, LayerInput as SdkLayerInput,
    PropertyDefault as SdkPropertyDefault, PropertyDesc as SdkPropertyDesc, PropertyScope as SdkPropertyScope,
    ResourceUse as SdkResourceUse, TerrainMode as SdkTerrainMode, TileOrder as SdkTileOrder, Vec2 as SdkVec2,
};
use mln_plugin_abi::json::{
    LayerDescJson, LayerInputJson, PropertyDefaultJson, PropertyScopeJson, ResourceUseFlagJson, TerrainModeJson,
    TileOrderJson,
};
use mln_plugin_abi::pod::{
    EvaluationResultPod, LayerBuildTileGeometryReqPod, LayerCreateInstanceReqPod, LayerCreateTileResourcesReqPod,
    LayerEvaluateReqPod, LayerHitFrameReqPod, LayerHitReqPod, LayerPrepareReqPod, LayerQueryRadiusReqPod,
    LayerUpdateReqPod, LendEncoderPod, LendFramePod, LendParametersPod, LendPassPod, LendStagePod, OverlapModePod,
};
use mln_plugin_abi::wire::{DecodeResourceReq, LayerHitReply};
use mln_plugin_abi::{GuestOp, decode_json, decode_wire, encode_wire, pod};
use mln_style::error::{Error as StyleError, ErrorKind};
use mln_style::feature::{FeatureState, GeometryCollection, GeometryTileFeature};

use crate::error::Error;
use crate::generated::types::MLN_STATUS_UNSUPPORTED;
use crate::log_target;
use crate::plugin_host::context::{HostEvaluateCx, HostPrepareCx, HostTileCx, HostUpdateCx};
use crate::plugin_host::query::HostFrameQueryCx;
use crate::plugin_host::resources::HostDraws;
use crate::plugin_host::{
    BorrowedEntry, CallScope, GuestTarget, HandleOwner, HostReply, abi_error, from_projection_variant_pod,
    instant_to_ns, next_handle, parse_registration_target, passes_from_flags, to_translate_anchor_pod, validate_color,
    with_registration,
};

// Per-tile state wrapper (leak-proof Drop & reuse)

pub(crate) struct PluginTileState {
    pub(crate) handle: u64,
    target: Arc<GuestTarget>,
}

impl Drop for PluginTileState {
    fn drop(&mut self) {
        if self.handle != 0 && !crate::process_exit::exiting() {
            crate::export::catch_and_log(|| {
                let _ = self.target.invoke_isolated(GuestOp::LayerDestroyTileResources, self.handle, &[], &[]);
            });
        }
    }
}

// DynamicLayerHandler / DynamicLayerInstance bridge

struct PluginLayerHandler {
    name: Arc<str>,
    registration_id: u64,
    target: Weak<GuestTarget>,
}

impl PluginLayerHandler {
    fn snapshot_binding(&self) -> Option<(u64, Arc<GuestTarget>)> {
        Some((self.registration_id, self.target.upgrade()?))
    }
}

struct PluginLayerInstance {
    name: Arc<str>,
    instance_handle: u64,
    target: Arc<GuestTarget>,
    warned_unsupported_lend: bool,
}

impl Drop for PluginLayerInstance {
    fn drop(&mut self) {
        if !crate::process_exit::exiting() {
            crate::export::catch_and_log(|| {
                let _ = self.target.invoke_isolated(GuestOp::LayerDestroyInstance, self.instance_handle, &[], &[]);
            });
        }
    }
}

/// Fallback instance returned if a plugin's `LayerCreateInstance` fails.
struct DisabledLayerInstance;

impl DynamicLayerInstance for DisabledLayerInstance {
    fn evaluate(&mut self, _cx: &mut DynamicEvaluateCx<'_>) -> Evaluation {
        Evaluation::NONE
    }
}

impl DynamicLayerHandler for PluginLayerHandler {
    fn create_instance(&self, values: &DynamicLayerValues) -> Box<dyn DynamicLayerInstance> {
        let Some((registration_id, target)) = self.snapshot_binding() else {
            return Box::new(DisabledLayerInstance);
        };
        let scope = CallScope::enter();
        let evaluated = scope.register(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(values.evaluated.as_ref())));
        let req = LayerCreateInstanceReqPod { evaluated }.to_bytes();
        let reply = match target.invoke_scoped(&scope, GuestOp::LayerCreateInstance, registration_id, &req, &[]) {
            Ok(reply) => reply,
            Err(err) => {
                tracing::error!(
                    target: log_target::GENERAL,
                    layer_type = %self.name,
                    status = err.status(),
                    error = err.message(),
                    "plugin layer create_instance failed; disabling layer instance"
                );
                return Box::new(DisabledLayerInstance);
            }
        };
        drop(scope);
        let instance_handle = if reply.reply.is_empty() {
            0
        } else {
            match pod::decode_u64(&reply.reply) {
                Ok(h) => h,
                Err(err) => {
                    tracing::error!(
                        target: log_target::GENERAL,
                        layer_type = %self.name,
                        error = %err,
                        "plugin layer create_instance returned invalid handle; disabling layer instance"
                    );
                    return Box::new(DisabledLayerInstance);
                }
            }
        };
        Box::new(PluginLayerInstance {
            name: Arc::clone(&self.name),
            instance_handle,
            target,
            warned_unsupported_lend: false,
        })
    }

    fn tile_fade(&self, layer: &DynamicEvaluatedLayer) -> Duration {
        let Some((registration_id, target)) = self.snapshot_binding() else {
            return Duration::ZERO;
        };
        let scope = CallScope::enter();
        let evaluated = scope.register(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(layer)));
        let req = pod::encode_u64(evaluated);
        let Ok(reply) = target.invoke_scoped(&scope, GuestOp::LayerTileFadeNs, registration_id, &req, &[]) else {
            return Duration::ZERO;
        };
        drop(scope);
        let ns = if reply.reply.is_empty() { 0 } else { pod::decode_u64(&reply.reply).unwrap_or(0) };
        Duration::from_nanos(ns)
    }

    fn build_bucket(&self, cx: &mut DynamicBuildCx<'_>) -> Result<Option<DynamicBucket>, StyleError> {
        let Some((registration_id, target)) = self.snapshot_binding() else {
            return Err(StyleError::failed(format!("plugin layer '{}' owner has been released", self.name)));
        };
        let source_layer = cx.source_layer()?;
        let mut host_cx = EngineTileBuildCx::new(cx, &source_layer);
        let mut bucket = DynamicBucket::default();
        let scope = CallScope::enter();
        let build_cx = scope.register(BorrowedEntry::TileBuildCx(core::ptr::from_mut(&mut host_cx).cast()));
        let geometry_builder = scope.register(BorrowedEntry::TileGeometryBuilder(core::ptr::from_mut(&mut bucket)));
        let req = LayerBuildTileGeometryReqPod { build_cx, geometry_builder }.to_bytes();
        let outcome =
            target
                .invoke_scoped_with(&scope, GuestOp::LayerBuildTileGeometry, registration_id, &req, &[], |_, _| Ok(()));
        drop(scope);
        bucket.draw_resources = host_cx.take_draw_resources();
        drop(host_cx);
        if let Err(err) = outcome {
            if err.status() == MLN_STATUS_UNSUPPORTED {
                return Ok(None);
            }
            return Err(StyleError::failed(format!(
                "plugin layer '{}' build_tile_geometry failed: {}",
                self.name,
                err.message()
            )));
        }
        if bucket.is_empty() {
            return Ok(None);
        }
        bucket.binders = cx.take_binders();
        Ok(Some(bucket))
    }

    fn decode_resource(
        &self,
        kind: u32,
        url: &str,
        bytes: &[u8],
        out: &mut ResourceDecodeBuilder,
    ) -> Result<(), StyleError> {
        let Some((registration_id, target)) = self.snapshot_binding() else {
            return Err(StyleError::failed(format!("plugin layer '{}' owner has been released", self.name)));
        };
        let scope = CallScope::enter();
        let builder_handle = scope.register(BorrowedEntry::ResourceBuilder(core::ptr::from_mut(out)));
        let req = DecodeResourceReq { kind, url: url.to_owned(), builder_handle };
        let req_bytes = encode_wire(&req).map_err(|err| StyleError::failed(err.to_string()))?;
        let outcome = target.invoke_scoped(&scope, GuestOp::LayerDecodeResource, registration_id, &req_bytes, bytes);
        drop(scope);
        match outcome {
            Ok(_) => Ok(()),
            Err(err) => Err(StyleError::failed(format!(
                "plugin layer '{}' decode_resource failed: {}",
                self.name,
                err.message()
            ))),
        }
    }

    fn query_radius(&self, bucket: &DynamicBucket, layer: &DynamicEvaluatedLayer) -> f32 {
        let Some((registration_id, target)) = self.snapshot_binding() else {
            return 0.0;
        };
        let scope = CallScope::enter();
        let geometry = scope.register(BorrowedEntry::TileGeometry(core::ptr::from_ref(bucket)));
        let evaluated = scope.register(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(layer)));
        let req = LayerQueryRadiusReqPod { geometry, evaluated }.to_bytes();
        let Ok(radius) =
            target.invoke_scoped_with(&scope, GuestOp::LayerQueryRadius, registration_id, &req, &[], |reply, _| {
                Ok(if reply.is_empty() { 0.0 } else { pod::decode_f32(reply).unwrap_or(0.0) })
            })
        else {
            return 0.0;
        };
        drop(scope);
        radius
    }
}

impl DynamicLayerInstance for PluginLayerInstance {
    fn evaluate(&mut self, cx: &mut DynamicEvaluateCx<'_>) -> Evaluation {
        let time_point = cx.time_point();
        let host_cx = HostEvaluateCx { parameters: cx.parameters };
        let scope = CallScope::enter();
        let evaluate_cx = scope.register(BorrowedEntry::EvaluateCx(core::ptr::from_ref(&host_cx).cast()));
        let evaluated = scope.register(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(cx.evaluated)));
        let req =
            LayerEvaluateReqPod { evaluate_cx, evaluated, time_point_ns: time_point.map(instant_to_ns) }.to_bytes();
        let Ok(out) = self.target.invoke_scoped_with(
            &scope,
            GuestOp::LayerEvaluate,
            self.instance_handle,
            &req,
            &[],
            |reply, _| EvaluationResultPod::from_bytes(reply).map_err(abi_error),
        ) else {
            return Evaluation::NONE;
        };
        drop(scope);
        let Some(passes) = passes_from_flags(out.passes) else {
            tracing::error!(
                target: log_target::GENERAL,
                layer_type = %self.name,
                passes = out.passes,
                "plugin layer evaluate returned unknown render pass bits"
            );
            return Evaluation::NONE;
        };
        let opaque = passes.contains(Pass::Opaque);
        let draws = !passes.is_empty();
        let solid = match out.solid_color {
            Some([r, g, b, a]) => match validate_color(r, g, b, a, "evaluation.solid_color") {
                Ok(color) => Some(color),
                Err(err) => {
                    tracing::error!(
                        target: log_target::GENERAL,
                        layer_type = %self.name,
                        error = err.message(),
                        "plugin layer evaluate returned invalid solid_color"
                    );
                    return Evaluation::NONE;
                }
            },
            None => None,
        };
        let repaint_at = out.repaint_after_ns.and_then(|ns| time_point?.checked_add(Duration::from_nanos(ns)));
        let placement = out.placement.map(|p| {
            let overlap = match p.overlap {
                OverlapModePod::Always => Overlap::Always,
                OverlapModePod::Cooperative => Overlap::Cooperative,
                OverlapModePod::Never => Overlap::Never,
            };
            let translate_anchor = to_translate_anchor_pod(p.translate_anchor);
            let box_scale = if p.box_scale > 0.0 && p.box_scale.is_finite() { p.box_scale } else { 1.0 };
            DynamicPlacementParams {
                overlap,
                ignore_placement: p.ignore_placement,
                pitch_with_map: p.pitch_with_map,
                rotate_with_map: p.rotate_with_map,
                translate_px: [p.translate_x, p.translate_y],
                translate_anchor,
                box_scale,
            }
        });
        Evaluation {
            draws,
            opaque,
            solid,
            drapes_by_bearing: out.drapes_by_bearing,
            drapes_by_zoom: out.drapes_by_zoom,
            draws_on_ground: false,
            repaint: Repaint::from_plugin(out.needs_repaint, repaint_at),
            reads_collision_shapes: out.reads_collision_shapes,
            reads_backdrop: out.reads_backdrop,
            blends: out.blends,
            casts_shadow: out.casts_shadow,
            placement,
            ..Evaluation::NONE
        }
    }

    fn update(&mut self, cx: &mut DynamicUpdateCx<'_, '_>, tiles: &[DynamicFrameTile<'_>]) {
        let mut host_cx = HostUpdateCx::new(cx, tiles);
        let scope = CallScope::enter();
        let evaluated = scope.register(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(host_cx.evaluated)));
        let update_cx = scope.register(BorrowedEntry::UpdateCx(core::ptr::from_mut(&mut host_cx).cast()));
        let req = LayerUpdateReqPod { update_cx, evaluated }.to_bytes();
        let _ = self.target.invoke_scoped_with(
            &scope,
            GuestOp::LayerUpdate,
            self.instance_handle,
            &req,
            &[],
            |_, _| Ok(()),
        );
        drop(scope);
    }

    fn tile(
        &mut self,
        cx: &mut DynamicTileCx<'_, '_>,
        tile: &DynamicFrameTile<'_>,
        previous: Option<Box<dyn Any>>,
    ) -> Option<Box<dyn Any>> {
        let prev_state: Option<PluginTileState> =
            previous.and_then(|b| b.downcast::<PluginTileState>().ok()).map(|b| *b);
        let prev_handle = prev_state.as_ref().map_or(0, |s| s.handle);
        let projection_variant = from_projection_variant_pod(cx.projection_variant());
        let mut host_cx = HostTileCx::new(cx, tile);
        let scope = CallScope::enter();
        let evaluated = scope.register(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(host_cx.evaluated)));
        let frame = scope.register(BorrowedEntry::Frame(core::ptr::from_ref(&host_cx.frame).cast()));
        let tile_handle = scope.register(BorrowedEntry::Tile(core::ptr::from_ref(&host_cx.tile).cast()));
        let resources = scope.register(BorrowedEntry::Resources(core::ptr::from_ref(&host_cx.res)));
        let tile_cx = scope.register(BorrowedEntry::TileCx(core::ptr::from_mut(&mut host_cx).cast()));
        let req = LayerCreateTileResourcesReqPod {
            tile_cx,
            evaluated,
            frame,
            tile: tile_handle,
            resources,
            previous_tile_resources: prev_handle,
            projection_variant,
        }
        .to_bytes();
        let Ok(out_handle) = self.target.invoke_scoped_with(
            &scope,
            GuestOp::LayerCreateTileResources,
            self.instance_handle,
            &req,
            &[],
            |reply, _| Ok(if reply.is_empty() { 0 } else { pod::decode_u64(reply).unwrap_or(0) }),
        ) else {
            return None;
        };
        drop(scope);
        if out_handle == 0 {
            return None;
        }
        if prev_handle != 0 && out_handle == prev_handle {
            return prev_state.map(|s| -> Box<dyn Any> { Box::new(s) });
        }
        drop(prev_state);
        Some(Box::new(PluginTileState { handle: out_handle, target: Arc::clone(&self.target) }))
    }

    fn prepare(&mut self, cx: &mut DynamicPrepareCx<'_, '_>, tiles: &[DynamicFrameTile<'_>], out: &mut Draws) {
        let projection_variant = from_projection_variant_pod(cx.projection_variant());
        let mut host_cx = HostPrepareCx::new(cx, tiles);
        let mut host_draws = HostDraws::new(out);
        let scope = CallScope::enter();
        let evaluated = scope.register(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(host_cx.evaluated)));
        let frame = scope.register(BorrowedEntry::Frame(core::ptr::from_ref(&host_cx.frame).cast()));
        let prepare_cx = scope.register(BorrowedEntry::PrepareCx(core::ptr::from_mut(&mut host_cx).cast()));
        let draws = scope.register(BorrowedEntry::Draws(core::ptr::from_mut(&mut host_draws).cast()));
        let req = LayerPrepareReqPod { prepare_cx, evaluated, frame, draws, projection_variant }.to_bytes();
        let _ =
            self.target
                .invoke_scoped_with(&scope, GuestOp::LayerPrepare, self.instance_handle, &req, &[], |_, _| Ok(()));
        drop(scope);
    }

    fn lend(&mut self, at: LendAt, lent: Lent<'_>) {
        if crate::process_exit::exiting() {
            return;
        }
        #[cfg(target_family = "wasm")]
        if matches!(self.target.as_ref(), GuestTarget::Wasm { .. }) {
            // Standalone Wasm plugins only import `mln_plugin_host.host_call`
            // and cannot resolve host `mln_web_object` WebGL2 handles.
            self.warn_unsupported_lend();
            return;
        }
        let Lent { raw, frame, transform, layer_depth, after_gpu } = lent;
        let mut web_objects = native::WebObjectGuard::default();
        let stage = match at {
            LendAt::BeforePasses => {
                let Some(encoder) = native::encoder(raw, &mut web_objects) else {
                    self.warn_unsupported_lend();
                    return;
                };
                LendStagePod::BeforePasses(encoder)
            }
            LendAt::Pass => {
                let Some(pass) = native::pass(raw, &mut web_objects) else {
                    self.warn_unsupported_lend();
                    return;
                };
                LendStagePod::Pass { pass, layer_depth: layer_depth.unwrap_or(0.0) }
            }
        };
        let view = frame.view().map_view(f64::from(frame.pixel_ratio()));
        let projection_matrix = [
            transform.matrix.col(0).to_array(),
            transform.matrix.col(1).to_array(),
            transform.matrix.col(2).to_array(),
            transform.matrix.col(3).to_array(),
        ];
        let lend_frame = LendFramePod {
            center_latitude: view.camera.center.latitude(),
            center_longitude: view.camera.center.longitude(),
            zoom: view.camera.zoom,
            bearing_deg: view.camera.bearing,
            pitch_deg: view.camera.pitch,
            projection_matrix,
            near_distance: transform.near_distance,
            far_distance: transform.far_distance,
            far_depth: transform.far_depth,
            width: frame.size().width,
            height: frame.size().height,
            clip_depth_zero_to_one: matches!(transform.clip_depth_range, ClipDepthRange::ZeroToOne),
            globe: transform.globe,
        };
        let scope = CallScope::enter();
        let after_gpu_handle = scope.register(BorrowedEntry::AfterGpu(core::ptr::from_ref(after_gpu)));
        let params = LendParametersPod { after_gpu: after_gpu_handle, frame: lend_frame, stage };
        if let Ok(req_bytes) = params.to_bytes() {
            let _ = self.target.invoke_scoped(&scope, GuestOp::LayerLend, self.instance_handle, &req_bytes, &[]);
        }
        drop(scope);
        let _ = web_objects;
    }

    fn hit(
        &self,
        values: &DynamicLayerValues,
        region: &QueryRegion<'_>,
        feature: &dyn GeometryTileFeature,
        geometry: &GeometryCollection,
        feature_state: &FeatureState,
    ) -> Hit {
        let host_cx = EngineHitCx::new(values, region, feature, geometry, feature_state);
        let scope = CallScope::enter();
        let hit_cx = scope.register(BorrowedEntry::HitCx(core::ptr::from_ref(&host_cx).cast()));
        let req = LayerHitReqPod { hit_cx }.to_bytes();
        let Ok(reply) = self.target.invoke_scoped(&scope, GuestOp::LayerHit, self.instance_handle, &req, &[]) else {
            return Hit::Miss;
        };
        drop(scope);
        if reply.reply.is_empty() {
            return Hit::Miss;
        }
        match decode_wire::<LayerHitReply>(&reply.reply) {
            Ok(LayerHitReply::InPlace) => Hit::InPlace,
            Ok(LayerHitReply::AtDistance(d)) => Hit::At(d),
            Ok(LayerHitReply::Miss) | Err(_) => Hit::Miss,
        }
    }

    fn hit_frame(&self, query: &DynamicFrameQuery<'_>, hits: &mut Vec<Feature>) {
        let mut host_cx = HostFrameQueryCx::new(query, hits);
        let scope = CallScope::enter();
        let frame_query_cx = scope.register(BorrowedEntry::FrameQueryCx(core::ptr::from_mut(&mut host_cx).cast()));
        let req = LayerHitFrameReqPod { frame_query_cx }.to_bytes();
        let _ = self.target.invoke_scoped(&scope, GuestOp::LayerHitFrame, self.instance_handle, &req, &[]);
        drop(scope);
    }
}

impl PluginLayerInstance {
    fn warn_unsupported_lend(&mut self) {
        if !self.warned_unsupported_lend {
            self.warned_unsupported_lend = true;
            tracing::warn!(
                target: log_target::GENERAL,
                layer_type = %self.name,
                "Draws::lend is not supported on the active render backend or standalone WebAssembly plugin; WebGPU raw handle lending awaits maplibre/mln-rs#263"
            );
        }
    }
}

/// Converts the active render backend's lent raw GPU commands into
/// pointer-free `LendEncoderPod` / `LendPassPod`.
mod native {
    use super::{Any, LendEncoderPod, LendPassPod};

    /// Releases temporary `mln_web_object` handles lent to a `lend` callback
    /// once the callback returns.
    #[derive(Default)]
    pub(super) struct WebObjectGuard {
        #[cfg(all(target_family = "wasm", feature = "gl"))]
        objects: [Option<crate::web::OwnedWebObject>; 2],
    }

    impl WebObjectGuard {
        #[cfg(all(target_family = "wasm", feature = "gl"))]
        fn insert(&mut self, value: wasm_bindgen::JsValue) -> crate::generated::types::mln_web_object {
            let Some(slot) = self.objects.iter_mut().find(|slot| slot.is_none()) else { return 0 };
            slot.insert(crate::web::OwnedWebObject::new(value)).handle()
        }
    }

    #[cfg_attr(
        not(any(
            backend_vulkan,
            backend_d3d12,
            backend_metal,
            backend_gl,
            all(target_family = "wasm", feature = "gl")
        )),
        expect(unused_variables, reason = "the build has no backend with lent commands")
    )]
    #[cfg_attr(
        all(
            not(all(target_family = "wasm", feature = "gl")),
            any(backend_vulkan, backend_d3d12, backend_metal, backend_gl)
        ),
        expect(unused_variables, reason = "`web_objects` is only populated on WebGL2")
    )]
    pub(super) fn encoder(encoder: &mut dyn Any, web_objects: &mut WebObjectGuard) -> Option<LendEncoderPod> {
        #[cfg(backend_vulkan)]
        if let Some(encoder) = encoder.downcast_ref::<mln_vulkan::CustomLayerEncoder>() {
            use mln_vulkan::ash::vk::Handle as _;
            return Some(LendEncoderPod::Vulkan(mln_plugin_abi::pod::VulkanEncoderPod {
                context: vulkan_context(&encoder.device),
                command_buffer: encoder.command_buffer.as_raw(),
            }));
        }
        #[cfg(backend_d3d12)]
        if let Some(encoder) = encoder.downcast_ref::<mln_d3d12::CustomLayerEncoder>() {
            use mln_d3d12::windows::core::Interface as _;
            return Some(LendEncoderPod::D3d12(mln_plugin_abi::pod::D3d12EncoderPod {
                device: encoder.device.as_raw().addr() as u64,
                command_list: encoder.command_list.as_raw().addr() as u64,
            }));
        }
        #[cfg(backend_metal)]
        if let Some(encoder) = encoder.downcast_ref::<mln_mtl::CustomLayerEncoder>() {
            return Some(LendEncoderPod::Metal(mln_plugin_abi::pod::MetalEncoderPod {
                command_buffer: objc2::rc::Retained::as_ptr(&encoder.command_buffer).addr() as u64,
            }));
        }
        #[cfg(any(backend_gl, all(target_family = "wasm", feature = "gl")))]
        if let Some(encoder) = encoder.downcast_ref::<mln_gl::CustomLayerEncoder>() {
            #[cfg(all(target_family = "wasm", feature = "gl"))]
            let web_context = web_objects.insert(encoder.webgl2().clone().into());
            #[cfg(not(all(target_family = "wasm", feature = "gl")))]
            let web_context = {
                let _ = encoder;
                0
            };
            return Some(LendEncoderPod::OpenGl(mln_plugin_abi::pod::OpenGlEncoderPod { web_context }));
        }
        None
    }

    #[cfg_attr(
        not(any(
            backend_vulkan,
            backend_d3d12,
            backend_metal,
            backend_gl,
            all(target_family = "wasm", feature = "gl")
        )),
        expect(unused_variables, reason = "the build has no backend with lent commands")
    )]
    #[cfg_attr(
        all(
            not(all(target_family = "wasm", feature = "gl")),
            any(backend_vulkan, backend_d3d12, backend_metal, backend_gl)
        ),
        expect(unused_variables, reason = "`web_objects` is only populated on WebGL2")
    )]
    pub(super) fn pass(pass: &mut dyn Any, web_objects: &mut WebObjectGuard) -> Option<LendPassPod> {
        #[cfg(backend_vulkan)]
        if let Some(pass) = pass.downcast_ref::<mln_vulkan::CustomLayerPass>() {
            use mln_vulkan::ash::vk::Handle as _;
            return Some(LendPassPod::Vulkan(mln_plugin_abi::pod::VulkanPassPod {
                context: vulkan_context(&pass.device),
                command_buffer: pass.command_buffer.as_raw(),
                render_pass: pass.render_pass.as_raw(),
                subpass: pass.subpass,
                sample_count: pass.samples.as_raw(),
                color_format: pass.color_format.as_raw() as u32,
                depth_stencil_format: pass.depth_stencil_format.as_raw() as u32,
            }));
        }
        #[cfg(backend_d3d12)]
        if let Some(pass) = pass.downcast_ref::<mln_d3d12::CustomLayerPass>() {
            use mln_d3d12::windows::core::Interface as _;
            return Some(LendPassPod::D3d12(mln_plugin_abi::pod::D3d12PassPod {
                device: pass.device.as_raw().addr() as u64,
                command_list: pass.command_list.as_raw().addr() as u64,
                render_target_view: pass.render_target.ptr as u64,
                depth_stencil_view: pass.depth_stencil.map_or(0, |view| view.ptr as u64),
                color_format: pass.color_format.0 as u32,
                depth_stencil_format: pass.depth_stencil_format.0 as u32,
            }));
        }
        #[cfg(backend_metal)]
        if let Some(pass) = pass.downcast_ref::<mln_mtl::CustomLayerPass>() {
            use mln_mtl::objc2::rc::Retained;
            let format =
                |format: Option<mln_mtl::objc2_metal::MTLPixelFormat>| format.map_or(0, |format| format.0 as u64);
            return Some(LendPassPod::Metal(mln_plugin_abi::pod::MetalPassPod {
                encoder: Retained::as_ptr(&pass.encoder).addr() as u64,
                command_buffer: Retained::as_ptr(&pass.command_buffer).addr() as u64,
                color_format: pass.formats.color.0 as u64,
                depth_format: format(pass.formats.depth),
                stencil_format: format(pass.formats.stencil),
                sample_count: pass.sample_count as u32,
            }));
        }
        #[cfg(any(backend_gl, all(target_family = "wasm", feature = "gl")))]
        if let Some(pass) = pass.downcast_ref::<mln_gl::CustomLayerPass>() {
            #[cfg(not(target_family = "wasm"))]
            let (framebuffer, web_context, web_framebuffer) =
                (pass.framebuffer.map_or(0, |framebuffer| framebuffer.0.get()), 0, 0);
            #[cfg(all(target_family = "wasm", feature = "gl"))]
            let (framebuffer, web_context, web_framebuffer) = (
                0,
                web_objects.insert(pass.webgl2().clone().into()),
                pass.web_framebuffer().map_or(0, |fb| web_objects.insert(fb.clone().into())),
            );
            return Some(LendPassPod::OpenGl(mln_plugin_abi::pod::OpenGlPassPod {
                framebuffer,
                web_context,
                web_framebuffer,
            }));
        }
        None
    }

    #[cfg(backend_vulkan)]
    fn vulkan_context(device: &mln_vulkan::RawDevice) -> mln_plugin_abi::pod::VulkanContextPod {
        use mln_vulkan::ash::vk::Handle as _;
        mln_plugin_abi::pod::VulkanContextPod {
            instance: device.instance.as_raw(),
            physical_device: device.physical_device.as_raw(),
            device: device.device.as_raw(),
            graphics_queue: device.queue.as_raw(),
            get_instance_proc_addr: device.get_instance_proc_addr as usize as u64,
            get_device_proc_addr: device.get_device_proc_addr as usize as u64,
            graphics_queue_family_index: device.queue_family_index,
        }
    }
}

fn scalar_default_from_json<'a>(
    default: &'a PropertyDefaultJson,
    variants: &'a [&'a str],
) -> Result<SdkPropertyDefault<'a>, Error> {
    match default {
        PropertyDefaultJson::Float { value } => Ok(SdkPropertyDefault::Float(*value)),
        PropertyDefaultJson::Bool { value } => Ok(SdkPropertyDefault::Bool(*value)),
        PropertyDefaultJson::Color { r, g, b, a, none } => {
            Ok(SdkPropertyDefault::Color(if *none { SdkColor::NONE } else { SdkColor::rgba(*r, *g, *b, *a) }))
        }
        PropertyDefaultJson::Vec2 { x, y } => Ok(SdkPropertyDefault::Vec2(SdkVec2::new(*x, *y))),
        PropertyDefaultJson::LatLng { latitude, longitude } => {
            Ok(SdkPropertyDefault::LatLng(SdkLatLng::new(*latitude, *longitude)))
        }
        PropertyDefaultJson::RotationDegrees { value } => Ok(SdkPropertyDefault::RotationDegrees(*value)),
        PropertyDefaultJson::String { value } => Ok(SdkPropertyDefault::String(value)),
        PropertyDefaultJson::Enum { default_index, .. } => {
            Ok(SdkPropertyDefault::Enum { variants, default_index: *default_index })
        }
        PropertyDefaultJson::Resource { default_url, usage: raw_usage, kind } => {
            let mut usage = SdkResourceUse::NONE;
            for flag in raw_usage {
                match flag {
                    ResourceUseFlagJson::Draw => usage |= SdkResourceUse::DRAW,
                    ResourceUseFlagJson::Layout => usage |= SdkResourceUse::LAYOUT,
                }
            }
            Ok(SdkPropertyDefault::Resource { default_url, usage, kind: *kind })
        }
        PropertyDefaultJson::Map { .. } => Err(Error::invalid_argument("nested map properties are not supported")),
    }
}

fn validate_layer_type(desc: &LayerDescJson) -> Result<ValidatedLayerDesc, Error> {
    let input = match desc.input {
        LayerInputJson::Frame => SdkLayerInput::Frame,
        LayerInputJson::ViewportTiles => SdkLayerInput::ViewportTiles,
        LayerInputJson::GeometryTiles => SdkLayerInput::GeometryTiles,
        LayerInputJson::GeometryData => SdkLayerInput::GeometryData,
        LayerInputJson::RasterTiles => SdkLayerInput::RasterTiles,
        LayerInputJson::RasterDemTiles => SdkLayerInput::RasterDemTiles,
        LayerInputJson::SourceTiles => SdkLayerInput::SourceTiles,
    };
    let tile_order = match desc.tile_order {
        TileOrderJson::ById => SdkTileOrder::ById,
        TileOrderJson::ByY => SdkTileOrder::ByY,
    };
    let terrain_mode = match desc.terrain_mode {
        TerrainModeJson::Flat => SdkTerrainMode::Flat,
        TerrainModeJson::Stands => SdkTerrainMode::Stands,
        TerrainModeJson::StandsHidingBehindGround => SdkTerrainMode::StandsHidingBehindGround,
        TerrainModeJson::Drapes => SdkTerrainMode::Drapes,
    };

    let enum_variants: Vec<Vec<&str>> = desc
        .properties
        .iter()
        .map(|p| match &p.default {
            PropertyDefaultJson::Enum { variants, .. } => variants.iter().map(String::as_str).collect(),
            PropertyDefaultJson::Map { value } => match value.as_ref() {
                PropertyDefaultJson::Enum { variants, .. } => variants.iter().map(String::as_str).collect(),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        })
        .collect();

    let map_inners: Vec<Option<SdkPropertyDefault<'_>>> = desc
        .properties
        .iter()
        .zip(&enum_variants)
        .map(|(p, variants)| match &p.default {
            PropertyDefaultJson::Map { value } => scalar_default_from_json(value, variants).map(Some),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>, _>>()?;

    let properties: Vec<SdkPropertyDesc<'_>> = desc
        .properties
        .iter()
        .zip(&enum_variants)
        .zip(&map_inners)
        .map(|((p, variants), map_inner)| {
            let scope = match p.scope {
                PropertyScopeJson::Paint => SdkPropertyScope::Paint,
                PropertyScopeJson::Layout => SdkPropertyScope::Layout,
            };
            let default = match map_inner {
                Some(inner) => SdkPropertyDefault::Map(inner),
                None => scalar_default_from_json(&p.default, variants)?,
            };
            Ok(SdkPropertyDesc {
                name: &p.name,
                scope,
                data_driven: p.data_driven,
                paint_lays_out: p.paint_lays_out,
                attribute_name: &p.attribute_name,
                default,
                transitions: scope == SdkPropertyScope::Paint && p.effective_transitions(),
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;

    let sdk_desc = SdkLayerDesc {
        name: &desc.name,
        input,
        tile_order,
        terrain_mode,
        is_volume: desc.is_volume,
        reports_content_elevation: desc.reports_content_elevation,
        reads_style_images: desc.reads_style_images,
        participates_in_placement: desc.participates_in_placement,
        properties: &properties,
    };
    validate_layer_desc(&sdk_desc).map_err(|e| Error::invalid_argument(e.message))
}

pub(crate) struct StagedLayer {
    validated: ValidatedLayerDesc,
    registration_id: u64,
    target: Weak<GuestTarget>,
}

impl StagedLayer {
    pub(crate) fn name(&self) -> &str {
        self.validated.name()
    }

    pub(crate) fn build(self) -> Result<DynamicLayerType, Error> {
        let registration_id = self.registration_id;
        let target = self.target;
        self.validated
            .build(|name| Arc::new(PluginLayerHandler { name, registration_id, target }))
            .map_err(|e| Error::invalid_argument(e.message))
    }
}

pub(crate) fn register_layer(owner: HandleOwner, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let desc: LayerDescJson = decode_json(req).map_err(abi_error)?;
    let validated = validate_layer_type(&desc)?;
    let registration_id = next_handle();
    let target = parse_registration_target(owner, payload, registration_id, true)?;

    with_registration(|builder, staged| {
        if builder.has_layer_type(validated.name()) || staged.has_layer_type(validated.name()) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                format!("layer type '{}' is already registered", validated.name()),
            ));
        }
        Ok(())
    })?;

    Ok(HostReply::reply(pod::encode_u64(registration_id).to_vec()).with_on_commit(move || {
        with_registration(|builder, staged| {
            if builder.has_layer_type(validated.name()) || staged.has_layer_type(validated.name()) {
                return Err(Error::new(
                    ErrorKind::AlreadyExists,
                    format!("layer type '{}' is already registered", validated.name()),
                ));
            }
            target.accept();
            let weak = Arc::downgrade(&target);
            staged.stage_layer(StagedLayer { validated, registration_id, target: weak }, target);
            Ok(())
        })
    }))
}
