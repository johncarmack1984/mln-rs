//! Host context wrappers and RPC handlers for evaluated layers, views, frames,
//! tiles, buckets, tile-worker geometry building, and decoded resources.

use std::num::NonZeroU64;
use std::sync::{Arc, Weak};
use std::time::Duration;

use glam::Vec2;
use mln_engine::camera::{TileProjector, View};
use mln_engine::draw::projection::{
    TileMatrix, TileTransform, camera_relative_projection, globe_extrude_scale, tile_projection_ubo_with_depth,
};
use mln_engine::draw::{DrawRange, LayerFrame, Pass, RenderTile};
use mln_engine::image::ImageStore;
use mln_engine::layer::dynamic::{
    DynamicBucket, DynamicCollisionItem, DynamicFrameTile, DynamicPrepareCx, DynamicTileCx, DynamicTileData,
    DynamicUpdateCx, PaintVertexCache,
};
use mln_engine::layer::layer_resource::{DecodedResource, LayerResource, PaintResources, ResourceDecodeBuilder};
use mln_engine::layer::{EvaluatedLayer, GeometryVec, bucket_indexes, bucket_vertices};
use mln_engine::placement::Shape;
use mln_engine::plugin::host::{
    EngineTileBuildCx, eval_paint_bool, eval_paint_color, eval_paint_color_constant_or, eval_paint_enum,
    eval_paint_f32, eval_paint_f32_constant_or, eval_paint_is_constant, eval_paint_lat_lng, eval_paint_map_bool,
    eval_paint_map_color, eval_paint_map_enum, eval_paint_map_f32, eval_paint_map_is_constant, eval_paint_map_keys,
    eval_paint_map_lat_lng, eval_paint_map_rotation_degrees, eval_paint_map_string, eval_paint_map_vec2,
    eval_paint_rotation_degrees, eval_paint_str, eval_paint_vec2, validate_vertex_bytes,
};
use mln_engine::tile::OverscaledTileID;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_plugin::Color as PluginColor;
use mln_plugin::backend::TileBuildCxBackend as _;
use mln_plugin_abi::wire::{
    AddVerticesReq, BinderStatsReq, BoolReply, CameraRelativeProjectionReq, DecodedImageMeta, EvaluatedPaintQuery,
    EvaluatedPaintReq, FrameMetaReply, GroundHeightF32Req, LayoutValueKind, LoadedResourceMeta, NameReq,
    PrepareCxInfoReply, ProjectTilePointReq, PropertyValueReply, RasterTileMeta, StringReply, StyleImageReq,
    TileBuildCxInfoReply, TileBuildEvalLayoutReq, TileBuildResourceReq, TileGeometryInfoReply, TileInfoReply,
    TilePaintAttributesReq, TilePointF64Req, TileProjectionReq, TileUnitTranslationReq, U32Reply, U32Req,
    UpdateCxInfoReply, VertexStreamInfo, WireAmbientLight, WireCollisionItem, WireCollisionShape,
    WireCollisionShapeKind, WireDrawRange, WireFrameInfo, WireGroundFrame, WireImageAlpha, WireLatLng, WireLightAnchor,
    WireLightInfo, WireLoadedFeatureInfo, WirePlacementItemState, WireProjectedPoint, WireProjectionUbo,
    WireShadowFrame, WireShadowTileReceiver, WireStyleImageInfo, WireTileId, WireVec2, WireViewInfo,
    decode_binder_interp_req_borrowed,
};
use mln_plugin_abi::{decode_wire, pod};
use mln_style::PropertyEvaluationParameters;
use mln_style::error::ErrorKind;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::Point;
use mln_style::types::LightAnchorType;

use crate::error::Error;
use crate::plugin_host::dispatch::ExclusiveHandle;
use crate::plugin_host::layer::PluginTileState;
use crate::plugin_host::resources::{HostResources, from_channel_type};
use crate::plugin_host::{
    BorrowedEntry, GLOBAL_HANDLES, HandleOwner, HostReply, ScratchBuf, abi_error, from_color, from_overscaled_tile_id,
    insert_texture_handle, instant_to_ns, lookup_borrowed, next_handle, optional_texture_reply, overscaled_tile_id,
    passes_to_flags, plugin_error, push_borrowed, release_global_handle, to_color, to_translate_anchor_wire,
    unwrapped_tile_id, wire_color_from_plugin, wire_feature_id_from_plugin, wire_feature_type_from_plugin,
    wire_lat_lng_from_plugin, wire_map_mode_from_plugin, wire_tile_id_from_plugin, wire_vec2_from_plugin,
    with_render_handles,
};

// Host wrapper types stored as borrowed entries during synchronous callbacks

pub(crate) struct HostEvaluateCx<'a> {
    pub(crate) parameters: &'a PropertyEvaluationParameters,
}

pub(crate) struct HostTile<'a> {
    pub(crate) inner: DynamicFrameTile<'a>,
    paint_vertices: PaintVertexCache,
}

impl<'a> HostTile<'a> {
    pub(crate) fn new(inner: DynamicFrameTile<'a>) -> Self {
        Self { inner, paint_vertices: PaintVertexCache::default() }
    }
}

pub(crate) struct HostFrame<'a, 'f> {
    pub(crate) inner: &'a LayerFrame<'f>,
}

impl<'a, 'f> HostFrame<'a, 'f> {
    pub(crate) fn new(inner: &'a LayerFrame<'f>) -> Self {
        Self { inner }
    }
}

pub(crate) struct HostUpdateCx<'a, 'p, 't> {
    pub(crate) evaluated: &'a EvaluatedLayer,
    pub(crate) source_max_zoom: Option<u8>,
    pub(crate) tiles: Vec<HostTile<'t>>,
    raw_cx: *mut DynamicUpdateCx<'a, 'p>,
}

impl<'a, 'p, 't> HostUpdateCx<'a, 'p, 't> {
    pub(crate) fn new(cx: &mut DynamicUpdateCx<'a, 'p>, tiles: &[DynamicFrameTile<'t>]) -> Self {
        let evaluated: &'a EvaluatedLayer = cx.values.evaluated.as_ref();
        let source_max_zoom = cx.source_max_zoom();
        let tiles = tiles.iter().copied().map(HostTile::new).collect();
        let raw_cx = core::ptr::from_mut(cx);
        Self { evaluated, source_max_zoom, tiles, raw_cx }
    }
}

pub(crate) struct HostTileCx<'a, 'f, 't> {
    pub(crate) evaluated: &'a EvaluatedLayer,
    pub(crate) frame: HostFrame<'a, 'f>,
    pub(crate) tile: HostTile<'t>,
    pub(crate) res: HostResources,
    pub(crate) paint_resources: &'a PaintResources,
}

impl<'a, 'f, 't> HostTileCx<'a, 'f, 't> {
    pub(crate) fn new(cx: &mut DynamicTileCx<'a, 'f>, tile: &DynamicFrameTile<'t>) -> Self {
        let evaluated: &'a EvaluatedLayer = cx.values.evaluated.as_ref();
        let frame = HostFrame::new(cx.frame);
        let paint_resources = cx.paint_resources;
        let res = HostResources::from_tile_cx(core::ptr::from_mut(cx));
        Self { evaluated, frame, tile: HostTile::new(*tile), res, paint_resources }
    }
}

pub(crate) struct HostPrepareCx<'a, 'f, 't> {
    pub(crate) evaluated: &'a EvaluatedLayer,
    pub(crate) frame: HostFrame<'a, 'f>,
    pub(crate) tiles: Vec<HostTile<'t>>,
    pub(crate) picked: &'a [OverscaledTileID],
    pub(crate) images: &'a ImageStore,
    pub(crate) res: HostResources,
    pub(crate) paint_resources: &'a PaintResources,
    raw_cx: *mut DynamicPrepareCx<'a, 'f>,
}

impl<'a, 'f, 't> HostPrepareCx<'a, 'f, 't> {
    pub(crate) fn new(cx: &mut DynamicPrepareCx<'a, 'f>, tiles: &[DynamicFrameTile<'t>]) -> Self {
        let evaluated: &'a EvaluatedLayer = cx.values.evaluated.as_ref();
        let frame = HostFrame::new(cx.frame);
        let picked = cx.picked;
        let paint_resources = cx.paint_resources;
        let images = cx.images;
        let tiles = tiles.iter().copied().map(HostTile::new).collect();
        let raw_cx = core::ptr::from_mut(cx);
        let res = HostResources::from_prepare_cx(raw_cx);
        Self { evaluated, frame, tiles, picked, images, res, paint_resources, raw_cx }
    }
}

pub(crate) struct HostLoadedResource {
    pub(crate) inner: Arc<DecodedResource>,
    pub(crate) resource: Weak<LayerResource>,
}

fn reply_loaded_resource(
    owner: HandleOwner,
    id: u64,
    inner: Arc<DecodedResource>,
    resource: &Arc<LayerResource>,
) -> Result<HostReply, Error> {
    let buffer_count = inner.buffers.len() as u32;
    let image_count = inner.images.len() as u32;
    let handle = next_handle();
    GLOBAL_HANDLES.lock().loaded_resources.insert(
        owner,
        handle,
        Arc::new(HostLoadedResource { inner, resource: Arc::downgrade(resource) }),
    );
    HostReply::wire(&Some(LoadedResourceMeta { handle, id, buffer_count, image_count }))
}

// Borrowed handle lookup helpers

pub(crate) fn borrow_evaluated_layer<'a>(handle: u64) -> Result<&'a EvaluatedLayer, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::EvaluatedLayer(ptr)) => Ok(unsafe { &*ptr }),
        _ => Err(Error::invalid_argument(format!("invalid evaluated_layer handle {handle}"))),
    }
}

pub(crate) fn borrow_evaluate_cx<'a>(handle: u64) -> Result<&'a HostEvaluateCx<'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::EvaluateCx(ptr)) => Ok(unsafe { &*ptr.cast::<HostEvaluateCx<'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid evaluate_cx handle {handle}"))),
    }
}

pub(crate) fn borrow_frame<'a>(handle: u64) -> Result<&'a HostFrame<'a, 'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::Frame(ptr)) => Ok(unsafe { &*ptr.cast::<HostFrame<'a, 'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid frame handle {handle}"))),
    }
}

fn borrow_view<'a>(handle: u64) -> Result<&'a View, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::View(ptr)) => Ok(unsafe { &*ptr }),
        _ => Err(Error::invalid_argument(format!("invalid view handle {handle}"))),
    }
}

fn borrow_tile<'a>(handle: u64) -> Result<&'a HostTile<'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::Tile(ptr)) => Ok(unsafe { &*ptr.cast::<HostTile<'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid tile handle {handle}"))),
    }
}

fn borrow_bucket<'a>(handle: u64) -> Result<&'a DynamicBucket, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::TileGeometry(ptr)) => Ok(unsafe { &*ptr }),
        _ => Err(Error::invalid_argument(format!("invalid tile_geometry handle {handle}"))),
    }
}

fn borrow_update_cx<'a>(handle: u64) -> Result<&'a HostUpdateCx<'a, 'a, 'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::UpdateCx(ptr)) => Ok(unsafe { &*ptr.cast::<HostUpdateCx<'a, 'a, 'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid update_cx handle {handle}"))),
    }
}

fn borrow_prepare_cx<'a>(handle: u64) -> Result<&'a HostPrepareCx<'a, 'a, 'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::PrepareCx(ptr)) => Ok(unsafe { &*ptr.cast::<HostPrepareCx<'a, 'a, 'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid prepare_cx handle {handle}"))),
    }
}

fn with_build_cx<R>(
    handle: &mut ExclusiveHandle,
    f: impl FnOnce(&mut EngineTileBuildCx<'_, '_>) -> Result<R, Error>,
) -> Result<R, Error> {
    match lookup_borrowed(handle.id()) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::TileBuildCx(ptr)) => f(unsafe { &mut *ptr }),
        _ => Err(Error::invalid_argument(format!("invalid tile_build_cx handle {}", handle.id()))),
    }
}

fn borrow_bucket_builder(handle: &mut ExclusiveHandle) -> Result<&mut DynamicBucket, Error> {
    match lookup_borrowed(handle.id()) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::TileGeometryBuilder(ptr)) => Ok(unsafe { &mut *ptr }),
        _ => Err(Error::invalid_argument(format!("invalid tile_geometry_builder handle {}", handle.id()))),
    }
}

fn borrow_resource_builder(handle: &mut ExclusiveHandle) -> Result<&mut ResourceDecodeBuilder, Error> {
    match lookup_borrowed(handle.id()) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::ResourceBuilder(ptr)) => Ok(unsafe { &mut *ptr }),
        _ => Err(Error::invalid_argument(format!("invalid resource_builder handle {}", handle.id()))),
    }
}

pub(crate) fn projection_ubo_to_wire(ubo: ProjectionUBO) -> WireProjectionUbo {
    WireProjectionUbo {
        matrix: ubo.matrix,
        fallback_matrix: ubo.fallback_matrix,
        tile_mercator_coords: ubo.tile_mercator_coords,
        clipping_plane: ubo.clipping_plane,
        projection_transition: ubo.projection_transition,
        depth_offset: ubo.depth_offset,
        translate: ubo.translate,
        anchor: ubo.anchor,
        anchor_angles: ubo.anchor_angles,
    }
}

pub(crate) fn projection_ubo_from_wire(ubo: WireProjectionUbo) -> ProjectionUBO {
    ProjectionUBO {
        matrix: ubo.matrix,
        fallback_matrix: ubo.fallback_matrix,
        tile_mercator_coords: ubo.tile_mercator_coords,
        clipping_plane: ubo.clipping_plane,
        projection_transition: ubo.projection_transition,
        depth_offset: ubo.depth_offset,
        translate: ubo.translate,
        anchor: ubo.anchor,
        anchor_angles: ubo.anchor_angles,
    }
}

fn wire_lat_lng(ll: WireLatLng) -> Result<LatLng, Error> {
    LatLng::new(ll.latitude, ll.longitude).map_err(|err| Error::invalid_argument(err.to_string()))
}

fn from_lat_lng(ll: LatLng) -> WireLatLng {
    WireLatLng { latitude: ll.latitude(), longitude: ll.longitude() }
}

// 0x0200: EvaluatedLayer

pub(crate) fn evaluated_layer_id(handle: u64) -> Result<HostReply, Error> {
    let layer = borrow_evaluated_layer(handle)?;
    HostReply::wire(&StringReply { value: layer.style.id.clone() })
}

pub(crate) fn evaluated_layer_paint(handle: u64, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let layer = borrow_evaluated_layer(handle)?;
    let EvaluatedPaintReq { slot, query } = decode_wire(req).map_err(abi_error)?;

    let reply = match query {
        EvaluatedPaintQuery::IsConstant => PropertyValueReply::Bool(eval_paint_is_constant(layer, slot)),
        EvaluatedPaintQuery::F32 => PropertyValueReply::F32(eval_paint_f32(layer, slot).map_err(plugin_error)?),
        EvaluatedPaintQuery::F32ConstantOr(fallback) => {
            PropertyValueReply::F32(eval_paint_f32_constant_or(layer, slot, fallback).map_err(plugin_error)?)
        }
        EvaluatedPaintQuery::Bool => PropertyValueReply::Bool(eval_paint_bool(layer, slot).map_err(plugin_error)?),
        EvaluatedPaintQuery::Color => {
            PropertyValueReply::Color(wire_color_from_plugin(eval_paint_color(layer, slot).map_err(plugin_error)?))
        }
        EvaluatedPaintQuery::ColorConstantOr(fallback) => {
            let [r, g, b, a] = to_color(fallback)?.straight_rgba();
            let color =
                eval_paint_color_constant_or(layer, slot, PluginColor::rgba(r, g, b, a)).map_err(plugin_error)?;
            PropertyValueReply::Color(wire_color_from_plugin(color))
        }
        EvaluatedPaintQuery::Vec2 => {
            PropertyValueReply::Vec2(wire_vec2_from_plugin(eval_paint_vec2(layer, slot).map_err(plugin_error)?))
        }
        EvaluatedPaintQuery::LatLng => {
            PropertyValueReply::LatLng(wire_lat_lng_from_plugin(eval_paint_lat_lng(layer, slot).map_err(plugin_error)?))
        }
        EvaluatedPaintQuery::RotationDegrees => {
            PropertyValueReply::F32(eval_paint_rotation_degrees(layer, slot).map_err(plugin_error)?)
        }
        EvaluatedPaintQuery::String => {
            PropertyValueReply::String(eval_paint_str(layer, slot).map_err(plugin_error)?.to_owned())
        }
        EvaluatedPaintQuery::Enum => PropertyValueReply::Enum(eval_paint_enum(layer, slot).map_err(plugin_error)?),
        EvaluatedPaintQuery::MapKeys => {
            PropertyValueReply::StringList(eval_paint_map_keys(layer, slot).map_err(plugin_error)?)
        }
        EvaluatedPaintQuery::MapIsConstant => {
            let key =
                core::str::from_utf8(payload).map_err(|_| Error::invalid_argument("map key must be valid UTF-8"))?;
            PropertyValueReply::Bool(eval_paint_map_is_constant(layer, slot, key))
        }
        EvaluatedPaintQuery::MapEntry(kind) => {
            let key =
                core::str::from_utf8(payload).map_err(|_| Error::invalid_argument("map key must be valid UTF-8"))?;
            match kind {
                LayoutValueKind::F32 => eval_paint_map_f32(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, PropertyValueReply::F32),
                LayoutValueKind::Bool => eval_paint_map_bool(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, PropertyValueReply::Bool),
                LayoutValueKind::Color => eval_paint_map_color(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, |c| PropertyValueReply::Color(wire_color_from_plugin(c))),
                LayoutValueKind::Vec2 => eval_paint_map_vec2(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, |v| PropertyValueReply::Vec2(wire_vec2_from_plugin(v))),
                LayoutValueKind::LatLng => eval_paint_map_lat_lng(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, |ll| PropertyValueReply::LatLng(wire_lat_lng_from_plugin(ll))),
                LayoutValueKind::RotationDegrees => eval_paint_map_rotation_degrees(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, PropertyValueReply::F32),
                LayoutValueKind::String => eval_paint_map_string(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, PropertyValueReply::String),
                LayoutValueKind::Enum => eval_paint_map_enum(layer, slot, key)
                    .map_err(plugin_error)?
                    .map_or(PropertyValueReply::None, PropertyValueReply::Enum),
            }
        }
    };
    HostReply::wire(&reply)
}

// 0x0300: View & Frame

pub(crate) fn view_info(handle: u64) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let size = v.size();
    let info = WireViewInfo {
        width: size.width,
        height: size.height,
        zoom: v.zoom(),
        integer_zoom: v.integer_zoom(),
        angle_rad: -v.bearing_rad(),
        pitch_rad: v.pitch(),
        camera_to_center_distance: v.camera_to_center_distance(),
        is_globe: v.is_globe(),
        world_wraps: v.world().wraps(),
        center: from_lat_lng(v.center(WrapMode::Unwrapped)),
        roll_rad: v.roll(),
        fov_rad: v.fov(),
    };
    HostReply::wire(&info)
}

pub(crate) fn view_eye_world(handle: u64) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    HostReply::wire(&v.eye_position().to_array())
}

pub(crate) fn view_world_from_lat_lng(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let ll: WireLatLng = decode_wire(req).map_err(abi_error)?;
    let p = v.world().world_from_lat_lng(&wire_lat_lng(ll)?);
    HostReply::wire(&(p.x, p.y))
}

pub(crate) fn view_lat_lng_near_center(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let ll: WireLatLng = decode_wire(req).map_err(abi_error)?;
    let near = v.lat_lng_near_center(&wire_lat_lng(ll)?);
    HostReply::wire(&from_lat_lng(near))
}

pub(crate) fn view_ground_meters_per_world_unit(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let ll: WireLatLng = decode_wire(req).map_err(abi_error)?;
    let m = v.ground_meters_per_world_unit_at(&wire_lat_lng(ll)?);
    HostReply::wire(&m)
}

pub(crate) fn view_world_copies(handle: u64) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let wraps: Vec<i16> = mln_engine::tile_store::tile_cover::visible_world_copies(v);
    HostReply::wire(&wraps)
}

pub(crate) fn view_project_tile_point(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let ProjectTilePointReq { tile_id, x, y, elevation_m } = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    let projected = TileProjector::new(v, &tile).project_as_drawn(&Point::new(x, y), elevation_m);
    HostReply::wire(&WireProjectedPoint {
        clip_x: projected.point.x,
        clip_y: projected.point.y,
        signed_distance_from_camera: projected.signed_distance_from_camera,
        occluded: projected.occluded,
    })
}

pub(crate) fn view_map_aligned_scale_at(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let TilePointF64Req { tile_id, x, y } = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    let scale = TileProjector::new(v, &tile).map_aligned_scale_at(&Point::new(x, y));
    HostReply::wire(&scale)
}

pub(crate) fn view_globe_extrude_scale(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let tile_id: WireTileId = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    HostReply::wire(&globe_extrude_scale(v, &tile))
}

pub(crate) fn view_tile_unit_translation(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let TileUnitTranslationReq { tile_id, translate, anchor } = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    let anchor = to_translate_anchor_wire(anchor);
    let [tx, ty] = RenderTile::tile_unit_translation(&tile, [translate.x, translate.y], anchor, v);
    HostReply::wire(&WireVec2 { x: tx, y: ty })
}

pub(crate) fn view_tile_ground_frame(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let TilePointF64Req { tile_id, x, y } = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    let frame = v.world().tile_ground_frame(&tile.canonical, [x, y]).and_then(|f| {
        let [ex, ey, nx, ny] = [f.east[0] as f32, f.east[1] as f32, f.north[0] as f32, f.north[1] as f32];
        (ex.is_finite() && ey.is_finite() && nx.is_finite() && ny.is_finite())
            .then_some(WireGroundFrame { east: WireVec2 { x: ex, y: ey }, north: WireVec2 { x: nx, y: ny } })
    });
    HostReply::wire(&frame)
}

pub(crate) fn view_height_meters_per_world_unit(handle: u64) -> Result<HostReply, Error> {
    let v = borrow_view(handle)?;
    let center = v.center(WrapMode::Unwrapped);
    HostReply::wire(&v.world().height_meters_per_world_unit(&center))
}

pub(crate) fn frame_info(handle: u64) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let f = frame.inner;
    let size = f.size();
    let info = WireFrameInfo {
        width: size.width,
        height: size.height,
        pixel_ratio: f.pixel_ratio(),
        pixel_scale: f.pixel_scale(),
        pixels_to_gl_units: f.pixels_to_gl_units,
        camera_moving: f.camera_moving,
        terrain: f.terrain,
        composites_with_frame_depth: f.composites_with_frame_depth,
        drape_lit: f.drape_lit(),
        has_ground: f.ground.is_some(),
        time_point_ns: f.time_point().map(instant_to_ns),
        placement_fade: f.placement_fade,
    };
    let light = f.light;
    let (anchor, position) = match light.anchor() {
        LightAnchorType::Map => (WireLightAnchor::Map, light.position().cartesian()),
        LightAnchorType::Viewport => (WireLightAnchor::Viewport, light.position().cartesian()),
        LightAnchorType::Planet => (WireLightAnchor::Map, mln_engine::draw::shadow::light_position(light, f.view)),
    };
    let light_info = WireLightInfo {
        anchor,
        position,
        color: from_color(light.color()),
        intensity: light.intensity(),
        ambient: light.ambient().map(|(color, intensity)| WireAmbientLight { color: from_color(color), intensity }),
    };
    let shadow = f.shadow.as_deref().map(|s| {
        let p = s.params();
        let rx = s.frame_receiver();
        WireShadowFrame {
            intensity: p.intensity,
            ground_darkening: p.ground_darkening,
            depth_bias: p.depth_bias,
            penumbra: p.penumbra,
            texel_size: p.texel_size,
            flat_z: rx.flat_z,
            globe_rows: rx.globe_rows,
        }
    });
    let view_handle = push_borrowed(BorrowedEntry::View(core::ptr::from_ref(f.view)))?;
    HostReply::wire(&FrameMetaReply { info, view_handle, light: light_info, shadow })
}

fn to_tile_transform(t: mln_plugin_abi::wire::WireTileTransform) -> TileTransform {
    let matrix = match t.matrix {
        mln_plugin_abi::wire::WireTileMatrix::Main => TileMatrix::Main,
        mln_plugin_abi::wire::WireTileMatrix::NearClipped => TileMatrix::NearClipped,
        mln_plugin_abi::wire::WireTileMatrix::PixelAligned => TileMatrix::PixelAligned,
    };
    TileTransform { translate: t.translate, anchor: to_translate_anchor_wire(t.translate_anchor), matrix }
}

pub(crate) fn frame_tile_projection(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let TileProjectionReq { tile_id, transform: t } = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    let ubo = tile_projection_ubo_with_depth(
        &tile,
        frame.inner,
        to_tile_transform(t),
        t.volume_depth,
        f64::from(t.depth_setback),
    );
    HostReply::wire(&projection_ubo_to_wire(ubo))
}

pub(crate) fn frame_camera_relative_projection(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let CameraRelativeProjectionReq { origin_world, volume_depth } = decode_wire(req).map_err(abi_error)?;
    let matrix = camera_relative_projection(frame.inner, origin_world, volume_depth);
    HostReply::wire(&matrix)
}

pub(crate) fn frame_ground_height(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let GroundHeightF32Req { tile_id, x, y } = decode_wire(req).map_err(abi_error)?;
    let height = match frame.inner.ground.as_deref() {
        Some(ground) => {
            let tile = unwrapped_tile_id(tile_id)?;
            ground.tile(tile).height(Vec2::new(x, y))
        }
        None => 0.0,
    };
    HostReply::wire(&height)
}

pub(crate) fn frame_ground_depth_texture(owner: HandleOwner, handle: u64) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    optional_texture_reply(owner, frame.inner.ground.as_deref().and_then(|g| g.depth()).cloned())
}

pub(crate) fn frame_collision_shapes(handle: u64) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let shapes: Vec<WireCollisionShape> = frame
        .inner
        .collision_shapes
        .iter()
        .map(|tested| {
            let kind = match tested.shape {
                Shape::Box(aabb) => WireCollisionShapeKind::Box {
                    min: WireVec2 { x: aabb.min.x, y: aabb.min.y },
                    max: WireVec2 { x: aabb.max.x, y: aabb.max.y },
                },
                Shape::Circle { center, radius } => {
                    WireCollisionShapeKind::Circle { center: WireVec2 { x: center.x, y: center.y }, radius }
                }
            };
            WireCollisionShape { kind, placed: tested.placed }
        })
        .collect();
    HostReply::wire(&shapes)
}

pub(crate) fn frame_shadow_map_texture(owner: HandleOwner, handle: u64) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let shadow = frame
        .inner
        .shadow
        .as_deref()
        .ok_or_else(|| Error::new(ErrorKind::InvalidState, "shadows are not active for this frame"))?;
    HostReply::wire(&insert_texture_handle(owner, shadow.map().clone()))
}

pub(crate) fn frame_shadow_caster_projection(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let TileProjectionReq { tile_id, transform: t } = decode_wire(req).map_err(abi_error)?;
    let shadow = frame
        .inner
        .shadow
        .as_deref()
        .ok_or_else(|| Error::new(ErrorKind::InvalidState, "shadows are not active for this frame"))?;
    let tile = unwrapped_tile_id(tile_id)?;
    let ubo = shadow.caster_projection(&tile, to_tile_transform(t));
    HostReply::wire(&projection_ubo_to_wire(ubo))
}

pub(crate) fn frame_shadow_tile_receiver(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let frame = borrow_frame(handle)?;
    let TileProjectionReq { tile_id, transform: t } = decode_wire(req).map_err(abi_error)?;
    let shadow = frame
        .inner
        .shadow
        .as_deref()
        .ok_or_else(|| Error::new(ErrorKind::InvalidState, "shadows are not active for this frame"))?;
    let tile = unwrapped_tile_id(tile_id)?;
    let rx = shadow.tile_receiver(&tile, to_tile_transform(t));
    HostReply::wire(&WireShadowTileReceiver { flat: rx.flat, globe: rx.globe })
}

// 0x0400: Tile & TileGeometry

pub(crate) fn tile_info(handle: u64) -> Result<HostReply, Error> {
    let tile = borrow_tile(handle)?;
    let mut data_passes = 0u32;
    if tile.inner.has_data_for_pass(Pass::Opaque) {
        data_passes |= pod::RENDER_PASS_OPAQUE;
    }
    if tile.inner.has_data_for_pass(Pass::Translucent) {
        data_passes |= pod::RENDER_PASS_TRANSLUCENT;
    }
    let (geometry_handle, placement_version) = match tile.inner.data() {
        DynamicTileData::Geometry { bucket, .. } => {
            let h = push_borrowed(BorrowedEntry::TileGeometry(core::ptr::from_ref(bucket)))?;
            (h, tile.inner.placement_version())
        }
        _ => (0, 0),
    };
    HostReply::wire(&TileInfoReply {
        id: from_overscaled_tile_id(tile.inner.id()),
        draw_id: from_overscaled_tile_id(tile.inner.draw_id()),
        shadow_only: tile.inner.shadow_only(),
        render_passes: passes_to_flags(tile.inner.render_passes()),
        data_passes,
        geometry_handle,
        placement_version,
    })
}

pub(crate) fn tile_geometry_vertices(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let tile = borrow_tile(handle)?;
    let U32Req { value: stream_index } = decode_wire(req).map_err(abi_error)?;
    let DynamicTileData::Geometry { bucket, geometry, .. } = tile.inner.data() else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let Some(stream) = bucket.vertices.get(stream_index as usize) else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let Some(buf) = bucket_vertices(geometry, &stream.bytes) else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let buf_handle = next_handle();
    with_render_handles(|tables| {
        tables.vertex_buffers.insert(owner, buf_handle, buf);
    });
    HostReply::wire(&Some(buf_handle))
}

pub(crate) fn tile_geometry_indexes(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let tile = borrow_tile(handle)?;
    let U32Req { value: stream_index } = decode_wire(req).map_err(abi_error)?;
    let DynamicTileData::Geometry { bucket, geometry, .. } = tile.inner.data() else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let Some(indexes) = bucket.indexes.get(stream_index as usize) else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let Some(buf) = bucket_indexes(geometry, indexes) else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let buf_handle = next_handle();
    with_render_handles(|tables| {
        tables.index_buffers.insert(owner, buf_handle, buf);
    });
    HostReply::wire(&Some(buf_handle))
}

pub(crate) fn tile_paint_attributes(
    owner: HandleOwner,
    handle: u64,
    req: &[u8],
    payload: &[u8],
) -> Result<HostReply, Error> {
    let tile = borrow_tile(handle)?;
    let TilePaintAttributesReq { resources_handle, evaluated_handle } = decode_wire(req).map_err(abi_error)?;
    let map_keys: Vec<(u32, String)> =
        if payload.is_empty() { Vec::new() } else { decode_wire(payload).map_err(abi_error)? };
    let res = crate::plugin_host::resources::borrow_resources(resources_handle)?;
    let evaluated = borrow_evaluated_layer(evaluated_handle)?;
    let DynamicTileData::Geometry { bucket, geometry, .. } = tile.inner.data() else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let Some(layer_type) = evaluated.dynamic_type() else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let Some(binders) = bucket.binders.get(&evaluated.style.id) else {
        return HostReply::wire(&Option::<u64>::None);
    };
    let key_refs: Vec<(u32, &str)> = map_keys.iter().map(|(s, k)| (*s, k.as_str())).collect();
    let paint = res.with_result(|r| {
        Ok(binders.paint_with_keys(layer_type.style_type(), &evaluated.paint, &key_refs, |buffer, depends| {
            tile.paint_vertices.resolve_with_resources(r, geometry, buffer, depends)
        }))
    })?;
    let paint_handle = next_handle();
    with_render_handles(|tables| {
        tables.paint_attributes.insert(owner, paint_handle, paint);
    });
    HostReply::wire(&Some(paint_handle))
}

pub(crate) fn tile_raster_info(handle: u64) -> Result<HostReply, Error> {
    let tile = borrow_tile(handle)?;
    let DynamicTileData::Raster(raster) = tile.inner.data() else {
        return HostReply::wire(&Option::<RasterTileMeta>::None);
    };
    // A plugin layer's source decodes its tiles to texels.
    let img = raster.pixels().ok_or_else(|| Error::new(ErrorKind::NotFound, "tile's texels are not in memory"))?;
    let image_id = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        raster.id().hash(&mut h);
        h.finish()
    };
    let meta = RasterTileMeta { image_id, width: img.size.width, height: img.size.height };
    HostReply::wire_with_payload(&Some(meta), img.data.clone())
}

pub(crate) fn tile_resource(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let tile = borrow_tile(handle)?;
    let U32Req { value: index } = decode_wire(req).map_err(abi_error)?;
    let DynamicTileData::Geometry { bucket, .. } = tile.inner.data() else {
        return HostReply::wire(&Option::<LoadedResourceMeta>::None);
    };
    let Some(resource) = bucket.held.get(index as usize) else {
        return HostReply::wire(&Option::<LoadedResourceMeta>::None);
    };
    let Some((id, inner)) = resource.loaded() else {
        return HostReply::wire(&Option::<LoadedResourceMeta>::None);
    };
    reply_loaded_resource(owner, id, inner, resource)
}

pub(crate) fn tile_placement_states(handle: u64) -> Result<HostReply, Error> {
    let tile = borrow_tile(handle)?;
    let states: Vec<WirePlacementItemState> = tile
        .inner
        .placement_states()
        .iter()
        .map(|s| WirePlacementItemState { opacity: s.opacity, placed: s.placed })
        .collect();
    HostReply::wire(&states)
}

pub(crate) fn tile_geometry_info(handle: u64) -> Result<HostReply, Error> {
    let bucket = borrow_bucket(handle)?;
    let vertex_streams: Vec<VertexStreamInfo> =
        bucket.vertices.iter().map(|s| VertexStreamInfo { count: s.vertex_count as u32, stride: s.stride }).collect();
    let index_counts: Vec<u32> = bucket.indexes.iter().map(|i| GeometryVec::len(i) as u32).collect();
    let draw_ranges: Vec<WireDrawRange> = bucket
        .ranges
        .iter()
        .map(|r| WireDrawRange {
            first_index: r.first_index,
            index_count: r.index_count,
            base_vertex: r.base_vertex,
            first_instance: r.first_instance,
            instance_count: r.instance_count,
        })
        .collect();
    let reply =
        TileGeometryInfoReply { vertex_streams, index_counts, draw_ranges, max_elevation: bucket.max_elevation };
    HostReply::wire_with_payload(&reply, bucket.metadata.clone())
}

pub(crate) fn tile_geometry_binder_interpolation_factor(
    handle: u64,
    req: &[u8],
    payload: &[u8],
) -> Result<HostReply, Error> {
    let bucket = borrow_bucket(handle)?;
    let (layer_id, paint_slot, zoom) = decode_binder_interp_req_borrowed(req).map_err(abi_error)?;
    let key: Option<String> = if payload.is_empty() { None } else { Some(decode_wire(payload).map_err(abi_error)?) };
    let factor = u16::try_from(paint_slot)
        .ok()
        .and_then(|slot| {
            bucket.binders.get(layer_id).map(|b| match key.as_deref() {
                Some(k) => b.map_interpolation_factor(slot, k, zoom),
                None => b.interpolation_factor(slot, zoom),
            })
        })
        .unwrap_or(0.0);
    HostReply::wire(&factor)
}

pub(crate) fn tile_geometry_binder_statistics_max_f32(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let bucket = borrow_bucket(handle)?;
    let BinderStatsReq { layer_id, paint_slot } = decode_wire(req).map_err(abi_error)?;
    let slot = u16::try_from(paint_slot).map_err(|_| Error::invalid_argument("paint_slot out of range"))?;
    let max = bucket.binders.get(&layer_id).and_then(|b| b.statistics_max_f32(slot));
    HostReply::wire(&max)
}

// 0x0500: UpdateCx, PrepareCx & PaintResources

pub(crate) fn update_cx_info(handle: u64) -> Result<HostReply, Error> {
    let cx = borrow_update_cx(handle)?;
    let mut tile_handles = Vec::with_capacity(cx.tiles.len());
    for tile in &cx.tiles {
        tile_handles.push(push_borrowed(BorrowedEntry::Tile(core::ptr::from_ref(tile).cast()))?);
    }
    HostReply::wire(&UpdateCxInfoReply { source_max_zoom: cx.source_max_zoom, tile_handles })
}

pub(crate) fn update_cx_pick_tiles(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_update_cx(handle)?;
    let raw_tiles: Vec<WireTileId> = decode_wire(req).map_err(abi_error)?;
    let parsed: Result<Vec<OverscaledTileID>, Error> = raw_tiles.into_iter().map(overscaled_tile_id).collect();
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `update` call.
    unsafe { (*cx.raw_cx).pick_tiles(parsed?) };
    Ok(HostReply::empty())
}

pub(crate) fn update_cx_set_elevation_bounds(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_update_cx(handle)?;
    let (min_elevation, max_elevation) = pod::decode_f32_pair(req).map_err(abi_error)?;
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `update` call.
    unsafe { (*cx.raw_cx).set_elevation_bounds(min_elevation, max_elevation) };
    Ok(HostReply::empty())
}

pub(crate) fn prepare_cx_info(handle: u64) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let resources_handle = push_borrowed(BorrowedEntry::Resources(core::ptr::from_ref(&cx.res)))?;
    let mut tile_handles = Vec::with_capacity(cx.tiles.len());
    for tile in &cx.tiles {
        tile_handles.push(push_borrowed(BorrowedEntry::Tile(core::ptr::from_ref(tile).cast()))?);
    }
    let picked_tiles: Vec<WireTileId> = cx.picked.iter().copied().map(from_overscaled_tile_id).collect();
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
    let (size, kind) = unsafe { (*cx.raw_cx).destination_info() };
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
    let style_image_version = unsafe { (*cx.raw_cx).style_image_version() };
    HostReply::wire(&PrepareCxInfoReply {
        resources_handle,
        tile_handles,
        picked_tiles,
        destination: mln_plugin_abi::wire::WireSharedTargetInfo {
            width: size.width,
            height: size.height,
            channel_type: from_channel_type(kind),
        },
        style_image_version,
    })
}

pub(crate) fn prepare_cx_tile_resources(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let tile_id: WireTileId = decode_wire(req).map_err(abi_error)?;
    let id = overscaled_tile_id(tile_id)?;
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
    let tile_res = unsafe { (*cx.raw_cx).tile_state(&id) }
        .and_then(|any| any.downcast_ref::<PluginTileState>())
        .map_or(0, |state| state.handle);
    Ok(HostReply::reply(pod::encode_u64(tile_res).to_vec()))
}

pub(crate) fn prepare_cx_take_tile_changes(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let tile_id: WireTileId = decode_wire(req).map_err(abi_error)?;
    let id = overscaled_tile_id(tile_id)?;
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
    let changes = unsafe { (*cx.raw_cx).take_tile_changes(&id) };
    let mut flags = 0u32;
    if changes.paint {
        flags |= 1 << 0;
    }
    if changes.opacity {
        flags |= 1 << 1;
    }
    if changes.dynamic {
        flags |= 1 << 2;
    }
    if changes.sort {
        flags |= 1 << 3;
    }
    HostReply::wire(&U32Reply { value: flags })
}

pub(crate) fn prepare_cx_style_image(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let StyleImageReq { name, include_pixels } = decode_wire(req).map_err(abi_error)?;
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
    unsafe { (*cx.raw_cx).record_image_dependency(&name) };
    let Some(img) = cx.images.image(&name).filter(|img| !include_pixels || !img.is_dynamic()) else {
        return HostReply::wire(&Option::<WireStyleImageInfo>::None);
    };
    let info = WireStyleImageInfo {
        width: img.size().width,
        height: img.size().height,
        pixel_ratio: img.pixel_ratio,
        sdf: img.sdf,
    };
    let pixels =
        if include_pixels { img.pixels().map_or_else(Vec::new, |pixels| pixels.data.clone()) } else { Vec::new() };
    HostReply::wire_with_payload(&Some(info), pixels)
}

pub(crate) fn prepare_cx_read_shared_target(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
    optional_texture_reply(owner, unsafe { (*cx.raw_cx).read_target(&name) })
}

pub(crate) fn prepare_cx_style_image_texture(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    // SAFETY: the synchronous prepare callback owns the context until it returns.
    optional_texture_reply(owner, unsafe { (*cx.raw_cx).style_image_texture(&name) })
}

pub(crate) fn prepare_cx_shared_target_info(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
    let info =
        unsafe { (*cx.raw_cx).target_info(&name) }.map(|(size, kind)| mln_plugin_abi::wire::WireSharedTargetInfo {
            width: size.width,
            height: size.height,
            channel_type: from_channel_type(kind),
        });
    HostReply::wire(&info)
}

pub(crate) fn prepare_cx_request_repaint(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_prepare_cx(handle)?;
    let delay_ns: Option<u64> = decode_wire(req).map_err(abi_error)?;
    match delay_ns {
        None => {
            // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
            unsafe { (*cx.raw_cx).request_repaint() };
        }
        Some(ns) => {
            // SAFETY: `cx.raw_cx` lives for the enclosing synchronous `prepare` call.
            unsafe { (*cx.raw_cx).request_repaint_after(Duration::from_nanos(ns)) };
        }
    }
    Ok(HostReply::empty())
}

pub(crate) fn paint_resource(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let U32Req { value: paint_slot } = decode_wire(req).map_err(abi_error)?;
    let paint_resources: &PaintResources = match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::TileCx(ptr)) => unsafe { (*ptr.cast::<HostTileCx<'_, '_, '_>>()).paint_resources },
        // SAFETY: borrowed handle is valid for the enclosing synchronous callback.
        Some(BorrowedEntry::PrepareCx(ptr)) => unsafe { (*ptr.cast::<HostPrepareCx<'_, '_, '_>>()).paint_resources },
        _ => return Err(Error::invalid_argument(format!("invalid tile_cx/prepare_cx handle {handle}"))),
    };
    let Some(resource) = paint_resources.get(paint_slot) else {
        return HostReply::wire(&Option::<LoadedResourceMeta>::None);
    };
    let Some((id, inner)) = resource.loaded() else {
        return HostReply::wire(&Option::<LoadedResourceMeta>::None);
    };
    reply_loaded_resource(owner, id, inner, resource)
}

// 0x0600: TileBuildCx & TileGeometryBuilder

pub(crate) fn tile_build_cx_info(handle: &mut ExclusiveHandle) -> Result<HostReply, Error> {
    with_build_cx(handle, |cx| {
        let count = cx.layer_count();
        let mut layer_handles = Vec::with_capacity(count);
        for index in 0..count {
            if let Some(layer) = cx.layer_ref(index) {
                layer_handles.push(push_borrowed(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(layer)))?);
            }
        }
        HostReply::wire(&TileBuildCxInfoReply {
            tile_id: wire_tile_id_from_plugin(cx.tile_id()),
            zoom: cx.zoom(),
            mode: wire_map_mode_from_plugin(cx.mode()),
            pixel_ratio: cx.pixel_ratio(),
            first_load: cx.first_load(),
            feature_count: cx.feature_count() as u32,
            layer_handles,
        })
    })
}

pub(crate) fn tile_build_cx_eval_layout(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let TileBuildEvalLayoutReq { layer_index, layout_slot, for_current_feature, kind } =
        decode_wire(req).map_err(abi_error)?;
    let layer_index = layer_index as usize;
    with_build_cx(handle, |cx| {
        let reply = match kind {
            LayoutValueKind::F32 => PropertyValueReply::F32(
                cx.eval_layout_f32(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?,
            ),
            LayoutValueKind::Bool => PropertyValueReply::Bool(
                cx.eval_layout_bool(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?,
            ),
            LayoutValueKind::Color => PropertyValueReply::Color(wire_color_from_plugin(
                cx.eval_layout_color(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?,
            )),
            LayoutValueKind::Vec2 => PropertyValueReply::Vec2(wire_vec2_from_plugin(
                cx.eval_layout_vec2(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?,
            )),
            LayoutValueKind::LatLng => PropertyValueReply::LatLng(wire_lat_lng_from_plugin(
                cx.eval_layout_lat_lng(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?,
            )),
            LayoutValueKind::RotationDegrees => PropertyValueReply::F32(
                cx.eval_layout_rotation_degrees(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?,
            ),
            LayoutValueKind::String => PropertyValueReply::String(
                cx.eval_layout_str(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?.to_owned(),
            ),
            LayoutValueKind::Enum => PropertyValueReply::Enum(
                cx.eval_layout_enum(layer_index, layout_slot, for_current_feature).map_err(plugin_error)?,
            ),
        };
        HostReply::wire(&reply)
    })
}

pub(crate) fn tile_build_cx_eval_draw_resource(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let TileBuildResourceReq { layer_index, layout_slot, for_current_feature } = decode_wire(req).map_err(abi_error)?;
    with_build_cx(handle, |cx| {
        let index =
            cx.eval_draw_resource(layer_index as usize, layout_slot, for_current_feature).map_err(plugin_error)?;
        HostReply::wire(&index)
    })
}

pub(crate) fn tile_build_cx_eval_layout_resource(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let TileBuildResourceReq { layer_index, layout_slot, for_current_feature } = decode_wire(req).map_err(abi_error)?;
    with_build_cx(handle, |cx| {
        let Some(resource) =
            cx.eval_layout_resource(layer_index as usize, layout_slot, for_current_feature).map_err(plugin_error)?
        else {
            return HostReply::wire(&Option::<u64>::None);
        };
        HostReply::wire_with_payload(&Some(resource.id.0), resource.bytes.to_vec())
    })
}

pub(crate) fn tile_build_cx_load_feature(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let U32Req { value: selected_index } = decode_wire(req).map_err(abi_error)?;
    with_build_cx(handle, |cx| {
        let info = cx.load_feature(selected_index as usize).map_err(plugin_error)?;
        HostReply::wire(&WireLoadedFeatureInfo {
            feature_index: info.feature_index as u32,
            feature_type: wire_feature_type_from_plugin(info.feature_type),
            ring_count: info.ring_count as u32,
            id: info.id.map(wire_feature_id_from_plugin),
        })
    })
}

pub(crate) fn tile_build_cx_feature_ring(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let U32Req { value: ring_index } = decode_wire(req).map_err(abi_error)?;
    with_build_cx(handle, |cx| {
        if !cx.has_loaded_feature() {
            return Err(Error::invalid_state("no feature loaded; call load_feature first"));
        }
        let Some(ring) = cx.raw_feature_ring(ring_index as usize) else {
            return HostReply::wire(&BoolReply { value: false });
        };
        let mut payload = ScratchBuf::take();
        let buf = payload.vec_mut();
        buf.reserve(ring.len() * 4);
        for p in ring {
            buf.extend_from_slice(&p.x.to_le_bytes());
            buf.extend_from_slice(&p.y.to_le_bytes());
        }
        HostReply::wire_with_payload_scratch(&BoolReply { value: true }, payload)
    })
}

pub(crate) fn tile_build_cx_populate_binders(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let U32Req { value: vertex_count } = decode_wire(req).map_err(abi_error)?;
    with_build_cx(handle, |cx| {
        cx.populate_binders(vertex_count as usize).map_err(plugin_error)?;
        Ok(HostReply::empty())
    })
}

pub(crate) fn tile_build_cx_index_current_feature(handle: &mut ExclusiveHandle) -> Result<HostReply, Error> {
    with_build_cx(handle, |cx| {
        cx.index_current_feature().map_err(plugin_error)?;
        Ok(HostReply::empty())
    })
}

pub(crate) fn tile_build_cx_depend_on_image(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    with_build_cx(handle, |cx| {
        cx.depend_on_image(&name).map_err(plugin_error)?;
        Ok(HostReply::empty())
    })
}

/// The ground frames at the tile points of `payload` (`[i16; 2]` each), as
/// packed `[east_x, east_y, north_x, north_y]` (`f32`) per point: all NaN
/// where the point has none.
pub(crate) fn tile_build_cx_ground_frames(handle: &mut ExclusiveHandle, payload: &[u8]) -> Result<HostReply, Error> {
    let points = pod::decode_i16_pairs(payload).map_err(abi_error)?;
    with_build_cx(handle, |cx| Ok(HostReply::payload(pod::encode_ground_frames(&cx.raw_ground_frames(&points)))))
}

pub(crate) fn tile_geom_builder_add_vertices(
    handle: &mut ExclusiveHandle,
    req: &[u8],
    payload: &[u8],
) -> Result<HostReply, Error> {
    let bucket = borrow_bucket_builder(handle)?;
    let AddVerticesReq { vertex_count, stride } = decode_wire(req).map_err(abi_error)?;
    validate_vertex_bytes(payload, vertex_count as usize, stride).map_err(plugin_error)?;
    let idx = bucket.add_vertices(payload.to_vec(), vertex_count as usize, stride);
    HostReply::wire(&U32Reply { value: idx as u32 })
}

pub(crate) fn tile_geom_builder_add_indexes(handle: &mut ExclusiveHandle, payload: &[u8]) -> Result<HostReply, Error> {
    let bucket = borrow_bucket_builder(handle)?;
    let indexes = pod::decode_u16_slice(payload).map_err(abi_error)?;
    let idx = bucket.add_indexes(indexes);
    HostReply::wire(&U32Reply { value: idx as u32 })
}

pub(crate) fn tile_geom_builder_add_draw_range(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let bucket = borrow_bucket_builder(handle)?;
    let range: WireDrawRange = decode_wire(req).map_err(abi_error)?;
    bucket.ranges.push(DrawRange {
        first_index: range.first_index,
        index_count: range.index_count,
        base_vertex: range.base_vertex,
        first_instance: range.first_instance,
        instance_count: range.instance_count,
    });
    Ok(HostReply::empty())
}

pub(crate) fn tile_geom_builder_set_metadata(handle: &mut ExclusiveHandle, payload: &[u8]) -> Result<HostReply, Error> {
    let bucket = borrow_bucket_builder(handle)?;
    bucket.metadata = payload.to_vec();
    Ok(HostReply::empty())
}

pub(crate) fn tile_geom_builder_set_max_elevation(
    handle: &mut ExclusiveHandle,
    req: &[u8],
) -> Result<HostReply, Error> {
    let bucket = borrow_bucket_builder(handle)?;
    let max_elevation = pod::decode_f32(req).map_err(abi_error)?;
    bucket.max_elevation = max_elevation;
    Ok(HostReply::empty())
}

pub(crate) fn tile_geom_builder_add_collision_item(
    handle: &mut ExclusiveHandle,
    req: &[u8],
) -> Result<HostReply, Error> {
    let bucket = borrow_bucket_builder(handle)?;
    let raw: WireCollisionItem = decode_wire(req).map_err(abi_error)?;
    let idx = bucket.collision_items.len();
    bucket.collision_items.push(DynamicCollisionItem {
        anchor: raw.anchor,
        elevation: raw.elevation,
        base_box_px: raw.base_box_px,
        sort_key: raw.sort_key,
        cross_tile_key: NonZeroU64::new(raw.cross_tile_key),
        feature_index: raw.feature_index,
    });
    HostReply::wire(&U32Reply { value: idx as u32 })
}

// 0x0900: Decoded resources (ResourceBuilder, LoadedResource, WeakResource)

pub(crate) fn resource_builder_set_layout(handle: &mut ExclusiveHandle, payload: &[u8]) -> Result<HostReply, Error> {
    let builder = borrow_resource_builder(handle)?;
    builder.set_layout(payload);
    Ok(HostReply::empty())
}

pub(crate) fn resource_builder_add_buffer(handle: &mut ExclusiveHandle, payload: &[u8]) -> Result<HostReply, Error> {
    let builder = borrow_resource_builder(handle)?;
    let idx = builder.add_buffer(payload);
    HostReply::wire(&U32Reply { value: idx as u32 })
}

pub(crate) fn resource_builder_add_encoded_image(
    handle: &mut ExclusiveHandle,
    req: &[u8],
    payload: &[u8],
) -> Result<HostReply, Error> {
    let builder = borrow_resource_builder(handle)?;
    let alpha: WireImageAlpha = decode_wire(req).map_err(abi_error)?;
    let premultiplied = matches!(alpha, WireImageAlpha::Premultiplied);
    let idx = builder.add_encoded_image(payload, premultiplied);
    HostReply::wire(&U32Reply { value: idx as u32 })
}

pub(crate) fn loaded_resource_buffer(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let U32Req { value: index } = decode_wire(req).map_err(abi_error)?;
    let res = GLOBAL_HANDLES
        .lock()
        .loaded_resources
        .get(owner, handle)
        .cloned()
        .ok_or_else(|| Error::invalid_argument(format!("unknown loaded_resource handle {handle}")))?;
    let Some(buf) = res.inner.buffers.get(index as usize) else {
        return HostReply::wire(&BoolReply { value: false });
    };
    HostReply::wire_with_payload(&BoolReply { value: true }, buf.bytes.clone())
}

pub(crate) fn loaded_resource_image(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let U32Req { value: index } = decode_wire(req).map_err(abi_error)?;
    let res = GLOBAL_HANDLES
        .lock()
        .loaded_resources
        .get(owner, handle)
        .cloned()
        .ok_or_else(|| Error::invalid_argument(format!("unknown loaded_resource handle {handle}")))?;
    let Some(img) = res.inner.images.get(index as usize) else {
        return HostReply::wire(&Option::<DecodedImageMeta>::None);
    };
    let meta = DecodedImageMeta {
        width: img.width,
        height: img.height,
        alpha: if img.premultiplied { WireImageAlpha::Premultiplied } else { WireImageAlpha::Straight },
    };
    HostReply::wire_with_payload(&Some(meta), img.pixels.clone())
}

pub(crate) fn loaded_resource_downgrade(owner: HandleOwner, handle: u64) -> Result<HostReply, Error> {
    let res = GLOBAL_HANDLES
        .lock()
        .loaded_resources
        .get(owner, handle)
        .cloned()
        .ok_or_else(|| Error::invalid_argument(format!("unknown loaded_resource handle {handle}")))?;
    let weak_handle = next_handle();
    GLOBAL_HANDLES.lock().weak_resources.insert(owner, weak_handle, Weak::clone(&res.resource));
    Ok(HostReply::reply(pod::encode_u64(weak_handle).to_vec()))
}

pub(crate) fn loaded_resource_release(owner: HandleOwner, handle: u64) -> HostReply {
    release_global_handle(owner, handle, |t| &mut t.loaded_resources)
}

pub(crate) fn weak_resource_is_alive(owner: HandleOwner, handle: u64) -> Result<HostReply, Error> {
    let alive = GLOBAL_HANDLES.lock().weak_resources.get(owner, handle).is_some_and(|weak| weak.strong_count() > 0);
    HostReply::wire(&BoolReply { value: alive })
}

pub(crate) fn weak_resource_release(owner: HandleOwner, handle: u64) -> HostReply {
    release_global_handle(owner, handle, |t| &mut t.weak_resources)
}
