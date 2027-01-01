//! Rendered-feature query host calls (`HitCx` and `FrameQueryCx`, `0x0A00`).

use glam::Vec2;
use mln_engine::layer::{EvaluatedLayer, FrameQuery};
use mln_engine::plugin::host::{EngineHitCx, push_geojson_feature};
use mln_engine::tile::feature::Feature;
use mln_plugin::backend::HitCxBackend as _;
use mln_plugin::{PointI16, Vec2 as PluginVec2};
use mln_plugin_abi::wire::{
    BoolReply, FrameQueryCxInfoReply, GroundHeightF32Req, GroundVisibilityReq, HitCxInfoReply, HitEvalPropertyReq,
    HitPitchScaledSizeReq, HitPlaneGeometryReq, HitPoint3Req, HitTranslatedGeometryReq, HitValueKind,
    PropertyValueReply, U32Req, WireLatLng, WirePointI16, WirePropertyScope, WireScreenPoint,
};
use mln_plugin_abi::{decode_wire, pod};
use mln_style::geo::LatLng;
use mln_style::geometry::Point;

use crate::error::Error;
use crate::plugin_host::dispatch::ExclusiveHandle;
use crate::plugin_host::{
    BorrowedEntry, HostReply, abi_error, lookup_borrowed, plugin_alignment_from_wire, plugin_error, push_borrowed,
    unwrapped_tile_id, wire_color_from_plugin, wire_tile_id_from_plugin, wire_vec2_from_plugin,
};

// Wrapper types

pub(crate) struct HostFrameQueryCx<'a> {
    evaluated: &'a EvaluatedLayer,
    query: &'a FrameQuery<'a>,
    screen_geometry: Vec<WireScreenPoint>,
    hits: &'a mut Vec<Feature>,
}

impl<'a> HostFrameQueryCx<'a> {
    pub(crate) fn new(query: &'a FrameQuery<'a>, hits: &'a mut Vec<Feature>) -> Self {
        let screen_geometry = query.geometry().iter().map(|p| WireScreenPoint { x: p.x, y: p.y }).collect();
        Self { evaluated: query.values().evaluated.as_ref(), query, screen_geometry, hits }
    }
}

fn borrow_hit_cx<'a>(handle: u64) -> Result<&'a EngineHitCx<'a>, Error> {
    match lookup_borrowed(handle) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `LayerHit` call.
        Some(BorrowedEntry::HitCx(ptr)) => Ok(unsafe { &*ptr.cast::<EngineHitCx<'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid hit_cx handle {handle}"))),
    }
}

fn borrow_frame_query_cx<'a>(handle: &'a mut ExclusiveHandle) -> Result<&'a mut HostFrameQueryCx<'a>, Error> {
    match lookup_borrowed(handle.id()) {
        // SAFETY: borrowed handle is valid for the enclosing synchronous `LayerHitFrame` call.
        Some(BorrowedEntry::FrameQueryCx(ptr)) => Ok(unsafe { &mut *ptr.cast::<HostFrameQueryCx<'a>>() }),
        _ => Err(Error::invalid_argument(format!("invalid frame_query_cx handle {}", handle.id()))),
    }
}

fn encode_point_i16_slice(points: &[PointI16]) -> Vec<u8> {
    let pairs: Vec<[i16; 2]> = points.iter().map(|p| [p.x, p.y]).collect();
    pod::encode_i16_pairs(&pairs)
}

// HitCx host calls

pub(crate) fn hit_cx_info(handle: u64) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let info = cx.info();
    let evaluated_handle = push_borrowed(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(cx.evaluated_layer())))?;
    let view_handle = push_borrowed(BorrowedEntry::View(core::ptr::from_ref(cx.raw_view())))?;
    HostReply::wire(&HitCxInfoReply {
        evaluated_handle,
        view_handle,
        tile_id: wire_tile_id_from_plugin(info.tile_id),
        pixels_to_tile_units: info.pixels_to_tile_units,
        has_ground: info.has_ground,
        query_geometry: info.query_geometry.iter().map(|p| WirePointI16 { x: p.x, y: p.y }).collect(),
        screen_geometry: info.screen_geometry.iter().map(|p| WireScreenPoint { x: p.x, y: p.y }).collect(),
        feature_ring_count: info.feature_ring_count as u32,
    })
}

pub(crate) fn hit_cx_feature_ring(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let U32Req { value: ring_index } = decode_wire(req).map_err(abi_error)?;
    let Some(ring) = cx.feature_ring(ring_index as usize) else {
        return HostReply::wire(&BoolReply { value: false });
    };
    HostReply::wire_with_payload(&BoolReply { value: true }, encode_point_i16_slice(ring.as_ref()))
}

pub(crate) fn hit_cx_eval_property(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let HitEvalPropertyReq { scope, slot, kind } = decode_wire(req).map_err(abi_error)?;
    let reply = match (scope, kind) {
        (WirePropertyScope::Paint, HitValueKind::F32) => {
            PropertyValueReply::F32(cx.eval_paint_f32(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Paint, HitValueKind::Bool) => {
            PropertyValueReply::Bool(cx.eval_paint_bool(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Paint, HitValueKind::Color) => {
            PropertyValueReply::Color(wire_color_from_plugin(cx.eval_paint_color(slot).map_err(plugin_error)?))
        }
        (WirePropertyScope::Paint, HitValueKind::Vec2) => {
            PropertyValueReply::Vec2(wire_vec2_from_plugin(cx.eval_paint_vec2(slot).map_err(plugin_error)?))
        }
        (WirePropertyScope::Paint, HitValueKind::RotationDegrees) => {
            PropertyValueReply::F32(cx.eval_paint_rotation_degrees(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Paint, HitValueKind::Enum) => {
            PropertyValueReply::Enum(cx.eval_paint_enum(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Paint, HitValueKind::String) => {
            PropertyValueReply::String(cx.eval_paint_string(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Layout, HitValueKind::F32) => {
            PropertyValueReply::F32(cx.eval_layout_f32(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Layout, HitValueKind::Bool) => {
            PropertyValueReply::Bool(cx.eval_layout_bool(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Layout, HitValueKind::Color) => {
            PropertyValueReply::Color(wire_color_from_plugin(cx.eval_layout_color(slot).map_err(plugin_error)?))
        }
        (WirePropertyScope::Layout, HitValueKind::Vec2) => {
            PropertyValueReply::Vec2(wire_vec2_from_plugin(cx.eval_layout_vec2(slot).map_err(plugin_error)?))
        }
        (WirePropertyScope::Layout, HitValueKind::RotationDegrees) => {
            PropertyValueReply::F32(cx.eval_layout_rotation_degrees(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Layout, HitValueKind::Enum) => {
            PropertyValueReply::Enum(cx.eval_layout_enum(slot).map_err(plugin_error)?)
        }
        (WirePropertyScope::Layout, HitValueKind::String) => {
            PropertyValueReply::String(cx.eval_layout_string(slot).map_err(plugin_error)?)
        }
    };
    HostReply::wire(&reply)
}

pub(crate) fn hit_cx_ground_height(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let p: WirePointI16 = decode_wire(req).map_err(abi_error)?;
    HostReply::wire(&cx.ground_height(PointI16::new(p.x, p.y)))
}

pub(crate) fn hit_cx_translated_query_geometry(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let HitTranslatedGeometryReq { translate, anchor } = decode_wire(req).map_err(abi_error)?;
    let points = cx
        .translated_query_geometry(PluginVec2::new(translate.x, translate.y), plugin_alignment_from_wire(anchor))
        .map_err(plugin_error)?;
    Ok(HostReply::payload(encode_point_i16_slice(&points)))
}

pub(crate) fn hit_cx_plane_geometry(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let HitPlaneGeometryReq { elevation_m, translate, anchor } = decode_wire(req).map_err(abi_error)?;
    let points = cx
        .plane_geometry(elevation_m, PluginVec2::new(translate.x, translate.y), plugin_alignment_from_wire(anchor))
        .map_err(plugin_error)?;
    Ok(HostReply::payload(encode_point_i16_slice(&points)))
}

pub(crate) fn hit_cx_viewport_point(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let HitPoint3Req { x, y, elevation_m } = decode_wire(req).map_err(abi_error)?;
    HostReply::wire(&cx.viewport_point(x, y, elevation_m).map(wire_vec2_from_plugin))
}

pub(crate) fn hit_cx_map_aligned_scale_at(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let (x, y): (f64, f64) = decode_wire(req).map_err(abi_error)?;
    HostReply::wire(&cx.map_aligned_scale_at(x, y))
}

pub(crate) fn hit_cx_pitch_scaled_size(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let HitPitchScaledSizeReq { size, point, elevation_m, pitch_scale, pitch_alignment } =
        decode_wire(req).map_err(abi_error)?;
    HostReply::wire(&cx.pitch_scaled_size(
        size,
        PointI16::new(point.x, point.y),
        elevation_m,
        plugin_alignment_from_wire(pitch_scale),
        plugin_alignment_from_wire(pitch_alignment),
    ))
}

pub(crate) fn hit_cx_shows(handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_hit_cx(handle)?;
    let HitPoint3Req { x, y, elevation_m } = decode_wire(req).map_err(abi_error)?;
    HostReply::wire(&BoolReply { value: cx.shows(x, y, elevation_m) })
}

// FrameQueryCx host calls

pub(crate) fn frame_query_cx_info(handle: &mut ExclusiveHandle) -> Result<HostReply, Error> {
    let cx = borrow_frame_query_cx(handle)?;
    let evaluated_handle = push_borrowed(BorrowedEntry::EvaluatedLayer(core::ptr::from_ref(cx.evaluated)))?;
    let view_handle = push_borrowed(BorrowedEntry::View(core::ptr::from_ref(cx.query.view())))?;
    let has_ground = cx.query.ground(mln_engine::tile::UnwrappedTileID::new(0, 0, 0)).is_some();
    HostReply::wire(&FrameQueryCxInfoReply {
        evaluated_handle,
        view_handle,
        has_ground,
        geometry: cx.screen_geometry.clone(),
    })
}

pub(crate) fn frame_query_cx_ground_height(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_frame_query_cx(handle)?;
    let GroundHeightF32Req { tile_id, x, y } = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    let height = cx.query.ground(tile).map_or(0.0, |g| g.height(Vec2::new(x, y)));
    HostReply::wire(&height)
}

pub(crate) fn frame_query_cx_ground_visibility(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_frame_query_cx(handle)?;
    let GroundVisibilityReq { tile_id, x, y, elevation_m } = decode_wire(req).map_err(abi_error)?;
    let tile = unwrapped_tile_id(tile_id)?;
    let vis = cx.query.ground(tile).map_or(1.0, |g| g.visibility(cx.query.view(), Point::new(x, y), elevation_m));
    HostReply::wire(&vis)
}

pub(crate) fn frame_query_cx_push_feature_json(
    handle: &mut ExclusiveHandle,
    payload: &[u8],
) -> Result<HostReply, Error> {
    let cx = borrow_frame_query_cx(handle)?;
    let json =
        core::str::from_utf8(payload).map_err(|_| Error::invalid_argument("geojson_feature must be valid UTF-8"))?;
    push_geojson_feature(cx.hits, json).map_err(plugin_error)?;
    Ok(HostReply::empty())
}

pub(crate) fn frame_query_cx_push_point_feature(handle: &mut ExclusiveHandle, req: &[u8]) -> Result<HostReply, Error> {
    let cx = borrow_frame_query_cx(handle)?;
    let pos: WireLatLng = decode_wire(req).map_err(abi_error)?;
    let ll = LatLng::new(pos.latitude, pos.longitude).map_err(|e| Error::invalid_argument(e.to_string()))?;
    let point = geo_types::Point::new(ll.longitude(), ll.latitude());
    cx.hits.push(Feature { geometry: Some(point.into()), ..Feature::default() });
    Ok(HostReply::empty())
}
