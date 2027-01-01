//! Conversions, handle downcasts, and evaluated-layer adapters between `mln_plugin` and `mln_engine`.

use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use mln_gfx::color_mode::ColorMode as GfxColorMode;
use mln_gfx::cull_face_mode::CullFaceMode as GfxCullFaceMode;
use mln_gfx::draw_mode::DrawMode as GfxDrawMode;
use mln_gfx::gfx_types::DrawModeType;
use mln_gfx::gpu::TextureFormat as GfxTextureFormat;
use mln_gfx::projection_variant::ProjectionVariant as GfxProjectionVariant;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Program as GfxProgram;
use mln_gfx::texture2d::SamplerState as GfxSamplerState;
use mln_gfx::types::{
    CullFaceSideType, CullFaceWindingType, DepthMaskType, TextureChannelDataType, TextureFilterType, TextureWrapType,
};
use mln_plugin::backend::{
    EvaluatedLayerBackend, GroundHeightsHandle, HostBackend, IndexBufferHandle, MeshHandle, PaintAttributesHandle,
    TargetHandle, TextureHandle, VertexBufferHandle,
};
use mln_plugin::{
    Alignment, Color as PluginColor, ColorMode, CullFaceMode, CullFaceSide, CullFaceWinding, DepthMode, DrawMode,
    DrawOptions, DrawRange as PluginDrawRange, Error as PluginError, Evaluation as PluginEvaluation,
    FeatureId as PluginFeatureId, FeatureType as PluginFeatureType, GroundFrame as PluginGroundFrame,
    GroundHeights as PluginGroundHeights, IndexBuffer as PluginIndexBuffer, LatLng as PluginLatLng, LayerBlend,
    MapMode as PluginMapMode, Mesh as PluginMesh, OverlapMode, PaintAttributes as PluginPaintAttributes,
    PlacementParams, ProjectionUbo, ProjectionVariant, RenderPass, RenderPasses, Result as PluginResult, SamplerState,
    SubLayer as PluginSubLayer, Target as PluginTarget, Texture as PluginTexture, TextureChannelType, TextureFilter,
    TextureFormat, TextureSlot as PluginTextureSlot, TextureWrap, TileId, Vec2 as PluginVec2,
    VertexBinding as PluginVertexBinding, VertexBuffer as PluginVertexBuffer,
};
use mln_style::color::Color;
use mln_style::crs::GroundFrame;
use mln_style::feature::Identifier;
use mln_style::geo::{LatLng, WrapMode};
use mln_style::geometry::FeatureType;
use mln_style::layer::ErasedLayerStyle;
use mln_style::layer::dynamic::{DynamicDefault, DynamicEvaluated, DynamicMapValue};
use mln_style::tile_id::CanonicalTileID;
use mln_style::time::Instant;
use mln_style::types::{AlignmentType, CirclePitchScaleType, LayerBlendType, TranslateAnchorType};

use crate::draw::draws::SubLayer;
use crate::draw::ground::GroundHeights;
use crate::draw::{
    Depth, Draw, DrawRange, IndexBuffer, Mesh, Target, Texture, VertexAttribute, VertexBinding, VertexBuffer,
};
use crate::layer::binders::PaintAttributes;
use crate::layer::dynamic::DynamicEvaluatedLayer;
use crate::layer::render_layer::{DynamicPlacementParams, Evaluation};
use crate::map::MapMode;
use crate::placement::Overlap;
use crate::plugin::program::{EngineProgram, create_program, resolve_attribute_name, to_attribute_format};
use crate::render::events::Repaint;
use crate::render::pass::{Pass, Passes};
use crate::tile::{OverscaledTileID, UnwrappedTileID};

// Time conversion

pub(super) fn instant_to_ns(instant: Instant) -> i64 {
    mln_style::time::instant_to_ns(instant)
}

#[must_use]
pub fn from_identifier(id: Identifier) -> Option<PluginFeatureId> {
    match id {
        Identifier::Null => None,
        Identifier::Uint(u) => Some(PluginFeatureId::U64(u)),
        Identifier::Int(i) => Some(PluginFeatureId::I64(i)),
        Identifier::Double(d) => {
            const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;
            if d.is_finite() && d.fract() == 0.0 && (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(&d) {
                if d >= 0.0 { Some(PluginFeatureId::U64(d as u64)) } else { Some(PluginFeatureId::I64(d as i64)) }
            } else {
                Some(PluginFeatureId::String(mln_wire::json::DisplayF64(d).to_string()))
            }
        }
        Identifier::String(s) => Some(PluginFeatureId::String(s)),
    }
}

// Value conversions

pub(super) fn to_color(c: PluginColor) -> Color {
    if c.is_none() { Color::NONE } else { Color::rgba(c.r, c.g, c.b, c.a.clamp(0.0, 1.0)) }
}

pub(super) fn from_color(c: Color) -> PluginColor {
    if c == Color::NONE {
        PluginColor::NONE
    } else {
        let [r, g, b, a] = c.straight_rgba();
        PluginColor::rgba(r, g, b, a)
    }
}

pub(super) fn to_lat_lng(ll: PluginLatLng) -> PluginResult<LatLng> {
    if !ll.latitude.is_finite() || !ll.longitude.is_finite() {
        return Err(PluginError::invalid_argument("latitude and longitude must be finite"));
    }
    Ok(LatLng::saturating(ll.latitude, ll.longitude, WrapMode::Unwrapped))
}

pub(super) fn from_lat_lng(ll: LatLng) -> PluginLatLng {
    PluginLatLng::new(ll.latitude(), ll.longitude())
}

pub(super) fn to_ground_frame(frame: GroundFrame) -> Option<PluginGroundFrame> {
    let [ex, ey] = [frame.east[0] as f32, frame.east[1] as f32];
    let [nx, ny] = [frame.north[0] as f32, frame.north[1] as f32];
    (ex.is_finite() && ey.is_finite() && nx.is_finite() && ny.is_finite())
        .then_some(PluginGroundFrame { east: PluginVec2::new(ex, ey), north: PluginVec2::new(nx, ny) })
}

pub(super) fn from_overscaled_tile_id(id: OverscaledTileID) -> TileId {
    TileId {
        overscaled_z: u32::from(id.overscaled_z),
        wrap: i32::from(id.wrap),
        canonical_z: u32::from(id.canonical.z),
        canonical_x: id.canonical.x,
        canonical_y: id.canonical.y,
    }
}

pub(super) fn from_unwrapped_tile_id(id: UnwrappedTileID) -> TileId {
    TileId {
        overscaled_z: u32::from(id.canonical.z),
        wrap: i32::from(id.wrap),
        canonical_z: u32::from(id.canonical.z),
        canonical_x: id.canonical.x,
        canonical_y: id.canonical.y,
    }
}

pub(super) fn overscaled_tile_id(id: TileId) -> PluginResult<OverscaledTileID> {
    let oz = u8::try_from(id.overscaled_z).map_err(|_| PluginError::invalid_argument("overscaled_z out of range"))?;
    let wrap = i16::try_from(id.wrap).map_err(|_| PluginError::invalid_argument("tile wrap out of range"))?;
    let cz = u8::try_from(id.canonical_z).map_err(|_| PluginError::invalid_argument("canonical_z out of range"))?;
    let canonical = CanonicalTileID::try_new(cz, id.canonical_x, id.canonical_y)
        .map_err(|error| PluginError::invalid_argument(error.into_message()))?;
    OverscaledTileID::try_new(oz, wrap, canonical).map_err(|error| PluginError::invalid_argument(error.into_message()))
}

pub(super) fn unwrapped_tile_id(id: TileId) -> PluginResult<UnwrappedTileID> {
    let wrap = i16::try_from(id.wrap).map_err(|_| PluginError::invalid_argument("tile wrap out of range"))?;
    let cz = u8::try_from(id.canonical_z).map_err(|_| PluginError::invalid_argument("canonical_z out of range"))?;
    let canonical = CanonicalTileID::try_new(cz, id.canonical_x, id.canonical_y)
        .map_err(|error| PluginError::invalid_argument(error.into_message()))?;
    Ok(UnwrappedTileID::with_wrap(wrap, canonical))
}

pub(super) fn from_projection_variant(v: GfxProjectionVariant) -> ProjectionVariant {
    match v {
        GfxProjectionVariant::Mercator => ProjectionVariant::Mercator,
        GfxProjectionVariant::Globe => ProjectionVariant::Globe,
        GfxProjectionVariant::Terrain => ProjectionVariant::MercatorStanding,
        GfxProjectionVariant::GlobeTerrain => ProjectionVariant::GlobeStanding,
    }
}

pub(super) fn to_projection_variant(v: ProjectionVariant) -> GfxProjectionVariant {
    match v {
        ProjectionVariant::Mercator => GfxProjectionVariant::Mercator,
        ProjectionVariant::Globe => GfxProjectionVariant::Globe,
        ProjectionVariant::MercatorStanding => GfxProjectionVariant::Terrain,
        ProjectionVariant::GlobeStanding => GfxProjectionVariant::GlobeTerrain,
    }
}

pub(super) fn from_projection_ubo(u: ProjectionUBO) -> ProjectionUbo {
    ProjectionUbo {
        matrix: u.matrix,
        fallback_matrix: u.fallback_matrix,
        tile_mercator_coords: u.tile_mercator_coords,
        clipping_plane: u.clipping_plane,
        projection_transition: u.projection_transition,
        depth_offset: u.depth_offset,
        translate: u.translate,
        anchor: u.anchor,
        anchor_angles: u.anchor_angles,
    }
}

pub(super) fn to_projection_ubo(u: &ProjectionUbo) -> ProjectionUBO {
    ProjectionUBO {
        matrix: u.matrix,
        fallback_matrix: u.fallback_matrix,
        tile_mercator_coords: u.tile_mercator_coords,
        clipping_plane: u.clipping_plane,
        projection_transition: u.projection_transition,
        depth_offset: u.depth_offset,
        translate: u.translate,
        anchor: u.anchor,
        anchor_angles: u.anchor_angles,
    }
}

pub(super) fn to_translate_anchor(a: Alignment) -> TranslateAnchorType {
    match a {
        Alignment::Map => TranslateAnchorType::Map,
        Alignment::Viewport => TranslateAnchorType::Viewport,
    }
}

pub(super) fn to_alignment_type(a: Alignment) -> AlignmentType {
    match a {
        Alignment::Map => AlignmentType::Map,
        Alignment::Viewport => AlignmentType::Viewport,
    }
}

pub(super) fn to_pitch_scale_type(a: Alignment) -> CirclePitchScaleType {
    match a {
        Alignment::Map => CirclePitchScaleType::Map,
        Alignment::Viewport => CirclePitchScaleType::Viewport,
    }
}

#[must_use]
pub fn from_feature_type(t: FeatureType) -> PluginFeatureType {
    match t {
        FeatureType::Unknown => PluginFeatureType::Unknown,
        FeatureType::Point => PluginFeatureType::Point,
        FeatureType::LineString => PluginFeatureType::LineString,
        FeatureType::Polygon => PluginFeatureType::Polygon,
    }
}

pub(super) fn from_map_mode(m: MapMode) -> PluginMapMode {
    match m {
        MapMode::Continuous => PluginMapMode::Continuous,
        MapMode::Static => PluginMapMode::Static,
        MapMode::Tile => PluginMapMode::Tile,
    }
}

pub(super) fn from_passes(passes: Passes) -> RenderPasses {
    let mut out = RenderPasses::NONE;
    if passes.contains(Pass::Opaque) {
        out |= RenderPasses::OPAQUE;
    }
    if passes.contains(Pass::Translucent) {
        out |= RenderPasses::TRANSLUCENT;
    }
    out
}

pub(super) fn to_pass(pass: RenderPass) -> Pass {
    match pass {
        RenderPass::Opaque => Pass::Opaque,
        RenderPass::Translucent => Pass::Translucent,
    }
}

pub(super) fn to_color_mode(m: ColorMode) -> GfxColorMode {
    match m {
        ColorMode::AlphaBlended => GfxColorMode::alpha_blended(),
        ColorMode::DestinationOver => GfxColorMode::destination_over(),
        ColorMode::Unblended => GfxColorMode::unblended(),
        ColorMode::Additive => GfxColorMode::additive(),
        ColorMode::Disabled => GfxColorMode::disabled(),
    }
}

pub(super) fn to_cull_face_mode(m: CullFaceMode) -> GfxCullFaceMode {
    let side = match m.side {
        CullFaceSide::Back => CullFaceSideType::Back,
        CullFaceSide::Front => CullFaceSideType::Front,
        CullFaceSide::FrontAndBack => CullFaceSideType::FrontAndBack,
    };
    let winding = match m.winding {
        CullFaceWinding::Ccw => CullFaceWindingType::CounterClockwise,
        CullFaceWinding::Cw => CullFaceWindingType::Clockwise,
    };
    GfxCullFaceMode { enabled: m.enabled, side, winding }
}

pub(super) fn to_draw_mode(m: DrawMode) -> GfxDrawMode {
    match m {
        DrawMode::Triangles => GfxDrawMode::Triangles(),
        DrawMode::TriangleStrip => GfxDrawMode::TriangleStrip(),
        DrawMode::TriangleFan => GfxDrawMode { kind: DrawModeType::TriangleFan, size: 0.0 },
        DrawMode::Lines(w) => GfxDrawMode::Lines(if w > 0.0 { w } else { 1.0 }),
        DrawMode::LineLoop(w) => GfxDrawMode { kind: DrawModeType::LineLoop, size: if w > 0.0 { w } else { 1.0 } },
        DrawMode::LineStrip(w) => GfxDrawMode { kind: DrawModeType::LineStrip, size: if w > 0.0 { w } else { 1.0 } },
        DrawMode::Points(s) => GfxDrawMode { kind: DrawModeType::Points, size: if s > 0.0 { s } else { 1.0 } },
    }
}

pub(super) fn to_draw_options(o: DrawOptions) -> Draw {
    let depth = match o.depth {
        DepthMode::Layer { sub_layer, write } => {
            let sub_layer = match sub_layer {
                PluginSubLayer::L0 => SubLayer::L0,
                PluginSubLayer::L1 => SubLayer::L1,
                PluginSubLayer::L2 => SubLayer::L2,
            };
            Depth::Layer { sub_layer, mask: if write { DepthMaskType::ReadWrite } else { DepthMaskType::ReadOnly } }
        }
        DepthMode::Off => Depth::Off,
        DepthMode::Volume { write } => {
            Depth::Volume { mask: if write { DepthMaskType::ReadWrite } else { DepthMaskType::ReadOnly } }
        }
    };
    Draw { order: o.order, opaque: o.opaque, depth, clip: o.clip }
}

pub(super) fn to_layer_blend(b: LayerBlend) -> LayerBlendType {
    match b {
        LayerBlend::Normal => LayerBlendType::Normal,
        LayerBlend::Multiply => LayerBlendType::Multiply,
        LayerBlend::Screen => LayerBlendType::Screen,
        LayerBlend::Overlay => LayerBlendType::Overlay,
        LayerBlend::Darken => LayerBlendType::Darken,
        LayerBlend::Lighten => LayerBlendType::Lighten,
        LayerBlend::ColorDodge => LayerBlendType::ColorDodge,
        LayerBlend::ColorBurn => LayerBlendType::ColorBurn,
        LayerBlend::HardLight => LayerBlendType::HardLight,
        LayerBlend::SoftLight => LayerBlendType::SoftLight,
        LayerBlend::Difference => LayerBlendType::Difference,
        LayerBlend::Exclusion => LayerBlendType::Exclusion,
        LayerBlend::Hue => LayerBlendType::Hue,
        LayerBlend::Saturation => LayerBlendType::Saturation,
        LayerBlend::Color => LayerBlendType::Color,
        LayerBlend::Luminosity => LayerBlendType::Luminosity,
        LayerBlend::PlusLighter => LayerBlendType::PlusLighter,
    }
}

pub(super) fn to_texture_format(f: TextureFormat) -> GfxTextureFormat {
    match f {
        TextureFormat::Rgba8Unorm => GfxTextureFormat::Rgba8Unorm,
        TextureFormat::R8Unorm => GfxTextureFormat::R8Unorm,
        TextureFormat::R16Float => GfxTextureFormat::R16Float,
        TextureFormat::R32Float => GfxTextureFormat::R32Float,
        TextureFormat::Rgba16Float => GfxTextureFormat::Rgba16Float,
        TextureFormat::Rgba32Float => GfxTextureFormat::Rgba32Float,
    }
}

pub(super) fn from_channel_type(c: TextureChannelDataType) -> TextureChannelType {
    match c {
        TextureChannelDataType::UnsignedByte => TextureChannelType::UnsignedByte,
        TextureChannelDataType::HalfFloat => TextureChannelType::HalfFloat,
        TextureChannelDataType::Float => TextureChannelType::Float,
    }
}

pub(super) fn to_channel_type(c: TextureChannelType) -> TextureChannelDataType {
    match c {
        TextureChannelType::UnsignedByte => TextureChannelDataType::UnsignedByte,
        TextureChannelType::HalfFloat => TextureChannelDataType::HalfFloat,
        TextureChannelType::Float => TextureChannelDataType::Float,
    }
}

pub(super) fn to_texture_slot(slot: PluginTextureSlot) -> PluginResult<TextureSlot> {
    TextureSlot::try_from(slot.get()).map_err(|error| PluginError::invalid_argument(error.to_string()))
}

pub(super) fn to_sampler(s: SamplerState) -> GfxSamplerState {
    GfxSamplerState {
        filter: match s.filter {
            TextureFilter::Nearest => TextureFilterType::Nearest,
            TextureFilter::Linear => TextureFilterType::Linear,
        },
        wrap_u: match s.wrap_u {
            TextureWrap::Clamp => TextureWrapType::Clamp,
            TextureWrap::Repeat => TextureWrapType::Repeat,
        },
        wrap_v: match s.wrap_v {
            TextureWrap::Clamp => TextureWrapType::Clamp,
            TextureWrap::Repeat => TextureWrapType::Repeat,
        },
        max_anisotropy: s.max_anisotropy.max(1),
        mipmapped: s.mipmapped,
        compare: None,
    }
}

pub(super) fn to_placement_params(p: PlacementParams) -> DynamicPlacementParams {
    DynamicPlacementParams {
        overlap: match p.overlap {
            OverlapMode::Never => Overlap::Never,
            OverlapMode::Always => Overlap::Always,
            OverlapMode::Cooperative => Overlap::Cooperative,
        },
        ignore_placement: p.ignore_placement,
        pitch_with_map: p.pitch_with_map,
        rotate_with_map: p.rotate_with_map,
        translate_px: [p.translate_px.x, p.translate_px.y],
        translate_anchor: to_translate_anchor(p.translate_anchor),
        box_scale: p.box_scale,
    }
}

pub(super) fn to_evaluation(ev: PluginEvaluation, time_point: Option<Instant>) -> Evaluation {
    let opaque = ev.passes.contains(RenderPasses::OPAQUE);
    let draws = opaque || ev.passes.contains(RenderPasses::TRANSLUCENT);
    let solid = ev.solid_color.map(to_color);
    let repaint_at = ev.repaint_after_ns.and_then(|ns| {
        let t = time_point?;
        t.checked_add(Duration::from_nanos(ns))
    });
    Evaluation {
        draws,
        opaque,
        solid,
        drapes_by_bearing: ev.drapes_by_bearing,
        drapes_by_zoom: ev.drapes_by_zoom,
        draws_on_ground: false,
        repaint: Repaint::from_plugin(ev.needs_repaint, repaint_at),
        reads_collision_shapes: ev.reads_collision_shapes,
        blend: to_layer_blend(ev.blend),
        casts_shadow: ev.casts_shadow,
        placement: ev.placement.map(to_placement_params),
        ..Evaluation::NONE
    }
}

pub(super) fn to_draw_range(r: PluginDrawRange) -> DrawRange {
    DrawRange {
        first_index: r.first_index,
        index_count: r.index_count,
        base_vertex: r.base_vertex,
        first_instance: r.first_instance,
        instance_count: r.instance_count,
    }
}

pub(super) fn from_draw_range(r: DrawRange) -> PluginDrawRange {
    PluginDrawRange {
        first_index: r.first_index,
        index_count: r.index_count,
        base_vertex: r.base_vertex,
        first_instance: r.first_instance,
        instance_count: r.instance_count,
    }
}

pub(super) fn convert_vertex_binding(
    program: &'static GfxProgram,
    binding: &PluginVertexBinding<'_>,
) -> PluginResult<VertexBinding> {
    let buf = downcast_vertex_buffer(binding.buffer)?;
    if binding.stride == 0 {
        return Err(PluginError::invalid_argument("vertex_binding.stride must not be zero"));
    }
    let mut attrs = Vec::with_capacity(binding.attributes.len());
    for attr in binding.attributes {
        let static_name = resolve_attribute_name(program, attr.name)?;
        attrs.push(VertexAttribute {
            name: static_name,
            format: to_attribute_format(attr.format),
            offset: attr.offset,
        });
    }
    Ok(VertexBinding::new(buf, binding.stride, attrs).starting_at(binding.first_vertex))
}

// Host & owned GPU resource handles

pub(super) struct EngineHost;

impl HostBackend for EngineHost {
    fn create_program(&self, desc: &mln_plugin::ProgramDesc<'_>) -> PluginResult<mln_plugin::Program> {
        create_program(desc)
    }
}

#[derive(Debug)]
pub(super) struct EngineVertexBuffer {
    pub(super) inner: VertexBuffer,
}

impl VertexBufferHandle for EngineVertexBuffer {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
pub(super) struct EngineIndexBuffer {
    pub(super) inner: IndexBuffer,
}

impl IndexBufferHandle for EngineIndexBuffer {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
pub(super) struct EngineTexture {
    pub(super) inner: Texture,
}

impl TextureHandle for EngineTexture {
    fn id(&self) -> u64 {
        self.inner.id()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
pub(super) struct EngineTarget {
    pub(super) inner: Target,
}

impl TargetHandle for EngineTarget {
    fn texture(&self) -> Option<PluginTexture> {
        Some(PluginTexture::from_handle(Box::new(EngineTexture { inner: self.inner.texture().clone() })))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
pub(super) struct EnginePaintAttributes {
    pub(super) inner: PaintAttributes,
}

impl PaintAttributesHandle for EnginePaintAttributes {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(super) struct EngineMesh {
    pub(super) inner: Mesh,
}

impl std::fmt::Debug for EngineMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineMesh").field("seq", &self.inner.seq()).finish_non_exhaustive()
    }
}

impl MeshHandle for EngineMesh {
    fn seq(&self) -> i64 {
        self.inner.seq()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(super) struct EngineGroundHeights {
    pub(super) inner: GroundHeights,
}

impl std::fmt::Debug for EngineGroundHeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineGroundHeights").finish_non_exhaustive()
    }
}

impl GroundHeightsHandle for EngineGroundHeights {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// Downcast helpers

pub(super) fn downcast_program(p: &mln_plugin::Program) -> PluginResult<&'static GfxProgram> {
    p.handle()
        .as_any()
        .downcast_ref::<EngineProgram>()
        .map(EngineProgram::inner)
        .ok_or_else(|| PluginError::invalid_argument("program was not created by the mln_engine host"))
}

pub(super) fn downcast_vertex_buffer(vb: &PluginVertexBuffer) -> PluginResult<&VertexBuffer> {
    vb.handle()
        .as_any()
        .downcast_ref::<EngineVertexBuffer>()
        .map(|b| &b.inner)
        .ok_or_else(|| PluginError::invalid_argument("vertex buffer was not created by the mln_engine host"))
}

pub(super) fn downcast_index_buffer(ib: &PluginIndexBuffer) -> PluginResult<&IndexBuffer> {
    ib.handle()
        .as_any()
        .downcast_ref::<EngineIndexBuffer>()
        .map(|b| &b.inner)
        .ok_or_else(|| PluginError::invalid_argument("index buffer was not created by the mln_engine host"))
}

pub(super) fn downcast_texture(tex: &PluginTexture) -> PluginResult<&Texture> {
    tex.handle()
        .as_any()
        .downcast_ref::<EngineTexture>()
        .map(|t| &t.inner)
        .ok_or_else(|| PluginError::invalid_argument("texture was not created by the mln_engine host"))
}

pub(super) fn downcast_target(target: &PluginTarget) -> PluginResult<&Target> {
    target
        .handle()
        .as_any()
        .downcast_ref::<EngineTarget>()
        .map(|t| &t.inner)
        .ok_or_else(|| PluginError::invalid_argument("target was not created by the mln_engine host"))
}

pub(super) fn downcast_paint_attributes(paint: &PluginPaintAttributes) -> PluginResult<&PaintAttributes> {
    paint
        .handle()
        .as_any()
        .downcast_ref::<EnginePaintAttributes>()
        .map(|p| &p.inner)
        .ok_or_else(|| PluginError::invalid_argument("paint attributes were not created by the mln_engine host"))
}

pub(super) fn downcast_mesh(mesh: &PluginMesh) -> PluginResult<&Mesh> {
    mesh.handle()
        .as_any()
        .downcast_ref::<EngineMesh>()
        .map(|m| &m.inner)
        .ok_or_else(|| PluginError::invalid_argument("mesh was not created by the mln_engine host"))
}

pub(super) fn downcast_ground_heights_mut(heights: &mut PluginGroundHeights) -> PluginResult<&mut GroundHeights> {
    heights
        .handle_mut()
        .as_any_mut()
        .downcast_mut::<EngineGroundHeights>()
        .map(|h| &mut h.inner)
        .ok_or_else(|| PluginError::invalid_argument("ground heights were not created by the mln_engine host"))
}

/// Validates that `bytes` has length `vertex_count * stride` with a non-zero stride.
pub fn validate_vertex_bytes(bytes: &[u8], vertex_count: usize, stride: u32) -> PluginResult<()> {
    if stride == 0 {
        return Err(PluginError::invalid_argument("stride must not be zero"));
    }
    let expected = vertex_count
        .checked_mul(stride as usize)
        .ok_or_else(|| PluginError::invalid_argument("vertex_count * stride overflow"))?;
    if bytes.len() != expected {
        return Err(PluginError::invalid_argument(format!(
            "vertex bytes length {} does not match vertex_count ({vertex_count}) * stride ({stride})",
            bytes.len()
        )));
    }
    Ok(())
}

// EvaluatedLayer backends

#[must_use]
pub fn eval_paint_is_constant(layer: &DynamicEvaluatedLayer, slot: u32) -> bool {
    layer.paint.get(slot as usize).is_some_and(DynamicEvaluated::is_constant)
}

pub fn eval_paint_f32(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<f32> {
    layer
        .paint
        .get(slot as usize)
        .and_then(DynamicEvaluated::uniform_float)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a float property")))
}

pub fn eval_paint_f32_constant_or(layer: &DynamicEvaluatedLayer, slot: u32, fallback: f32) -> PluginResult<f32> {
    let prop = layer
        .paint
        .get(slot as usize)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} out of range")))?;
    if prop.as_float().is_none() {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a float property")));
    }
    Ok(prop.constant_or_float(fallback))
}

pub fn eval_paint_bool(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<bool> {
    layer
        .paint
        .get(slot as usize)
        .and_then(DynamicEvaluated::uniform_bool)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a bool property")))
}

pub fn eval_paint_color(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<PluginColor> {
    layer
        .paint
        .get(slot as usize)
        .and_then(DynamicEvaluated::uniform_color)
        .map(from_color)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a color property")))
}

pub fn eval_paint_color_constant_or(
    layer: &DynamicEvaluatedLayer,
    slot: u32,
    fallback: PluginColor,
) -> PluginResult<PluginColor> {
    let prop = layer
        .paint
        .get(slot as usize)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} out of range")))?;
    if prop.as_color().is_none() {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a color property")));
    }
    Ok(from_color(prop.constant_or_color(to_color(fallback))))
}

pub fn eval_paint_vec2(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<PluginVec2> {
    let [x, y] = layer
        .paint
        .get(slot as usize)
        .and_then(DynamicEvaluated::uniform_vec2)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a vec2 property")))?;
    Ok(PluginVec2::new(x, y))
}

pub fn eval_paint_lat_lng(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<PluginLatLng> {
    layer
        .paint
        .get(slot as usize)
        .and_then(DynamicEvaluated::uniform_lat_lng)
        .map(from_lat_lng)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a lat_lng property")))
}

pub fn eval_paint_rotation_degrees(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<f32> {
    layer
        .paint
        .get(slot as usize)
        .and_then(DynamicEvaluated::uniform_rotation)
        .map(|r| r.angle() as f32)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a rotation property")))
}

pub fn eval_paint_str(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<&str> {
    layer
        .paint
        .get(slot as usize)
        .and_then(|v| v.uniform_str())
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a string/enum property")))
}

pub fn eval_paint_enum(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<u32> {
    let idx = slot as usize;
    let desc = layer
        .style
        .dynamic_type()
        .paint_property(idx)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} out of range")))?;
    let DynamicDefault::Enum { variants, default } = &desc.default else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not an enum property")));
    };
    layer
        .paint
        .get(idx)
        .and_then(|v| v.enum_index(variants, *default))
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not an enum property")))
}

fn paint_map_at(
    layer: &DynamicEvaluatedLayer,
    slot: u32,
) -> PluginResult<&DynamicMapValue<mln_style::property::stage::PossiblyEvaluated>> {
    layer
        .paint
        .get(slot as usize)
        .and_then(DynamicEvaluated::as_map)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} is not a map property")))
}

pub fn eval_paint_map_keys(layer: &DynamicEvaluatedLayer, slot: u32) -> PluginResult<Vec<String>> {
    Ok(paint_map_at(layer, slot)?.keys())
}

#[must_use]
pub fn eval_paint_map_is_constant(layer: &DynamicEvaluatedLayer, slot: u32, key: &str) -> bool {
    layer.paint.get(slot as usize).is_none_or(|v| v.map_is_constant(key))
}

pub fn eval_paint_map_f32(layer: &DynamicEvaluatedLayer, slot: u32, key: &str) -> PluginResult<Option<f32>> {
    let DynamicMapValue::Float(m) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a float map property")));
    };
    Ok(m.constant(key))
}

pub fn eval_paint_map_bool(layer: &DynamicEvaluatedLayer, slot: u32, key: &str) -> PluginResult<Option<bool>> {
    let DynamicMapValue::Bool(m) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a bool map property")));
    };
    Ok(m.constant(key))
}

pub fn eval_paint_map_color(layer: &DynamicEvaluatedLayer, slot: u32, key: &str) -> PluginResult<Option<PluginColor>> {
    let DynamicMapValue::Color(m) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a color map property")));
    };
    Ok(m.constant(key).filter(|c| *c != Color::NONE).map(from_color))
}

pub fn eval_paint_map_vec2(layer: &DynamicEvaluatedLayer, slot: u32, key: &str) -> PluginResult<Option<PluginVec2>> {
    let DynamicMapValue::Vec2(m) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a vec2 map property")));
    };
    Ok(m.constant(key).map(|[x, y]| PluginVec2::new(x, y)))
}

pub fn eval_paint_map_lat_lng(
    layer: &DynamicEvaluatedLayer,
    slot: u32,
    key: &str,
) -> PluginResult<Option<PluginLatLng>> {
    let DynamicMapValue::LatLng(m) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a lat_lng map property")));
    };
    Ok(m.constant(key).map(from_lat_lng))
}

pub fn eval_paint_map_rotation_degrees(
    layer: &DynamicEvaluatedLayer,
    slot: u32,
    key: &str,
) -> PluginResult<Option<f32>> {
    let DynamicMapValue::Rotation(m) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a rotation map property")));
    };
    Ok(m.constant(key).map(|r| r.angle() as f32))
}

pub fn eval_paint_map_string(layer: &DynamicEvaluatedLayer, slot: u32, key: &str) -> PluginResult<Option<String>> {
    let (DynamicMapValue::String(m) | DynamicMapValue::Enum(m)) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not a string/enum map property")));
    };
    Ok(m.constant(key))
}

pub fn eval_paint_map_enum(layer: &DynamicEvaluatedLayer, slot: u32, key: &str) -> PluginResult<Option<u32>> {
    let idx = slot as usize;
    let desc = layer
        .style
        .dynamic_type()
        .paint_property(idx)
        .ok_or_else(|| PluginError::invalid_argument(format!("paint slot {slot} out of range")))?;
    let DynamicDefault::Map(inner) = &desc.default else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not an enum map property")));
    };
    let DynamicDefault::Enum { variants, default } = inner.as_ref() else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not an enum map property")));
    };
    let DynamicMapValue::Enum(m) = paint_map_at(layer, slot)? else {
        return Err(PluginError::invalid_argument(format!("paint slot {slot} is not an enum map property")));
    };
    Ok(m.constant(key).map(|s| variants.iter().position(|v| v.as_ref() == s).map_or(*default, |i| i as u32)))
}

/// Wrapper backing both owned (`Arc<DynamicEvaluatedLayer>`, supporting
/// `as_any` for `Tile::paint_attributes`) and borrowed (`&DynamicEvaluatedLayer`)
/// evaluated layers through a single [`EvaluatedLayerBackend`] implementation.
pub(super) struct EngineEvaluatedLayer<T> {
    pub(super) inner: T,
}

pub(super) type EngineArcEvaluatedLayer = EngineEvaluatedLayer<Arc<DynamicEvaluatedLayer>>;
pub(super) type EngineRefEvaluatedLayer<'a> = EngineEvaluatedLayer<&'a DynamicEvaluatedLayer>;

pub(super) trait EvaluatedLayerHolder {
    fn layer(&self) -> &DynamicEvaluatedLayer;
    fn as_any_holder(_wrapper: &EngineEvaluatedLayer<Self>) -> Option<&dyn Any>
    where
        Self: Sized,
    {
        None
    }
}

impl EvaluatedLayerHolder for Arc<DynamicEvaluatedLayer> {
    fn layer(&self) -> &DynamicEvaluatedLayer {
        self
    }
    fn as_any_holder(wrapper: &EngineEvaluatedLayer<Self>) -> Option<&dyn Any> {
        Some(wrapper)
    }
}

impl EvaluatedLayerHolder for &DynamicEvaluatedLayer {
    fn layer(&self) -> &DynamicEvaluatedLayer {
        self
    }
}

impl<T: EvaluatedLayerHolder> EvaluatedLayerBackend for EngineEvaluatedLayer<T> {
    fn id(&self) -> &str {
        &self.inner.layer().style.id
    }
    fn paint_is_constant(&self, slot: u32) -> bool {
        eval_paint_is_constant(self.inner.layer(), slot)
    }
    fn paint_f32(&self, slot: u32) -> PluginResult<f32> {
        eval_paint_f32(self.inner.layer(), slot)
    }
    fn paint_f32_constant_or(&self, slot: u32, fallback: f32) -> PluginResult<f32> {
        eval_paint_f32_constant_or(self.inner.layer(), slot, fallback)
    }
    fn paint_bool(&self, slot: u32) -> PluginResult<bool> {
        eval_paint_bool(self.inner.layer(), slot)
    }
    fn paint_color(&self, slot: u32) -> PluginResult<PluginColor> {
        eval_paint_color(self.inner.layer(), slot)
    }
    fn paint_color_constant_or(&self, slot: u32, fallback: PluginColor) -> PluginResult<PluginColor> {
        eval_paint_color_constant_or(self.inner.layer(), slot, fallback)
    }
    fn paint_vec2(&self, slot: u32) -> PluginResult<PluginVec2> {
        eval_paint_vec2(self.inner.layer(), slot)
    }
    fn paint_lat_lng(&self, slot: u32) -> PluginResult<PluginLatLng> {
        eval_paint_lat_lng(self.inner.layer(), slot)
    }
    fn paint_rotation_degrees(&self, slot: u32) -> PluginResult<f32> {
        eval_paint_rotation_degrees(self.inner.layer(), slot)
    }
    fn paint_str(&self, slot: u32) -> PluginResult<&str> {
        eval_paint_str(self.inner.layer(), slot)
    }
    fn paint_enum(&self, slot: u32) -> PluginResult<u32> {
        eval_paint_enum(self.inner.layer(), slot)
    }
    fn paint_map_keys(&self, slot: u32) -> PluginResult<Vec<String>> {
        eval_paint_map_keys(self.inner.layer(), slot)
    }
    fn paint_map_is_constant(&self, slot: u32, key: &str) -> bool {
        eval_paint_map_is_constant(self.inner.layer(), slot, key)
    }
    fn paint_map_f32(&self, slot: u32, key: &str) -> PluginResult<Option<f32>> {
        eval_paint_map_f32(self.inner.layer(), slot, key)
    }
    fn paint_map_bool(&self, slot: u32, key: &str) -> PluginResult<Option<bool>> {
        eval_paint_map_bool(self.inner.layer(), slot, key)
    }
    fn paint_map_color(&self, slot: u32, key: &str) -> PluginResult<Option<PluginColor>> {
        eval_paint_map_color(self.inner.layer(), slot, key)
    }
    fn paint_map_vec2(&self, slot: u32, key: &str) -> PluginResult<Option<PluginVec2>> {
        eval_paint_map_vec2(self.inner.layer(), slot, key)
    }
    fn paint_map_lat_lng(&self, slot: u32, key: &str) -> PluginResult<Option<PluginLatLng>> {
        eval_paint_map_lat_lng(self.inner.layer(), slot, key)
    }
    fn paint_map_rotation_degrees(&self, slot: u32, key: &str) -> PluginResult<Option<f32>> {
        eval_paint_map_rotation_degrees(self.inner.layer(), slot, key)
    }
    fn paint_map_string(&self, slot: u32, key: &str) -> PluginResult<Option<String>> {
        eval_paint_map_string(self.inner.layer(), slot, key)
    }
    fn paint_map_enum(&self, slot: u32, key: &str) -> PluginResult<Option<u32>> {
        eval_paint_map_enum(self.inner.layer(), slot, key)
    }
    fn member_any(&self, name: &str) -> Option<&(dyn Any + Send + Sync)> {
        self.inner.layer().style.base().members().parsed(name)
    }
    fn as_any(&self) -> Option<&dyn Any> {
        T::as_any_holder(self)
    }
}
