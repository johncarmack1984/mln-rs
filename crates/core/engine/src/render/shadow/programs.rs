//! Shadow shader constants and engine programs.

use mln_gfx::shaders::program::{Program, ProgramBuffer, ProgramTexture, Projection, Stages, Variants};
use mln_gfx::shaders::source::Sources;

use super::ubo::{GroundShadowDrawableUBO, GroundShadowPropsUBO};
use super::{glsl, hlsl, msl, wgsl};
use crate::draw::POS;

/// Shader define enabling shadow map sampling in shadow-receiving programs.
pub const SHADOWS_DEFINE: &str = "SHADOWS";

/// The frame's hardware depth-compare shadow map, bound when [`SHADOWS_DEFINE`]
/// is active.
pub const SHADOW_MAP: ProgramTexture =
    ProgramTexture::depth_compare("shadow_map", Stages::Fragment).only_in(Variants::Defined(SHADOWS_DEFINE));

/// Engine pass that darkens flat Mercator and globe ground surfaces under cast
/// shadows in the translucent pass immediately below the lowest 3D volume layer.
pub(crate) static GROUND_SHADOW: Program = Program {
    name: "GroundShadowShader",
    buffers: &[
        ProgramBuffer::storage::<GroundShadowDrawableUBO>("drawableVector", Stages::Vertex),
        ProgramBuffer::uniform::<GroundShadowPropsUBO>("props", 0, Stages::Both),
    ],
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[ProgramTexture::depth_compare("shadow_map", Stages::Fragment)],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::GROUND_SHADOW)
        .msl(&msl::GROUND_SHADOW)
        .hlsl(&hlsl::GROUND_SHADOW)
        .glsl(&glsl::GROUND_SHADOW)
        .spirv(mln_gfx::include_spirv!("../../spirv/GroundShadowShader.br"))
        .glsl_es(&glsl::GROUND_SHADOW_ES),
};
