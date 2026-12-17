//! The programs that only the conformance cases draw with.

use mln_engine::shaders::terrain::programs::{GROUND_DEM, TERRAIN_SURFACE};
use mln_gfx::gfx_types::AttributeDataType::{Float4, Short4};
use mln_gfx::shaders::program::{Attribute, Program, ProgramTexture, Projection, Stages};
use mln_gfx::shaders::source::Sources;

use super::{glsl, hlsl, msl, wgsl};

/// For the backend conformance cases: quads whose vertex stage reads their
/// color from a texture, by texel. The renderer doesn't draw with it.
pub static VERTEX_TEXEL: Program = Program {
    name: "VertexTexelShader",
    buffers: &[],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[Attribute::new("pos_texel", Short4)],
    instance_attributes: &[],
    textures: &[ProgramTexture::texels("image", Stages::Vertex)],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::VERTEX_TEXEL)
        .msl(&msl::VERTEX_TEXEL)
        .hlsl(&hlsl::VERTEX_TEXEL)
        .glsl(&glsl::VERTEX_TEXEL)
        .spirv(mln_gfx::include_spirv!("../spirv/VertexTexelShader.br"))
        .glsl_es(&glsl::VERTEX_TEXEL_ES),
};

/// For the backend conformance cases: probes whose vertex stage reads a
/// height by the terrain's height rule, and whose fragment stage writes its
/// bits. The renderer doesn't draw with it.
pub static TERRAIN_PROBE: Program = Program {
    name: "TerrainProbeShader",
    buffers: &[TERRAIN_SURFACE],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[
        // Where a probe draws, in clip x and y, then where it reads the
        // height, in tile units.
        Attribute::new("pos", Float4),
        // Where the probe reads its DEM: the scale and offset that map the
        // tile's uv to the DEM's (`uv * scale + offset`), then the DEM's
        // width in pixels, 0 for flat ground.
        Attribute::new("dem_coords", Float4),
    ],
    instance_attributes: &[],
    textures: &[ProgramTexture::UNUSED, ProgramTexture::UNUSED, GROUND_DEM],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::TERRAIN_PROBE)
        .msl(&msl::TERRAIN_PROBE)
        .hlsl(&hlsl::TERRAIN_PROBE)
        .glsl(&glsl::TERRAIN_PROBE)
        .spirv(mln_gfx::include_spirv!("../spirv/TerrainProbeShader.br"))
        .glsl_es(&glsl::TERRAIN_PROBE_ES),
};

/// For the backend conformance cases: samples a depth texture with a hardware
/// comparison sampler and writes the comparison result to color.
pub static DEPTH_COMPARE: Program = Program {
    name: "DepthCompareShader",
    buffers: &[],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[
        // Clip xy, then shadow uv.
        Attribute::new("pos_uv", Float4),
    ],
    instance_attributes: &[],
    textures: &[ProgramTexture::depth_compare("shadow", Stages::Fragment)],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::DEPTH_COMPARE)
        .msl(&msl::DEPTH_COMPARE)
        .hlsl(&hlsl::DEPTH_COMPARE)
        .glsl(&glsl::DEPTH_COMPARE)
        .spirv(mln_gfx::include_spirv!("../spirv/DepthCompareShader.br"))
        .glsl_es(&glsl::DEPTH_COMPARE_ES),
};
