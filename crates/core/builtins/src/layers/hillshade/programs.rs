//! The hillshades' programs.

use mln_engine::draw::POS;
use mln_engine::shaders::terrain::programs as terrain;
use mln_gfx::shaders::program::{Program, ProgramBuffer, Projection, Stages};
use mln_gfx::shaders::source::Sources;

use super::ubo::{
    HillshadeDrawableUBO, HillshadeEvaluatedPropsUBO, HillshadePrepareDrawableUBO, HillshadePrepareTilePropsUBO,
    HillshadeTilePropsUBO,
};
use super::{glsl, hlsl, msl, wgsl};
use crate::shaders::{IMAGE, TEXTURE_POS};

pub static HILLSHADE: Program = Program {
    name: "HillshadeShader",
    buffers: &[
        ProgramBuffer::storage::<HillshadeDrawableUBO>("drawableVector", Stages::Vertex),
        ProgramBuffer::storage::<HillshadeTilePropsUBO>("tilePropsVector", Stages::Fragment),
        ProgramBuffer::uniform::<HillshadeEvaluatedPropsUBO>("props", 0, Stages::Fragment),
    ],
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: true,
    attributes: &[POS, TEXTURE_POS],
    instance_attributes: &[],
    textures: &[IMAGE],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::HILLSHADE)
        .msl(&msl::HILLSHADE)
        .hlsl(&hlsl::HILLSHADE)
        .glsl(&glsl::HILLSHADE)
        .spirv(mln_gfx::include_spirv!("../../spirv/HillshadeShader.br"))
        .glsl_es(&glsl::HILLSHADE_ES),
};

pub static HILLSHADE_PREPARE: Program = Program {
    name: "HillshadePrepareShader",
    buffers: &[
        ProgramBuffer::draw_uniform::<HillshadePrepareDrawableUBO>("drawable", Stages::Vertex),
        ProgramBuffer::draw_uniform::<HillshadePrepareTilePropsUBO>("tileProps", Stages::Both),
    ],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[POS, TEXTURE_POS],
    instance_attributes: &[],
    textures: &[IMAGE],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::HILLSHADE_PREPARE)
        .msl(&msl::HILLSHADE_PREPARE)
        .hlsl(&hlsl::HILLSHADE_PREPARE)
        .glsl(&glsl::HILLSHADE_PREPARE)
        .spirv(mln_gfx::include_spirv!("../../spirv/HillshadePrepareShader.br"))
        .glsl_es(&glsl::HILLSHADE_PREPARE_ES),
};

/// Terrain surface shader that shades a viewport-lit hillshade drape holding
/// premultiplied slope vectors with per-frame bearing-rotated lights.
pub static TERRAIN_HILLSHADE: Program = Program {
    name: "TerrainHillshadeShader",
    buffers: &[
        terrain::TERRAIN_DRAWABLE,
        ProgramBuffer::storage::<HillshadeTilePropsUBO>("lightVector", Stages::Fragment),
        terrain::TERRAIN_SURFACE_BOTH,
        ProgramBuffer::uniform::<HillshadeEvaluatedPropsUBO>("props", 1, Stages::Fragment),
    ],
    paint_params: terrain::TERRAIN.paint_params,
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: terrain::TERRAIN.attributes,
    instance_attributes: &[],
    textures: terrain::TERRAIN.textures,
    properties: &[],
    defines: terrain::TERRAIN.defines,
    sources: Sources::NONE
        .wgsl(&wgsl::TERRAIN_HILLSHADE)
        .msl(&msl::TERRAIN_HILLSHADE)
        .hlsl(&hlsl::TERRAIN_HILLSHADE)
        .glsl(&glsl::TERRAIN_HILLSHADE)
        .spirv(mln_gfx::include_spirv!("../../spirv/TerrainHillshadeShader.br"))
        .glsl_es(&glsl::TERRAIN_HILLSHADE_ES),
};
