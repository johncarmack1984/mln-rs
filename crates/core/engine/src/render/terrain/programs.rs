//! The terrain's programs, and what the programs that stand on it read of
//! the ground.

use mln_gfx::gfx_types::AttributeDataType::{Float, Short4};
use mln_gfx::shaders::program::{Attribute, Program, ProgramBuffer, ProgramTexture, Projection, Stages, Variants};
use mln_gfx::shaders::source::Sources;

use super::ubo::{TerrainDrawableUBO, TerrainSurfaceUBO};
use super::{glsl, hlsl, msl, wgsl};
use crate::render::shadow::{SHADOW_MAP, SHADOWS_DEFINE};

/// Over terrain, the height of the ground under a feature's anchor, in
/// meters with the exaggeration, which the terrain variants of the programs
/// that stand on it read.
pub const GROUND_HEIGHT: Attribute = Attribute::new("ground_height", Float).only_in(Variants::Standing);

/// Eye distance to the nearest ground at each pixel, or zero off the map.
/// Each RGBA8 texel stores an `f32` with its least significant byte first.
/// Occlusion reads it in the vertex stage. Screen-space fog binds it in
/// the fragment stage.
pub const GROUND_DEPTH: ProgramTexture =
    ProgramTexture::texels("ground_depth", Stages::Vertex).only_in(Variants::Standing);

/// The DEM: RGBA8 texels behind a two-texel border, which the vertex stage
/// reads texel by texel, without a sampler. It is at slot 2, which the
/// sources name, so that a program that reads the ground keeps slots 0 and 1
/// for its own textures.
pub const GROUND_DEM: ProgramTexture = ProgramTexture::texels("ground_dem", Stages::Vertex);

/// The primary drape texture of a terrain surface draw (slot 1).
pub const DRAPE: ProgramTexture = ProgramTexture::new("drape", Stages::Fragment);

/// Adjacent plain drape composited beneath a custom-shaded drape in a single
/// terrain surface pass (slot 3).
pub const DRAPE_BELOW: ProgramTexture = ProgramTexture::new("drape_below", Stages::Fragment);

/// Adjacent plain drape composited above a custom-shaded drape in a single
/// terrain surface pass (slot 4).
pub const DRAPE_ABOVE: ProgramTexture = ProgramTexture::new("drape_above", Stages::Fragment);

/// Texture layout for a custom terrain surface shader that composites adjacent
/// plain drapes (`drape_below` and `drape_above`) in one pass.
pub const COMPOSITE_TEXTURES: &[ProgramTexture] = &[SHADOW_MAP, DRAPE, GROUND_DEM, DRAPE_BELOW, DRAPE_ABOVE];

/// Per-tile terrain drawable storage block (DEM, drape, and shadow coordinates).
pub const TERRAIN_DRAWABLE: ProgramBuffer =
    ProgramBuffer::storage::<TerrainDrawableUBO>("drawableVector", Stages::Vertex);

/// How the terrain's surface stands (vertex stage).
pub const TERRAIN_SURFACE: ProgramBuffer = ProgramBuffer::uniform::<TerrainSurfaceUBO>("terrain", 0, Stages::Vertex);

/// How the terrain's surface stands, and how it receives shadows (vertex and
/// fragment stages).
pub const TERRAIN_SURFACE_BOTH: ProgramBuffer = ProgramBuffer { stages: Stages::Both, ..TERRAIN_SURFACE };

/// Define enabling DEM surface-normal lighting on terrain surface shaders.
pub const LIGHTING_DEFINE: &str = "LIGHTING";

/// Raise the grid to the tile's DEM and apply lighting, shadows, and fog to its shaded drape.
pub static TERRAIN: Program = Program {
    name: "TerrainShader",
    buffers: &[TERRAIN_DRAWABLE, TERRAIN_SURFACE_BOTH],
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    // A grid vertex: x and y in tile units, whether it is a skirt's lower
    // edge, and 0.
    attributes: &[Attribute::new("pos", Short4)],
    instance_attributes: &[],
    textures: &[SHADOW_MAP, ProgramTexture::new("drape", Stages::Fragment), GROUND_DEM],
    properties: &[],
    defines: &[SHADOWS_DEFINE, LIGHTING_DEFINE],
    sources: Sources::NONE
        .wgsl(&wgsl::TERRAIN)
        .msl(&msl::TERRAIN)
        .hlsl(&hlsl::TERRAIN)
        .glsl(&glsl::TERRAIN)
        .spirv(mln_gfx::include_spirv!("../../spirv/TerrainShader.br"))
        .glsl_es(&glsl::TERRAIN_ES)
        .defines(&[LIGHTING_DEFINE]),
};

/// The ground's depth: the terrain's surface, as [`TERRAIN`] raises it,
/// writing each pixel's eye distance, which the layers that stand on
/// terrain read to hide behind the ground in front of them.
pub static TERRAIN_DEPTH: Program = Program {
    name: "TerrainDepthShader",
    buffers: &[TERRAIN_DRAWABLE, TERRAIN_SURFACE],
    paint_params: None,
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[Attribute::new("pos", Short4)],
    instance_attributes: &[],
    textures: &[ProgramTexture::UNUSED, ProgramTexture::UNUSED, GROUND_DEM],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::TERRAIN_DEPTH)
        .msl(&msl::TERRAIN_DEPTH)
        .hlsl(&hlsl::TERRAIN_DEPTH)
        .glsl(&glsl::TERRAIN_DEPTH)
        .spirv(mln_gfx::include_spirv!("../../spirv/TerrainDepthShader.br"))
        .glsl_es(&glsl::TERRAIN_DEPTH_ES),
};
