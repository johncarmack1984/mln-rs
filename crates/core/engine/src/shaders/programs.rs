//! The engine's programs.

#[cfg(not(target_family = "wasm"))]
use mln_gfx::shaders::program::Variants;
use mln_gfx::shaders::program::{Program, ProgramBuffer, ProgramTexture, Projection, Stages};
use mln_gfx::shaders::source::Sources;

#[cfg(not(target_family = "wasm"))]
use super::ubo::VideoFramePropsUBO;
use super::ubo::{AtmospherePropsUBO, LayerCompositeUBO, SkyPropsUBO};
use super::{glsl, hlsl, msl, wgsl};
use crate::draw::POS;

pub static CLIPPING_MASK: Program = Program {
    name: "ClippingMaskProgram",
    buffers: &[],
    paint_params: None,
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::CLIPPING_MASK)
        .msl(&msl::CLIPPING_MASK)
        .hlsl(&hlsl::CLIPPING_MASK)
        .glsl(&glsl::CLIPPING_MASK)
        .spirv(mln_gfx::include_spirv!("../spirv/ClippingMaskProgram.br"))
        .glsl_es(&glsl::CLIPPING_MASK_ES),
};

pub static GLOBE_DEPTH: Program = Program {
    name: "GlobeDepthShader",
    buffers: &[],
    paint_params: None,
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::GLOBE_DEPTH)
        .msl(&msl::GLOBE_DEPTH)
        .hlsl(&hlsl::GLOBE_DEPTH)
        .glsl(&glsl::GLOBE_DEPTH)
        .spirv(mln_gfx::include_spirv!("../spirv/GlobeDepthShader.br"))
        .glsl_es(&glsl::GLOBE_DEPTH_ES),
};

pub static SKY: Program = Program {
    name: "SkyShader",
    buffers: &[ProgramBuffer::uniform::<SkyPropsUBO>("sky", 0, Stages::Both)],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::SKY)
        .msl(&msl::SKY)
        .hlsl(&hlsl::SKY)
        .glsl(&glsl::SKY)
        .spirv(mln_gfx::include_spirv!("../spirv/SkyShader.br"))
        .glsl_es(&glsl::SKY_ES),
};

pub static ATMOSPHERE: Program = Program {
    name: "AtmosphereShader",
    buffers: &[ProgramBuffer::uniform::<AtmospherePropsUBO>("atmosphere", 0, Stages::Both)],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::ATMOSPHERE)
        .msl(&msl::ATMOSPHERE)
        .hlsl(&hlsl::ATMOSPHERE)
        .glsl(&glsl::ATMOSPHERE)
        .spirv(mln_gfx::include_spirv!("../spirv/AtmosphereShader.br"))
        .glsl_es(&glsl::ATMOSPHERE_ES),
};

/// A layer drawn into a texture, composited onto the frame.
pub static LAYER_COMPOSITE: Program = Program {
    name: "LayerCompositeShader",
    buffers: &[ProgramBuffer::uniform::<LayerCompositeUBO>("props", 0, Stages::Fragment)],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[
        ProgramTexture::texels("image", Stages::Fragment),
        ProgramTexture::texels("backdrop", Stages::Fragment),
    ],
    properties: &[],
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::LAYER_COMPOSITE)
        .msl(&msl::LAYER_COMPOSITE)
        .hlsl(&hlsl::LAYER_COMPOSITE)
        .glsl(&glsl::LAYER_COMPOSITE)
        .spirv(mln_gfx::include_spirv!("../spirv/LayerCompositeShader.br"))
        .glsl_es(&glsl::LAYER_COMPOSITE_ES),
};

/// A video frame's planes, in memory or imported from the GPU, drawn into
/// an RGBA texture of the frame's size. NV12 stores Cb and Cr together
/// in the second plane. I420 stores Cr in a separate third plane.
#[cfg(not(target_family = "wasm"))]
pub static VIDEO_FRAME: Program = Program {
    name: "VideoFrameShader",
    buffers: &[ProgramBuffer::uniform::<VideoFramePropsUBO>("props", 0, Stages::Fragment)],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[
        ProgramTexture::new("plane0", Stages::Fragment),
        ProgramTexture::new("plane1", Stages::Fragment).only_in(Variants::Defined("VIDEO_CHROMA")),
        ProgramTexture::new("plane2", Stages::Fragment).only_in(Variants::Defined("VIDEO_CR")),
    ],
    properties: &[],
    // `EXTERNAL_u_plane0` is only declared here (not in `Variants::Defined` or
    // `Sources::defines`) so GL ES can declare `u_plane0` as `samplerExternalOES`
    // without adding variants to the offline Vulkan SPIR-V pack.
    defines: &["VIDEO_CHROMA", "VIDEO_CR", "EXTERNAL_u_plane0"],
    sources: Sources::NONE
        .wgsl(&wgsl::VIDEO_FRAME)
        .hlsl(&hlsl::VIDEO_FRAME)
        .spirv(mln_gfx::include_spirv!("../spirv/VideoFrameShader.br"))
        .msl(&msl::VIDEO_FRAME)
        .glsl(&glsl::VIDEO_FRAME)
        .glsl_es(&glsl::VIDEO_FRAME_ES),
};
