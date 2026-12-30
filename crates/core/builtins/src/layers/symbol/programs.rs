//! The symbols' programs.

use mln_engine::draw::ground::GROUND_DEPTH;
use mln_gfx::gfx_types::AttributeDataType::{Float, Float4, Short4, UInt, UShort2, UShort4};
use mln_gfx::shaders::program::{
    Attribute, Define, Program, ProgramBuffer, ProgramTexture, Projection, Property, Stages, Variants, VertexWord,
};
use mln_gfx::shaders::source::Sources;

use super::ubo::{SymbolDrawableUBO, SymbolEvaluatedPropsUBO};
use super::{glsl, hlsl, msl, wgsl};
use crate::layers::rows;

const SYMBOL_BUFFERS: &[ProgramBuffer] = &[
    ProgramBuffer::storage::<SymbolDrawableUBO>("drawableVector", Stages::Vertex),
    ProgramBuffer::uniform::<SymbolEvaluatedPropsUBO>("props", 1, Stages::Both),
];

const SYMBOL_POS_OFFSET: Attribute = Attribute::new("pos_offset", Short4);

const SYMBOL_DATA: Attribute = Attribute::new("data", UShort4);

const SYMBOL_PIXEL_OFFSET: Attribute = Attribute::new("pixeloffset", Short4);

const SYMBOL_PROJECTED_POS: Attribute = Attribute::new("projected_pos", Float4);

const SYMBOL_FADE_OPACITY: Attribute = Attribute::new("fade_opacity", Float);

const FEATURE: Attribute = Attribute::new("feature", UInt).only_in(Variants::PerVertex);
const ROW_TEXTURE: ProgramTexture = ProgramTexture::texels("feature_rows", Stages::Vertex).only_in(Variants::PerVertex);
const ROW_BUFFER: ProgramBuffer =
    ProgramBuffer::vertices("featureRows", 0, VertexWord::Float4).only_in(Variants::PerVertex);
const DEFINES: &[&str] = &["SOURCE_ROWS"];
pub(crate) const SOURCE_ROWS: Define = SYMBOL_SDF.define("SOURCE_ROWS");

/// The quad's origin in its atlas (`SymbolLayoutVertex::a4`).
const SYMBOL_TEX_ORIGIN: Attribute = Attribute::new("tex_origin", UShort2);

/// The symbol's `symbol-height-offset` (`SymbolLayoutVertex::a5`).
const SYMBOL_HEIGHT_OFFSET: Attribute = Attribute::new("height_offset", Float);

const SYMBOL_SDF_PROPERTIES: &[Property] = &[
    Property::new("opacity"),
    Property::new("fill_color"),
    Property::new("halo_color"),
    Property::new("halo_width"),
    Property::new("halo_blur"),
];

/// The glyphs' or icons' atlas.
const SYMBOL_TEXTURE: ProgramTexture = ProgramTexture::new("texture", Stages::Fragment);

pub static SYMBOL_ICON: Program = Program {
    name: "SymbolIconShader",
    // Only the icons' fragment stage reads the uniform block.
    buffers: &[SYMBOL_BUFFERS[0], ProgramBuffer { stages: Stages::Fragment, ..SYMBOL_BUFFERS[1] }],
    paint_params: Some(Stages::Both),
    projection: Projection::PerDraw,
    clip_layer_depth: true,
    attributes: &[
        SYMBOL_POS_OFFSET,
        SYMBOL_DATA,
        SYMBOL_PIXEL_OFFSET,
        SYMBOL_PROJECTED_POS,
        SYMBOL_FADE_OPACITY,
        SYMBOL_TEX_ORIGIN,
        SYMBOL_HEIGHT_OFFSET,
        FEATURE,
    ],
    instance_attributes: &[],
    textures: &[SYMBOL_TEXTURE, ProgramTexture::UNUSED, GROUND_DEPTH, ROW_TEXTURE],
    properties: &[Property::new("opacity")],
    defines: DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(DEFINES)
        .wgsl(&wgsl::SYMBOL_ICON)
        .msl(&msl::SYMBOL_ICON)
        .hlsl(&hlsl::SYMBOL_ICON)
        .glsl(&glsl::SYMBOL_ICON)
        .spirv(mln_gfx::include_spirv!("../../spirv/SymbolIconShader.br"))
        .glsl_es(&glsl::SYMBOL_ICON_ES),
};

pub static SYMBOL_ICON_BUFFER: Program = Program {
    name: "SymbolIconBufferShader",
    buffers: &[SYMBOL_ICON.buffers[0], SYMBOL_ICON.buffers[1], ROW_BUFFER],
    textures: &[SYMBOL_TEXTURE, ProgramTexture::UNUSED, GROUND_DEPTH],
    sources: SYMBOL_ICON
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/SymbolIconBufferShader.br")),
    ..SYMBOL_ICON
};

pub static SYMBOL_SDF: Program = Program {
    name: "SymbolSDFShader",
    buffers: SYMBOL_BUFFERS,
    paint_params: Some(Stages::Both),
    projection: Projection::PerDraw,
    clip_layer_depth: true,
    attributes: &[
        SYMBOL_POS_OFFSET,
        SYMBOL_DATA,
        SYMBOL_PIXEL_OFFSET,
        SYMBOL_PROJECTED_POS,
        SYMBOL_FADE_OPACITY,
        SYMBOL_TEX_ORIGIN,
        SYMBOL_HEIGHT_OFFSET,
        FEATURE,
    ],
    instance_attributes: &[],
    textures: &[SYMBOL_TEXTURE, ProgramTexture::UNUSED, GROUND_DEPTH, ROW_TEXTURE],
    properties: SYMBOL_SDF_PROPERTIES,
    defines: DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(DEFINES)
        .wgsl(&wgsl::SYMBOL_SDF)
        .msl(&msl::SYMBOL_SDF)
        .hlsl(&hlsl::SYMBOL_SDF)
        .glsl(&glsl::SYMBOL_SDF)
        .spirv(mln_gfx::include_spirv!("../../spirv/SymbolSDFShader.br"))
        .glsl_es(&glsl::SYMBOL_SDF_ES),
};

pub static SYMBOL_SDF_BUFFER: Program = Program {
    name: "SymbolSDFBufferShader",
    buffers: &[SYMBOL_SDF.buffers[0], SYMBOL_SDF.buffers[1], ROW_BUFFER],
    textures: &[SYMBOL_TEXTURE, ProgramTexture::UNUSED, GROUND_DEPTH],
    sources: SYMBOL_SDF
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/SymbolSDFBufferShader.br")),
    ..SYMBOL_SDF
};

pub static SYMBOL_TEXT_AND_ICON: Program = Program {
    name: "SymbolTextAndIconShader",
    buffers: SYMBOL_BUFFERS,
    paint_params: Some(Stages::Both),
    projection: Projection::PerDraw,
    clip_layer_depth: true,
    attributes: &[
        SYMBOL_POS_OFFSET,
        SYMBOL_DATA,
        SYMBOL_PIXEL_OFFSET,
        SYMBOL_PROJECTED_POS,
        SYMBOL_FADE_OPACITY,
        SYMBOL_TEX_ORIGIN,
        SYMBOL_HEIGHT_OFFSET,
        FEATURE,
    ],
    instance_attributes: &[],
    textures: &[SYMBOL_TEXTURE, ProgramTexture::new("texture_icon", Stages::Fragment), GROUND_DEPTH, ROW_TEXTURE],
    properties: &[
        SYMBOL_SDF_PROPERTIES[0],
        SYMBOL_SDF_PROPERTIES[1],
        SYMBOL_SDF_PROPERTIES[2],
        SYMBOL_SDF_PROPERTIES[3],
        SYMBOL_SDF_PROPERTIES[4],
        Property::new("palette"),
    ],
    defines: DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(DEFINES)
        .wgsl(&wgsl::SYMBOL_TEXT_AND_ICON)
        .msl(&msl::SYMBOL_TEXT_AND_ICON)
        .hlsl(&hlsl::SYMBOL_TEXT_AND_ICON)
        .glsl(&glsl::SYMBOL_TEXT_AND_ICON)
        .spirv(mln_gfx::include_spirv!("../../spirv/SymbolTextAndIconShader.br"))
        .glsl_es(&glsl::SYMBOL_TEXT_AND_ICON_ES),
};

pub static SYMBOL_TEXT_AND_ICON_BUFFER: Program = Program {
    name: "SymbolTextAndIconBufferShader",
    buffers: &[SYMBOL_TEXT_AND_ICON.buffers[0], SYMBOL_TEXT_AND_ICON.buffers[1], ROW_BUFFER],
    textures: &[SYMBOL_TEXTURE, ProgramTexture::new("texture_icon", Stages::Fragment), GROUND_DEPTH],
    sources: SYMBOL_TEXT_AND_ICON
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/SymbolTextAndIconBufferShader.br")),
    ..SYMBOL_TEXT_AND_ICON
};
