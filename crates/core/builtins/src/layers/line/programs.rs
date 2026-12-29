//! The lines' programs.

use mln_engine::draw::shadow::{SHADOW_MAP, SHADOWS_DEFINE};
use mln_gfx::gfx_types::AttributeDataType::{Byte4, Float, Float2, Float3, Short2, Short4, UInt, UShort4};
use mln_gfx::shaders::block::UniformBlock;
use mln_gfx::shaders::program::{
    Attribute, Define, Program, ProgramBuffer, ProgramTexture, Projection, Property, Stages, Variants, VertexWord,
};
use mln_gfx::shaders::source::Sources;

use super::ubo::{
    LineDrawableUBO, LineDrawableUnionUBO, LineEvaluatedPropsUBO, LinePatternDrawableUBO, LinePatternTilePropsUBO,
    LineSDFDrawableUBO, LineSDFTilePropsUBO, LineShadowUBO, LineTilePropsUnionUBO,
};
use super::{glsl, hlsl, msl, wgsl};
use crate::layers::rows;
use crate::shaders::IMAGE;

/// The define of the line programs' variants that color along a gradient.
const LINE_GRADIENT_DEFINE: &str = "LINE_GRADIENT";

/// The define of the line programs' variants that draw lines at their
/// height.
const LINE_HEIGHT_DEFINE: &str = "LINE_HEIGHT";

/// The defines of the line programs that support `line-gradient`.
const LINE_GRADIENT_DEFINES: &[&str] =
    &["TILE_CLIP", LINE_GRADIENT_DEFINE, LINE_HEIGHT_DEFINE, SHADOWS_DEFINE, "SOURCE_ROWS"];

/// The defines of the line pattern program.
const LINE_PATTERN_DEFINES: &[&str] = &["TILE_CLIP", LINE_HEIGHT_DEFINE, SHADOWS_DEFINE, "SOURCE_ROWS"];

/// The define of the line programs' variants that clip to their tile.
pub(crate) const TILE_CLIP: Define = LINE.define("TILE_CLIP");

/// The define of the line programs' variants that color along a gradient.
pub(crate) const LINE_GRADIENT: Define = LINE.define(LINE_GRADIENT_DEFINE);

/// The define of the line programs' variants that draw lines at their
/// height, and clip them to their tile.
pub(crate) const LINE_HEIGHT: Define = LINE.define(LINE_HEIGHT_DEFINE);

/// The tile's color ramp texture, read under [`LINE_GRADIENT`].
const LINE_COLOR_RAMP: ProgramTexture =
    ProgramTexture::new("color_ramp", Stages::Fragment).only_in(Variants::Defined(LINE_GRADIENT_DEFINE));

/// A line program's buffer of draws, of `T`s: the draws of a layer's line
/// programs write one buffer of draws and one of tiles.
const fn line_drawable<T: UniformBlock>() -> ProgramBuffer {
    ProgramBuffer::union_storage::<T, LineDrawableUnionUBO>("drawableVector", Stages::Vertex).shared_with_fragment()
}

/// A line program's buffer of tiles, of `T`s.
const fn line_tile_props<T: UniformBlock>() -> ProgramBuffer {
    ProgramBuffer::union_storage::<T, LineTilePropsUnionUBO>("tilePropsVector", Stages::Fragment)
}

const LINE_PROPS: ProgramBuffer = ProgramBuffer::uniform::<LineEvaluatedPropsUBO>("props", 0, Stages::Both);

pub(crate) const SHADOWS: Define = LINE.define(SHADOWS_DEFINE);
const LINE_SHADOW: ProgramBuffer =
    ProgramBuffer::uniform::<LineShadowUBO>("shadow", 1, Stages::Both).only_in(Variants::Defined(SHADOWS_DEFINE));

const LINE_POS_NORMAL: Attribute = Attribute::new("pos_normal", Short2);

/// The extrusion and offset directions at a map vertex.
const LINE_DATA: Attribute = Attribute::new("data", Byte4);

const LINE_PATH: Attribute = Attribute::new("path", Float3);

/// A vertex's progress along its clipped line, and the row of the tile's
/// color ramp that covers the clipped line.
const LINE_PROGRESS: Attribute = Attribute::new("progress", Float2).only_in(Variants::Defined(LINE_GRADIENT_DEFINE));

/// A raised vertex’s height in meters.
const LINE_HEIGHTS: Attribute = Attribute::new("height", Float).only_in(Variants::Defined(LINE_HEIGHT_DEFINE));

const LINE_JOIN: Attribute = Attribute::new("join_data", UShort4);
const LINE_NEIGHBORS: Attribute = Attribute::new("neighbors", Short4);
const LINE_LENGTHS: Attribute = Attribute::new("lengths", Float2);
const LINE_VIEWPORT_HEIGHTS: Attribute = Attribute::new("heights", Float3);

const FEATURE: Attribute = Attribute::new("feature", UInt).only_in(Variants::PerVertex);
const ROW_TEXTURE: ProgramTexture = ProgramTexture::texels("feature_rows", Stages::Vertex).only_in(Variants::PerVertex);
const ROW_BUFFER: ProgramBuffer =
    ProgramBuffer::vertices("featureRows", 0, VertexWord::Float4).only_in(Variants::PerVertex);
pub(crate) const SOURCE_ROWS: Define = LINE.define("SOURCE_ROWS");

pub static LINE: Program = Program {
    name: "LineShader",
    buffers: &[line_drawable::<LineDrawableUBO>(), LINE_PROPS, LINE_SHADOW],
    paint_params: Some(Stages::Both),
    projection: Projection::PerDraw,
    clip_layer_depth: true,
    attributes: &[FEATURE, LINE_POS_NORMAL, LINE_DATA, LINE_PROGRESS, LINE_HEIGHTS],
    instance_attributes: &[],
    textures: &[LINE_COLOR_RAMP, SHADOW_MAP, ProgramTexture::UNUSED, ROW_TEXTURE],
    properties: &[
        Property::new("color"),
        Property::new("blur"),
        Property::new("opacity"),
        Property::new("gapwidth"),
        Property::new("offset"),
        Property::new("width"),
    ],
    defines: LINE_GRADIENT_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(&["SOURCE_ROWS"])
        .wgsl(&wgsl::LINE)
        .msl(&msl::LINE)
        .hlsl(&hlsl::LINE)
        .glsl(&glsl::LINE)
        .spirv(mln_gfx::include_spirv!("../../spirv/LineShader.br"))
        .glsl_es(&glsl::LINE_ES),
};

pub static LINE_BUFFER: Program = Program {
    name: "LineBufferShader",
    buffers: &[line_drawable::<LineDrawableUBO>(), LINE_PROPS, LINE_SHADOW, ROW_BUFFER],
    textures: &[LINE_COLOR_RAMP, SHADOW_MAP],
    sources: LINE
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/LineBufferShader.br")),
    ..LINE
};

// Viewport sources share the TILE_CLIP and SHADOWS conditionals with map lines. Only
// map programs bind the shadow resources that enable a shadow variant.
pub static LINE_VIEWPORT: Program = Program {
    name: "LineViewportShader",
    textures: &[LINE_COLOR_RAMP, ProgramTexture::UNUSED, ProgramTexture::UNUSED, ROW_TEXTURE],
    buffers: &[line_drawable::<LineDrawableUBO>(), LINE_PROPS],
    attributes: &[
        FEATURE,
        LINE_POS_NORMAL,
        LINE_JOIN,
        LINE_NEIGHBORS,
        LINE_LENGTHS,
        LINE_PROGRESS,
        LINE_VIEWPORT_HEIGHTS,
    ],
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(&[LINE_HEIGHT_DEFINE, "SOURCE_ROWS"])
        .wgsl(&wgsl::LINE_VIEWPORT)
        .msl(&msl::LINE_VIEWPORT)
        .hlsl(&hlsl::LINE_VIEWPORT)
        .glsl(&glsl::LINE_VIEWPORT)
        .spirv(mln_gfx::include_spirv!("../../spirv/LineViewportShader.br"))
        .glsl_es(&glsl::LINE_VIEWPORT_ES),
    ..LINE
};

pub static LINE_VIEWPORT_BUFFER: Program = Program {
    name: "LineViewportBufferShader",
    buffers: &[line_drawable::<LineDrawableUBO>(), LINE_PROPS, ROW_BUFFER],
    textures: &[LINE_COLOR_RAMP],
    sources: LINE_VIEWPORT
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/LineViewportBufferShader.br")),
    ..LINE_VIEWPORT
};

pub static LINE_PATTERN: Program = Program {
    name: "LinePatternShader",
    buffers: &[
        line_drawable::<LinePatternDrawableUBO>(),
        line_tile_props::<LinePatternTilePropsUBO>(),
        LINE_PROPS,
        LINE_SHADOW,
    ],
    paint_params: Some(Stages::Both),
    projection: Projection::PerDraw,
    clip_layer_depth: true,
    attributes: &[FEATURE, LINE_POS_NORMAL, LINE_DATA, LINE_PATH, LINE_HEIGHTS],
    instance_attributes: &[],
    textures: &[IMAGE, SHADOW_MAP, ProgramTexture::UNUSED, ROW_TEXTURE],
    properties: &[
        Property::new("blur"),
        Property::new("opacity"),
        Property::new("gapwidth"),
        Property::new("offset"),
        Property::new("width"),
        Property::new("pattern_from"),
        Property::new("pattern_to"),
    ],
    defines: LINE_PATTERN_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(&["SOURCE_ROWS"])
        .wgsl(&wgsl::LINE_PATTERN)
        .msl(&msl::LINE_PATTERN)
        .hlsl(&hlsl::LINE_PATTERN)
        .glsl(&glsl::LINE_PATTERN)
        .spirv(mln_gfx::include_spirv!("../../spirv/LinePatternShader.br"))
        .glsl_es(&glsl::LINE_PATTERN_ES),
};

pub static LINE_PATTERN_BUFFER: Program = Program {
    name: "LinePatternBufferShader",
    buffers: &[
        line_drawable::<LinePatternDrawableUBO>(),
        line_tile_props::<LinePatternTilePropsUBO>(),
        LINE_PROPS,
        LINE_SHADOW,
        ROW_BUFFER,
    ],
    textures: &[IMAGE, SHADOW_MAP],
    sources: LINE_PATTERN
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/LinePatternBufferShader.br")),
    ..LINE_PATTERN
};

pub static LINE_PATTERN_VIEWPORT: Program = Program {
    name: "LinePatternViewportShader",
    textures: &[IMAGE, ProgramTexture::UNUSED, ProgramTexture::UNUSED, ROW_TEXTURE],
    buffers: &[line_drawable::<LinePatternDrawableUBO>(), line_tile_props::<LinePatternTilePropsUBO>(), LINE_PROPS],
    attributes: &[FEATURE, LINE_POS_NORMAL, LINE_JOIN, LINE_NEIGHBORS, LINE_LENGTHS, LINE_PATH, LINE_VIEWPORT_HEIGHTS],
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(&[LINE_HEIGHT_DEFINE, "SOURCE_ROWS"])
        .wgsl(&wgsl::LINE_PATTERN_VIEWPORT)
        .msl(&msl::LINE_PATTERN_VIEWPORT)
        .hlsl(&hlsl::LINE_PATTERN_VIEWPORT)
        .glsl(&glsl::LINE_PATTERN_VIEWPORT)
        .spirv(mln_gfx::include_spirv!("../../spirv/LinePatternViewportShader.br"))
        .glsl_es(&glsl::LINE_PATTERN_VIEWPORT_ES),
    ..LINE_PATTERN
};

pub static LINE_PATTERN_VIEWPORT_BUFFER: Program = Program {
    name: "LinePatternViewportBufferShader",
    buffers: &[
        line_drawable::<LinePatternDrawableUBO>(),
        line_tile_props::<LinePatternTilePropsUBO>(),
        LINE_PROPS,
        ROW_BUFFER,
    ],
    textures: &[IMAGE],
    sources: LINE_PATTERN_VIEWPORT
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/LinePatternViewportBufferShader.br")),
    ..LINE_PATTERN_VIEWPORT
};

pub static LINE_SDF: Program = Program {
    name: "LineSDFShader",
    buffers: &[
        line_drawable::<LineSDFDrawableUBO>(),
        line_tile_props::<LineSDFTilePropsUBO>(),
        LINE_PROPS,
        LINE_SHADOW,
    ],
    paint_params: Some(Stages::Both),
    projection: Projection::PerDraw,
    clip_layer_depth: true,
    attributes: &[FEATURE, LINE_POS_NORMAL, LINE_DATA, LINE_PROGRESS, LINE_PATH, LINE_HEIGHTS],
    instance_attributes: &[],
    textures: &[IMAGE, LINE_COLOR_RAMP, SHADOW_MAP, ROW_TEXTURE],
    properties: &[
        Property::new("color"),
        Property::new("blur"),
        Property::new("opacity"),
        Property::new("gapwidth"),
        Property::new("offset"),
        Property::new("width"),
        Property::new("floorwidth"),
        Property::new("dasharray"),
    ],
    defines: LINE_GRADIENT_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(&["SOURCE_ROWS"])
        .wgsl(&wgsl::LINE_SDF)
        .msl(&msl::LINE_SDF)
        .hlsl(&hlsl::LINE_SDF)
        .glsl(&glsl::LINE_SDF)
        .spirv(mln_gfx::include_spirv!("../../spirv/LineSDFShader.br"))
        .glsl_es(&glsl::LINE_SDF_ES),
};

pub static LINE_SDF_BUFFER: Program = Program {
    name: "LineSDFBufferShader",
    buffers: &[
        line_drawable::<LineSDFDrawableUBO>(),
        line_tile_props::<LineSDFTilePropsUBO>(),
        LINE_PROPS,
        LINE_SHADOW,
        ROW_BUFFER,
    ],
    textures: &[IMAGE, LINE_COLOR_RAMP, SHADOW_MAP],
    sources: LINE_SDF
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/LineSDFBufferShader.br")),
    ..LINE_SDF
};

pub static LINE_SDF_VIEWPORT: Program = Program {
    name: "LineSDFViewportShader",
    textures: &[IMAGE, LINE_COLOR_RAMP, ProgramTexture::UNUSED, ROW_TEXTURE],
    buffers: &[line_drawable::<LineSDFDrawableUBO>(), line_tile_props::<LineSDFTilePropsUBO>(), LINE_PROPS],
    attributes: &[
        FEATURE,
        LINE_POS_NORMAL,
        LINE_JOIN,
        LINE_NEIGHBORS,
        LINE_LENGTHS,
        LINE_PROGRESS,
        LINE_PATH,
        LINE_VIEWPORT_HEIGHTS,
    ],
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .defines(&[LINE_HEIGHT_DEFINE, "SOURCE_ROWS"])
        .wgsl(&wgsl::LINE_SDF_VIEWPORT)
        .msl(&msl::LINE_SDF_VIEWPORT)
        .hlsl(&hlsl::LINE_SDF_VIEWPORT)
        .glsl(&glsl::LINE_SDF_VIEWPORT)
        .spirv(mln_gfx::include_spirv!("../../spirv/LineSDFViewportShader.br"))
        .glsl_es(&glsl::LINE_SDF_VIEWPORT_ES),
    ..LINE_SDF
};

pub static LINE_SDF_VIEWPORT_BUFFER: Program = Program {
    name: "LineSDFViewportBufferShader",
    buffers: &[line_drawable::<LineSDFDrawableUBO>(), line_tile_props::<LineSDFTilePropsUBO>(), LINE_PROPS, ROW_BUFFER],
    textures: &[IMAGE, LINE_COLOR_RAMP],
    sources: LINE_SDF_VIEWPORT
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/LineSDFViewportBufferShader.br")),
    ..LINE_SDF_VIEWPORT
};
