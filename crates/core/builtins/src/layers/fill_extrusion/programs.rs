//! The fill extrusions' programs.

use mln_engine::draw::POS;
use mln_engine::draw::ground::GROUND_HEIGHT;
use mln_engine::draw::shadow::{SHADOW_MAP, SHADOWS_DEFINE};
use mln_gfx::gfx_types::AttributeDataType::{Float2, Float3, Short2, UInt, UShort2, UShort4};
use mln_gfx::shaders::program::{
    Attribute, Define, Program, ProgramBuffer, ProgramTexture, Projection, Property, Stages, Variants, VertexWord,
};
use mln_gfx::shaders::source::Sources;

use super::elevation::ELEVATION_COLOR_DEFINE;
use super::ubo::{FillExtrusionDrawableUBO, FillExtrusionPropsUBO, FillExtrusionTilePropsUBO};
use super::{glsl, hlsl, msl, wgsl};
use crate::layers::rows;
use crate::shaders::IMAGE;

/// The fill extrusions' buffers. The uniform block is at slot 1, which
/// leaves slot 0 for the pattern's tiles. The fragment stages read the
/// uniform block too: the patterns', and those of the variants that color by
/// elevation, which light each fragment.
const FILL_EXTRUSION_DRAWABLE: ProgramBuffer =
    ProgramBuffer::storage::<FillExtrusionDrawableUBO>("drawableVector", Stages::Vertex).shared_with_fragment();

const FILL_EXTRUSION_PROPS: ProgramBuffer = ProgramBuffer::uniform::<FillExtrusionPropsUBO>("props", 1, Stages::Both);

/// The define of the roofs' and walls' variants that darken the walls near
/// the ground, by the props' wall occlusion.
pub(crate) const WALL_OCCLUSION_DEFINE: &str = "WALL_OCCLUSION";

/// Only partial fallbacks need a fragment discard. Whole tiles can use
/// early depth rejection even when other tiles of the layer are clipped.
const PARTIAL_TILE_DEFINE: &str = "PARTIAL_TILE";
pub(crate) const PARTIAL_TILE: Define = FILL_EXTRUSION.define(PARTIAL_TILE_DEFINE);

/// The define of unified variants that write only depth (translucent depth
/// prepass and shadow-map casters), skipping color, lighting, and fog.
pub(crate) const DEPTH_ONLY_DEFINE: &str = "DEPTH_ONLY";
pub(crate) const DEPTH_ONLY: Define = FILL_EXTRUSION_PULLED.define(DEPTH_ONLY_DEFINE);

/// The defines that the split roofs' and walls' text tests.
const FILL_EXTRUSION_DEFINES: &[&str] = &[PARTIAL_TILE_DEFINE, WALL_OCCLUSION_DEFINE, "SOURCE_ROWS"];

/// The defines that the unified flat-roof + wall text tests.
const FILL_EXTRUSION_UNIFIED_TEXT_DEFINES: &[&str] =
    &[PARTIAL_TILE_DEFINE, WALL_OCCLUSION_DEFINE, DEPTH_ONLY_DEFINE, "SOURCE_ROWS"];
pub(crate) const SOURCE_ROWS: Define = FILL_EXTRUSION.define("SOURCE_ROWS");

/// The define of the variant of [`FILL_EXTRUSION_GROUND_OCCLUSION`] that
/// darkens the frame by what the other drew into the layer's target.
pub(crate) const OCCLUSION_RESOLVE_DEFINE: &str = "OCCLUSION_RESOLVE";

const FILL_EXTRUSION_BUFFERS: &[ProgramBuffer] = &[FILL_EXTRUSION_DRAWABLE, FILL_EXTRUSION_PROPS];

const FILL_EXTRUSION_PATTERN_BUFFERS: &[ProgramBuffer] = &[
    FILL_EXTRUSION_DRAWABLE,
    ProgramBuffer::storage::<FillExtrusionTilePropsUBO>("tilePropsVector", Stages::Both),
    FILL_EXTRUSION_PROPS,
];

/// The ground occlusion's buffers: its vertex stage reads the base, height
/// and opacity of the layer's values.
const FILL_EXTRUSION_GROUND_OCCLUSION_BUFFERS: &[ProgramBuffer] =
    &[FILL_EXTRUSION_DRAWABLE, ProgramBuffer::uniform::<FillExtrusionPropsUBO>("props", 1, Stages::Vertex)];

/// What the ground occlusion's draws into the layer's target drew, which
/// its resolve darkens the frame by.
pub(crate) const GROUND_OCCLUSION: ProgramTexture =
    ProgramTexture::new("ground_occlusion", Stages::Fragment).only_in(Variants::Defined(OCCLUSION_RESOLVE_DEFINE));

/// The defines of the programs that color their roofs or walls.
const FILL_EXTRUSION_COLOR_DEFINES: &[&str] = &[
    PARTIAL_TILE_DEFINE,
    ELEVATION_COLOR_DEFINE,
    PITCHED_ROOFS_DEFINE,
    WALL_OCCLUSION_DEFINE,
    SHADOWS_DEFINE,
    "SOURCE_ROWS",
];

/// The defines of the unified flat-roof + wall programs (pulled and quad).
const FILL_EXTRUSION_PULLED_DEFINES: &[&str] = &[
    PARTIAL_TILE_DEFINE,
    ELEVATION_COLOR_DEFINE,
    WALL_OCCLUSION_DEFINE,
    SHADOWS_DEFINE,
    DEPTH_ONLY_DEFINE,
    "SOURCE_ROWS",
];

/// The defines of the pattern programs, which don't color by elevation.
const FILL_EXTRUSION_PATTERN_DEFINES: &[&str] =
    &[PARTIAL_TILE_DEFINE, PITCHED_ROOFS_DEFINE, WALL_OCCLUSION_DEFINE, SHADOWS_DEFINE, "SOURCE_ROWS"];

/// The define of the variants that color by elevation.
pub(crate) const ELEVATION_COLOR: Define = FILL_EXTRUSION.define(ELEVATION_COLOR_DEFINE);

/// The define of the variants that draw a bucket with roofs that aren't flat.
pub(crate) const PITCHED_ROOFS: Define = FILL_EXTRUSION.define(PITCHED_ROOFS_DEFINE);

/// The define of the walls' variants that darken near the ground.
pub(crate) const WALL_OCCLUSION: Define = FILL_EXTRUSION.define(WALL_OCCLUSION_DEFINE);

/// The define of the variants that receive directional shadows.
pub(crate) const SHADOWS: Define = FILL_EXTRUSION.define(SHADOWS_DEFINE);

/// The define of the ground occlusion's resolve variant.
pub(crate) const OCCLUSION_RESOLVE: Define = FILL_EXTRUSION_GROUND_OCCLUSION.define(OCCLUSION_RESOLVE_DEFINE);

/// The runs of colors by elevation ([`super::elevation`]), which the variants
/// that color by elevation read.
pub(crate) const ELEVATION_COLORS: ProgramTexture =
    ProgramTexture::texels("elevation_colors", Stages::Fragment).only_in(Variants::Defined(ELEVATION_COLOR_DEFINE));

/// The define of the programs' variants that draw a bucket with roofs that
/// aren't flat: they read where each vertex is on its roof.
pub(crate) const PITCHED_ROOFS_DEFINE: &str = "PITCHED_ROOFS";

/// Where a vertex is on its roof ([`super::bucket::FillExtrusionRoofVertex`]);
/// for a wall, its outline vertex.
const FILL_EXTRUSION_ROOF: Attribute = Attribute::new("roof", UShort4).only_in(Variants::Defined(PITCHED_ROOFS_DEFINE));

const FILL_EXTRUSION_DECIMALS_ED: Attribute = Attribute::new("decimals_ed", UShort2);

/// Packed wall normal + top/bottom flag (`x == 0` for roofs) and 16-bit feature
/// row index (`y`).
const FILL_EXTRUSION_NORMAL_T: Attribute = Attribute::new("normal_t", UShort2);

/// Anchor height and, with wall occlusion, local ground height at a unified vertex.
const UNIFIED_GROUND: Attribute = Attribute::new("ground_height", Float2).only_in(Variants::Standing);

const FEATURE: Attribute = Attribute::new("feature", UInt).only_in(Variants::PerVertex);
const ROW_TEXTURE: ProgramTexture = ProgramTexture::texels("feature_rows", Stages::Vertex).only_in(Variants::PerVertex);
const ROW_BUFFER: ProgramBuffer =
    ProgramBuffer::vertices("featureRows", 0, VertexWord::Float4).only_in(Variants::PerVertex);

/// A wall instance's outline vertex, and the outline vertex after it.
const FILL_EXTRUSION_OUTLINE_POS: Attribute = Attribute::new("outline_pos", Short2);

const FILL_EXTRUSION_NEXT_OUTLINE_POS: Attribute = Attribute::new("next_outline_pos", Short2);

const FILL_EXTRUSION_NEXT_DECIMALS_ED: Attribute = Attribute::new("next_decimals_ed", UShort2);

/// The polygon's anchor height and, with wall occlusion, the ground at
/// both ends of the wall. A scalar binding supplies just the anchor.
const WALL_GROUND: Attribute = Attribute::new("ground_height", Float3).only_in(Variants::Standing);

const FILL_EXTRUSION_PROPERTIES: &[Property] = &[
    Property::new("base"),
    Property::new("color"),
    Property::new("height"),
    Property::new("opacity"),
    Property::new("roof_height"),
];

/// The roofs' properties: the walls', and the roofs' color.
const FILL_EXTRUSION_ROOF_PROPERTIES: &[Property] = &[
    Property::new("base"),
    Property::new("color"),
    Property::new("height"),
    Property::new("opacity"),
    Property::new("roof_height"),
    Property::new("roof_color"),
];

/// The properties of the unified flat-roof + wall programs (pulled and quad).
const FILL_EXTRUSION_PULLED_PROPERTIES: &[Property] = &[
    Property::new("base"),
    Property::new("color"),
    Property::new("height"),
    Property::new("opacity"),
    Property::new("roof_color"),
];

const FILL_EXTRUSION_PATTERN_PROPERTIES: &[Property] = &[
    Property::new("base"),
    Property::new("height"),
    Property::new("opacity"),
    Property::new("pattern_from"),
    Property::new("pattern_to"),
    Property::new("pattern_pixel_ratio"),
    Property::new("roof_height"),
];

pub static FILL_EXTRUSION: Program = Program {
    name: "FillExtrusionShader",
    buffers: FILL_EXTRUSION_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS, FILL_EXTRUSION_DECIMALS_ED, FEATURE, GROUND_HEIGHT, FILL_EXTRUSION_ROOF],
    instance_attributes: &[],
    textures: &[ELEVATION_COLORS, SHADOW_MAP, ROW_TEXTURE],
    properties: FILL_EXTRUSION_ROOF_PROPERTIES,
    defines: FILL_EXTRUSION_COLOR_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION)
        .msl(&msl::FILL_EXTRUSION)
        .hlsl(&hlsl::FILL_EXTRUSION)
        .glsl(&glsl::FILL_EXTRUSION)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_ES)
        .defines(FILL_EXTRUSION_DEFINES),
};

pub static FILL_EXTRUSION_BUFFER: Program = Program {
    name: "FillExtrusionBufferShader",
    buffers: &[FILL_EXTRUSION_BUFFERS[0], FILL_EXTRUSION_BUFFERS[1], ROW_BUFFER],
    textures: &[ELEVATION_COLORS, SHADOW_MAP],
    sources: FILL_EXTRUSION
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionBufferShader.br")),
    ..FILL_EXTRUSION
};

pub static FILL_EXTRUSION_INSTANCED: Program = Program {
    name: "FillExtrusionInstancedShader",
    buffers: FILL_EXTRUSION_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[
        FILL_EXTRUSION_OUTLINE_POS,
        FILL_EXTRUSION_DECIMALS_ED,
        FEATURE,
        FILL_EXTRUSION_NEXT_OUTLINE_POS,
        FILL_EXTRUSION_NEXT_DECIMALS_ED,
        WALL_GROUND,
        FILL_EXTRUSION_ROOF,
    ],
    textures: &[ELEVATION_COLORS, SHADOW_MAP, ROW_TEXTURE],
    properties: FILL_EXTRUSION_PROPERTIES,
    defines: FILL_EXTRUSION_COLOR_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION_INSTANCED)
        .msl(&msl::FILL_EXTRUSION_INSTANCED)
        .hlsl(&hlsl::FILL_EXTRUSION_INSTANCED)
        .glsl(&glsl::FILL_EXTRUSION_INSTANCED)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionInstancedShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_INSTANCED_ES)
        .defines(FILL_EXTRUSION_DEFINES),
};

pub static FILL_EXTRUSION_INSTANCED_BUFFER: Program = Program {
    name: "FillExtrusionInstancedBufferShader",
    buffers: &[FILL_EXTRUSION_BUFFERS[0], FILL_EXTRUSION_BUFFERS[1], ROW_BUFFER],
    textures: &[ELEVATION_COLORS, SHADOW_MAP],
    sources: FILL_EXTRUSION_INSTANCED
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionInstancedBufferShader.br")),
    ..FILL_EXTRUSION_INSTANCED
};

/// The walls of [`FILL_EXTRUSION_INSTANCED`] with every attribute per
/// vertex, for walls whose quads are in the vertex buffer.
pub static FILL_EXTRUSION_WALL: Program = Program {
    name: "FillExtrusionWallShader",
    buffers: FILL_EXTRUSION_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[
        POS,
        FILL_EXTRUSION_OUTLINE_POS,
        FILL_EXTRUSION_DECIMALS_ED,
        FEATURE,
        FILL_EXTRUSION_NEXT_OUTLINE_POS,
        FILL_EXTRUSION_NEXT_DECIMALS_ED,
        WALL_GROUND,
        FILL_EXTRUSION_ROOF,
    ],
    instance_attributes: &[],
    textures: &[ELEVATION_COLORS, SHADOW_MAP, ROW_TEXTURE],
    properties: FILL_EXTRUSION_PROPERTIES,
    defines: FILL_EXTRUSION_COLOR_DEFINES,
    // The instanced walls' text with every attribute per vertex, used when
    // walls draw as indexed quads (devices without storage-buffer vertex
    // pulling or CPU rasterizers).
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION_INSTANCED)
        .msl(&msl::FILL_EXTRUSION_INSTANCED)
        .hlsl(&hlsl::FILL_EXTRUSION_INSTANCED)
        .glsl(&glsl::FILL_EXTRUSION_INSTANCED)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionInstancedShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_INSTANCED_ES)
        .defines(FILL_EXTRUSION_DEFINES),
};

pub static FILL_EXTRUSION_WALL_BUFFER: Program = Program {
    name: "FillExtrusionWallBufferShader",
    buffers: &[FILL_EXTRUSION_BUFFERS[0], FILL_EXTRUSION_BUFFERS[1], ROW_BUFFER],
    textures: &[ELEVATION_COLORS, SHADOW_MAP],
    sources: FILL_EXTRUSION_WALL
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionInstancedBufferShader.br")),
    ..FILL_EXTRUSION_WALL
};

/// Unified flat-roof + wall mesh drawn from storage buffers without vertex
/// attributes: a vertex reads its outline vertex (and next vertex for walls)
/// and paint values by index.
pub static FILL_EXTRUSION_PULLED: Program = Program {
    name: "FillExtrusionPulledShader",
    buffers: &[
        FILL_EXTRUSION_BUFFERS[0],
        FILL_EXTRUSION_BUFFERS[1],
        ProgramBuffer::vertices("wallVertices", 0, VertexWord::Uint),
        ProgramBuffer::vertices("featureRows", 1, VertexWord::Float4).only_in(Variants::PerVertex),
        ProgramBuffer::vertices("wallHeights", 2, VertexWord::Float).only_in(Variants::Standing),
    ],
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[],
    instance_attributes: &[],
    textures: &[ELEVATION_COLORS, SHADOW_MAP],
    properties: FILL_EXTRUSION_PULLED_PROPERTIES,
    defines: FILL_EXTRUSION_PULLED_DEFINES,
    // No GL ES, whose vertex stages read no storage buffers.
    sources: Sources::NONE
        .vertex_prelude(&rows::BUFFER)
        .wgsl(&wgsl::FILL_EXTRUSION_PULLED)
        .msl(&msl::FILL_EXTRUSION_PULLED)
        .hlsl(&hlsl::FILL_EXTRUSION_PULLED)
        .glsl(&glsl::FILL_EXTRUSION_PULLED)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionPulledShader.br"))
        .defines(FILL_EXTRUSION_UNIFIED_TEXT_DEFINES),
};

/// Unified flat-roof + wall mesh with compact per-vertex attributes for
/// backends without storage-buffer vertex pulling (WebGL 2 / OpenGL ES).
pub static FILL_EXTRUSION_UNIFIED: Program = Program {
    name: "FillExtrusionUnifiedShader",
    buffers: FILL_EXTRUSION_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS, FILL_EXTRUSION_NORMAL_T, UNIFIED_GROUND],
    instance_attributes: &[],
    textures: &[ELEVATION_COLORS, SHADOW_MAP, ROW_TEXTURE],
    properties: FILL_EXTRUSION_PULLED_PROPERTIES,
    defines: FILL_EXTRUSION_PULLED_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION_UNIFIED)
        .msl(&msl::FILL_EXTRUSION_UNIFIED)
        .hlsl(&hlsl::FILL_EXTRUSION_UNIFIED)
        .glsl(&glsl::FILL_EXTRUSION_UNIFIED)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionUnifiedShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_UNIFIED_ES)
        .defines(FILL_EXTRUSION_UNIFIED_TEXT_DEFINES),
};

pub static FILL_EXTRUSION_PATTERN: Program = Program {
    name: "FillExtrusionPatternShader",
    buffers: FILL_EXTRUSION_PATTERN_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS, FILL_EXTRUSION_DECIMALS_ED, FEATURE, GROUND_HEIGHT, FILL_EXTRUSION_ROOF],
    instance_attributes: &[],
    textures: &[IMAGE, SHADOW_MAP, ROW_TEXTURE],
    properties: FILL_EXTRUSION_PATTERN_PROPERTIES,
    defines: FILL_EXTRUSION_PATTERN_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION_PATTERN)
        .msl(&msl::FILL_EXTRUSION_PATTERN)
        .hlsl(&hlsl::FILL_EXTRUSION_PATTERN)
        .glsl(&glsl::FILL_EXTRUSION_PATTERN)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionPatternShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_PATTERN_ES)
        .defines(FILL_EXTRUSION_DEFINES),
};

pub static FILL_EXTRUSION_PATTERN_BUFFER: Program = Program {
    name: "FillExtrusionPatternBufferShader",
    buffers: &[
        FILL_EXTRUSION_PATTERN_BUFFERS[0],
        FILL_EXTRUSION_PATTERN_BUFFERS[1],
        FILL_EXTRUSION_PATTERN_BUFFERS[2],
        ROW_BUFFER,
    ],
    textures: &[IMAGE, SHADOW_MAP],
    sources: FILL_EXTRUSION_PATTERN
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionPatternBufferShader.br")),
    ..FILL_EXTRUSION_PATTERN
};

pub static FILL_EXTRUSION_PATTERN_INSTANCED: Program = Program {
    name: "FillExtrusionPatternInstancedShader",
    buffers: FILL_EXTRUSION_PATTERN_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[
        FILL_EXTRUSION_OUTLINE_POS,
        FILL_EXTRUSION_DECIMALS_ED,
        FEATURE,
        FILL_EXTRUSION_NEXT_OUTLINE_POS,
        FILL_EXTRUSION_NEXT_DECIMALS_ED,
        WALL_GROUND,
        FILL_EXTRUSION_ROOF,
    ],
    textures: &[IMAGE, SHADOW_MAP, ROW_TEXTURE],
    properties: FILL_EXTRUSION_PATTERN_PROPERTIES,
    defines: FILL_EXTRUSION_PATTERN_DEFINES,
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .msl(&msl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .hlsl(&hlsl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .glsl(&glsl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionPatternInstancedShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_PATTERN_INSTANCED_ES)
        .defines(FILL_EXTRUSION_DEFINES),
};

pub static FILL_EXTRUSION_PATTERN_INSTANCED_BUFFER: Program = Program {
    name: "FillExtrusionPatternInstancedBufferShader",
    buffers: &[
        FILL_EXTRUSION_PATTERN_BUFFERS[0],
        FILL_EXTRUSION_PATTERN_BUFFERS[1],
        FILL_EXTRUSION_PATTERN_BUFFERS[2],
        ROW_BUFFER,
    ],
    textures: &[IMAGE, SHADOW_MAP],
    sources: FILL_EXTRUSION_PATTERN_INSTANCED
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionPatternInstancedBufferShader.br")),
    ..FILL_EXTRUSION_PATTERN_INSTANCED
};

/// [`FILL_EXTRUSION_WALL`] of the pattern walls.
pub static FILL_EXTRUSION_PATTERN_WALL: Program = Program {
    name: "FillExtrusionPatternWallShader",
    buffers: FILL_EXTRUSION_PATTERN_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[
        POS,
        FILL_EXTRUSION_OUTLINE_POS,
        FILL_EXTRUSION_DECIMALS_ED,
        FEATURE,
        FILL_EXTRUSION_NEXT_OUTLINE_POS,
        FILL_EXTRUSION_NEXT_DECIMALS_ED,
        WALL_GROUND,
        FILL_EXTRUSION_ROOF,
    ],
    instance_attributes: &[],
    textures: &[IMAGE, SHADOW_MAP, ROW_TEXTURE],
    properties: FILL_EXTRUSION_PATTERN_PROPERTIES,
    defines: FILL_EXTRUSION_PATTERN_DEFINES,
    // As `FILL_EXTRUSION_WALL`.
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .msl(&msl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .hlsl(&hlsl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .glsl(&glsl::FILL_EXTRUSION_PATTERN_INSTANCED)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionPatternInstancedShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_PATTERN_INSTANCED_ES)
        .defines(FILL_EXTRUSION_DEFINES),
};

pub static FILL_EXTRUSION_PATTERN_WALL_BUFFER: Program = Program {
    name: "FillExtrusionPatternWallBufferShader",
    buffers: &[
        FILL_EXTRUSION_PATTERN_BUFFERS[0],
        FILL_EXTRUSION_PATTERN_BUFFERS[1],
        FILL_EXTRUSION_PATTERN_BUFFERS[2],
        ROW_BUFFER,
    ],
    textures: &[IMAGE, SHADOW_MAP],
    sources: FILL_EXTRUSION_PATTERN_WALL
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionPatternInstancedBufferShader.br")),
    ..FILL_EXTRUSION_PATTERN_WALL
};

/// The ground's occlusion around the walls of [`FILL_EXTRUSION_INSTANCED`]:
/// an instance is a wall, and draws a quad on the ground around it. Its
/// draws into the layer's target keep, at each pixel, the occlusion of the
/// nearest wall, and those of its resolve variant (`OCCLUSION_RESOLVE`)
/// darken the frame by what the target holds at their pixels.
pub static FILL_EXTRUSION_GROUND_OCCLUSION: Program = Program {
    name: "FillExtrusionGroundOcclusionShader",
    buffers: FILL_EXTRUSION_GROUND_OCCLUSION_BUFFERS,
    paint_params: Some(Stages::Fragment),
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[
        FILL_EXTRUSION_OUTLINE_POS,
        FILL_EXTRUSION_DECIMALS_ED,
        FEATURE,
        FILL_EXTRUSION_NEXT_OUTLINE_POS,
    ],
    textures: &[GROUND_OCCLUSION, ProgramTexture::UNUSED, ROW_TEXTURE],
    properties: &[Property::new("base"), Property::new("height"), Property::new("opacity")],
    defines: &[PARTIAL_TILE_DEFINE, OCCLUSION_RESOLVE_DEFINE, "SOURCE_ROWS"],
    sources: Sources::NONE
        .vertex_prelude(&rows::TEXTURE)
        .wgsl(&wgsl::FILL_EXTRUSION_GROUND_OCCLUSION)
        .msl(&msl::FILL_EXTRUSION_GROUND_OCCLUSION)
        .hlsl(&hlsl::FILL_EXTRUSION_GROUND_OCCLUSION)
        .glsl(&glsl::FILL_EXTRUSION_GROUND_OCCLUSION)
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionGroundOcclusionShader.br"))
        .glsl_es(&glsl::FILL_EXTRUSION_GROUND_OCCLUSION_ES)
        .defines(&[PARTIAL_TILE_DEFINE, "SOURCE_ROWS"]),
};

pub static FILL_EXTRUSION_GROUND_OCCLUSION_BUFFER: Program = Program {
    name: "FillExtrusionGroundOcclusionBufferShader",
    buffers: &[FILL_EXTRUSION_GROUND_OCCLUSION_BUFFERS[0], FILL_EXTRUSION_GROUND_OCCLUSION_BUFFERS[1], ROW_BUFFER],
    textures: &[GROUND_OCCLUSION],
    sources: FILL_EXTRUSION_GROUND_OCCLUSION
        .sources
        .vertex_prelude(&rows::BUFFER)
        .without_glsl_es()
        .spirv(mln_gfx::include_spirv!("../../spirv/FillExtrusionGroundOcclusionBufferShader.br")),
    ..FILL_EXTRUSION_GROUND_OCCLUSION
};
