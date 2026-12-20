//! The heatmaps' programs.

use mln_engine::draw::POS;
use mln_engine::draw::ground::{GROUND_DEPTH, GROUND_HEIGHT};
use mln_gfx::gfx_types::AttributeDataType::{Float2, Float4, Short2};
use mln_gfx::shaders::program::{
    Attribute, Define, Program, ProgramBuffer, ProgramTexture, Projection, Property, Stages, Variants,
};
use mln_gfx::shaders::source::Sources;

use super::ubo::{HeatmapDrawableUBO, HeatmapEvaluatedPropsUBO, HeatmapTexturePropsUBO};
use super::{glsl, hlsl, msl, wgsl};
use crate::layers::point_grid::EXTRUDE;
use crate::shaders::IMAGE;

const HEATMAP_BUFFERS: &[ProgramBuffer] = &[
    ProgramBuffer::storage::<HeatmapDrawableUBO>("drawableVector", Stages::Vertex),
    ProgramBuffer::uniform::<HeatmapEvaluatedPropsUBO>("props", 0, Stages::Both),
];

const HEATMAP_ATTRIBUTES: &[Attribute] =
    &[POS, Attribute::new("weight", Float2), Attribute::new("radius", Float2), GROUND_HEIGHT];

const HEATMAP_PROPERTIES: &[Property] = &[Property::new("weight"), Property::new("radius")];

pub static HEATMAP: Program = Program {
    name: "HeatmapShader",
    buffers: HEATMAP_BUFFERS,
    paint_params: None,
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: HEATMAP_ATTRIBUTES,
    instance_attributes: &[],
    textures: &[],
    properties: HEATMAP_PROPERTIES,
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::HEATMAP)
        .msl(&msl::HEATMAP)
        .hlsl(&hlsl::HEATMAP)
        .glsl(&glsl::HEATMAP)
        .spirv(mln_gfx::include_spirv!("../../spirv/HeatmapShader.br"))
        .glsl_es(&glsl::HEATMAP_ES),
};

/// Draws each heatmap kernel as an instanced 3 by 3 grid whose per-vertex
/// `extrude` coordinates curve over the globe, reading each point's position
/// and paint attributes per instance from the bucket's quad buffers.
pub static HEATMAP_GRID: Program = Program {
    name: "HeatmapGridShader",
    buffers: HEATMAP_BUFFERS,
    paint_params: None,
    projection: Projection::PerDraw,
    clip_layer_depth: false,
    attributes: &[EXTRUDE],
    instance_attributes: HEATMAP_ATTRIBUTES,
    textures: &[],
    properties: HEATMAP_PROPERTIES,
    defines: &[],
    sources: Sources::NONE
        .wgsl(&wgsl::HEATMAP_GRID)
        .msl(&msl::HEATMAP_GRID)
        .hlsl(&hlsl::HEATMAP_GRID)
        .glsl(&glsl::HEATMAP_GRID)
        .spirv(mln_gfx::include_spirv!("../../spirv/HeatmapGridShader.br"))
        .glsl_es(&glsl::HEATMAP_GRID_ES),
};

const SHAPES_DEFINE: &str = "HEATMAP_SHAPES";
pub(crate) const SHAPES: Define = HEATMAP_TEXTURE.define(SHAPES_DEFINE);

/// The kernels add heat in screen space. Fog the ramp color at the ground
/// depth under each pixel, including pixels where the density is zero.
///
/// For coarse textures, add the cubic Lagrange correction along each axis
/// before mapping density to color. The inner two weights of the four-point
/// interpolant have the same ratio as linear interpolation, so both axes
/// share the central bilinear sample. Omitting the product of the two
/// corrections saves the four corner samples.
///
/// Points contribute only nonnegative red values. At zero the outer
/// weights can only lower the result, which the ramp clamps to zero.
/// Shapes can have signed contributions in the other channels.
pub static HEATMAP_TEXTURE: Program = Program {
    name: "HeatmapTextureShader",
    buffers: &[ProgramBuffer::uniform::<HeatmapTexturePropsUBO>("ubo", 0, Stages::Both)],
    paint_params: Some(Stages::Both),
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[POS],
    instance_attributes: &[],
    textures: &[
        IMAGE,
        ProgramTexture::new("color_ramp", Stages::Fragment),
        ProgramTexture { stages: Stages::Fragment, ..GROUND_DEPTH },
    ],
    properties: &[],
    defines: &[SHAPES_DEFINE],
    sources: Sources::NONE
        .wgsl(&wgsl::HEATMAP_TEXTURE)
        .msl(&msl::HEATMAP_TEXTURE)
        .hlsl(&hlsl::HEATMAP_TEXTURE)
        .glsl(&glsl::HEATMAP_TEXTURE)
        .spirv(mln_gfx::include_spirv!("../../spirv/HeatmapTextureShader.br"))
        .glsl_es(&glsl::HEATMAP_TEXTURE_ES)
        .defines(&[SHAPES_DEFINE]),
};

const POLYGON_DEFINE: &str = "HEATMAP_POLYGON";

/// The variant of [`HEATMAP_SHAPE`] that draws polygons' fills and
/// boundaries, reading Owen's T from the integral table. Without it, the
/// shader draws line segments in closed form and binds no texture.
pub(crate) const POLYGON: Define = HEATMAP_SHAPE.define(POLYGON_DEFINE);

/// Draws the instanced shape templates: line segments by default, and
/// polygons' fills and boundaries with the `HEATMAP_POLYGON` define.
pub static HEATMAP_SHAPE: Program = Program {
    name: "HeatmapShapeShader",
    attributes: &[Attribute::new("corner", Short2)],
    instance_attributes: &[
        Attribute::new("start_pos", Short2),
        Attribute::new("end_pos", Short2),
        Attribute::new("third_pos", Short2),
        Attribute::new("neighbor_pos", Short2).only_in(Variants::Standing),
        Attribute::new("weight", Float2),
        Attribute::new("radius", Float2),
        Attribute::new("ground_height", Float4).only_in(Variants::Standing),
    ],
    textures: &[ProgramTexture::new("integral", Stages::Fragment).only_in(Variants::Defined(POLYGON_DEFINE))],
    defines: &[POLYGON_DEFINE],
    sources: Sources::NONE
        .wgsl(&wgsl::HEATMAP_SHAPE)
        .msl(&msl::HEATMAP_SHAPE)
        .hlsl(&hlsl::HEATMAP_SHAPE)
        .glsl(&glsl::HEATMAP_SHAPE)
        .spirv(mln_gfx::include_spirv!("../../spirv/HeatmapShapeShader.br"))
        .glsl_es(&glsl::HEATMAP_SHAPE_ES),
    ..HEATMAP
};
