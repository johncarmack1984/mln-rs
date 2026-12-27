//! The shader program and draw block layout for `org.maplibre.mlnrs.plugin.location-puck`.

use core::mem::offset_of;

use bytemuck::{Pod, Zeroable};
#[cfg(feature = "glsl-es")]
use mln_plugin::GlslEsSource;
#[cfg(target_vendor = "apple")]
use mln_plugin::MslSource;
#[cfg(feature = "wgsl")]
use mln_plugin::WgslSource;
#[cfg(feature = "glsl-es")]
use mln_plugin::shaders::GROUND_VISIBILITY_GLSL;
#[cfg(target_vendor = "apple")]
use mln_plugin::shaders::GROUND_VISIBILITY_MSL;
#[cfg(feature = "wgsl")]
use mln_plugin::shaders::GROUND_VISIBILITY_WGSL;
use mln_plugin::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMember, BlockMemberType, BufferDesc, BufferKind, Host, Program,
    ProgramDesc, ProjectionUniforms, Result, ShaderStages, TextureDesc, TextureRead, Variants,
};

#[cfg(feature = "glsl-es")]
use crate::glsl;
#[cfg(target_vendor = "apple")]
use crate::msl;
#[cfg(feature = "wgsl")]
use crate::wgsl;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct PartDraw {
    pub(crate) style: [f32; 4],
    pub(crate) fill: [f32; 4],
    pub(crate) border: [f32; 4],
    pub(crate) ground: [f32; 4],
    pub(crate) globe_axes: [f32; 4],
    pub(crate) center: [f32; 2],
    pub(crate) axis_x: [f32; 2],
    pub(crate) axis_y: [f32; 2],
    pub(crate) pad1: f32,
    pub(crate) pad2: f32,
}

pub(crate) fn create_program(host: &Host<'_>) -> Result<Program> {
    let members = [
        BlockMember::new("style", BlockMemberType::Vec4, offset_of!(PartDraw, style) as u32),
        BlockMember::new("fill", BlockMemberType::Vec4, offset_of!(PartDraw, fill) as u32),
        BlockMember::new("border", BlockMemberType::Vec4, offset_of!(PartDraw, border) as u32),
        BlockMember::new("ground", BlockMemberType::Vec4, offset_of!(PartDraw, ground) as u32),
        BlockMember::new("globe_axes", BlockMemberType::Vec4, offset_of!(PartDraw, globe_axes) as u32),
        BlockMember::new("center", BlockMemberType::Vec2, offset_of!(PartDraw, center) as u32),
        BlockMember::new("axis_x", BlockMemberType::Vec2, offset_of!(PartDraw, axis_x) as u32),
        BlockMember::new("axis_y", BlockMemberType::Vec2, offset_of!(PartDraw, axis_y) as u32),
        BlockMember::new("pad1", BlockMemberType::Float, offset_of!(PartDraw, pad1) as u32),
        BlockMember::new("pad2", BlockMemberType::Float, offset_of!(PartDraw, pad2) as u32),
    ];
    let buffers = [BufferDesc {
        name: "drawableVector",
        kind: BufferKind::Storage,
        slot: 0,
        stages: ShaderStages::Vertex,
        variants: Variants::All,
        block: Some(BlockDesc { name: "PartDraw", byte_size: size_of::<PartDraw>() as u32, members: &members }),
        storage_stride: size_of::<PartDraw>() as u32,
    }];
    let attributes = [AttributeDesc::new("pos", AttributeFormat::Short2)];
    let textures = [
        TextureDesc {
            name: "sprite_tex",
            read: TextureRead::Filtered,
            stages: ShaderStages::Fragment,
            variants: Variants::All,
        },
        TextureDesc {
            name: "ground_depth",
            read: TextureRead::Texels,
            stages: ShaderStages::Vertex,
            variants: Variants::Standing,
        },
    ];
    #[cfg(feature = "wgsl")]
    let wgsl_vert = format!("{GROUND_VISIBILITY_WGSL}{}", wgsl::VERTEX);
    #[cfg(target_vendor = "apple")]
    let msl_src = format!("{GROUND_VISIBILITY_MSL}{}", msl::SOURCE);
    #[cfg(windows)]
    let hlsl_vertex = format!("{}{}", mln_plugin::shaders::GROUND_VISIBILITY_HLSL, crate::hlsl::LOCATION_PUCK.vertex);
    #[cfg(feature = "glsl-es")]
    let glsl_vert = format!("{GROUND_VISIBILITY_GLSL}{}", glsl::VERTEX);
    #[cfg(feature = "glsl-es")]
    let highp_samplers = ["ground_depth"];

    host.create_program(&ProgramDesc {
        name: "LocationPuckShader",
        buffers: &buffers,
        paint_params: Some(ShaderStages::Both),
        projection: ProjectionUniforms::PerDraw,
        clip_layer_depth: false,
        attributes: &attributes,
        instance_attributes: &[],
        textures: &textures,
        properties: &[],
        #[cfg(feature = "wgsl")]
        wgsl: Some(WgslSource { vertex: &wgsl_vert, fragment: wgsl::FRAGMENT, prelude: wgsl::PRELUDE }),
        #[cfg(not(feature = "wgsl"))]
        wgsl: None,
        #[cfg(target_vendor = "apple")]
        msl: Some(MslSource {
            vertex_main_function: "vertexMain",
            fragment_main_function: "fragmentMain",
            source: &msl_src,
            fast_math: true,
        }),
        #[cfg(not(target_vendor = "apple"))]
        msl: None,
        #[cfg(windows)]
        hlsl: Some(mln_plugin::HlslSource { vertex: &hlsl_vertex, ..crate::hlsl::LOCATION_PUCK }),
        #[cfg(not(windows))]
        hlsl: None,
        spirv: mln_plugin::include_spirv!("shader.br"),
        #[cfg(feature = "glsl-es")]
        glsl_es: Some(GlslEsSource {
            vertex: &glsl_vert,
            fragment: glsl::FRAGMENT,
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &highp_samplers,
        }),
        #[cfg(not(feature = "glsl-es"))]
        glsl_es: None,
    })
}
