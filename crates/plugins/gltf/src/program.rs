//! Shader programs and uniform block layouts for `org.maplibre.gltf`.

use core::mem::offset_of;

use bytemuck::{Pod, Zeroable};
#[cfg(not(target_family = "wasm"))]
use mln_plugin::GlslSource;
#[cfg(target_vendor = "apple")]
use mln_plugin::MslSource;
#[cfg(windows)]
use mln_plugin::shaders::SHADOW_SAMPLE_HLSL;
#[cfg(target_vendor = "apple")]
use mln_plugin::shaders::SHADOW_SAMPLE_MSL;
use mln_plugin::shaders::{SHADOW_SAMPLE_GLSL, SHADOW_SAMPLE_WGSL, SHADOWS_DEFINE};
use mln_plugin::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMember, BlockMemberType, BufferDesc, BufferKind, GlslEsSource,
    Host, Program, ProgramDesc, ProjectionUniforms, Result, ShaderStages, TextureDesc, TextureRead, TextureSlot,
    Variants, WgslSource,
};

#[cfg(target_vendor = "apple")]
use crate::msl;
use crate::{glsl, wgsl};

/// Define passed to `GltfShader` for opaque depth-prepass and shadow-caster draws
/// so they skip color/lighting work and preserve early-Z.
pub(crate) const DEPTH_ONLY_DEFINE: &str = "DEPTH_ONLY";

/// Per-draw storage block (`drawableVector`, read by both vertex and fragment stages).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GltfDrawableUbo {
    /// Linear RGBA base color factor from the glTF material.
    pub(crate) base_color_factor: [f32; 4],
    /// `xyz` = linear emissive factor, `w` = alpha test cutoff for `ALPHA_MODE_MASK`.
    pub(crate) emissive_and_cutoff: [f32; 4],
    /// Binder zoom interpolation factors: `[heading_t, pitch_t, roll_t, scale_t]`.
    pub(crate) interp_a: [f32; 4],
    /// `[altitude_t, color_t, globe_extrude_scale, height_tile_units_per_meter]`.
    pub(crate) interp_b: [f32; 4],
    /// `0` = OPAQUE, `1` = MASK, `2` = BLEND.
    pub(crate) alpha_mode: i32,
    /// Non-zero when `KHR_materials_unlit` is active on this primitive.
    pub(crate) unlit: i32,
    /// Non-zero when a base-color texture is bound.
    pub(crate) has_texture: i32,
    /// The tile units that a logical pixel spans at the tile's zoom.
    pub(crate) pixels_to_tile_units: f32,
    /// `[u_offset, v_offset, u_scale, v_scale]` for flat Mercator tile shadow coordinates.
    pub(crate) shadow_flat: [f32; 4],
    /// `[origin_u, origin_v, origin_z, 0.0]` for globe anchor-relative shadow coordinates.
    pub(crate) shadow_globe: [f32; 4],
}

/// Layer-wide uniform block (`props`, shared by every draw of the layer in a frame).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GltfPropsUbo {
    /// Premultiplied sRGB tint from constant `model-color`.
    pub(crate) color: [f32; 4],
    /// `xyz` = directional light direction in `(East, South, Up)`, `w` = light intensity.
    pub(crate) light_dir: [f32; 4],
    /// `xyz` = directional light direction in globe unit-sphere frame, `w` = effective layer opacity.
    pub(crate) globe_light_dir: [f32; 4],
    /// `xyz` = linear light RGB color, `w` = unused.
    pub(crate) light_color: [f32; 4],
    pub(crate) heading: f32,
    pub(crate) pitch: f32,
    pub(crate) roll: f32,
    pub(crate) scale: f32,
    pub(crate) altitude: f32,
    /// `0` = `"meters"`, `1` = `"viewport"`.
    pub(crate) scale_mode: i32,
    pub(crate) pad1: f32,
    pub(crate) pad2: f32,
    /// `[intensity, normal_bias_m, depth_bias, slope_bias]` when shadows are active.
    pub(crate) shadow_params: [f32; 4],
    /// `[shear_u, shear_v, z_scale, z_offset]` for flat Mercator elevation terms.
    pub(crate) shadow_flat_z: [f32; 4],
    /// Rows 0..2 of the globe shadow linear 3×3 transform (`w = 0`).
    pub(crate) shadow_globe_row0: [f32; 4],
    pub(crate) shadow_globe_row1: [f32; 4],
    pub(crate) shadow_globe_row2: [f32; 4],
}

const _: () = {
    assert!(size_of::<GltfDrawableUbo>() == 112);
    assert!(size_of::<GltfPropsUbo>() == 176);
};

#[derive(Clone, Debug)]
pub(crate) struct GltfPrograms {
    pub(crate) program: Program,
    pub(crate) base_color_slot: TextureSlot,
    pub(crate) shadow_map_slot: TextureSlot,
}

pub(crate) fn create_programs(host: &Host<'_>) -> Result<GltfPrograms> {
    let drawable_members = [
        BlockMember::new(
            "base_color_factor",
            BlockMemberType::Vec4,
            offset_of!(GltfDrawableUbo, base_color_factor) as u32,
        ),
        BlockMember::new(
            "emissive_and_cutoff",
            BlockMemberType::Vec4,
            offset_of!(GltfDrawableUbo, emissive_and_cutoff) as u32,
        ),
        BlockMember::new("interp_a", BlockMemberType::Vec4, offset_of!(GltfDrawableUbo, interp_a) as u32),
        BlockMember::new("interp_b", BlockMemberType::Vec4, offset_of!(GltfDrawableUbo, interp_b) as u32),
        BlockMember::new("alpha_mode", BlockMemberType::Int, offset_of!(GltfDrawableUbo, alpha_mode) as u32),
        BlockMember::new("unlit", BlockMemberType::Int, offset_of!(GltfDrawableUbo, unlit) as u32),
        BlockMember::new("has_texture", BlockMemberType::Int, offset_of!(GltfDrawableUbo, has_texture) as u32),
        BlockMember::new(
            "pixels_to_tile_units",
            BlockMemberType::Float,
            offset_of!(GltfDrawableUbo, pixels_to_tile_units) as u32,
        ),
        BlockMember::new("shadow_flat", BlockMemberType::Vec4, offset_of!(GltfDrawableUbo, shadow_flat) as u32),
        BlockMember::new("shadow_globe", BlockMemberType::Vec4, offset_of!(GltfDrawableUbo, shadow_globe) as u32),
    ];

    let props_members = [
        BlockMember::new("color", BlockMemberType::Vec4, offset_of!(GltfPropsUbo, color) as u32),
        BlockMember::new("light_dir", BlockMemberType::Vec4, offset_of!(GltfPropsUbo, light_dir) as u32),
        BlockMember::new("globe_light_dir", BlockMemberType::Vec4, offset_of!(GltfPropsUbo, globe_light_dir) as u32),
        BlockMember::new("light_color", BlockMemberType::Vec4, offset_of!(GltfPropsUbo, light_color) as u32),
        BlockMember::new("heading", BlockMemberType::Float, offset_of!(GltfPropsUbo, heading) as u32),
        BlockMember::new("pitch", BlockMemberType::Float, offset_of!(GltfPropsUbo, pitch) as u32),
        BlockMember::new("roll", BlockMemberType::Float, offset_of!(GltfPropsUbo, roll) as u32),
        BlockMember::new("scale", BlockMemberType::Float, offset_of!(GltfPropsUbo, scale) as u32),
        BlockMember::new("altitude", BlockMemberType::Float, offset_of!(GltfPropsUbo, altitude) as u32),
        BlockMember::new("scale_mode", BlockMemberType::Int, offset_of!(GltfPropsUbo, scale_mode) as u32),
        BlockMember::new("pad1", BlockMemberType::Float, offset_of!(GltfPropsUbo, pad1) as u32),
        BlockMember::new("pad2", BlockMemberType::Float, offset_of!(GltfPropsUbo, pad2) as u32),
        BlockMember::new("shadow_params", BlockMemberType::Vec4, offset_of!(GltfPropsUbo, shadow_params) as u32),
        BlockMember::new("shadow_flat_z", BlockMemberType::Vec4, offset_of!(GltfPropsUbo, shadow_flat_z) as u32),
        BlockMember::new(
            "shadow_globe_row0",
            BlockMemberType::Vec4,
            offset_of!(GltfPropsUbo, shadow_globe_row0) as u32,
        ),
        BlockMember::new(
            "shadow_globe_row1",
            BlockMemberType::Vec4,
            offset_of!(GltfPropsUbo, shadow_globe_row1) as u32,
        ),
        BlockMember::new(
            "shadow_globe_row2",
            BlockMemberType::Vec4,
            offset_of!(GltfPropsUbo, shadow_globe_row2) as u32,
        ),
    ];

    let buffers = [
        BufferDesc {
            name: "drawableVector",
            kind: BufferKind::Storage,
            slot: 0,
            stages: ShaderStages::Both,
            variants: Variants::All,
            block: Some(BlockDesc {
                name: "GltfDrawableUBO",
                byte_size: size_of::<GltfDrawableUbo>() as u32,
                members: &drawable_members,
            }),
            storage_stride: size_of::<GltfDrawableUbo>() as u32,
        },
        BufferDesc {
            name: "props",
            kind: BufferKind::Uniform,
            slot: 1,
            stages: ShaderStages::Both,
            variants: Variants::All,
            block: Some(BlockDesc {
                name: "GltfPropsUBO",
                byte_size: size_of::<GltfPropsUbo>() as u32,
                members: &props_members,
            }),
            storage_stride: 0,
        },
    ];

    let attributes = [
        AttributeDesc::new("pos_u", AttributeFormat::Float4),
        AttributeDesc::new("normal_v", AttributeFormat::Float4),
        AttributeDesc::new("vertex_color", AttributeFormat::UByte4Normalized),
    ];

    let instance_attributes = [
        AttributeDesc::new("anchor", AttributeFormat::Short2),
        AttributeDesc::new("ground_frame", AttributeFormat::Float4),
        AttributeDesc::new("heading", AttributeFormat::Float2),
        AttributeDesc::new("pitch", AttributeFormat::Float2),
        AttributeDesc::new("roll", AttributeFormat::Float2),
        AttributeDesc::new("scale", AttributeFormat::Float2),
        AttributeDesc::new("altitude", AttributeFormat::Float2),
        AttributeDesc::new("color", AttributeFormat::Float4),
        AttributeDesc::standing("ground_height", AttributeFormat::Float),
    ];

    let textures = [
        TextureDesc {
            name: "base_color",
            read: TextureRead::Filtered,
            stages: ShaderStages::Fragment,
            variants: Variants::All,
        },
        TextureDesc {
            name: "shadow_map",
            read: TextureRead::DepthCompare,
            stages: ShaderStages::Fragment,
            variants: Variants::Defined(SHADOWS_DEFINE),
        },
    ];

    let properties = ["heading", "pitch", "roll", "scale", "altitude", "color"];

    let wgsl_fragment = format!("{SHADOW_SAMPLE_WGSL}{}", wgsl::FRAGMENT);
    #[cfg(windows)]
    let hlsl_fragment = format!("{SHADOW_SAMPLE_HLSL}{}", crate::hlsl::GLTF.fragment);
    let glsl_fragment = format!("{SHADOW_SAMPLE_GLSL}{}", glsl::FRAGMENT);
    #[cfg(target_vendor = "apple")]
    let msl_source = format!("{SHADOW_SAMPLE_MSL}{}", msl::SOURCE);
    #[cfg(target_vendor = "apple")]
    let msl = Some(MslSource {
        vertex_main_function: "vertexMain",
        fragment_main_function: "fragmentMain",
        source: &msl_source,
        fast_math: true,
    });
    #[cfg(not(target_vendor = "apple"))]
    let msl = None;

    #[cfg(not(target_family = "wasm"))]
    let glsl = Some(GlslSource { vertex: glsl::VERTEX, fragment: &glsl_fragment });
    #[cfg(target_family = "wasm")]
    let glsl = None;

    let program = host.create_program(&ProgramDesc {
        name: "GltfShader",
        buffers: &buffers,
        paint_params: Some(ShaderStages::Vertex),
        projection: ProjectionUniforms::PerDraw,
        attributes: &attributes,
        instance_attributes: &instance_attributes,
        textures: &textures,
        properties: &properties,
        wgsl: Some(WgslSource { vertex: wgsl::VERTEX, fragment: &wgsl_fragment, prelude: wgsl::PRELUDE }),
        msl,
        #[cfg(windows)]
        hlsl: Some(mln_plugin::HlslSource { fragment: &hlsl_fragment, ..crate::hlsl::GLTF }),
        #[cfg(not(windows))]
        hlsl: None,
        glsl,
        glsl_es: Some(GlslEsSource {
            vertex: glsl::VERTEX,
            fragment: &glsl_fragment,
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &[],
        }),
    })?;

    let base_color_slot = program.texture_slot("base_color")?;
    let shadow_map_slot = program.texture_slot("shadow_map")?;
    Ok(GltfPrograms { program, base_color_slot, shadow_map_slot })
}

#[cfg(all(test, not(any(all(target_vendor = "apple", not(target_os = "macos")), target_family = "wasm"))))]
mod tests {
    use core::mem::offset_of;

    use mln_gfx::gfx_types::AttributeDataType;
    use mln_gfx::shaders::bindings::{BlockBinding, BufferBinding};
    use mln_gfx::shaders::block::{Block, Member, MemberType};
    use mln_gfx::shaders::program::{
        Attribute, BufferKind as GfxBufferKind, Program as GfxProgram, ProgramBuffer, ProgramTexture, Projection,
        Property, Stage, Stages, TextureRead as GfxTextureRead, Variants as GfxVariants,
    };
    use mln_gfx::shaders::source::{GlslSource as GfxGlslSource, Sources};

    use super::{GltfDrawableUbo, GltfPropsUbo};
    use crate::glsl;

    #[test]
    fn glsl_validates_in_all_projection_and_property_variants() {
        static DRAWABLE_BLOCK: Block = Block {
            name: "GltfDrawableUBO",
            size: size_of::<GltfDrawableUbo>(),
            members: &[
                Member {
                    name: "base_color_factor",
                    ty: MemberType::Vec4,
                    offset: offset_of!(GltfDrawableUbo, base_color_factor),
                },
                Member {
                    name: "emissive_and_cutoff",
                    ty: MemberType::Vec4,
                    offset: offset_of!(GltfDrawableUbo, emissive_and_cutoff),
                },
                Member { name: "interp_a", ty: MemberType::Vec4, offset: offset_of!(GltfDrawableUbo, interp_a) },
                Member { name: "interp_b", ty: MemberType::Vec4, offset: offset_of!(GltfDrawableUbo, interp_b) },
                Member { name: "alpha_mode", ty: MemberType::Int, offset: offset_of!(GltfDrawableUbo, alpha_mode) },
                Member { name: "unlit", ty: MemberType::Int, offset: offset_of!(GltfDrawableUbo, unlit) },
                Member { name: "has_texture", ty: MemberType::Int, offset: offset_of!(GltfDrawableUbo, has_texture) },
                Member {
                    name: "pixels_to_tile_units",
                    ty: MemberType::Float,
                    offset: offset_of!(GltfDrawableUbo, pixels_to_tile_units),
                },
                Member { name: "shadow_flat", ty: MemberType::Vec4, offset: offset_of!(GltfDrawableUbo, shadow_flat) },
                Member {
                    name: "shadow_globe",
                    ty: MemberType::Vec4,
                    offset: offset_of!(GltfDrawableUbo, shadow_globe),
                },
            ],
        };
        static PROPS_BLOCK: Block = Block {
            name: "GltfPropsUBO",
            size: size_of::<GltfPropsUbo>(),
            members: &[
                Member { name: "color", ty: MemberType::Vec4, offset: offset_of!(GltfPropsUbo, color) },
                Member { name: "light_dir", ty: MemberType::Vec4, offset: offset_of!(GltfPropsUbo, light_dir) },
                Member {
                    name: "globe_light_dir",
                    ty: MemberType::Vec4,
                    offset: offset_of!(GltfPropsUbo, globe_light_dir),
                },
                Member { name: "light_color", ty: MemberType::Vec4, offset: offset_of!(GltfPropsUbo, light_color) },
                Member { name: "heading", ty: MemberType::Float, offset: offset_of!(GltfPropsUbo, heading) },
                Member { name: "pitch", ty: MemberType::Float, offset: offset_of!(GltfPropsUbo, pitch) },
                Member { name: "roll", ty: MemberType::Float, offset: offset_of!(GltfPropsUbo, roll) },
                Member { name: "scale", ty: MemberType::Float, offset: offset_of!(GltfPropsUbo, scale) },
                Member { name: "altitude", ty: MemberType::Float, offset: offset_of!(GltfPropsUbo, altitude) },
                Member { name: "scale_mode", ty: MemberType::Int, offset: offset_of!(GltfPropsUbo, scale_mode) },
                Member { name: "pad1", ty: MemberType::Float, offset: offset_of!(GltfPropsUbo, pad1) },
                Member { name: "pad2", ty: MemberType::Float, offset: offset_of!(GltfPropsUbo, pad2) },
                Member { name: "shadow_params", ty: MemberType::Vec4, offset: offset_of!(GltfPropsUbo, shadow_params) },
                Member { name: "shadow_flat_z", ty: MemberType::Vec4, offset: offset_of!(GltfPropsUbo, shadow_flat_z) },
                Member {
                    name: "shadow_globe_row0",
                    ty: MemberType::Vec4,
                    offset: offset_of!(GltfPropsUbo, shadow_globe_row0),
                },
                Member {
                    name: "shadow_globe_row1",
                    ty: MemberType::Vec4,
                    offset: offset_of!(GltfPropsUbo, shadow_globe_row1),
                },
                Member {
                    name: "shadow_globe_row2",
                    ty: MemberType::Vec4,
                    offset: offset_of!(GltfPropsUbo, shadow_globe_row2),
                },
            ],
        };
        static EMPTY_SRC: GfxGlslSource = GfxGlslSource { vertex: glsl::VERTEX, fragment: glsl::FRAGMENT };
        static PROGRAM: GfxProgram = GfxProgram {
            name: "GltfShader",
            buffers: &[
                ProgramBuffer {
                    id: BufferBinding::Block(Stages::Both.id()),
                    name: "drawableVector",
                    kind: GfxBufferKind::Storage { block: &DRAWABLE_BLOCK, stride: size_of::<GltfDrawableUbo>() },
                    stages: Stages::Both,
                    variants: GfxVariants::All,
                },
                ProgramBuffer {
                    id: BufferBinding::Block(BlockBinding::uniform(1).unwrap()),
                    name: "props",
                    kind: GfxBufferKind::Uniform(&PROPS_BLOCK),
                    stages: Stages::Both,
                    variants: GfxVariants::All,
                },
            ],
            paint_params: Some(Stages::Vertex),
            projection: Projection::PerDraw,
            clip_layer_depth: false,
            attributes: &[
                Attribute::new("pos_u", AttributeDataType::Float4),
                Attribute::new("normal_v", AttributeDataType::Float4),
                Attribute::new("vertex_color", AttributeDataType::UByte4Normalized),
            ],
            instance_attributes: &[
                Attribute::new("anchor", AttributeDataType::Short2),
                Attribute::new("ground_frame", AttributeDataType::Float4),
                Attribute::new("heading", AttributeDataType::Float2),
                Attribute::new("pitch", AttributeDataType::Float2),
                Attribute::new("roll", AttributeDataType::Float2),
                Attribute::new("scale", AttributeDataType::Float2),
                Attribute::new("altitude", AttributeDataType::Float2),
                Attribute::new("color", AttributeDataType::Float4),
                Attribute::new("ground_height", AttributeDataType::Float).only_in(GfxVariants::Standing),
            ],
            textures: &[
                ProgramTexture {
                    name: "base_color",
                    read: GfxTextureRead::Filtered,
                    stages: Stages::Fragment,
                    variants: GfxVariants::All,
                },
                ProgramTexture {
                    name: "shadow_map",
                    read: GfxTextureRead::DepthCompare,
                    stages: Stages::Fragment,
                    variants: GfxVariants::Defined("SHADOWS"),
                },
            ],
            properties: &[
                Property { name: "heading" },
                Property { name: "pitch" },
                Property { name: "roll" },
                Property { name: "scale" },
                Property { name: "altitude" },
                Property { name: "color" },
            ],
            defines: &["DEPTH_ONLY", "SHADOWS"],
            sources: Sources::NONE.glsl(&EMPTY_SRC),
        };
        let glsl_fragment: &'static str =
            Box::leak(format!("{}{}", mln_plugin::shaders::SHADOW_SAMPLE_GLSL, glsl::FRAGMENT).into_boxed_str());
        let src = GfxGlslSource { vertex: glsl::VERTEX, fragment: glsl_fragment };

        let uniform_all = "#define HAS_UNIFORM_u_heading\n#define HAS_UNIFORM_u_pitch\n#define HAS_UNIFORM_u_roll\n#define HAS_UNIFORM_u_scale\n#define HAS_UNIFORM_u_altitude\n#define HAS_UNIFORM_u_color\n";
        let projection_defines =
            ["", "#define PROJECTION_GLOBE\n", "#define TERRAIN\n", "#define PROJECTION_GLOBE\n#define TERRAIN\n"];

        for proj_def in projection_defines {
            for prop_def in ["", uniform_all] {
                for mode_def in ["", "#define DEPTH_ONLY\n", "#define SHADOWS\n"] {
                    let defines = format!("{proj_def}{prop_def}{mode_def}");
                    for stage in [Stage::Vertex, Stage::Fragment] {
                        let composed = mln_glsl::compose(&src, &PROGRAM, stage, &defines)
                            .unwrap_or_else(|e| panic!("compose failed ({stage:?}, {defines}): {e}"));
                        mln_glsl::Module::parse(stage, &composed)
                            .unwrap_or_else(|e| panic!("naga GLSL parse failed ({stage:?}, {defines}):\n{e}"));
                    }
                }
            }
        }
    }
}
