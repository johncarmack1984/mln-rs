//! HLSL declarations for the root signature. Each descriptor set has its
//! own register space. Buffer registers match their descriptor bindings.
//! Each texture's sampler index selects a descriptor in the shared heap.

use std::fmt::Write as _;

use mln_gfx::gfx_types::AttributeDataType;
use mln_gfx::gpu::ShaderKey;
use mln_gfx::shaders::block::{Block, MemberType};
use mln_gfx::shaders::layout::{DescriptorSetType, IMAGE_TEXTURE_COUNT, buffer_binding};
use mln_gfx::shaders::program::{BufferKind, Projection, Stage, TextureRead, VertexWord};
use mln_gfx::shaders::source::HlslSource;

use super::prelude;
use crate::heaps::SAMPLER_HEAP_SIZE;

pub(crate) const ROOT_CONSTANT_SPACE: u8 = DescriptorSetType::COUNT as u8;
pub(crate) const SAMPLER_HEAP_SPACE: u8 = ROOT_CONSTANT_SPACE + 1;
pub(crate) const COMPARISON_SAMPLER_HEAP_SPACE: u8 = SAMPLER_HEAP_SPACE + 1;
pub(crate) const SPECIAL_CONSTANTS_REGISTER: u32 = 1;
pub(crate) const SPECIAL_CONSTANTS_VALUES: u32 = 2;
pub(crate) const SAMPLER_INDEX_REGISTER: u32 = IMAGE_TEXTURE_COUNT as u32;

pub(crate) fn compose(key: &ShaderKey, stage: Stage, source: &HlslSource) -> Result<String, String> {
    let mut out = String::new();
    for (name, value) in key.define_values() {
        let _ = writeln!(out, "#define {name} {value}");
    }
    declare_buffers(&mut out, key, stage)?;
    declare_textures(&mut out, key, stage);
    out.push_str(prelude::COMMON);
    if stage == Stage::Vertex {
        declare_inputs(&mut out, key, uses_draw_offsets(source.vertex));
        match key.program().projection {
            Projection::PerDraw => out.push_str("#define MLN_PROJECTION projectionVector[ubo_index]\n"),
            Projection::Own => out.push_str("#define MLN_PROJECTION projection\n"),
            Projection::None => {}
        }
        out.push_str(prelude::VERTEX);
        out.push_str(key.program().sources.vertex_prelude.hlsl);
    } else {
        out.push_str(prelude::FRAGMENT);
        if key.program().fragment_reads_paint_params() {
            out.push_str(prelude::FOG);
        }
    }
    out.push_str(source.shared);
    out.push('\n');
    let sections = match stage {
        Stage::Vertex => source.vertex,
        Stage::Fragment => source.fragment,
    };
    for section in sections {
        out.push_str(section);
        out.push('\n');
    }
    Ok(out)
}

fn declare_buffers(out: &mut String, key: &ShaderKey, stage: Stage) -> Result<(), String> {
    let mut structs = Vec::new();
    let mut indexed = false;
    for buffer in key.buffers().filter(|buffer| stage.reads(buffer.stages)) {
        let (set, binding) = buffer_binding(&buffer).ok_or_else(|| format!("no binding for {}", buffer.name))?;
        let space = set.set_index();
        let name = buffer.name;
        let (class, ty) = match buffer.kind {
            BufferKind::Uniform(block) | BufferKind::DrawUniform(block) => {
                let ty = declare_struct(out, &mut structs, block, block.size);
                ('b', format!("ConstantBuffer<{ty}>"))
            }
            BufferKind::Storage { block, stride } => {
                if !indexed {
                    let _ =
                        writeln!(out, "cbuffer Draw : register(b0, space{ROOT_CONSTANT_SPACE}) {{ uint ubo_index; }};");
                    indexed = true;
                }
                let ty = declare_struct(out, &mut structs, block, stride);
                ('t', format!("StructuredBuffer<{ty}>"))
            }
            BufferKind::Vertices(word) => {
                let word = match word {
                    VertexWord::Uint => "uint",
                    VertexWord::Float => "float",
                    VertexWord::Float4 => "float4",
                };
                ('t', format!("StructuredBuffer<{word}>"))
            }
        };
        let _ = writeln!(out, "{ty} {name} : register({class}{binding}, space{space});");
    }
    Ok(())
}

fn declare_struct(out: &mut String, structs: &mut Vec<(&'static str, usize)>, block: &Block, stride: usize) -> String {
    // A program may bind the same block with different storage strides.
    let name = if stride == block.size { block.name.to_owned() } else { format!("{}_{stride}", block.name) };
    let key = (block.name, stride);
    if structs.contains(&key) {
        return name;
    }
    structs.push(key);
    let _ = writeln!(out, "struct {name} {{");
    for member in block.members {
        let field = member.name;
        let ty = match member.ty {
            MemberType::Float => "float",
            MemberType::Int => "int",
            MemberType::Uint => "uint",
            MemberType::Vec2 => "float2",
            MemberType::Vec3 => "float3",
            MemberType::Vec4 => "float4",
            MemberType::UVec4 => "uint4",
            MemberType::Mat4 => "column_major float4x4",
            MemberType::Vec4Array(count) => {
                let _ = writeln!(out, "    float4 {field}[{count}];");
                continue;
            }
        };
        let _ = writeln!(out, "    {ty} {field};");
    }
    // The stride of a StructuredBuffer is the size of its element type.
    // A union of per-draw blocks uses the largest member's stride.
    if stride > block.size {
        let padding = (stride - block.size) / 16;
        let _ = writeln!(out, "    float4 mln_pad[{padding}];");
    }
    out.push_str("};\n");
    name
}

fn declare_textures(out: &mut String, key: &ShaderKey, stage: Stage) {
    let space = DescriptorSetType::DrawableImage.set_index();
    let mut indices = false;
    let mut samplers = [false; 2];
    for (slot, texture) in key.textures().filter(|(_, texture)| stage.reads(texture.stages)) {
        let name = texture.name;
        let index = slot.index();
        let compare = texture.read == TextureRead::DepthCompare;
        let ty = if compare { "float" } else { "float4" };
        let _ = writeln!(out, "Texture2D<{ty}> {name}_texture : register(t{index}, space{space});");
        if !texture.sampled() {
            continue;
        }
        if !indices {
            let _ = writeln!(
                out,
                "StructuredBuffer<uint> sampler_indices : register(t{SAMPLER_INDEX_REGISTER}, space{space});"
            );
            indices = true;
        }
        let (ty, heap, register) = if compare {
            ("SamplerComparisonState", "comparison_samplers", COMPARISON_SAMPLER_HEAP_SPACE)
        } else {
            ("SamplerState", "samplers", SAMPLER_HEAP_SPACE)
        };
        if !samplers[usize::from(compare)] {
            let _ = writeln!(out, "{ty} {heap}[{SAMPLER_HEAP_SIZE}] : register(s0, space{register});");
            samplers[usize::from(compare)] = true;
        }
        let _ = writeln!(out, "#define {name}_sampler {heap}[sampler_indices[{index}]]");
    }
}

/// Whether any vertex HLSL section references `first_vertex` or
/// `first_instance` as a whole identifier outside comments.
pub(super) fn uses_draw_offsets(sections: &[&str]) -> bool {
    sections.iter().any(|section| contains_draw_offset_ident(section))
}

fn contains_draw_offset_ident(source: &str) -> bool {
    let bytes = source.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if matches!(&bytes[start..i], b"first_vertex" | b"first_instance") {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

fn declare_inputs(out: &mut String, key: &ShaderKey, draw_offsets: bool) {
    if draw_offsets {
        let _ = writeln!(
            out,
            "cbuffer DrawOffsets : register(b{SPECIAL_CONSTANTS_REGISTER}, space{ROOT_CONSTANT_SPACE}) {{ uint first_vertex; uint first_instance; }};"
        );
    }
    let program = key.program();
    let mut inputs = program.locations().filter(|(_, _, attribute)| key.reads(attribute)).peekable();
    if inputs.peek().is_none() {
        return;
    }
    out.push_str("struct VertexInput {\n");
    for (location, _, attribute) in inputs {
        let ty = input_type(attribute.format, program.is_property(attribute));
        let _ = writeln!(out, "    {ty} a_{} : LOC{location};", attribute.name);
    }
    out.push_str("};\n");
}

/// A float paint property supplies two stops for interpolation.
fn input_type(format: AttributeDataType, property: bool) -> &'static str {
    use AttributeDataType::{
        Byte, Byte2, Byte3, Byte4, Float, Float2, Float3, Float4, Int, Int2, Int3, Int4, Short, Short2, Short3, Short4,
        UByte, UByte2, UByte3, UByte4, UByte4Normalized, UInt, UInt2, UInt3, UInt4, UShort, UShort2, UShort3, UShort4,
    };
    match format {
        Float if property => "float2",
        Float => "float",
        Float2 => "float2",
        Float3 => "float3",
        Float4 | UByte4Normalized => "float4",
        Byte | Short | Int => "int",
        Byte2 | Short2 | Int2 => "int2",
        Byte3 | Short3 | Int3 => "int3",
        Byte4 | Short4 | Int4 => "int4",
        UByte | UShort | UInt => "uint",
        UByte2 | UShort2 | UInt2 => "uint2",
        UByte3 | UShort3 | UInt3 => "uint3",
        UByte4 | UShort4 | UInt4 => "uint4",
    }
}

#[cfg(test)]
mod tests {
    use mln_builtins::layers::circle::programs::CIRCLE;
    use mln_builtins::layers::fill::programs::FILL_OUTLINE_INSTANCED;
    use mln_builtins::layers::fill_extrusion::programs::FILL_EXTRUSION_PULLED;
    use mln_gfx::projection_variant::ProjectionVariant;

    use super::*;

    #[test]
    fn a_union_stride_pads_the_block_to_it() {
        let key = FILL_OUTLINE_INSTANCED.variant_key([], ProjectionVariant::Mercator);
        let source = FILL_OUTLINE_INSTANCED.sources.hlsl.expect("HLSL source");
        let composed = compose(&key, Stage::Vertex, source).expect("compose");
        assert!(composed.contains("struct FillOutlineDrawableUBO_48 {"), "{composed}");
        assert!(composed.contains("    float4 mln_pad[2];\n};"), "{composed}");
        assert!(composed.contains("StructuredBuffer<FillOutlineDrawableUBO_48> drawableVector"), "{composed}");
    }

    #[test]
    fn a_stage_declares_only_what_it_reads() {
        let key = CIRCLE.variant_key([], ProjectionVariant::Terrain);
        let source = CIRCLE.sources.hlsl.expect("HLSL source");
        let vertex = compose(&key, Stage::Vertex, source).expect("vertex");
        assert!(vertex.contains("ConstantBuffer<GlobalPaintParamsUBO> paintParams : register(b0, space0);"));
        assert!(vertex.contains("StructuredBuffer<CircleDrawableUBO> drawableVector : register(t0, space1);"));
        assert!(vertex.contains("StructuredBuffer<ProjectionUBO> projectionVector : register(t2, space1);"));
        assert!(vertex.contains("ConstantBuffer<CircleEvaluatedPropsUBO> props : register(b4, space1);"));
        assert!(vertex.contains("Texture2D<float4> ground_depth_texture : register(t1, space3);"));
        assert!(!vertex.contains("ground_depth_sampler"), "texel-read texture needs no sampler");

        let fragment = compose(&key, Stage::Fragment, source).expect("fragment");
        assert!(fragment.contains("ConstantBuffer<CircleEvaluatedPropsUBO> props : register(b4, space1);"));
        assert!(!fragment.contains("drawableVector"));
        assert!(!fragment.contains("projectionVector"));
        assert!(!fragment.contains("ground_depth_texture"));
        assert!(!fragment.contains("struct VertexInput"));
    }

    #[test]
    fn a_variant_reads_the_feature_index_only_for_data_driven_paint() {
        let per_vertex = CIRCLE.variant_key([], ProjectionVariant::Terrain);
        let source = CIRCLE.sources.hlsl.expect("HLSL source");
        let composed = compose(&per_vertex, Stage::Vertex, source).expect("per-vertex");
        assert!(composed.contains("    float2 a_extrude : LOC0;\n"));
        assert!(composed.contains("    int2 a_pos : LOC1;\n"));
        assert!(composed.contains("    uint a_feature : LOC2;\n"));
        assert!(composed.contains("Texture2D<float4> feature_rows_texture : register(t0, space3);\n"));
        assert!(composed.contains("    float a_ground_height : LOC3;\n"));

        let all_uniforms = CIRCLE.variant_key(CIRCLE.properties, ProjectionVariant::Mercator);
        let composed = compose(&all_uniforms, Stage::Vertex, source).expect("all-uniforms");
        assert!(composed.contains("    float2 a_extrude : LOC0;\n"));
        assert!(composed.contains("    int2 a_pos : LOC1;\n"));
        assert!(!composed.contains("a_feature : LOC"));
        assert!(!composed.contains("feature_rows_texture : register"));
        assert!(!composed.contains("a_ground_height : LOC"));
    }

    #[test]
    fn a_pulled_program_reads_its_vertices_as_words_and_omits_vertex_input() {
        let key = FILL_EXTRUSION_PULLED.variant_key([], ProjectionVariant::Mercator);
        let source = FILL_EXTRUSION_PULLED.sources.hlsl.expect("HLSL source");
        let vertex = compose(&key, Stage::Vertex, source).expect("vertex");
        assert!(vertex.contains("StructuredBuffer<uint> wallVertices : register(t5, space2);"));
        assert!(vertex.contains("StructuredBuffer<float4> featureRows : register(t6, space2);"));
        assert!(vertex.contains("cbuffer DrawOffsets : register(b1, space4)"));
        assert!(!vertex.contains("struct VertexInput"), "{vertex}");
    }

    #[test]
    fn uses_draw_offsets_matches_whole_identifiers_outside_comments() {
        assert!(uses_draw_offsets(&["uint v = vertex_id + first_vertex;"]));
        assert!(uses_draw_offsets(&["uint i = instance_id + first_instance;"]));
        assert!(!uses_draw_offsets(&["uint my_first_vertex = 0; uint first_instance_id = 1;"]));
        assert!(!uses_draw_offsets(&["// first_vertex\n/* first_instance */ uint x = 0;"]));
        assert!(uses_draw_offsets(&["/* comment */ uint i = first_instance;"]));
    }
}
