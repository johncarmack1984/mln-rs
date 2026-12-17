//! Shader program validation, creation, and lookup for the Plugin ABI.

use mln_gfx::gfx_types::AttributeDataType;
use mln_gfx::shaders::block::Block;
use mln_gfx::shaders::program::Program;
use mln_plugin::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMember, BlockMemberType, BufferDesc, BufferKind,
    GlslEsAttributePrecision, GlslEsMemberPrecision, GlslEsSource, GlslPrecision, GlslSource, HlslSource, MslSource,
    ProgramDesc, ProjectionUniforms, ShaderStages, TextureDesc, TextureRead, Variants, WgslSource,
};
use mln_plugin_abi::json::{
    AttributeFormatJson, BlockMemberTypeJson, BufferKindJson, GlslPrecisionJson, ProgramDescJson, ProjectionModeJson,
    ShaderStagesJson, TextureReadJson, VariantsJson,
};
use mln_plugin_abi::wire::{NameReq, U32Reply, WireAttributeFormat};
use mln_plugin_abi::{decode_json, decode_wire, pod};
use mln_style::error::ErrorKind;

use crate::error::Error;
use crate::plugin_host::{GLOBAL_HANDLES, HandleOwner, HostReply, abi_error, next_handle};

pub(crate) fn resolve(owner: HandleOwner, handle: u64) -> Result<&'static Program, Error> {
    if handle == 0 {
        return Err(Error::invalid_argument("program handle must not be 0"));
    }
    GLOBAL_HANDLES
        .lock()
        .programs
        .get(owner, handle)
        .copied()
        .ok_or_else(|| Error::invalid_argument(format!("unknown program handle {handle}")))
}

/// Resolves an attribute name against `program`'s declared vertex and instance
/// attributes, returning its `&'static str` name without allocating or leaking.
pub(crate) fn resolve_attribute_name(program: &'static Program, name: &str) -> Result<&'static str, Error> {
    mln_engine::plugin::resolve_attribute_name(program, name).map_err(|e| Error::invalid_argument(e.message))
}

/// Resolves a shared layer uniform block (`BufferKind::Uniform`) by buffer name
/// on `program`.
pub(crate) fn resolve_uniform_block(program: &'static Program, buffer_name: &str) -> Result<&'static Block, Error> {
    mln_engine::plugin::resolve_uniform_block(program, buffer_name).map_err(|e| Error::invalid_argument(e.message))
}

pub(crate) fn wire_to_attribute_format(format: WireAttributeFormat) -> AttributeDataType {
    let sdk = match format {
        WireAttributeFormat::Byte => AttributeFormat::Byte,
        WireAttributeFormat::Byte2 => AttributeFormat::Byte2,
        WireAttributeFormat::Byte3 => AttributeFormat::Byte3,
        WireAttributeFormat::Byte4 => AttributeFormat::Byte4,
        WireAttributeFormat::UByte => AttributeFormat::UByte,
        WireAttributeFormat::UByte2 => AttributeFormat::UByte2,
        WireAttributeFormat::UByte3 => AttributeFormat::UByte3,
        WireAttributeFormat::UByte4 => AttributeFormat::UByte4,
        WireAttributeFormat::Short => AttributeFormat::Short,
        WireAttributeFormat::Short2 => AttributeFormat::Short2,
        WireAttributeFormat::Short3 => AttributeFormat::Short3,
        WireAttributeFormat::Short4 => AttributeFormat::Short4,
        WireAttributeFormat::UShort => AttributeFormat::UShort,
        WireAttributeFormat::UShort2 => AttributeFormat::UShort2,
        WireAttributeFormat::UShort3 => AttributeFormat::UShort3,
        WireAttributeFormat::UShort4 => AttributeFormat::UShort4,
        WireAttributeFormat::Int => AttributeFormat::Int,
        WireAttributeFormat::Int2 => AttributeFormat::Int2,
        WireAttributeFormat::Int3 => AttributeFormat::Int3,
        WireAttributeFormat::Int4 => AttributeFormat::Int4,
        WireAttributeFormat::UInt => AttributeFormat::UInt,
        WireAttributeFormat::UInt2 => AttributeFormat::UInt2,
        WireAttributeFormat::UInt3 => AttributeFormat::UInt3,
        WireAttributeFormat::UInt4 => AttributeFormat::UInt4,
        WireAttributeFormat::Float => AttributeFormat::Float,
        WireAttributeFormat::Float2 => AttributeFormat::Float2,
        WireAttributeFormat::Float3 => AttributeFormat::Float3,
        WireAttributeFormat::Float4 => AttributeFormat::Float4,
        WireAttributeFormat::UByte4Normalized => AttributeFormat::UByte4Normalized,
    };
    mln_engine::plugin::to_attribute_format(sdk)
}

fn json_to_attribute_format(format: AttributeFormatJson) -> AttributeFormat {
    match format {
        AttributeFormatJson::Byte => AttributeFormat::Byte,
        AttributeFormatJson::Byte2 => AttributeFormat::Byte2,
        AttributeFormatJson::Byte3 => AttributeFormat::Byte3,
        AttributeFormatJson::Byte4 => AttributeFormat::Byte4,
        AttributeFormatJson::UByte => AttributeFormat::UByte,
        AttributeFormatJson::UByte2 => AttributeFormat::UByte2,
        AttributeFormatJson::UByte3 => AttributeFormat::UByte3,
        AttributeFormatJson::UByte4 => AttributeFormat::UByte4,
        AttributeFormatJson::Short => AttributeFormat::Short,
        AttributeFormatJson::Short2 => AttributeFormat::Short2,
        AttributeFormatJson::Short3 => AttributeFormat::Short3,
        AttributeFormatJson::Short4 => AttributeFormat::Short4,
        AttributeFormatJson::UShort => AttributeFormat::UShort,
        AttributeFormatJson::UShort2 => AttributeFormat::UShort2,
        AttributeFormatJson::UShort3 => AttributeFormat::UShort3,
        AttributeFormatJson::UShort4 => AttributeFormat::UShort4,
        AttributeFormatJson::Int => AttributeFormat::Int,
        AttributeFormatJson::Int2 => AttributeFormat::Int2,
        AttributeFormatJson::Int3 => AttributeFormat::Int3,
        AttributeFormatJson::Int4 => AttributeFormat::Int4,
        AttributeFormatJson::UInt => AttributeFormat::UInt,
        AttributeFormatJson::UInt2 => AttributeFormat::UInt2,
        AttributeFormatJson::UInt3 => AttributeFormat::UInt3,
        AttributeFormatJson::UInt4 => AttributeFormat::UInt4,
        AttributeFormatJson::Float => AttributeFormat::Float,
        AttributeFormatJson::Float2 => AttributeFormat::Float2,
        AttributeFormatJson::Float3 => AttributeFormat::Float3,
        AttributeFormatJson::Float4 => AttributeFormat::Float4,
        AttributeFormatJson::UByte4Normalized => AttributeFormat::UByte4Normalized,
    }
}

fn to_stages(stages: ShaderStagesJson) -> ShaderStages {
    match stages {
        ShaderStagesJson::Vertex => ShaderStages::Vertex,
        ShaderStagesJson::Fragment => ShaderStages::Fragment,
        ShaderStagesJson::Both => ShaderStages::Both,
    }
}

fn to_projection(mode: ProjectionModeJson) -> ProjectionUniforms {
    match mode {
        ProjectionModeJson::None => ProjectionUniforms::None,
        ProjectionModeJson::PerDraw => ProjectionUniforms::PerDraw,
        ProjectionModeJson::Own => ProjectionUniforms::Own,
    }
}

fn to_variants(variants: &VariantsJson) -> Variants<'_> {
    match variants {
        VariantsJson::All => Variants::All,
        VariantsJson::Standing => Variants::Standing,
        VariantsJson::PerVertex => Variants::PerVertex,
        VariantsJson::Defined(name) => Variants::Defined(name),
    }
}

fn to_member_type(ty: BlockMemberTypeJson) -> BlockMemberType {
    match ty {
        BlockMemberTypeJson::Float => BlockMemberType::Float,
        BlockMemberTypeJson::Int => BlockMemberType::Int,
        BlockMemberTypeJson::Uint => BlockMemberType::Uint,
        BlockMemberTypeJson::Vec2 => BlockMemberType::Vec2,
        BlockMemberTypeJson::Vec3 => BlockMemberType::Vec3,
        BlockMemberTypeJson::Vec4 => BlockMemberType::Vec4,
        BlockMemberTypeJson::Mat4 => BlockMemberType::Mat4,
        BlockMemberTypeJson::Vec4Array(n) => BlockMemberType::Vec4Array(n),
    }
}

fn to_buffer_kind(kind: BufferKindJson) -> BufferKind {
    match kind {
        BufferKindJson::Uniform => BufferKind::Uniform,
        BufferKindJson::DrawUniform => BufferKind::DrawUniform,
        BufferKindJson::Storage => BufferKind::Storage,
        BufferKindJson::VerticesUint => BufferKind::VerticesUint,
        BufferKindJson::VerticesFloat => BufferKind::VerticesFloat,
    }
}

fn to_texture_read(read: TextureReadJson) -> TextureRead {
    match read {
        TextureReadJson::Filtered => TextureRead::Filtered,
        TextureReadJson::Unfiltered => TextureRead::Unfiltered,
        TextureReadJson::Texels => TextureRead::Texels,
        TextureReadJson::DepthCompare => TextureRead::DepthCompare,
    }
}

fn to_precision(precision: GlslPrecisionJson) -> GlslPrecision {
    match precision {
        GlslPrecisionJson::Low => GlslPrecision::Low,
        GlslPrecisionJson::Medium => GlslPrecision::Medium,
        GlslPrecisionJson::High => GlslPrecision::High,
    }
}

fn create_program_from_json(desc: &ProgramDescJson) -> Result<&'static Program, Error> {
    let block_members: Vec<Option<Vec<BlockMember<'_>>>> = desc
        .buffers
        .iter()
        .map(|b| {
            b.block.as_ref().map(|blk| {
                blk.members
                    .iter()
                    .map(|m| BlockMember { name: &m.name, ty: to_member_type(m.ty), offset: m.offset })
                    .collect()
            })
        })
        .collect();

    let buffers: Vec<BufferDesc<'_>> = desc
        .buffers
        .iter()
        .zip(&block_members)
        .map(|(b, members)| BufferDesc {
            name: &b.name,
            kind: to_buffer_kind(b.kind),
            slot: b.slot,
            stages: to_stages(b.stages),
            variants: to_variants(&b.variants),
            block: b.block.as_ref().zip(members.as_deref()).map(|(blk, m)| BlockDesc {
                name: &blk.name,
                byte_size: blk.byte_size,
                members: m,
            }),
            storage_stride: b.storage_stride,
        })
        .collect();

    let attributes: Vec<AttributeDesc<'_>> = desc
        .attributes
        .iter()
        .map(|a| AttributeDesc {
            name: &a.name,
            format: json_to_attribute_format(a.format),
            variants: to_variants(&a.variants),
        })
        .collect();

    let instance_attributes: Vec<AttributeDesc<'_>> = desc
        .instance_attributes
        .iter()
        .map(|a| AttributeDesc {
            name: &a.name,
            format: json_to_attribute_format(a.format),
            variants: to_variants(&a.variants),
        })
        .collect();

    let textures: Vec<TextureDesc<'_>> = desc
        .textures
        .iter()
        .map(|t| TextureDesc {
            name: &t.name,
            read: to_texture_read(t.read),
            stages: to_stages(t.stages),
            variants: to_variants(&t.variants),
        })
        .collect();

    let properties: Vec<&str> = desc.properties.iter().map(String::as_str).collect();

    let wgsl = desc.wgsl.as_ref().map(|w| WgslSource { vertex: &w.vertex, fragment: &w.fragment, prelude: &w.prelude });
    let msl = desc.msl.as_ref().map(|m| MslSource {
        vertex_main_function: &m.vertex_main_function,
        fragment_main_function: &m.fragment_main_function,
        source: &m.source,
        fast_math: m.fast_math,
    });
    let glsl = desc.glsl.as_ref().map(|g| GlslSource { vertex: &g.vertex, fragment: &g.fragment });

    let es_member_names: Vec<Vec<&str>> = desc
        .glsl_es
        .as_ref()
        .map(|es| es.member_precisions.iter().map(|mp| mp.member_names.iter().map(String::as_str).collect()).collect())
        .unwrap_or_default();
    let es_attr_names: Vec<Vec<&str>> = desc
        .glsl_es
        .as_ref()
        .map(|es| {
            es.attribute_precisions.iter().map(|ap| ap.attribute_names.iter().map(String::as_str).collect()).collect()
        })
        .unwrap_or_default();
    let es_members: Vec<GlslEsMemberPrecision<'_>> = desc
        .glsl_es
        .as_ref()
        .map(|es| {
            es.member_precisions
                .iter()
                .zip(&es_member_names)
                .map(|(mp, names)| GlslEsMemberPrecision {
                    block_name: &mp.block_name,
                    precision: to_precision(mp.precision),
                    member_names: names,
                })
                .collect()
        })
        .unwrap_or_default();
    let es_attrs: Vec<GlslEsAttributePrecision<'_>> = desc
        .glsl_es
        .as_ref()
        .map(|es| {
            es.attribute_precisions
                .iter()
                .zip(&es_attr_names)
                .map(|(ap, names)| GlslEsAttributePrecision {
                    precision: to_precision(ap.precision),
                    attribute_names: names,
                })
                .collect()
        })
        .unwrap_or_default();
    let es_samplers: Vec<&str> =
        desc.glsl_es.as_ref().map(|es| es.highp_samplers.iter().map(String::as_str).collect()).unwrap_or_default();
    let glsl_es = desc.glsl_es.as_ref().map(|es| GlslEsSource {
        vertex: &es.vertex,
        fragment: &es.fragment,
        member_precisions: &es_members,
        attribute_precisions: &es_attrs,
        highp_samplers: &es_samplers,
    });

    let sdk_desc = ProgramDesc {
        name: &desc.name,
        buffers: &buffers,
        paint_params: desc.paint_params.map(to_stages),
        projection: to_projection(desc.projection),
        attributes: &attributes,
        instance_attributes: &instance_attributes,
        textures: &textures,
        properties: &properties,
        wgsl,
        msl,
        hlsl: desc.hlsl.as_ref().map(|h| HlslSource { shared: &h.shared, vertex: &h.vertex, fragment: &h.fragment }),
        glsl,
        glsl_es,
    };
    mln_engine::plugin::create_program_static(&sdk_desc).map_err(|e| Error::invalid_argument(e.message))
}

pub(crate) fn create_program(owner: HandleOwner, req: &[u8]) -> Result<HostReply, Error> {
    let desc: ProgramDescJson = decode_json(req).map_err(abi_error)?;
    let program = create_program_from_json(&desc)?;
    let handle = next_handle();
    GLOBAL_HANDLES.lock().programs.insert(owner, handle, program);
    Ok(HostReply::reply(pod::encode_u64(handle).to_vec()))
}

pub(crate) fn release_program(owner: HandleOwner, handle: u64) -> HostReply {
    if handle != 0 {
        let _ = GLOBAL_HANDLES.lock().programs.remove(owner, handle);
    }
    HostReply::empty()
}

pub(crate) fn buffer_id(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let program = resolve(owner, handle)?;
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    for buf in program.buffers {
        if buf.name == name {
            return HostReply::wire(&U32Reply { value: buf.id.index() as u32 });
        }
    }
    Err(Error::new(ErrorKind::NotFound, format!("program '{}' has no buffer named '{name}'", program.name)))
}

pub(crate) fn texture_slot(owner: HandleOwner, handle: u64, req: &[u8]) -> Result<HostReply, Error> {
    let program = resolve(owner, handle)?;
    let NameReq { name } = decode_wire(req).map_err(abi_error)?;
    for (slot, tex) in program.textures.iter().enumerate() {
        if !tex.is_unused() && tex.name == name {
            return HostReply::wire(&U32Reply { value: slot as u32 });
        }
    }
    Err(Error::new(ErrorKind::NotFound, format!("program '{}' has no texture named '{name}'", program.name)))
}
