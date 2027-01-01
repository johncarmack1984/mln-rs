//! In-process shader program validation and `ProgramHandle` implementation for
//! `mln_plugin::ProgramDesc`.

use std::any::Any;
use std::sync::{Arc, LazyLock};

use mln_gfx::gfx_types::AttributeDataType;
use mln_gfx::shaders::bindings::{
    BlockBinding, BufferBinding, MAX_ATTRIBUTES, UNIFORM_SLOTS, VERTICES_SLOTS, VerticesBinding,
};
use mln_gfx::shaders::block::{Block, Member, MemberType};
use mln_gfx::shaders::program::{
    Attribute, BufferKind, Program, ProgramBuffer, ProgramTexture, Projection, Property, PropertySet, Stages,
    TextureRead, Variants, VertexWord,
};
use mln_gfx::shaders::source::{
    GlslEsDeclarations, GlslEsSource, GlslSection, GlslSource, HlslSource, MslSource, Precision, Sources, WgslSource,
};
use mln_plugin::backend::ProgramHandle;
use mln_plugin::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMemberType, BufferKind as PluginBufferKind, Error, GlslPrecision,
    MAX_TEXTURES, Program as PluginProgram, ProgramDesc, ProjectionUniforms, Result, ShaderStages,
    TextureRead as PluginTextureRead, Variants as PluginVariants,
};
use mln_style::hash::{HashMap, HashSet};
use parking_lot::Mutex;

// Built-in programs may also bind feature rows after the plugin texture slots.
const _: () = assert!(MAX_TEXTURES <= mln_gfx::shaders::bindings::MAX_TEXTURES);

#[derive(Debug)]
pub(crate) struct EngineProgram {
    program: &'static Program,
}

impl EngineProgram {
    pub(crate) const fn inner(&self) -> &'static Program {
        self.program
    }
}

impl ProgramHandle for EngineProgram {
    fn buffer_id(&self, name: &str) -> Result<u32> {
        for buf in self.program.buffers {
            if buf.name == name {
                return Ok(buf.id.index() as u32);
            }
        }
        Err(Error::not_found(format!("program '{}' has no buffer named '{name}'", self.program.name)))
    }

    fn texture_slot(&self, name: &str) -> Result<u32> {
        for (slot, tex) in self.program.textures.iter().enumerate() {
            if tex.name == name {
                return u32::try_from(slot).map_err(|_| Error::invalid_argument("texture slot overflow"));
            }
        }
        Err(Error::not_found(format!("program '{}' has no texture named '{name}'", self.program.name)))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub fn resolve_attribute_name(program: &'static Program, name: &str) -> Result<&'static str> {
    for attr in program.attributes.iter().chain(program.instance_attributes.iter()) {
        if attr.name == name {
            return Ok(attr.name);
        }
    }
    Err(Error::invalid_argument(format!("program '{}' has no attribute named '{name}'", program.name)))
}

pub fn resolve_uniform_block(program: &'static Program, buffer_name: &str) -> Result<&'static Block> {
    for buffer in program.buffers {
        if buffer.name == buffer_name {
            return match buffer.kind {
                BufferKind::Uniform(block) => Ok(block),
                _ => Err(Error::invalid_argument(format!(
                    "buffer '{buffer_name}' on program '{}' is not a shared layer uniform block",
                    program.name
                ))),
            };
        }
    }
    Err(Error::invalid_argument(format!("program '{}' has no uniform buffer named '{buffer_name}'", program.name)))
}

#[must_use]
pub fn to_attribute_format(format: AttributeFormat) -> AttributeDataType {
    match format {
        AttributeFormat::Byte => AttributeDataType::Byte,
        AttributeFormat::Byte2 => AttributeDataType::Byte2,
        AttributeFormat::Byte3 => AttributeDataType::Byte3,
        AttributeFormat::Byte4 => AttributeDataType::Byte4,
        AttributeFormat::UByte => AttributeDataType::UByte,
        AttributeFormat::UByte2 => AttributeDataType::UByte2,
        AttributeFormat::UByte3 => AttributeDataType::UByte3,
        AttributeFormat::UByte4 => AttributeDataType::UByte4,
        AttributeFormat::Short => AttributeDataType::Short,
        AttributeFormat::Short2 => AttributeDataType::Short2,
        AttributeFormat::Short3 => AttributeDataType::Short3,
        AttributeFormat::Short4 => AttributeDataType::Short4,
        AttributeFormat::UShort => AttributeDataType::UShort,
        AttributeFormat::UShort2 => AttributeDataType::UShort2,
        AttributeFormat::UShort3 => AttributeDataType::UShort3,
        AttributeFormat::UShort4 => AttributeDataType::UShort4,
        AttributeFormat::Int => AttributeDataType::Int,
        AttributeFormat::Int2 => AttributeDataType::Int2,
        AttributeFormat::Int3 => AttributeDataType::Int3,
        AttributeFormat::Int4 => AttributeDataType::Int4,
        AttributeFormat::UInt => AttributeDataType::UInt,
        AttributeFormat::UInt2 => AttributeDataType::UInt2,
        AttributeFormat::UInt3 => AttributeDataType::UInt3,
        AttributeFormat::UInt4 => AttributeDataType::UInt4,
        AttributeFormat::Float => AttributeDataType::Float,
        AttributeFormat::Float2 => AttributeDataType::Float2,
        AttributeFormat::Float3 => AttributeDataType::Float3,
        AttributeFormat::Float4 => AttributeDataType::Float4,
        AttributeFormat::UByte4Normalized => AttributeDataType::UByte4Normalized,
    }
}

fn to_stages(stages: ShaderStages) -> Stages {
    match stages {
        ShaderStages::Vertex => Stages::Vertex,
        ShaderStages::Fragment => Stages::Fragment,
        ShaderStages::Both => Stages::Both,
    }
}

fn to_projection(mode: ProjectionUniforms) -> Projection {
    match mode {
        ProjectionUniforms::None => Projection::None,
        ProjectionUniforms::PerDraw => Projection::PerDraw,
        ProjectionUniforms::Own => Projection::Own,
    }
}

fn to_texture_read(read: PluginTextureRead) -> TextureRead {
    match read {
        PluginTextureRead::Filtered => TextureRead::Filtered,
        PluginTextureRead::Unfiltered => TextureRead::Unfiltered,
        PluginTextureRead::Texels => TextureRead::Texels,
        PluginTextureRead::DepthCompare => TextureRead::DepthCompare,
    }
}

fn to_precision(p: GlslPrecision) -> Precision {
    match p {
        GlslPrecision::Low => Precision::Low,
        GlslPrecision::Medium => Precision::Medium,
        GlslPrecision::High => Precision::High,
    }
}

fn member_layout(ty: BlockMemberType) -> Result<(MemberType, usize, usize)> {
    match ty {
        BlockMemberType::Float => Ok((MemberType::Float, 4, 4)),
        BlockMemberType::Int => Ok((MemberType::Int, 4, 4)),
        BlockMemberType::Uint => Ok((MemberType::Uint, 4, 4)),
        BlockMemberType::Vec2 => Ok((MemberType::Vec2, 8, 8)),
        BlockMemberType::Vec3 => Ok((MemberType::Vec3, 16, 12)),
        BlockMemberType::Vec4 => Ok((MemberType::Vec4, 16, 16)),
        BlockMemberType::Mat4 => Ok((MemberType::Mat4, 16, 64)),
        BlockMemberType::Vec4Array(array_length) => {
            if array_length == 0 {
                return Err(Error::invalid_argument("Vec4Array member must have length > 0"));
            }
            let len =
                usize::try_from(array_length).map_err(|_| Error::invalid_argument("Vec4Array length out of range"))?;
            let size =
                len.checked_mul(16).ok_or_else(|| Error::invalid_argument("Vec4Array member byte size overflow"))?;
            Ok((MemberType::Vec4Array(len), 16, size))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ValidatedMember {
    name: String,
    ty: MemberType,
    offset: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ValidatedBlock {
    name: String,
    size: usize,
    members: Vec<ValidatedMember>,
}

enum ValidatedVariants {
    All,
    Standing,
    PerVertex,
    Defined(String),
}

enum ValidatedBufferKind {
    Uniform(ValidatedBlock),
    DrawUniform(ValidatedBlock),
    Storage { block: ValidatedBlock, stride: usize },
    Vertices(VertexWord),
}

struct ValidatedBuffer {
    id: BufferBinding,
    name: String,
    kind: ValidatedBufferKind,
    stages: Stages,
    variants: ValidatedVariants,
}

struct ValidatedAttribute {
    name: String,
    format: AttributeDataType,
    variants: ValidatedVariants,
}

struct ValidatedTexture {
    name: String,
    read: TextureRead,
    stages: Stages,
    variants: ValidatedVariants,
}

fn validate_variants(v: PluginVariants<'_>, label: &str) -> Result<ValidatedVariants> {
    match v {
        PluginVariants::All => Ok(ValidatedVariants::All),
        PluginVariants::Standing => Ok(ValidatedVariants::Standing),
        PluginVariants::PerVertex => Ok(ValidatedVariants::PerVertex),
        PluginVariants::Defined(text) => {
            if text.is_empty() {
                return Err(Error::invalid_argument(format!("{label} must not be empty for Variants::Defined")));
            }
            Ok(ValidatedVariants::Defined(text.to_owned()))
        }
    }
}

fn validate_block(desc: BlockDesc<'_>, context: &str) -> Result<ValidatedBlock> {
    if desc.name.is_empty() {
        return Err(Error::invalid_argument(format!("{context}: block name must not be empty")));
    }
    let byte_size = desc.byte_size as usize;
    if byte_size == 0 || !byte_size.is_multiple_of(16) {
        return Err(Error::invalid_argument(format!(
            "block '{}' byte_size ({byte_size}) must be non-zero and a multiple of 16",
            desc.name
        )));
    }
    let mut members = Vec::with_capacity(desc.members.len());
    let mut seen_members: HashSet<String> = HashSet::default();
    let mut running_offset = 0usize;

    for m in desc.members {
        if m.name.is_empty() {
            return Err(Error::invalid_argument(format!("block '{}' has a member with an empty name", desc.name)));
        }
        if !seen_members.insert(m.name.to_owned()) {
            return Err(Error::invalid_argument(format!("block '{}' has duplicate member '{}'", desc.name, m.name)));
        }
        let (ty, align, elem_size) = member_layout(m.ty)?;
        let offset = m.offset as usize;
        if offset != running_offset {
            return Err(Error::invalid_argument(format!(
                "block '{}' member '{}' offset {offset} does not match expected contiguous offset {running_offset}",
                desc.name, m.name
            )));
        }
        if !offset.is_multiple_of(align) {
            return Err(Error::invalid_argument(format!(
                "block '{}' member '{}' offset {offset} is not aligned to {align} bytes",
                desc.name, m.name
            )));
        }
        running_offset = running_offset
            .checked_add(elem_size)
            .ok_or_else(|| Error::invalid_argument(format!("block '{}' member offset overflow", desc.name)))?;
        members.push(ValidatedMember { name: m.name.to_owned(), ty, offset });
    }

    if running_offset != byte_size {
        return Err(Error::invalid_argument(format!(
            "block '{}' members end at {running_offset} bytes, expected byte_size {byte_size}",
            desc.name
        )));
    }

    Ok(ValidatedBlock { name: desc.name.to_owned(), size: byte_size, members })
}

fn validate_attributes(
    attrs: &[AttributeDesc<'_>],
    program_name: &str,
    seen: &mut HashSet<String>,
) -> Result<Vec<ValidatedAttribute>> {
    let mut out = Vec::with_capacity(attrs.len());
    for a in attrs {
        if a.name.is_empty() {
            return Err(Error::invalid_argument(format!(
                "program '{program_name}' has an attribute with an empty name"
            )));
        }
        if !seen.insert(a.name.to_owned()) {
            return Err(Error::invalid_argument(format!(
                "program '{program_name}' has duplicate attribute '{}'",
                a.name
            )));
        }
        out.push(ValidatedAttribute {
            name: a.name.to_owned(),
            format: to_attribute_format(a.format),
            variants: validate_variants(a.variants, "attribute.variants")?,
        });
    }
    Ok(out)
}

static INTERNED_STRS: LazyLock<Mutex<HashSet<&'static str>>> = LazyLock::new(|| Mutex::new(HashSet::default()));
static INTERNED_PROGRAMS: Mutex<Vec<&'static Program>> = Mutex::new(Vec::new());

pub(in crate::plugin) fn intern_str(s: String) -> &'static str {
    let mut interned = INTERNED_STRS.lock();
    if let Some(&existing) = interned.get(s.as_str()) {
        return existing;
    }
    let leaked: &'static str = Box::leak(s.into_boxed_str());
    interned.insert(leaked);
    leaked
}

fn leak_str(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

fn leak_variants(v: ValidatedVariants) -> Variants {
    match v {
        ValidatedVariants::All => Variants::All,
        ValidatedVariants::Standing => Variants::Standing,
        ValidatedVariants::PerVertex => Variants::PerVertex,
        ValidatedVariants::Defined(s) => Variants::Defined(intern_str(s)),
    }
}

fn leak_block(b: ValidatedBlock) -> &'static Block {
    let members: Vec<Member> =
        b.members.into_iter().map(|m| Member { name: intern_str(m.name), ty: m.ty, offset: m.offset }).collect();
    Box::leak(Box::new(Block { name: intern_str(b.name), size: b.size, members: leak_slice(members) }))
}

fn variants_match(a: Variants, b: &ValidatedVariants) -> bool {
    match (a, b) {
        (Variants::All, ValidatedVariants::All)
        | (Variants::Standing, ValidatedVariants::Standing)
        | (Variants::PerVertex, ValidatedVariants::PerVertex) => true,
        (Variants::Defined(a), ValidatedVariants::Defined(b)) => a == b,
        _ => false,
    }
}

fn block_matches(a: &Block, b: &ValidatedBlock) -> bool {
    a.name == b.name
        && a.size == b.size
        && a.members.len() == b.members.len()
        && a.members.iter().zip(&b.members).all(|(m, vm)| m.name == vm.name && m.ty == vm.ty && m.offset == vm.offset)
}

fn buffer_kind_matches(a: BufferKind, b: &ValidatedBufferKind) -> bool {
    match (a, b) {
        (BufferKind::Uniform(a), ValidatedBufferKind::Uniform(b))
        | (BufferKind::DrawUniform(a), ValidatedBufferKind::DrawUniform(b)) => block_matches(a, b),
        (BufferKind::Storage { block: a, stride: sa }, ValidatedBufferKind::Storage { block: b, stride: sb }) => {
            sa == *sb && block_matches(a, b)
        }
        (BufferKind::Vertices(a), ValidatedBufferKind::Vertices(b)) => a == *b,
        _ => false,
    }
}

fn optional_section_matches(sections: &[&str], text: &str) -> bool {
    if text.is_empty() { sections.is_empty() } else { sections == [text] }
}

fn sources_match(s: &Sources, desc: &ProgramDesc<'_>, source: Option<&'static GlslSource>) -> bool {
    let wgsl_ok = match (s.wgsl, Sources::WGSL_ENABLED.then_some(desc.wgsl).flatten()) {
        (Some(a), Some(b)) => {
            optional_section_matches(a.vertex, b.vertex)
                && optional_section_matches(a.fragment, b.fragment)
                && optional_section_matches(a.prelude, b.prelude)
        }
        (None, None) => true,
        _ => false,
    };
    let msl_ok = match (s.msl, Sources::MSL_ENABLED.then_some(desc.msl).flatten()) {
        (Some(a), Some(b)) => {
            a.vertex_main_function == b.vertex_main_function
                && a.fragment_main_function == b.fragment_main_function
                && a.source == [b.source]
                && a.fast_math == b.fast_math
        }
        (None, None) => true,
        _ => false,
    };
    let hlsl_ok = match (s.hlsl, Sources::HLSL_ENABLED.then_some(desc.hlsl).flatten()) {
        (Some(a), Some(b)) => a.shared == b.shared && a.vertex == [b.vertex] && a.fragment == [b.fragment],
        (None, None) => true,
        _ => false,
    };
    let glsl_ok = match (s.glsl, Sources::GLSL_ENABLED.then_some(source).flatten()) {
        (Some(a), Some(b)) => a.vertex == b.vertex && a.fragment == b.fragment,
        (None, None) => true,
        _ => false,
    };
    let spirv_ok = s.spirv == (source.is_none() && Sources::SPIRV_ENABLED).then_some(desc.spirv).flatten();
    let glsl_es_ok = match (s.glsl_es, Sources::GLSL_ES_ENABLED.then_some(desc.glsl_es).flatten()) {
        (Some(a), Some(b)) => {
            a.vertex.len() == 1
                && a.vertex[0].glsl_es() == b.vertex
                && a.fragment.len() == 1
                && a.fragment[0].glsl_es() == b.fragment
                && a.declarations.highp_samplers == b.highp_samplers
                && a.declarations.members.len() == b.member_precisions.len()
                && a.declarations.members.iter().zip(b.member_precisions).all(|((blk, prec, names), mp)| {
                    blk.name == mp.block_name && *prec == to_precision(mp.precision) && *names == mp.member_names
                })
                && a.declarations.attributes.len() == b.attribute_precisions.len()
                && a.declarations
                    .attributes
                    .iter()
                    .zip(b.attribute_precisions)
                    .all(|((prec, names), ap)| *prec == to_precision(ap.precision) && *names == ap.attribute_names)
        }
        (None, None) => true,
        _ => false,
    };
    wgsl_ok && msl_ok && hlsl_ok && glsl_ok && spirv_ok && glsl_es_ok
}

struct ValidatedProgram<'a> {
    desc: &'a ProgramDesc<'a>,
    paint_params: Option<Stages>,
    projection: Projection,
    buffers: &'a [ValidatedBuffer],
    attributes: &'a [ValidatedAttribute],
    instance_attributes: &'a [ValidatedAttribute],
    textures: &'a [ValidatedTexture],
    properties: &'a [String],
    source: Option<&'static GlslSource>,
}

fn program_matches(p: &Program, v: &ValidatedProgram<'_>) -> bool {
    let attrs_match = |a: &[Attribute], b: &[ValidatedAttribute]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| a.name == b.name && a.format == b.format && variants_match(a.variants, &b.variants))
    };
    p.name == v.desc.name
        && p.paint_params == v.paint_params
        && p.projection == v.projection
        && p.clip_layer_depth == v.desc.clip_layer_depth
        && p.buffers.len() == v.buffers.len()
        && p.buffers.iter().zip(v.buffers).all(|(a, b)| {
            a.id == b.id
                && a.name == b.name
                && a.stages == b.stages
                && variants_match(a.variants, &b.variants)
                && buffer_kind_matches(a.kind, &b.kind)
        })
        && attrs_match(p.attributes, v.attributes)
        && attrs_match(p.instance_attributes, v.instance_attributes)
        && p.textures.len() == v.textures.len()
        && p.textures.iter().zip(v.textures).all(|(a, b)| {
            if b.name.is_empty() {
                a.is_unused()
            } else {
                a.name == b.name && a.read == b.read && a.stages == b.stages && variants_match(a.variants, &b.variants)
            }
        })
        && p.properties.len() == v.properties.len()
        && p.properties.iter().zip(v.properties).all(|(a, b)| a.name == b)
        && sources_match(&p.sources, v.desc, v.source)
}

/// Validates a [`ProgramDesc`] and leaks a static [`Program`] usable by the GPU
/// backends.
pub fn create_program_static(desc: &ProgramDesc<'_>) -> Result<&'static Program> {
    program_with_source(desc, None)
}

/// Supplies the offline compiler with the same layout the renderer uses.
#[doc(hidden)]
pub fn program_with_source(desc: &ProgramDesc<'_>, source: Option<&'static GlslSource>) -> Result<&'static Program> {
    if desc.name.is_empty() {
        return Err(Error::invalid_argument("program.name must not be empty"));
    }
    if desc.clip_layer_depth && desc.projection == ProjectionUniforms::None {
        return Err(Error::invalid_argument("program.clip_layer_depth requires a projection"));
    }

    let paint_params = desc.paint_params.map(to_stages);
    let projection = to_projection(desc.projection);

    let mut buffers = Vec::with_capacity(desc.buffers.len());
    let mut seen_buffer_ids = HashSet::default();
    let mut seen_buffer_names = HashSet::default();
    let mut blocks_by_name: HashMap<String, ValidatedBlock> = HashMap::default();

    for (idx, b) in desc.buffers.iter().enumerate() {
        if b.name.is_empty() {
            return Err(Error::invalid_argument(format!(
                "program '{}' buffer[{idx}] name must not be empty",
                desc.name
            )));
        }
        if !seen_buffer_names.insert(b.name.to_owned()) {
            return Err(Error::invalid_argument(format!(
                "program '{}' has duplicate buffer name '{}'",
                desc.name, b.name
            )));
        }
        let stages = to_stages(b.stages);
        let variants = validate_variants(b.variants, "buffer.variants")?;
        let (id, kind) = match b.kind {
            PluginBufferKind::Uniform => {
                let slot = b.slot as usize;
                let Some(id) = BlockBinding::uniform(slot) else {
                    return Err(Error::invalid_argument(format!(
                        "uniform buffer '{}' slot {slot} exceeds maximum ({UNIFORM_SLOTS})",
                        b.name
                    )));
                };
                let block = validate_block(
                    b.block.ok_or_else(|| {
                        Error::invalid_argument(format!("uniform buffer '{}' requires a block", b.name))
                    })?,
                    b.name,
                )?;
                (id.into(), ValidatedBufferKind::Uniform(block))
            }
            PluginBufferKind::DrawUniform => {
                let block = validate_block(
                    b.block.ok_or_else(|| {
                        Error::invalid_argument(format!("draw uniform buffer '{}' requires a block", b.name))
                    })?,
                    b.name,
                )?;
                (stages.id().into(), ValidatedBufferKind::DrawUniform(block))
            }
            PluginBufferKind::Storage => {
                let block = validate_block(
                    b.block.ok_or_else(|| {
                        Error::invalid_argument(format!("storage buffer '{}' requires a block", b.name))
                    })?,
                    b.name,
                )?;
                let stride = if b.storage_stride == 0 { block.size } else { b.storage_stride as usize };
                if stride < block.size || !stride.is_multiple_of(16) {
                    return Err(Error::invalid_argument(format!(
                        "storage buffer '{}' stride ({stride}) must be >= block byte_size ({}) and a multiple of 16",
                        b.name, block.size
                    )));
                }
                (stages.id().into(), ValidatedBufferKind::Storage { block, stride })
            }
            PluginBufferKind::VerticesUint | PluginBufferKind::VerticesFloat => {
                let slot = b.slot as usize;
                let Some(id) = VerticesBinding::slot(slot) else {
                    return Err(Error::invalid_argument(format!(
                        "vertex storage buffer '{}' slot {slot} exceeds maximum ({VERTICES_SLOTS})",
                        b.name
                    )));
                };
                if stages != Stages::Vertex {
                    return Err(Error::invalid_argument(format!(
                        "vertex storage buffer '{}' must use ShaderStages::Vertex",
                        b.name
                    )));
                }
                if b.block.is_some() {
                    return Err(Error::invalid_argument(format!(
                        "vertex storage buffer '{}' must not specify a block",
                        b.name
                    )));
                }
                let word = if b.kind == PluginBufferKind::VerticesUint { VertexWord::Uint } else { VertexWord::Float };
                (id.into(), ValidatedBufferKind::Vertices(word))
            }
        };

        if !seen_buffer_ids.insert(id) {
            return Err(Error::invalid_argument(format!(
                "program '{}' buffer '{}' collides on binding id {id}",
                desc.name, b.name
            )));
        }

        if let ValidatedBufferKind::Uniform(ref block)
        | ValidatedBufferKind::DrawUniform(ref block)
        | ValidatedBufferKind::Storage { ref block, .. } = kind
        {
            if let Some(existing) = blocks_by_name.get(&block.name) {
                if existing != block {
                    return Err(Error::invalid_argument(format!(
                        "program '{}' declares block '{}' with conflicting layouts",
                        desc.name, block.name
                    )));
                }
            } else {
                blocks_by_name.insert(block.name.clone(), block.clone());
            }
        }

        buffers.push(ValidatedBuffer { id, name: b.name.to_owned(), kind, stages, variants });
    }

    if desc.attributes.len().saturating_add(desc.instance_attributes.len()) > MAX_ATTRIBUTES {
        return Err(Error::invalid_argument(format!(
            "program '{}' declares {} attributes, exceeding maximum ({MAX_ATTRIBUTES})",
            desc.name,
            desc.attributes.len().saturating_add(desc.instance_attributes.len())
        )));
    }
    let mut seen_attrs = HashSet::default();
    let attributes = validate_attributes(desc.attributes, desc.name, &mut seen_attrs)?;
    let instance_attributes = validate_attributes(desc.instance_attributes, desc.name, &mut seen_attrs)?;

    if desc.textures.len() > MAX_TEXTURES {
        return Err(Error::invalid_argument(format!(
            "program '{}' declares {} textures, exceeding maximum ({MAX_TEXTURES})",
            desc.name,
            desc.textures.len()
        )));
    }
    let mut textures = Vec::with_capacity(desc.textures.len());
    let mut seen_textures = HashSet::default();
    for t in desc.textures {
        if !t.name.is_empty() && !seen_textures.insert(t.name.to_owned()) {
            return Err(Error::invalid_argument(format!(
                "program '{}' has duplicate texture name '{}'",
                desc.name, t.name
            )));
        }
        textures.push(ValidatedTexture {
            name: t.name.to_owned(),
            read: to_texture_read(t.read),
            stages: to_stages(t.stages),
            variants: validate_variants(t.variants, "texture.variants")?,
        });
    }

    if desc.properties.len() > PropertySet::CAPACITY {
        return Err(Error::invalid_argument(format!(
            "program '{}' has more than {} properties",
            desc.name,
            PropertySet::CAPACITY
        )));
    }
    let mut properties = Vec::with_capacity(desc.properties.len());
    let mut seen_props = HashSet::default();
    for &p in desc.properties {
        if p.is_empty() {
            return Err(Error::invalid_argument(format!("program '{}' has an empty property name", desc.name)));
        }
        if !seen_props.insert(p.to_owned()) {
            return Err(Error::invalid_argument(format!("program '{}' has duplicate property '{p}'", desc.name)));
        }
        properties.push(p.to_owned());
    }

    if desc.wgsl.is_none()
        && desc.msl.is_none()
        && desc.hlsl.is_none()
        && source.is_none()
        && desc.spirv.is_none()
        && desc.glsl_es.is_none()
    {
        return Err(Error::invalid_argument(format!(
            "program '{}' must provide at least one shader source",
            desc.name
        )));
    }
    if let Some(w) = desc.wgsl
        && w.vertex.is_empty()
        && w.fragment.is_empty()
    {
        return Err(Error::invalid_argument(format!(
            "program '{}' wgsl source must provide vertex or fragment text",
            desc.name
        )));
    }
    if let Some(m) = desc.msl
        && (m.vertex_main_function.is_empty() || m.fragment_main_function.is_empty() || m.source.is_empty())
    {
        return Err(Error::invalid_argument(format!(
            "program '{}' msl source must provide non-empty vertex_main_function, fragment_main_function, and source",
            desc.name
        )));
    }
    if let Some(h) = desc.hlsl
        && (h.vertex.is_empty() || h.fragment.is_empty())
    {
        return Err(Error::invalid_argument(format!(
            "program '{}' hlsl source must provide non-empty vertex and fragment text",
            desc.name
        )));
    }
    if source.is_none() && desc.spirv.is_some_and(<[u8]>::is_empty) {
        return Err(Error::invalid_argument("empty Vulkan shader pack"));
    }
    if let Some(es) = desc.glsl_es {
        if es.vertex.is_empty() || es.fragment.is_empty() {
            return Err(Error::invalid_argument(format!(
                "program '{}' glsl_es source must provide non-empty vertex and fragment text",
                desc.name
            )));
        }
        for mp in es.member_precisions {
            let Some(block) = blocks_by_name.get(mp.block_name) else {
                return Err(Error::invalid_argument(format!(
                    "program '{}' glsl_es references unknown block '{}'",
                    desc.name, mp.block_name
                )));
            };
            for &m_name in mp.member_names {
                if !block.members.iter().any(|m| m.name == m_name) {
                    return Err(Error::invalid_argument(format!(
                        "program '{}' glsl_es references unknown member '{m_name}' on block '{}'",
                        desc.name, mp.block_name
                    )));
                }
            }
        }
        for ap in es.attribute_precisions {
            for &a_name in ap.attribute_names {
                if !seen_attrs.contains(a_name) {
                    return Err(Error::invalid_argument(format!(
                        "program '{}' glsl_es references unknown attribute '{a_name}'",
                        desc.name
                    )));
                }
            }
        }
        for &t_name in es.highp_samplers {
            if !seen_textures.contains(t_name) {
                return Err(Error::invalid_argument(format!(
                    "program '{}' glsl_es references unknown texture '{t_name}'",
                    desc.name
                )));
            }
        }
    }

    // Reuse an identical already-interned static `Program` so re-registering
    // the same plugin does not accumulate leaked memory.
    let validated = ValidatedProgram {
        desc,
        paint_params,
        projection,
        buffers: &buffers,
        attributes: &attributes,
        instance_attributes: &instance_attributes,
        textures: &textures,
        properties: &properties,
        source,
    };
    let mut interned = INTERNED_PROGRAMS.lock();
    if let Some(&existing) = interned.iter().find(|p| program_matches(p, &validated)) {
        return Ok(existing);
    }

    // Leak the validated static `Program`.
    let mut block_cache: HashMap<String, &'static Block> = HashMap::default();
    let mut leak_cached_block = |block: ValidatedBlock| -> &'static Block {
        if let Some(&existing) = block_cache.get(&block.name) {
            return existing;
        }
        let key = block.name.clone();
        let leaked = leak_block(block);
        block_cache.insert(key, leaked);
        leaked
    };

    let leaked_buffers: Vec<ProgramBuffer> = buffers
        .into_iter()
        .map(|b| {
            let kind = match b.kind {
                ValidatedBufferKind::Uniform(block) => BufferKind::Uniform(leak_cached_block(block)),
                ValidatedBufferKind::DrawUniform(block) => BufferKind::DrawUniform(leak_cached_block(block)),
                ValidatedBufferKind::Storage { block, stride } => {
                    BufferKind::Storage { block: leak_cached_block(block), stride }
                }
                ValidatedBufferKind::Vertices(word) => BufferKind::Vertices(word),
            };
            ProgramBuffer {
                id: b.id,
                name: intern_str(b.name),
                kind,
                stages: b.stages,
                variants: leak_variants(b.variants),
            }
        })
        .collect();

    let leaked_attrs: Vec<Attribute> = attributes
        .into_iter()
        .map(|a| Attribute { name: intern_str(a.name), format: a.format, variants: leak_variants(a.variants) })
        .collect();

    let leaked_inst_attrs: Vec<Attribute> = instance_attributes
        .into_iter()
        .map(|a| Attribute { name: intern_str(a.name), format: a.format, variants: leak_variants(a.variants) })
        .collect();

    let leaked_textures: Vec<ProgramTexture> = textures
        .into_iter()
        .map(|t| {
            if t.name.is_empty() {
                ProgramTexture::UNUSED
            } else {
                ProgramTexture {
                    name: intern_str(t.name),
                    read: t.read,
                    stages: t.stages,
                    variants: leak_variants(t.variants),
                }
            }
        })
        .collect();

    let leaked_props: Vec<Property> = properties.into_iter().map(|p| Property { name: intern_str(p) }).collect();

    let mut sources = Sources::NONE;
    if Sources::WGSL_ENABLED
        && let Some(w) = desc.wgsl
    {
        let leak_optional = |text: &str| {
            if text.is_empty() { &[][..] } else { leak_slice(vec![leak_str(text.to_owned())]) }
        };
        let leaked = Box::leak(Box::new(WgslSource {
            vertex: leak_optional(w.vertex),
            fragment: leak_optional(w.fragment),
            prelude: leak_optional(w.prelude),
        }));
        sources = sources.wgsl(leaked);
    }
    if Sources::MSL_ENABLED
        && let Some(m) = desc.msl
    {
        let leaked = Box::leak(Box::new(MslSource {
            vertex_main_function: leak_str(m.vertex_main_function.to_owned()),
            fragment_main_function: leak_str(m.fragment_main_function.to_owned()),
            source: leak_slice(vec![leak_str(m.source.to_owned())]),
            fast_math: m.fast_math,
        }));
        sources = sources.msl(leaked);
    }
    if Sources::HLSL_ENABLED
        && let Some(h) = desc.hlsl
    {
        sources = sources.hlsl(Box::leak(Box::new(HlslSource {
            shared: leak_str(h.shared.to_owned()),
            vertex: leak_slice(vec![leak_str(h.vertex.to_owned())]),
            fragment: leak_slice(vec![leak_str(h.fragment.to_owned())]),
        })));
    }
    if let Some(source) = source {
        sources = sources.glsl(source);
    } else if Sources::SPIRV_ENABLED
        && let Some(pack) = desc.spirv
    {
        sources = sources.spirv(leak_slice(pack.to_vec()));
    }
    if Sources::GLSL_ES_ENABLED
        && let Some(es) = desc.glsl_es
    {
        let members: Vec<(&'static Block, Precision, &'static [&'static str])> = es
            .member_precisions
            .iter()
            .filter_map(|mp| {
                let block = *block_cache.get(mp.block_name)?;
                let names: Vec<&'static str> = mp.member_names.iter().map(|s| intern_str((*s).to_owned())).collect();
                Some((block, to_precision(mp.precision), leak_slice(names)))
            })
            .collect();
        let attributes: Vec<(Precision, &'static [&'static str])> = es
            .attribute_precisions
            .iter()
            .map(|ap| {
                let names: Vec<&'static str> = ap.attribute_names.iter().map(|s| intern_str((*s).to_owned())).collect();
                (to_precision(ap.precision), leak_slice(names))
            })
            .collect();
        let highp_samplers: Vec<&'static str> = es.highp_samplers.iter().map(|s| intern_str((*s).to_owned())).collect();
        let declarations: &'static GlslEsDeclarations = Box::leak(Box::new(GlslEsDeclarations {
            members: leak_slice(members),
            attributes: leak_slice(attributes),
            highp_samplers: leak_slice(highp_samplers),
        }));
        let leaked = Box::leak(Box::new(GlslEsSource {
            vertex: leak_slice(vec![GlslSection::from_es(leak_str(es.vertex.to_owned()))]),
            fragment: leak_slice(vec![GlslSection::from_es(leak_str(es.fragment.to_owned()))]),
            declarations,
        }));
        sources = sources.glsl_es(leaked);
    }

    let program: &'static Program = Box::leak(Box::new(Program {
        name: intern_str(desc.name.to_owned()),
        buffers: leak_slice(leaked_buffers),
        paint_params,
        projection,
        clip_layer_depth: desc.clip_layer_depth,
        attributes: leak_slice(leaked_attrs),
        instance_attributes: leak_slice(leaked_inst_attrs),
        textures: leak_slice(leaked_textures),
        properties: leak_slice(leaked_props),
        defines: &[],
        sources,
    }));
    interned.push(program);
    Ok(program)
}

/// Creates a handle for a validated plugin program.
pub fn create_program(desc: &ProgramDesc<'_>) -> Result<PluginProgram> {
    let program = create_program_static(desc)?;
    Ok(PluginProgram::from_handle(Arc::new(EngineProgram { program })))
}

#[cfg(test)]
mod tests {
    use mln_plugin::{
        BlockMember, BufferDesc, GlslEsAttributePrecision, GlslEsMemberPrecision, GlslEsSource as PluginGlslEsSource,
        MslSource as PluginMslSource, WgslSource as PluginWgslSource,
    };

    use super::*;

    fn empty_program<'a>() -> ProgramDesc<'a> {
        ProgramDesc {
            name: "test-program",
            buffers: &[],
            paint_params: None,
            projection: ProjectionUniforms::None,
            clip_layer_depth: false,
            attributes: &[],
            instance_attributes: &[],
            textures: &[],
            properties: &[],
            wgsl: None,
            msl: None,
            hlsl: None,
            spirv: None,
            glsl_es: None,
        }
    }

    #[test]
    fn create_program_static_rejects_empty_shader_sources() {
        let mut desc = empty_program();
        desc.wgsl = Some(PluginWgslSource { vertex: "", fragment: "", prelude: "" });
        assert!(create_program_static(&desc).is_err());

        let mut desc = empty_program();
        desc.msl = Some(PluginMslSource {
            vertex_main_function: "",
            fragment_main_function: "frag",
            source: "kernel",
            fast_math: true,
        });
        assert!(create_program_static(&desc).is_err());

        let mut desc = empty_program();
        desc.hlsl = Some(mln_plugin::HlslSource { shared: "", vertex: "void main() {}", fragment: "" });
        assert!(create_program_static(&desc).is_err());

        let mut desc = empty_program();
        desc.spirv = Some(&[]);
        assert!(create_program_static(&desc).is_err());

        let mut desc = empty_program();
        desc.glsl_es = Some(PluginGlslEsSource {
            vertex: "",
            fragment: "void main() {}",
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &[],
        });
        assert!(create_program_static(&desc).is_err());
    }

    #[test]
    fn create_program_static_rejects_unknown_glsl_es_precision_references() {
        let block = BlockDesc {
            name: "Params",
            byte_size: 16,
            members: &[BlockMember { name: "u_alpha", ty: BlockMemberType::Float, offset: 0 }],
        };
        let buffers = [BufferDesc {
            name: "params",
            kind: PluginBufferKind::Uniform,
            slot: 0,
            stages: ShaderStages::Both,
            variants: PluginVariants::All,
            block: Some(block),
            storage_stride: 0,
        }];

        let mut desc = empty_program();
        desc.buffers = &buffers;
        desc.glsl_es = Some(PluginGlslEsSource {
            vertex: "void main() {}",
            fragment: "void main() {}",
            member_precisions: &[GlslEsMemberPrecision {
                block_name: "MissingBlock",
                precision: GlslPrecision::High,
                member_names: &["u_alpha"],
            }],
            attribute_precisions: &[],
            highp_samplers: &[],
        });
        assert!(create_program_static(&desc).is_err());

        desc.glsl_es = Some(PluginGlslEsSource {
            vertex: "void main() {}",
            fragment: "void main() {}",
            member_precisions: &[GlslEsMemberPrecision {
                block_name: "Params",
                precision: GlslPrecision::High,
                member_names: &["u_missing"],
            }],
            attribute_precisions: &[],
            highp_samplers: &[],
        });
        assert!(create_program_static(&desc).is_err());

        desc.glsl_es = Some(PluginGlslEsSource {
            vertex: "void main() {}",
            fragment: "void main() {}",
            member_precisions: &[],
            attribute_precisions: &[GlslEsAttributePrecision {
                precision: GlslPrecision::High,
                attribute_names: &["a_missing"],
            }],
            highp_samplers: &[],
        });
        assert!(create_program_static(&desc).is_err());

        desc.glsl_es = Some(PluginGlslEsSource {
            vertex: "void main() {}",
            fragment: "void main() {}",
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &["u_missing_tex"],
        });
        assert!(create_program_static(&desc).is_err());
    }

    #[test]
    fn identical_programs_and_strings_are_interned() {
        let mut first = empty_program();
        first.name = "intern_test_program";
        first.wgsl = Some(PluginWgslSource { vertex: "fn vs() {}", fragment: "fn fs() {}", prelude: "" });

        let a = create_program_static(&first).expect("valid program");
        let b = create_program_static(&first).expect("interned program");
        assert!(std::ptr::eq(a, b));

        let mut different = first;
        different.name = "intern_test_program_other";
        let c = create_program_static(&different).expect("distinct program");
        assert!(!std::ptr::eq(a, c));

        let s1 = intern_str("intern_test_attr".to_owned());
        let s2 = intern_str("intern_test_attr".to_owned());
        assert!(std::ptr::eq(s1, s2));
    }

    #[test]
    fn clip_layer_depth_requires_projection_and_distinguishes_interned_programs() {
        let mut invalid = empty_program();
        invalid.name = "clip_layer_depth_without_projection";
        invalid.clip_layer_depth = true;
        assert!(create_program_static(&invalid).is_err());

        let mut base = empty_program();
        base.name = "clip_layer_depth_projected";
        base.projection = ProjectionUniforms::PerDraw;
        base.wgsl = Some(PluginWgslSource { vertex: "fn vs() {}", fragment: "fn fs() {}", prelude: "" });

        let unclipped = create_program_static(&base).expect("unclipped program");
        assert!(!unclipped.clip_layer_depth);

        let mut clipped_desc = base;
        clipped_desc.clip_layer_depth = true;
        let clipped = create_program_static(&clipped_desc).expect("clipped program");
        assert!(clipped.clip_layer_depth);
        assert!(!std::ptr::eq(unclipped, clipped));
    }
}
