//! A variant's WGSL declarations, written from its program: the structs of
//! the blocks it reads, its vertex input, and the variables of its buffers,
//! textures and samplers. Its bind group layouts follow from the same
//! bindings.

use std::fmt::Write as _;

use crate::gfx_types::AttributeDataType;
use crate::gpu::validation::ShaderBinding;
use crate::gpu::{GpuError, ShaderKey};
use crate::shaders::bindings::{GLOBAL_INDEX_ID, TextureSlot};
use crate::shaders::block::{Block, MemberType, UniformBlock};
use crate::shaders::layer_ubo::{GlobalPaintParamsUBO, ProjectionUBO};
use crate::shaders::program::{Attribute, BufferKind, Stages, TextureRead, VertexWord};

/// The group of the buffers, each at the binding of its id.
pub const BUFFER_GROUP: u32 = 0;
/// The group of the textures: of the texture at slot `s`, its sampler at
/// binding `2s` and the texture at `2s + 1`.
pub const TEXTURE_GROUP: u32 = 1;

/// A slot's sampler and texture bindings, even where the sampler is omitted.
#[must_use]
pub fn texture_bindings(slot: TextureSlot) -> (u32, u32) {
    let sampler = 2 * slot.index() as u32;
    (sampler, sampler + 1)
}

/// The struct of the draw's index, `globalIndex`, a `u32` padded to the
/// index table's entries (`index_table.rs`).
const GLOBAL_INDEX_STRUCT: &str = "struct GlobalIndexUBO {\n    value: u32,\n    pad0: vec3<u32>,\n};\n";

/// How a draw supplies its element index to the shader's storage buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawIndex {
    Unused,
    Immediate,
    /// A dynamic uniform in the bind group after the buffers and textures.
    Uniform(u32),
}

/// What a variant of a program declares: the WGSL of its stages'
/// declarations, and the bindings its layouts have.
pub struct Declaration {
    /// The structs and the variables, which both stages declare.
    pub declarations: String,
    /// The vertex stage's input, `VertexInput`; empty for a program
    /// without attributes.
    pub vertex_input: String,
    /// One entry per logical buffer or texture, buffers first.
    pub reads: Vec<ShaderBinding>,
    pub buffers: Vec<LayoutEntry>,
    pub textures: Vec<LayoutEntry>,
    pub index: DrawIndex,
}

impl Declaration {
    /// The declaration of the variant of `key`.
    ///
    /// A variant reads each of the program's buffers, textures and
    /// attributes that its `Variants` include, and of an attribute of a
    /// property, only where it reads the property per vertex, without its
    /// `HAS_UNIFORM_u_<name>`. It reads the paint parameters where the
    /// program does, its projection as the program's
    /// `projection` says, and `globalIndex` where it
    /// reads a storage buffer. Fails where a block's struct would differ
    /// between two of its buffers.
    pub fn new(key: &ShaderKey, immediates: bool) -> Result<Declaration, GpuError> {
        let program = key.program();
        let mut structs = Structs::default();
        structs.add(GlobalPaintParamsUBO::BLOCK, None)?;
        // The prelude's functions take a projection.
        structs.add(ProjectionUBO::BLOCK, None)?;
        let mut declarations = String::new();
        let mut reads = Vec::new();
        let mut buffers = Vec::new();
        let mut textures = Vec::new();
        let mut indexed = false;
        for buffer in key.buffers() {
            let (kind, space, ty) = match buffer.kind {
                BufferKind::Uniform(block) | BufferKind::DrawUniform(block) => {
                    structs.add(block, None)?;
                    (BindingKind::Uniform, "uniform", block.name.to_owned())
                }
                BufferKind::Storage { block, stride } => {
                    indexed = true;
                    structs.add(block, Some(stride))?;
                    (BindingKind::Storage, "storage, read", format!("array<{}>", block.name))
                }
                BufferKind::Vertices(word) => {
                    let word = match word {
                        VertexWord::Uint => "u32",
                        VertexWord::Float => "f32",
                        VertexWord::Float4 => "vec4<f32>",
                    };
                    (BindingKind::Storage, "storage, read", format!("array<{word}>"))
                }
            };
            let binding = buffer.id.index() as u32;
            _ = writeln!(
                declarations,
                "@group({BUFFER_GROUP}) @binding({binding}) var<{space}> {}: {ty};",
                buffer.name
            );
            reads.push(ShaderBinding::Buffer { id: buffer.id, min_size: buffer.min_size() as u64 });
            buffers.push(LayoutEntry { binding, visibility: buffer.stages, kind });
        }
        for (slot, texture) in key.textures() {
            let visibility = texture.stages;
            let (sampler, binding) = texture_bindings(slot);
            let depth_compare = texture.is_depth_compare();
            reads.push(ShaderBinding::Texture { slot, depth_compare });
            let sampler_type = match texture.read {
                TextureRead::Filtered => Some(BindingKind::Filtering),
                TextureRead::Unfiltered => Some(BindingKind::NonFiltering),
                TextureRead::DepthCompare => Some(BindingKind::Comparison),
                TextureRead::Texels => None,
            };
            if let Some(kind) = sampler_type {
                let ty = if depth_compare { "sampler_comparison" } else { "sampler" };
                _ = writeln!(
                    declarations,
                    "@group({TEXTURE_GROUP}) @binding({sampler}) var {}_sampler: {ty};",
                    texture.name
                );
                textures.push(LayoutEntry { binding: sampler, visibility, kind });
            }
            let (ty, sample_type) = if depth_compare {
                ("texture_depth_2d", BindingKind::Depth)
            } else {
                ("texture_2d<f32>", BindingKind::Float { filterable: texture.filterable() })
            };
            _ = writeln!(declarations, "@group({TEXTURE_GROUP}) @binding({binding}) var {}: {ty};", texture.name);
            textures.push(LayoutEntry { binding, visibility, kind: sample_type });
        }
        let index = if !indexed {
            DrawIndex::Unused
        } else if immediates {
            declarations
                .push_str("struct GlobalIndexUBO { value: u32, };\nvar<immediate> globalIndex: GlobalIndexUBO;\n");
            DrawIndex::Immediate
        } else {
            let group = if textures.is_empty() { TEXTURE_GROUP } else { TEXTURE_GROUP + 1 };
            _ = writeln!(
                declarations,
                "@group({group}) @binding({GLOBAL_INDEX_ID}) var<uniform> globalIndex: GlobalIndexUBO;"
            );
            DrawIndex::Uniform(group)
        };

        let mut vertex_input = String::new();
        let mut inputs = program.locations().filter(|(_, _, attribute)| key.reads(attribute)).peekable();
        if inputs.peek().is_some() {
            vertex_input.push_str("struct VertexInput {\n");
            for (location, _, attribute) in inputs {
                let ty = input_type(attribute, program.is_property(attribute));
                _ = writeln!(vertex_input, "    @location({location}) {}: {ty},", attribute.name);
            }
            vertex_input.push_str("};\n");
        }

        let mut text = structs.text;
        if matches!(index, DrawIndex::Uniform(_)) {
            text.push_str(GLOBAL_INDEX_STRUCT);
        }
        text.push_str(&declarations);
        Ok(Declaration { declarations: text, vertex_input, reads, buffers, textures, index })
    }
}

/// One binding of a WebGPU bind group layout.
pub struct LayoutEntry {
    pub binding: u32,
    pub visibility: Stages,
    pub kind: BindingKind,
}

#[derive(Clone, Copy)]
pub enum BindingKind {
    Uniform,
    Storage,
    Filtering,
    NonFiltering,
    Comparison,
    Depth,
    Float { filterable: bool },
}

/// The WGSL type that the vertex stage reads `attribute` as: of its
/// format, but a property's float values as a pair, to mix by zoom.
fn input_type(attribute: &Attribute, property: bool) -> String {
    use AttributeDataType as A;
    let (scalar, count) = match attribute.format {
        A::Byte | A::Short | A::Int => ("i32", 1),
        A::Byte2 | A::Short2 | A::Int2 => ("i32", 2),
        A::Byte3 | A::Short3 | A::Int3 => ("i32", 3),
        A::Byte4 | A::Short4 | A::Int4 => ("i32", 4),
        A::UByte | A::UShort | A::UInt => ("u32", 1),
        A::UByte2 | A::UShort2 | A::UInt2 => ("u32", 2),
        A::UByte3 | A::UShort3 | A::UInt3 => ("u32", 3),
        A::UByte4 | A::UShort4 | A::UInt4 => ("u32", 4),
        A::Float if property => ("f32", 2),
        A::Float => ("f32", 1),
        A::Float2 => ("f32", 2),
        A::Float3 => ("f32", 3),
        A::Float4 | A::UByte4Normalized => ("f32", 4),
    };
    if count == 1 { scalar.to_owned() } else { format!("vec{count}<{scalar}>") }
}

/// The structs of the blocks a variant reads, each once.
#[derive(Default)]
struct Structs {
    /// Each block's name and size in WGSL.
    written: Vec<(&'static str, usize)>,
    text: String,
}

impl Structs {
    /// Adds the struct of `block`, the element of an array `stride` bytes
    /// apart if `stride` is given: one larger than the block ends in
    /// padding, its last member's `@size`. Fails if the struct is written
    /// already with another size.
    fn add(&mut self, block: &'static Block, stride: Option<usize>) -> Result<(), GpuError> {
        let size = stride.unwrap_or(block.size);
        if let Some(&(_, written)) = self.written.iter().find(|(name, _)| *name == block.name) {
            return if written == size {
                Ok(())
            } else {
                Err(GpuError::invalid(format!("{} is read with strides of {written} and {size}", block.name)))
            };
        }
        self.written.push((block.name, size));
        _ = writeln!(self.text, "struct {} {{", block.name);
        for (index, member) in block.members.iter().enumerate() {
            let ty = match member.ty {
                MemberType::Float => "f32".to_owned(),
                MemberType::Int => "i32".to_owned(),
                MemberType::Uint => "u32".to_owned(),
                MemberType::Vec2 => "vec2<f32>".to_owned(),
                MemberType::Vec3 => "vec3<f32>".to_owned(),
                MemberType::Vec4 => "vec4<f32>".to_owned(),
                MemberType::UVec4 => "vec4<u32>".to_owned(),
                MemberType::Mat4 => "mat4x4<f32>".to_owned(),
                MemberType::Vec4Array(n) => format!("array<vec4<f32>, {n}>"),
            };
            let padding = size - block.size;
            if index + 1 == block.members.len() && padding > 0 {
                let member_size = block.size - member.offset;
                _ = writeln!(self.text, "    @size({}) {}: {ty},", member_size + padding, member.name);
            } else {
                _ = writeln!(self.text, "    {}: {ty},", member.name);
            }
        }
        self.text.push_str("};\n");
        Ok(())
    }
}

#[test]
fn a_union_stride_pads_the_block_to_it() {
    use crate::shaders::block::Member;
    const BLOCK: &Block =
        &Block { name: "Item", size: 16, members: &[Member { name: "value", ty: MemberType::Vec4, offset: 0 }] };
    let mut structs = Structs::default();
    structs.add(BLOCK, Some(48)).unwrap();
    assert!(structs.text.ends_with("    @size(48) value: vec4<f32>,\n};\n"));
    assert!(structs.add(BLOCK, Some(48)).is_ok());
    assert!(structs.add(BLOCK, None).is_err());
}
