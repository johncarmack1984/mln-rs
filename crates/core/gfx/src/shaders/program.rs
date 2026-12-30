//! What a program reads, the same on every backend, and the text it
//! compiles from in each language.

use std::hash::{Hash, Hasher};
use std::{fmt, ptr};

use crate::gfx_types::AttributeDataType;
use crate::gpu::{ShaderKey, VertexStep};
use crate::projection_variant::ProjectionVariant;
use crate::shaders::bindings::{
    BlockBinding, BufferBinding, FIRST_UNIFORM_ID, FIRST_VERTICES_ID, FRAGMENT_DRAW_ID, MAX_TEXTURES, PAINT_PARAMS_ID,
    PROJECTION_ID, TextureSlot, UNIFORM_SLOTS, VERTEX_DRAW_ID, VERTICES_SLOTS, VerticesBinding,
};
use crate::shaders::block::{Block, UniformBlock};
use crate::shaders::layer_ubo::{GlobalPaintParamsUBO, ProjectionUBO};
use crate::shaders::source::Sources;

/// A program: the buffers, attributes, textures and paint properties its
/// shader reads, and the text its shaders compile from.
///
/// A program is the `static` that declares it: two programs are equal only
/// if they are the same `static`. A backend compiles it from its text in the
/// backend's language ([`sources`](Program::sources)).
///
/// A buffer binds at the id of its [`ProgramBuffer`]
/// ([`buffer_id`](Program::buffer_id)). A program reads the engine's paint
/// parameters ([`PAINT_PARAMS`]) as its
/// [`paint_params`](Program::paint_params) says, its projection as its
/// [`projection`](Program::projection) says, and the draw's index where it
/// reads a storage buffer. Each buffer, texture and attribute says which
/// stages read it, and which of the program's variants do ([`Variants`]).
/// An attribute's location is its
/// index in [`attributes`](Program::attributes), or, past the vertex
/// attributes', in [`instance_attributes`](Program::instance_attributes),
/// and a texture's slot its index in [`textures`](Program::textures): a draw
/// names them by these ([`location`](Program::location),
/// [`texture_slot`](Program::texture_slot)), and a backend binds each where
/// its shaders read it, which is there unless its sources number them
/// otherwise.
pub struct Program {
    /// Its name, for logs and labels.
    pub name: &'static str,
    /// The buffers of its own that its shaders read.
    pub buffers: &'static [ProgramBuffer],
    /// The stages that read the engine's paint parameters
    /// ([`PAINT_PARAMS`]), if any. The renderer binds them for every draw.
    pub paint_params: Option<Stages>,
    /// How its vertex stage reads the draw's projection.
    pub projection: Projection,
    /// Whether the vertex stage honors `projection.depth_offset` in
    /// `applyLayerDepth` on non-globe projections (positive for a fixed `[0, 1]`
    /// viewport sublayer depth, negative to flatten clip Z to `0.0` under a
    /// per-layer viewport depth range).
    pub clip_layer_depth: bool,
    /// The attributes that step once a vertex.
    pub attributes: &'static [Attribute],
    /// The attributes that step once an instance.
    pub instance_attributes: &'static [Attribute],
    /// The textures it samples.
    pub textures: &'static [ProgramTexture],
    /// The paint properties it reads: those whose `HAS_UNIFORM_u_<name>`
    /// its source tests, and no others, since a variant defines only these.
    /// At most [`PropertySet::CAPACITY`].
    pub properties: &'static [Property],
    /// The defines a draw may add to its key ([`define`](Program::define)):
    /// those of its [`Variants::Defined`] items, and those its sources test
    /// alone. At most [`Define::CAPACITY`].
    pub defines: &'static [&'static str],
    /// The text its shaders compile from, in each language it has.
    pub sources: Sources,
}

/// How a [`Program`]'s vertex stage reads the draw's projection block, a
/// [`ProjectionUBO`], at [`PROJECTION_ID`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    /// It reads none: its geometry is in clip space or the view's, as a quad
    /// over the whole frame.
    None,
    /// From [`PROJECTION`], the element of each draw.
    PerDraw,
    /// From [`OWN_PROJECTION`], a block of the draw's own.
    Own,
}

/// A buffer a program reads, by its name in the program's shaders.
///
/// A program's buffers take the ids that the constructors give them
/// ([`bindings`](crate::shaders::bindings)):
///
/// - a uniform block that all of a layer's draws share, the id of its slot
///   ([`uniform`](ProgramBuffer::uniform));
/// - a block of each draw's values, in a storage buffer of an element per
///   draw ([`storage`](ProgramBuffer::storage)) or in a uniform block of the
///   draw's own ([`draw_uniform`](ProgramBuffer::draw_uniform)), the id of
///   the [`Stages`] that read it;
/// - a vertex buffer that the vertex stage reads as a storage buffer, the
///   id of its slot ([`vertices`](ProgramBuffer::vertices)).
#[derive(Clone, Copy, Debug)]
pub struct ProgramBuffer {
    /// The id a draw binds it at.
    pub id: BufferBinding,
    /// The name its shaders read it by: the variable of a block, or of an
    /// array of its elements or of the vertices.
    pub name: &'static str,
    pub kind: BufferKind,
    /// The stages that read it.
    pub stages: Stages,
    /// The variants that read it.
    pub variants: Variants,
}

/// How a program reads a [`ProgramBuffer`].
#[derive(Clone, Copy, Debug)]
pub enum BufferKind {
    /// A block that all of a layer's draws share.
    Uniform(&'static Block),
    /// A block of the draw's own.
    DrawUniform(&'static Block),
    /// An array of blocks, `stride` bytes apart, which a shader indexes by
    /// the draw's `globalIndex`
    /// ([`Draw::global_index`](crate::gpu::Draw::global_index)). A stride
    /// larger than the block's size is that of a union of the blocks of the
    /// layer's programs, whose draws write one buffer.
    Storage { block: &'static Block, stride: usize },
    /// A vertex buffer, which the vertex stage reads as a storage buffer
    /// by vertex index, where the backend binds one
    /// ([`Caps::binds_vertex_buffers`](crate::gpu::Caps::binds_vertex_buffers)).
    Vertices(VertexWord),
}

/// The elements a vertex stage reads from a [`Vertices`](BufferKind::Vertices) buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexWord {
    /// `u32`s, which pack integers.
    Uint,
    /// `f32`s.
    Float,
    /// Four floats at a time, aligned to 16 bytes.
    Float4,
}

/// A shader stage of a [`Program`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The vertex stage.
    Vertex,
    /// The fragment stage.
    Fragment,
}

impl Stage {
    /// Whether `stages` includes this stage.
    #[must_use]
    pub const fn reads(self, stages: Stages) -> bool {
        stages.includes(self)
    }
}

/// The stages of a program that read an item of it. Those that read a block
/// of each draw's values give the block its id: a program has one such
/// block for each, and the block that both stages read takes the id of
/// uniform slot 0, so a program with one has its uniform block at slot 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stages {
    /// Only the vertex stage.
    Vertex,
    /// Only the fragment stage.
    Fragment,
    /// Both stages.
    Both,
}

impl Stages {
    /// Whether the vertex stage is one of these.
    #[must_use]
    pub const fn vertex(self) -> bool {
        matches!(self, Stages::Vertex | Stages::Both)
    }

    /// Whether the fragment stage is one of these.
    #[must_use]
    pub const fn fragment(self) -> bool {
        matches!(self, Stages::Fragment | Stages::Both)
    }

    /// Whether `stage` is one of these.
    #[must_use]
    pub const fn includes(self, stage: Stage) -> bool {
        match stage {
            Stage::Vertex => self.vertex(),
            Stage::Fragment => self.fragment(),
        }
    }

    /// The id of a block of each draw's values that these stages read.
    #[must_use]
    pub const fn id(self) -> BlockBinding {
        match self {
            Stages::Vertex => VERTEX_DRAW_ID,
            Stages::Fragment => FRAGMENT_DRAW_ID,
            Stages::Both => FIRST_UNIFORM_ID,
        }
    }
}

/// The variants of a program that read an item of it, which a backend's
/// source declares it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variants {
    /// All of them.
    All,
    /// Those that stand on terrain ([`TERRAIN_DEFINE`]).
    Standing,
    /// Those that read some of the program's properties per vertex: not
    /// every one from its uniform.
    PerVertex,
    /// Those compiled with the define of this name, which a draw adds to
    /// its key ([`ShaderKey::with_define`]).
    Defined(&'static str),
}

impl ProgramBuffer {
    /// The uniform block `name` of a `T`, which all the draws of a layer
    /// share, at uniform block slot `slot`, 0 or 1, and which `stages` read.
    #[must_use]
    pub const fn uniform<T: UniformBlock>(name: &'static str, slot: usize, stages: Stages) -> ProgramBuffer {
        assert!(slot < UNIFORM_SLOTS, "a program has two uniform block slots");
        let id = BlockBinding(FIRST_UNIFORM_ID.0 + slot as u8);
        ProgramBuffer::new(BufferBinding::Block(id), name, BufferKind::Uniform(T::BLOCK), stages)
    }

    /// The uniform block `name` of a `T` of a draw's own values, which
    /// `stages` read.
    #[must_use]
    pub const fn draw_uniform<T: UniformBlock>(name: &'static str, stages: Stages) -> ProgramBuffer {
        ProgramBuffer::new(BufferBinding::Block(stages.id()), name, BufferKind::DrawUniform(T::BLOCK), stages)
    }

    /// The storage buffer `name` of a `T` per draw, which `stages` read.
    #[must_use]
    pub const fn storage<T: UniformBlock>(name: &'static str, stages: Stages) -> ProgramBuffer {
        ProgramBuffer::union_storage::<T, T>(name, stages)
    }

    /// The storage buffer `name` of elements of a `U`, a union of a `T` and
    /// the blocks of the other programs whose draws write the buffer, which
    /// `stages` read.
    #[must_use]
    pub const fn union_storage<T: UniformBlock, U: bytemuck::Pod>(name: &'static str, stages: Stages) -> ProgramBuffer {
        assert!(size_of::<T>() <= size_of::<U>(), "a union is as large as its blocks");
        let kind = BufferKind::Storage { block: T::BLOCK, stride: size_of::<U>() };
        ProgramBuffer::new(BufferBinding::Block(stages.id()), name, kind, stages)
    }

    /// The vertex buffer `name`, which the vertex stage reads as a storage
    /// buffer of `word`s, at vertex buffer slot `slot`, 0, 1 or 2.
    #[must_use]
    pub const fn vertices(name: &'static str, slot: usize, word: VertexWord) -> ProgramBuffer {
        assert!(slot < VERTICES_SLOTS, "a program has three vertex buffer slots");
        let id = VerticesBinding(FIRST_VERTICES_ID.0 + slot as u8);
        ProgramBuffer::new(BufferBinding::Vertices(id), name, BufferKind::Vertices(word), Stages::Vertex)
    }

    const fn new(id: BufferBinding, name: &'static str, kind: BufferKind, stages: Stages) -> ProgramBuffer {
        ProgramBuffer { id, name, kind, stages, variants: Variants::All }
    }

    /// It, read only in `variants`.
    #[must_use]
    pub const fn only_in(self, variants: Variants) -> ProgramBuffer {
        ProgramBuffer { variants, ..self }
    }

    /// Exposes this buffer to the fragment stage too while keeping its
    /// existing binding slot (for example, [`VERTEX_DRAW_ID`] when uniform
    /// slot 0 or another `Stages::Both` buffer already occupies
    /// [`FIRST_UNIFORM_ID`]).
    #[must_use]
    pub const fn shared_with_fragment(self) -> ProgramBuffer {
        ProgramBuffer { stages: Stages::Both, ..self }
    }

    /// Moves this buffer to the vertex stage while keeping its existing
    /// binding slot (for example, [`FRAGMENT_DRAW_ID`] when another vertex
    /// storage buffer already occupies [`VERTEX_DRAW_ID`]).
    #[must_use]
    pub const fn vertex_only(self) -> ProgramBuffer {
        ProgramBuffer { stages: Stages::Vertex, ..self }
    }

    /// The block the shaders read of it, or of each of its elements; `None`
    /// for a vertex buffer.
    #[must_use]
    pub const fn block(&self) -> Option<&'static Block> {
        match self.kind {
            BufferKind::Uniform(block) | BufferKind::DrawUniform(block) | BufferKind::Storage { block, .. } => {
                Some(block)
            }
            BufferKind::Vertices(_) => None,
        }
    }

    /// Bytes needed for one block, one storage element including its padding,
    /// or one element of a vertex buffer.
    #[must_use]
    pub const fn min_size(&self) -> usize {
        match self.kind {
            BufferKind::Uniform(block) | BufferKind::DrawUniform(block) => block.size,
            BufferKind::Storage { stride, .. } => stride,
            BufferKind::Vertices(VertexWord::Float4) => size_of::<[f32; 4]>(),
            BufferKind::Vertices(VertexWord::Float | VertexWord::Uint) => size_of::<u32>(),
        }
    }

    /// The bytes between its elements; `None` for a buffer of one block or
    /// of vertices.
    #[must_use]
    pub const fn stride(&self) -> Option<usize> {
        match self.kind {
            BufferKind::Storage { stride, .. } => Some(stride),
            _ => None,
        }
    }
}

/// The paint parameters' block, which the renderer binds for every draw, and
/// which the stages that a program's
/// [`paint_params`](Program::paint_params) names read.
pub const PAINT_PARAMS: ProgramBuffer = ProgramBuffer::new(
    BufferBinding::Block(PAINT_PARAMS_ID),
    "paintParams",
    BufferKind::Uniform(GlobalPaintParamsUBO::BLOCK),
    Stages::Both,
);

/// The projection of each draw, a storage buffer that a layer writes from
/// the tile projections of its draws.
pub const PROJECTION: ProgramBuffer = ProgramBuffer::new(
    BufferBinding::Block(PROJECTION_ID),
    "projectionVector",
    BufferKind::Storage { block: ProjectionUBO::BLOCK, stride: size_of::<ProjectionUBO>() },
    Stages::Vertex,
);

/// The projection of a draw's own.
pub const OWN_PROJECTION: ProgramBuffer = ProgramBuffer::new(
    BufferBinding::Block(PROJECTION_ID),
    "projection",
    BufferKind::DrawUniform(ProjectionUBO::BLOCK),
    Stages::Vertex,
);

/// A vertex or instance attribute of a program, which its vertex stage
/// reads (in GLSL and GLSL ES, as `a_<name>`): of a paint property's values
/// where it has the property's name, which only the variants that read the
/// property per vertex read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attribute {
    pub name: &'static str,
    /// The format a draw without data for it binds.
    pub format: AttributeDataType,
    /// The variants that read it.
    pub variants: Variants,
}

impl Attribute {
    #[must_use]
    pub const fn new(name: &'static str, format: AttributeDataType) -> Attribute {
        Attribute { name, format, variants: Variants::All }
    }

    /// It, read only in `variants`.
    #[must_use]
    pub const fn only_in(self, variants: Variants) -> Attribute {
        Attribute { variants, ..self }
    }
}

/// A texture a program reads (in GLSL and GLSL ES, as `u_<name>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramTexture {
    pub name: &'static str,
    pub read: TextureRead,
    /// The stages that read it.
    pub stages: Stages,
    /// The variants that read it.
    pub variants: Variants,
}

/// How a program's shaders read a [`ProgramTexture`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureRead {
    /// With a sampler, which may filter it.
    Filtered,
    /// With a sampler that doesn't filter it: of a format that can't be
    /// filtered, as `Rgba32Float`.
    Unfiltered,
    /// Texel by texel, without a sampler.
    Texels,
    /// A depth texture read with a hardware comparison sampler.
    DepthCompare,
}

impl ProgramTexture {
    /// A slot that the program's shaders don't read, which keeps the
    /// textures after it at the slots their sources name.
    pub const UNUSED: ProgramTexture =
        ProgramTexture { name: "", read: TextureRead::Filtered, stages: Stages::Both, variants: Variants::All };

    /// The texture `name`, which `stages` sample and may filter.
    #[must_use]
    pub const fn new(name: &'static str, stages: Stages) -> ProgramTexture {
        ProgramTexture { name, read: TextureRead::Filtered, stages, variants: Variants::All }
    }

    /// The texture `name`, which `stages` sample without filtering it.
    #[must_use]
    pub const fn unfilterable(name: &'static str, stages: Stages) -> ProgramTexture {
        ProgramTexture { name, read: TextureRead::Unfiltered, stages, variants: Variants::All }
    }

    /// The texture `name`, whose texels `stages` read.
    #[must_use]
    pub const fn texels(name: &'static str, stages: Stages) -> ProgramTexture {
        ProgramTexture { name, read: TextureRead::Texels, stages, variants: Variants::All }
    }

    /// The depth texture `name`, which `stages` sample with a hardware
    /// comparison sampler.
    #[must_use]
    pub const fn depth_compare(name: &'static str, stages: Stages) -> ProgramTexture {
        ProgramTexture { name, read: TextureRead::DepthCompare, stages, variants: Variants::All }
    }

    /// It, read only in `variants`.
    #[must_use]
    pub const fn only_in(self, variants: Variants) -> ProgramTexture {
        ProgramTexture { variants, ..self }
    }

    /// Whether a shader may filter it as a color texture.
    #[must_use]
    pub const fn filterable(&self) -> bool {
        matches!(self.read, TextureRead::Filtered)
    }

    /// Whether its shaders read it with a sampler.
    #[must_use]
    pub const fn sampled(&self) -> bool {
        !matches!(self.read, TextureRead::Texels)
    }

    /// Whether its shaders read it as a depth texture with a comparison
    /// sampler.
    #[must_use]
    pub const fn is_depth_compare(&self) -> bool {
        matches!(self.read, TextureRead::DepthCompare)
    }

    /// Whether it is [`UNUSED`](Self::UNUSED).
    #[must_use]
    pub const fn is_unused(&self) -> bool {
        self.name.is_empty()
    }
}

/// A paint property a program reads: from its uniform, `u_<name>`, in a
/// variant that reads it from there, otherwise from the values a layer binds
/// to the program's attribute of its name.
#[derive(Clone, Copy, Debug)]
pub struct Property {
    pub name: &'static str,
}

impl Property {
    #[must_use]
    pub const fn new(name: &'static str) -> Property {
        Property { name }
    }
}

/// The properties of a program that a variant reads from their uniforms,
/// by their index in [`properties`](Program::properties).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PropertySet(u16);

impl PropertySet {
    /// The most properties a program has.
    pub const CAPACITY: usize = u16::BITS as usize;

    /// The properties of `program` that `read` picks.
    #[must_use]
    pub fn of(program: &Program, mut read: impl FnMut(&Property) -> bool) -> PropertySet {
        let mut bits = 0;
        for (index, property) in program.properties.iter().enumerate().take(PropertySet::CAPACITY) {
            if read(property) {
                bits |= 1 << index;
            }
        }
        PropertySet(bits)
    }

    pub(crate) fn bits(self) -> u16 {
        self.0
    }

    /// Whether it has the property at `index`.
    #[must_use]
    pub fn contains(self, index: usize) -> bool {
        index < PropertySet::CAPACITY && self.0 & (1 << index) != 0
    }
}

/// The define that compiles a program's globe variants.
pub const GLOBE_DEFINE: &str = "PROJECTION_GLOBE";
/// The define that compiles a program's variants that stand on terrain.
pub const TERRAIN_DEFINE: &str = "TERRAIN";
/// The define that compiles a program's 2D variants that apply the layer's depth ([`clip_layer_depth`](Program::clip_layer_depth)).
pub const CLIP_LAYER_DEPTH_DEFINE: &str = "CLIP_LAYER_DEPTH";
/// The defines the engine itself sets on shader variants.
pub const ENGINE_DEFINES: &[&str] = &[GLOBE_DEFINE, TERRAIN_DEFINE, CLIP_LAYER_DEPTH_DEFINE];
/// The start of the define that has a variant read the property named by the rest from its uniform.
pub const UNIFORM_DEFINE_PREFIX: &str = "HAS_UNIFORM_u_";

/// One of a program's [`defines`](Program::defines), which a draw adds to
/// its key ([`ShaderKey::with_define`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Define {
    name: &'static str,
}

impl Define {
    /// The most defines a program declares.
    pub const CAPACITY: usize = u8::BITS as usize;

    #[must_use]
    pub const fn name(self) -> &'static str {
        self.name
    }
}

impl Program {
    /// The location of the attribute `name`: its index in
    /// [`attributes`](Program::attributes), or in
    /// [`instance_attributes`](Program::instance_attributes) past the
    /// vertex attributes'. For a `const`, whose build fails where the
    /// program has no such attribute, as the call does.
    #[must_use]
    pub const fn location(&self, name: &str) -> usize {
        let location = match position(self.attributes, name) {
            Some(index) => Some(index),
            None => match position(self.instance_attributes, name) {
                Some(index) => Some(self.attributes.len() + index),
                None => None,
            },
        };
        assert!(location.is_some(), "the program has no attribute of the name");
        match location {
            Some(location) => location,
            None => 0,
        }
    }

    /// The attribute at `location` ([`location`](Program::location)), and
    /// the step of its buffer.
    #[must_use]
    pub fn attribute_at(&self, location: usize) -> Option<(VertexStep, &'static Attribute)> {
        match location.checked_sub(self.attributes.len()) {
            None => Some((VertexStep::Vertex, &self.attributes[location])),
            Some(index) => self.instance_attributes.get(index).map(|attribute| (VertexStep::Instance, attribute)),
        }
    }

    /// The attributes, each with its location and the step of its buffer.
    pub fn locations(&self) -> impl Iterator<Item = (usize, VertexStep, &'static Attribute)> + use<> {
        let vertex = self.attributes.iter().map(|attribute| (VertexStep::Vertex, attribute));
        let instance = self.instance_attributes.iter().map(|attribute| (VertexStep::Instance, attribute));
        vertex.chain(instance).enumerate().map(|(location, (step, attribute))| (location, step, attribute))
    }

    /// The define `name` of [`defines`](Program::defines). For a `const`,
    /// whose build fails where the program doesn't declare it, as the call
    /// does.
    #[must_use]
    pub const fn define(&self, name: &str) -> Define {
        let mut index = 0;
        while index < self.defines.len() && !same(self.defines[index], name) {
            index += 1;
        }
        assert!(index < self.defines.len(), "the program declares no define of the name");
        assert!(index < Define::CAPACITY, "the program declares more defines than a key holds");
        Define { name: self.defines[index] }
    }

    /// The index of the define `name` in [`defines`](Program::defines).
    #[must_use]
    pub fn define_index(&self, name: &str) -> Option<usize> {
        self.defines.iter().take(Define::CAPACITY).position(|&define| define == name)
    }

    /// The index of the property `name` in [`properties`](Program::properties).
    #[must_use]
    pub fn property_index(&self, name: &str) -> Option<usize> {
        self.properties.iter().take(PropertySet::CAPACITY).position(|property| property.name == name)
    }

    /// The defines of the variants that read some of its buffers,
    /// attributes or textures only where a draw adds the define
    /// ([`Variants::Defined`]), and those its sources test
    /// ([`Sources::defines`]), each once.
    #[must_use]
    pub fn variant_defines(&self) -> Vec<&'static str> {
        let buffers = self.buffers.iter().map(|buffer| buffer.variants);
        let attributes = self.locations().map(|(_, _, attribute)| attribute.variants);
        let textures = self.textures.iter().map(|texture| texture.variants);
        let mut defines: Vec<&'static str> = buffers
            .chain(attributes)
            .chain(textures)
            .filter_map(|variants| match variants {
                Variants::Defined(define) => Some(define),
                Variants::All | Variants::Standing | Variants::PerVertex => None,
            })
            .chain(self.sources.defines.iter().copied())
            .collect();
        defines.sort_unstable();
        defines.dedup();
        defines
    }

    /// Asserts that each of `programs` samples at most [`MAX_TEXTURES`]
    /// textures. For a `const` over a crate's programs, whose build fails
    /// where one samples more, as the call does.
    pub const fn assert_textures_fit(programs: &[&Program]) {
        let mut i = 0;
        while i < programs.len() {
            assert!(
                programs[i].textures.len() <= MAX_TEXTURES,
                "a program has more textures than a program can sample"
            );
            i += 1;
        }
    }

    /// Whether the program declares a depth-compare texture at `slot`.
    #[must_use]
    pub const fn is_depth_compare(&self, slot: TextureSlot) -> bool {
        let index = slot.index();
        index < self.textures.len() && self.textures[index].is_depth_compare()
    }

    /// The slot of the texture `name` in `textures`. For a `const`, whose
    /// build fails where `textures` has no such texture, as the call does.
    #[must_use]
    pub const fn texture_slot_in(textures: &[ProgramTexture], name: &str) -> TextureSlot {
        let mut slot = 0;
        while slot < textures.len() && (textures[slot].is_unused() || !same(textures[slot].name, name)) {
            slot += 1;
        }
        assert!(slot < textures.len(), "the program has no texture of the name");
        assert!(slot < MAX_TEXTURES, "the program has more textures than a program can sample");
        TextureSlot(slot as u8)
    }

    /// The slot of the texture `name`, its index in
    /// [`textures`](Program::textures). For a `const`, whose build fails
    /// where the program has no such texture, as the call does.
    #[must_use]
    pub const fn texture_slot(&self, name: &str) -> TextureSlot {
        Self::texture_slot_in(self.textures, name)
    }

    /// The id of the buffer `name` of [`buffers`](Program::buffers). For a
    /// `const`, whose build fails where the program has no such buffer, as
    /// the call does.
    #[must_use]
    pub const fn buffer_id(&self, name: &str) -> BufferBinding {
        let mut index = 0;
        while index < self.buffers.len() && !same(self.buffers[index].name, name) {
            index += 1;
        }
        assert!(index < self.buffers.len(), "the program has no buffer of the name");
        self.buffers[index].id
    }

    /// The id of the block `name` of [`buffers`](Program::buffers). For a
    /// `const`, as [`buffer_id`](Program::buffer_id) is.
    #[must_use]
    pub const fn block_binding(&self, name: &str) -> BlockBinding {
        let id = self.buffer_id(name);
        assert!(matches!(id, BufferBinding::Block(_)), "the program's buffer of the name is not a block");
        BlockBinding(id.index() as u8)
    }

    /// The id of the vertex buffer `name` of [`buffers`](Program::buffers),
    /// which the vertex stage reads as a storage buffer. For a `const`, as
    /// [`buffer_id`](Program::buffer_id) is.
    #[must_use]
    pub const fn vertices_binding(&self, name: &str) -> VerticesBinding {
        let id = self.buffer_id(name);
        assert!(matches!(id, BufferBinding::Vertices(_)), "the program's buffer of the name is not a vertex buffer");
        VerticesBinding(id.index() as u8)
    }

    /// The engine's buffer that the program reads its projection from, as
    /// its [`projection`](Program::projection) says.
    #[must_use]
    pub const fn projection_buffer(&self) -> Option<&'static ProgramBuffer> {
        match self.projection {
            Projection::None => None,
            Projection::PerDraw => Some(&PROJECTION),
            Projection::Own => Some(&OWN_PROJECTION),
        }
    }

    /// Whether the fragment prelude can use the frame's paint parameters.
    #[must_use]
    pub fn fragment_reads_paint_params(&self) -> bool {
        self.paint_params.is_some_and(Stages::fragment)
    }

    /// Every buffer the program reads: the paint parameters (with the stages
    /// that read them), the projection buffer if any, and its own buffers.
    pub fn all_buffers(&self) -> impl Iterator<Item = ProgramBuffer> + use<'_> {
        let paint_params = self.paint_params.map(|stages| ProgramBuffer { stages, ..PAINT_PARAMS });
        paint_params.into_iter().chain(self.projection_buffer().copied()).chain(self.buffers.iter().copied())
    }

    /// Whether `attribute` carries the per-vertex values of one of this
    /// program's [`properties`](Program::properties).
    #[must_use]
    pub fn is_property(&self, attribute: &Attribute) -> bool {
        self.properties.iter().any(|property| property.name == attribute.name)
    }

    /// The preprocessor `#if` directive that guards items read only in
    /// `variants`, or `None` when every variant reads them.
    #[must_use]
    pub fn variant_condition(&self, variants: Variants) -> Option<String> {
        match variants {
            Variants::All => None,
            Variants::Standing => Some(format!("#if defined({TERRAIN_DEFINE})")),
            Variants::PerVertex if self.properties.is_empty() => None,
            Variants::PerVertex => {
                let uniforms: Vec<String> = self
                    .properties
                    .iter()
                    .map(|property| format!("!defined({UNIFORM_DEFINE_PREFIX}{})", property.name))
                    .collect();
                Some(format!("#if {}", uniforms.join(" || ")))
            }
            Variants::Defined(name) => Some(format!("#if defined({name})")),
        }
    }

    /// The preprocessor `#if` directives (one per line) that guard
    /// `attribute`: its [`Variants`] condition and, when it backs a paint
    /// property, `!defined(HAS_UNIFORM_u_<name>)`.
    #[must_use]
    pub fn attribute_condition(&self, attribute: &Attribute) -> Option<String> {
        let property =
            self.is_property(attribute).then(|| format!("#if !defined({UNIFORM_DEFINE_PREFIX}{})", attribute.name));
        match (self.variant_condition(attribute.variants), property) {
            (None, None) => None,
            (Some(condition), None) | (None, Some(condition)) => Some(condition),
            (Some(variants), Some(property)) => Some(format!("{variants}\n{property}")),
        }
    }

    /// The key of the variant that reads `uniforms`, properties of the
    /// program, from their uniforms, for `variant`'s projection: a
    /// `HAS_UNIFORM_u_<name>` define for each of `uniforms`, and the globe's
    /// and terrain's defines of its variant. The pixel ratio isn't part of
    /// it: shaders read it from the paint parameters, so one variant draws
    /// at every ratio.
    #[must_use]
    pub fn variant_key<'a>(
        &'static self,
        uniforms: impl IntoIterator<Item = &'a Property>,
        variant: ProjectionVariant,
    ) -> ShaderKey {
        let names: Vec<&str> = uniforms.into_iter().map(|property| property.name).collect();
        let uniforms = PropertySet::of(self, |property| names.contains(&property.name));
        ShaderKey::variant(self, variant, uniforms)
    }
}

/// Writes what `write` appends to `out`, wrapped in the `#if` lines of
/// `condition` and matching `#endif` lines when `condition` is `Some`.
pub fn write_conditional(out: &mut String, condition: Option<&str>, write: impl FnOnce(&mut String)) {
    let Ok(()) = try_write_conditional::<std::convert::Infallible>(out, condition, |out| {
        write(out);
        Ok(())
    });
}

/// Fallible counterpart of [`write_conditional`].
pub fn try_write_conditional<E>(
    out: &mut String,
    condition: Option<&str>,
    write: impl FnOnce(&mut String) -> Result<(), E>,
) -> Result<(), E> {
    let Some(condition) = condition else {
        return write(out);
    };
    out.push_str(condition);
    out.push('\n');
    write(out)?;
    for _ in condition.lines() {
        out.push_str("#endif\n");
    }
    Ok(())
}

/// The index of the attribute `name` in `attributes`.
const fn position(attributes: &[Attribute], name: &str) -> Option<usize> {
    let mut index = 0;
    while index < attributes.len() {
        if same(attributes[index].name, name) {
            return Some(index);
        }
        index += 1;
    }
    None
}

/// Whether `a` and `b` are the same string, in a `const`.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

impl PartialEq for Program {
    fn eq(&self, other: &Program) -> bool {
        ptr::eq(self, other)
    }
}

impl Eq for Program {}

impl Hash for Program {
    fn hash<H: Hasher>(&self, state: &mut H) {
        ptr::hash(self, state);
    }
}

impl fmt::Debug for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx_types::AttributeDataType::{Float, Float2};

    crate::uniform_block! {
        struct SampleUBO {
            pub value: [f32; 4],
        }
    }

    static TEST_PROGRAM: Program = Program {
        name: "TestProgram",
        buffers: &[ProgramBuffer::uniform::<SampleUBO>("sample", 0, Stages::Fragment)],
        paint_params: Some(Stages::Vertex),
        projection: Projection::PerDraw,
        clip_layer_depth: false,
        attributes: &[
            Attribute::new("pos", Float2),
            Attribute::new("opacity", Float),
            Attribute::new("ground_height", Float).only_in(Variants::Standing),
            Attribute::new("elevation", Float).only_in(Variants::Defined("ELEVATION_COLOR")),
        ],
        instance_attributes: &[],
        textures: &[],
        properties: &[Property::new("opacity"), Property::new("elevation")],
        defines: &["ELEVATION_COLOR"],
        sources: Sources::NONE,
    };

    #[test]
    fn variant_defines_are_those_of_the_items_and_of_the_sources() {
        assert_eq!(TEST_PROGRAM.variant_defines(), ["ELEVATION_COLOR"]);
        let sources = Sources::NONE.defines(&["WALL_OCCLUSION", "ELEVATION_COLOR"]);
        let program = Program {
            name: "TestProgram",
            buffers: &[],
            paint_params: None,
            projection: Projection::None,
            clip_layer_depth: false,
            attributes: TEST_PROGRAM.attributes,
            instance_attributes: &[],
            textures: &[],
            properties: &[],
            defines: &["ELEVATION_COLOR", "WALL_OCCLUSION"],
            sources,
        };
        assert_eq!(program.variant_defines(), ["ELEVATION_COLOR", "WALL_OCCLUSION"]);
    }

    #[test]
    fn stage_and_stages_membership_agree() {
        let cases = [
            (Stage::Vertex, Stages::Vertex, true),
            (Stage::Vertex, Stages::Fragment, false),
            (Stage::Vertex, Stages::Both, true),
            (Stage::Fragment, Stages::Vertex, false),
            (Stage::Fragment, Stages::Fragment, true),
            (Stage::Fragment, Stages::Both, true),
        ];
        for (stage, stages, expected) in cases {
            assert_eq!(stage.reads(stages), expected, "{stage:?} vs {stages:?}");
            assert_eq!(stages.includes(stage), expected, "{stages:?} vs {stage:?}");
        }
    }

    #[test]
    fn all_buffers_lists_paint_params_projection_and_own_buffers() {
        let names: Vec<(&str, Stages)> = TEST_PROGRAM.all_buffers().map(|b| (b.name, b.stages)).collect();
        assert_eq!(
            names,
            vec![("paintParams", Stages::Vertex), ("projectionVector", Stages::Vertex), ("sample", Stages::Fragment),]
        );
    }

    #[test]
    fn variant_and_attribute_conditions_format_guards() {
        assert_eq!(TEST_PROGRAM.variant_condition(Variants::All), None);
        assert_eq!(TEST_PROGRAM.variant_condition(Variants::Standing).as_deref(), Some("#if defined(TERRAIN)"));
        assert_eq!(
            TEST_PROGRAM.variant_condition(Variants::PerVertex).as_deref(),
            Some("#if !defined(HAS_UNIFORM_u_opacity) || !defined(HAS_UNIFORM_u_elevation)")
        );
        assert_eq!(
            TEST_PROGRAM.variant_condition(Variants::Defined("ELEVATION_COLOR")).as_deref(),
            Some("#if defined(ELEVATION_COLOR)")
        );

        let expected_attrs = [
            None,
            Some("#if !defined(HAS_UNIFORM_u_opacity)"),
            Some("#if defined(TERRAIN)"),
            Some("#if defined(ELEVATION_COLOR)\n#if !defined(HAS_UNIFORM_u_elevation)"),
        ];
        for (attr, expected) in TEST_PROGRAM.attributes.iter().zip(expected_attrs) {
            assert_eq!(TEST_PROGRAM.attribute_condition(attr).as_deref(), expected, "{}", attr.name);
        }
    }

    #[test]
    fn write_conditional_matches_endif_count_and_propagates_errors() {
        let mut out = String::new();
        write_conditional(&mut out, None, |s| s.push_str("body;\n"));
        assert_eq!(out, "body;\n");

        out.clear();
        write_conditional(&mut out, Some("#if A\n#if B"), |s| s.push_str("body;\n"));
        assert_eq!(out, "#if A\n#if B\nbody;\n#endif\n#endif\n");

        let err: Result<(), &str> = try_write_conditional(&mut out, Some("#if A"), |_| Err("boom"));
        assert_eq!(err, Err("boom"));
    }
}
