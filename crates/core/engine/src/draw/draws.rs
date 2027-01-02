//! A layer's draws of a frame, which the engine holds, writes, uploads and
//! draws.
//!
//! Each frame, a layer pushes its draws into its [`Draws`]' main
//! [`Group`]: each a [`Draw`] of one of its [`Mesh`]es, placed in the
//! group's order, with how it tests depth and whether it clips to its tile,
//! with the values of its program's blocks of each draw ([`DrawBlocks`]),
//! and, for a draw of a tile, the tile's projection. The blocks the group's
//! draws share go in once ([`Group::block`]), and the group may composite
//! onto the frame as one surface ([`Group::composite`]). A layer can also
//! push draws into textures of its own ([`Draws::target`]), which its draws
//! of the frame sample, and have the frame lend it the backend's commands
//! at its time in the frame ([`Draws::lend`]). The engine then
//! sorts the draws, writes the buffers they read once for the group, with
//! a drape's paint parameters where the frame is a drape's, uploads their
//! meshes, places the group in the layers' order and depth, and draws it in
//! the frame's passes, with the masks of the layer's tiles in the stencil
//! where its draws clip. A layer sees its frame as a [`LayerFrame`]: the
//! map's, or a drape's.

use std::any::Any;
use std::ops::Range;
use std::rc::Rc;

use mln_gfx::Size;
use mln_gfx::depth_mode::DepthMode;
use mln_gfx::gpu::{CompileJob, DepthState, Gpu, StencilState, TargetFormats};
use mln_gfx::shaders::bindings::{BufferBinding, PAINT_PARAMS_ID, PROJECTION_ID, PerBlock};
use mln_gfx::shaders::block::{Block, DrawBlocks, UniformBlock};
use mln_gfx::shaders::layer_ubo::{GlobalPaintParamsUBO, ProjectionUBO};
use mln_gfx::shaders::program::{BufferKind, Program, Projection, Variants};
use mln_gfx::stencil_mode::StencilMode;
use mln_gfx::types::{CompareFunction, DepthMaskType};
use mln_style::collections::VecSet;
use mln_style::error::Error;
use mln_style::light::LightPaint;
use mln_style::time::Instant;

use crate::camera::{FrameTransform, View};
use crate::draw::after_gpu::AfterGpu;
use crate::draw::context::Context;
use crate::draw::identity::SimpleIdentity;
use crate::draw::objects::{DrawAt, DrawBuffers, DrawObjects, Mesh, PipelinePass};
use crate::draw::target::Target;
use crate::placement::TestedShape;
use crate::render::layer_composite::{Composite, LayerComposite};
use crate::render::paint_parameters::{Composited, PaintParameters, TransformParameters};
use crate::render::pass::{Pass, Passes};
use crate::render::shadow::{CasterProjection, FrameShadow};
use crate::render::terrain::FrameGround;
use crate::tile::{OverscaledTileID, UnwrappedTileID};

/// Callback invoked by [`Group::finish`] when any draw clips, populating the
/// stencil tile list directly.
pub(crate) type FillClipTiles<'a> = &'a mut dyn FnMut(&mut Vec<UnwrappedTileID>);

/// What a layer's frame draws into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrawsInto {
    /// The map.
    Map,
    /// A drape of a terrain tile, whose shading the terrain's surface adds
    /// where `lit` ([`SurfaceShading`](crate::render::terrain::SurfaceShading)).
    Drape { lit: bool },
    /// Layers with different mixes must be shaded before a non-normal blend.
    BlendedDrape,
}

/// The frame a layer makes its draws for, as it reads it: the camera, the
/// target's size and scale, the light and ground, and what it draws into.
#[derive(Clone)]
pub struct LayerFrame<'a> {
    pub view: &'a View,
    pub(crate) transform_params: &'a TransformParameters,
    /// Whether a gesture or an animation moves the camera: draws favor speed
    /// over crispness then.
    pub camera_moving: bool,
    pub light: LightPaint<'a>,
    pub pixel_ratio: f32,
    pub renderable_size: Size,
    pub pixels_to_gl_units: [f32; 2],
    /// Whether the frame draws terrain, under which 2D layers draw without
    /// depth.
    pub terrain: bool,
    /// Whether a screen-space layer needs to supply depth for sky fog.
    pub fog: bool,
    /// Whether a group drawn as a whole ([`Group::composite`]) can draw
    /// with the frame's depth and stencil: the frame has them, and a pass can
    /// draw into them together with the layer composite's texture.
    pub composites_with_frame_depth: bool,
    /// The ground that the layers that stand on terrain stand on, where the
    /// frame has terrain and such layers.
    pub ground: Option<Rc<FrameGround>>,
    /// The frame's directional shadow map and fitted light frustum, where
    /// shadows are active (`light.shadow-intensity > 0`, at least one layer
    /// casts shadows, and not in tile or drape mode).
    pub shadow: Option<Rc<FrameShadow>>,
    /// The frame's time, from the host's clock; `None` in still modes, which
    /// have no clock and show transitions and animations as ended.
    pub time_point: Option<Instant>,
    /// Fade progress since the last placement commit (`[0.0, 1.0]`, `1.0` in
    /// still modes and drapes).
    pub placement_fade: f32,
    /// The shapes the frame's placement tested, while a layer the frame
    /// draws reads them ([`Evaluation::reads_collision_shapes`]); empty
    /// otherwise.
    ///
    /// [`Evaluation::reads_collision_shapes`]: crate::layer::render_layer::Evaluation::reads_collision_shapes
    pub collision_shapes: &'a [TestedShape],
    /// The backend's clip-space depth convention (`ZeroToOne` or `NegativeOneToOne`).
    pub clip_depth: crate::camera::ClipDepthRange,
    pub(crate) into: DrawsInto,
}

impl LayerFrame<'_> {
    /// The frame's camera.
    #[must_use]
    pub fn view(&self) -> &View {
        self.view
    }

    /// The pixel scale that the frame's draws size what they size in pixels
    /// at ([`Projection::pixel_scale`]): the view's, or in a drape over the
    /// globe the globe's.
    ///
    /// [`Projection::pixel_scale`]: crate::camera::Projection::pixel_scale
    #[must_use]
    pub fn pixel_scale(&self) -> f64 {
        self.transform_params.pixel_scale
    }

    /// The device pixels of the frame's target per logical pixel.
    #[must_use]
    pub fn pixel_ratio(&self) -> f32 {
        self.pixel_ratio
    }

    /// The size of the frame's target, in device pixels.
    #[must_use]
    pub fn size(&self) -> Size {
        self.renderable_size
    }

    /// The frame's time, from the host's clock; `None` in still modes.
    #[must_use]
    pub fn time_point(&self) -> Option<Instant> {
        self.time_point
    }

    /// The shapes the frame's placement tested
    /// ([`collision_shapes`](Self::collision_shapes)).
    #[must_use]
    pub fn collision_shapes(&self) -> &[TestedShape] {
        self.collision_shapes
    }

    /// Whether the frame draws into an offscreen terrain drape rather than the
    /// map target itself.
    #[must_use]
    pub fn is_drape(&self) -> bool {
        !matches!(self.into, DrawsInto::Map)
    }

    /// Whether ground lighting is applied after this layer draws.
    #[must_use]
    pub fn defers_ground_lighting(&self) -> bool {
        matches!(self.into, DrawsInto::Drape { .. })
    }

    /// Whether the frame is a drape whose shading the terrain's surface
    /// adds: a hillshade draws its slopes there, unlit.
    #[must_use]
    pub fn drape_lit(&self) -> bool {
        matches!(self.into, DrawsInto::Drape { lit: true })
    }
}

/// One of the depth steps a 2D layer owns; a lower one draws beneath a higher
/// one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubLayer {
    L0,
    L1,
    L2,
}

impl SubLayer {
    /// The number of depth steps a 2D layer owns.
    pub(crate) const COUNT: u32 = Self::L2 as u32 + 1;

    pub(crate) const fn step(self) -> u32 {
        self as u32
    }
}

/// How a draw tests and writes depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    /// It draws without a depth test.
    Off,
    /// It tests the depth of a sub-layer of the layer's depth, and writes it
    /// as `mask` says.
    Layer { sub_layer: SubLayer, mask: DepthMaskType },
    /// It tests the depth range of 3D geometry, which the 3D draws of all
    /// layers share, and writes it as `mask` says.
    Volume { mask: DepthMaskType },
}

/// How a draw of a mesh draws: its place among its group's draws, its pass,
/// its depth and whether it clips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw {
    /// Where the draw is among its group's draws: lower orders draw first,
    /// and draws of one order in the order they were pushed. A layer that
    /// draws its meshes in the order they were made gives each draw its
    /// mesh's [`seq`](Mesh::seq).
    pub order: i64,
    /// Whether the draw may draw in the opaque pass, where its layer draws
    /// there, rather than in the translucent pass. It draws in one of the
    /// two.
    pub opaque: bool,
    pub depth: Depth,
    /// Whether the draw clips: a draw at the layer's depth to the mask of
    /// its tile ([`Group::push_at`]), a 3D one to where none of the group's
    /// 3D draws of the pass drew before it, so no pixel blends twice. A
    /// group with a draw that clips draws the masks of its layer's tiles.
    pub clip: bool,
}

impl Draw {
    /// A draw of order 0 in the translucent pass that tests, and doesn't
    /// write, the nearest depth of its layer, and doesn't clip.
    pub const DEFAULT: Draw = Draw {
        order: 0,
        opaque: false,
        depth: Depth::Layer { sub_layer: SubLayer::L0, mask: DepthMaskType::ReadOnly },
        clip: false,
    };

    /// The passes the draw draws in.
    fn passes(self) -> Passes {
        if self.opaque { Passes::ALL } else { Passes::only(Pass::Translucent) }
    }
}

impl Default for Draw {
    fn default() -> Self {
        Draw::DEFAULT
    }
}

/// Parameters for patching 2D layer draws' clip-space Z
/// (`ProjectionUBO::depth_offset`) during [`Group::upload`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipLayerDepth {
    pub(crate) depth_range_size: f32,
    pub(crate) current_layer: u32,
}

/// How [`Group::upload`] patched a draw's `ProjectionUBO::depth_offset` for
/// non-globe 2D layer depth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ClipDepthPatch {
    /// `depth_offset` is untouched; the draw uses a per-layer viewport depth range.
    #[default]
    None,
    /// `depth_offset > 0.0` carries the sublayer depth in clip-space Z with a
    /// fixed `(0.0, 1.0)` viewport depth range.
    FixedViewport,
    /// `depth_offset < 0.0` flattens clip-space Z to 0 while keeping the
    /// per-layer viewport depth range `(d, d)`.
    FlatZero,
}

/// One of a group's draws as the engine draws it. Its uniform values are
/// the entries at its index in the storage buffers of its group.
#[derive(Clone)]
struct GroupDraw {
    mesh: Mesh,
    /// The mesh's ranges it draws, `None` for all of them.
    ranges: Option<Range<usize>>,
    /// The tile whose mask it clips to.
    tile: Option<OverscaledTileID>,
    passes: Passes,
    depth: Depth,
    clip: bool,
    /// How `ProjectionUBO::depth_offset` was patched by [`Group::upload`].
    clip_depth_patch: ClipDepthPatch,
}

/// Where a program's blocks of each draw are in the bytes a draw was pushed
/// with, by the ids of their buffers: each block with its offset.
struct ProgramBlocks {
    program: &'static Program,
    at: PerBlock<Option<(usize, &'static Block)>>,
    /// Whether one of the draws whose buffers a write writes draws with it.
    drawn: bool,
}

impl ProgramBlocks {
    fn of(program: &'static Program) -> ProgramBlocks {
        let mut at = PerBlock::default();
        let mut offset = 0;
        for buffer in program.buffers {
            if let (BufferBinding::Block(id), BufferKind::Storage { block, .. } | BufferKind::DrawUniform(block)) =
                (buffer.id, buffer.kind)
            {
                at[id] = Some((offset, block));
                offset += block.size;
            }
        }
        ProgramBlocks { program, at, drawn: false }
    }
}

const CASCADE_NEAR: u8 = 1;
const CASCADE_FAR: u8 = 2;
const CASCADE_BOTH: u8 = CASCADE_NEAR | CASCADE_FAR;

/// A draw as it was pushed: the index of its program's blocks, its
/// projection, where its blocks start in the pushes' bytes, and which shadow
/// atlas cascades it enters (push-time only, unused outside shadow groups).
#[derive(Clone, Copy)]
struct Pushed {
    program: usize,
    projection: ProjectionUBO,
    blocks: usize,
    cascades: u8,
}

/// A frame's draws as a layer pushed them, by the index it pushed them at,
/// with the bytes of their blocks and of the blocks they share, which the
/// engine writes to the buffers of the group's draws.
#[derive(Default)]
struct Pushes {
    pushed: Vec<Pushed>,
    /// The bytes of the pushed draws' blocks.
    bytes: Vec<u8>,
    /// The blocks of each draw of the pushed draws' programs.
    programs: Vec<ProgramBlocks>,
    /// The blocks the draws share, each its layout and where its bytes are
    /// in `shared_bytes`.
    shared: Vec<(&'static Block, Range<usize>)>,
    shared_bytes: Vec<u8>,
    /// Where a write of one of the draws' buffers gathers its bytes.
    scratch: Vec<u8>,
}

/// Whether `a` and `b` are the layout of one block.
fn same_block(a: &Block, b: &Block) -> bool {
    std::ptr::eq(a, b) || a.name == b.name
}

impl Pushes {
    fn clear(&mut self) {
        self.pushed.clear();
        self.bytes.clear();
        self.shared.clear();
        self.shared_bytes.clear();
    }

    /// Adds a draw of `program` with `projection`, whose blocks, of the
    /// layouts `layouts`, are the pushes' bytes from `start`.
    fn push(
        &mut self,
        program: &'static Program,
        projection: Option<&ProjectionUBO>,
        start: usize,
        layouts: &'static [&'static Block],
    ) {
        debug_assert!(
            program
                .buffers
                .iter()
                .filter_map(|buffer| match buffer.kind {
                    BufferKind::Storage { block, .. } | BufferKind::DrawUniform(block) => Some(block),
                    _ => None,
                })
                .map(|block| block.name)
                .eq(layouts.iter().map(|block| block.name)),
            "a draw of {} pushed with blocks other than its program's of each draw",
            program.name
        );
        debug_assert!(program.projection != Projection::Own, "a draw of {} with a projection of its own", program.name);
        let index = self.programs.iter().position(|of| std::ptr::eq(of.program, program)).unwrap_or_else(|| {
            self.programs.push(ProgramBlocks::of(program));
            self.programs.len() - 1
        });
        self.pushed.push(Pushed {
            program: index,
            projection: projection.copied().unwrap_or_default(),
            blocks: start,
            cascades: CASCADE_BOTH,
        });
    }

    /// Adds a draw of `program` with `projection`, whose already-validated
    /// per-draw blocks are the pushes' bytes from `start`.
    fn push_unchecked(&mut self, program: &'static Program, projection: Option<&ProjectionUBO>, start: usize) {
        let index = self.programs.iter().position(|of| std::ptr::eq(of.program, program)).unwrap_or_else(|| {
            self.programs.push(ProgramBlocks::of(program));
            self.programs.len() - 1
        });
        self.pushed.push(Pushed {
            program: index,
            projection: projection.copied().unwrap_or_default(),
            blocks: start,
            cascades: CASCADE_BOTH,
        });
    }

    /// Makes `bytes` the value of the shared block of the layout `layout`.
    fn block(&mut self, layout: &'static Block, bytes: &[u8]) {
        if let Some((_, range)) = self.shared.iter().find(|(given, _)| same_block(given, layout)) {
            self.shared_bytes[range.clone()].copy_from_slice(bytes);
        } else {
            let start = self.shared_bytes.len();
            self.shared_bytes.extend_from_slice(bytes);
            self.shared.push((layout, start..self.shared_bytes.len()));
        }
    }

    /// Validated version of [`block`](Self::block) for raw plugin bytes:
    /// checks `bytes.len() == layout.size` and guards against same-name
    /// different-size collisions before copying.
    fn try_block(&mut self, layout: &'static Block, bytes: &[u8]) -> Result<(), Error> {
        if bytes.len() != layout.size {
            return Err(Error::invalid_argument(format!(
                "uniform block '{}' expects {} bytes, got {}",
                layout.name,
                layout.size,
                bytes.len()
            )));
        }
        if let Some((given, range)) = self.shared.iter().find(|(given, _)| same_block(given, layout)) {
            if range.len() != bytes.len() {
                return Err(Error::invalid_argument(format!(
                    "uniform block '{}' size {} conflicts with existing block '{}' of size {}",
                    layout.name,
                    bytes.len(),
                    given.name,
                    range.len()
                )));
            }
            self.shared_bytes[range.clone()].copy_from_slice(bytes);
        } else {
            let start = self.shared_bytes.len();
            self.shared_bytes.extend_from_slice(bytes);
            self.shared.push((layout, start..self.shared_bytes.len()));
        }
        Ok(())
    }

    /// Writes to `buffers` the buffers that the pushed draws at `order`'s
    /// indexes, in drawing order, read: at the id of each of their
    /// programs' uniform blocks, the block of its layout that they share; at
    /// the id of each storage buffer of an element per draw, each draw's
    /// block, or zeros for a draw whose program reads none there; at the id
    /// of a uniform block of a draw's own, which one draw reads, its block;
    /// the draws' projections, where a draw reads one; and the frame's paint
    /// parameters, `paint_params`, where it has its own.
    fn write(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        order: &[(i64, usize)],
        paint_params: Option<&GlobalPaintParamsUBO>,
        buffers: &mut DrawBuffers,
        projections: &mut Vec<ProjectionUBO>,
    ) {
        let Pushes { pushed, bytes, programs, shared, shared_bytes, scratch } = self;
        for of in programs.iter_mut() {
            of.drawn = false;
        }
        for &(_, index) in order {
            programs[pushed[index].program].drawn = true;
        }
        let mut written = PerBlock::<bool>::default();
        let (mut per_draw_projection, mut reads_paint_params) = (false, false);
        for of in programs.iter().filter(|of| of.drawn) {
            per_draw_projection |= of.program.projection == Projection::PerDraw;
            reads_paint_params |= of.program.paint_params.is_some();
        }
        // The shared blocks first, then the draws': a backend joins writes
        // to buffers next to each other into one copy, and the shared
        // blocks' buffers, whose size doesn't change, stay where the first
        // frame made them, before the draws' buffers.
        let shared_first = programs.iter().filter(|of| of.drawn).flat_map(|of| {
            let shared = of.program.buffers.iter().filter(|buffer| matches!(buffer.kind, BufferKind::Uniform(_)));
            shared.map(move |buffer| (of, buffer))
        });
        let per_draw = programs.iter().filter(|of| of.drawn).flat_map(|of| {
            let per_draw = of.program.buffers.iter().filter(|buffer| !matches!(buffer.kind, BufferKind::Uniform(_)));
            per_draw.map(move |buffer| (of, buffer))
        });
        for (of, buffer) in shared_first.chain(per_draw) {
            // A mesh binds its vertices read as storage buffers.
            let BufferBinding::Block(id) = buffer.id else { continue };
            if std::mem::replace(&mut written[id], true) {
                continue;
            }
            match buffer.kind {
                BufferKind::Uniform(block) => {
                    let Some((_, range)) = shared.iter().find(|(given, _)| same_block(given, block)) else {
                        debug_assert!(
                            buffer.variants != Variants::All,
                            "draws of {} without their uniform block {}",
                            of.program.name,
                            block.name
                        );
                        continue;
                    };
                    buffers.write_uniform(gpu, id, &shared_bytes[range.clone()], context.device());
                }
                BufferKind::Storage { stride, .. } => {
                    scratch.clear();
                    scratch.reserve(order.len() * stride);
                    for &(_, index) in order {
                        let Pushed { program, blocks, .. } = pushed[index];
                        if let Some((offset, block)) = programs[program].at[id] {
                            let at = blocks + offset;
                            scratch.extend_from_slice(&bytes[at..at + block.size]);
                            if block.size < stride {
                                scratch.resize(scratch.len() + (stride - block.size), 0);
                            }
                        } else {
                            scratch.resize(scratch.len() + stride, 0);
                        }
                    }
                    buffers.write_storage(gpu, id, scratch, context.device());
                }
                BufferKind::DrawUniform(block) => {
                    let mut own = order
                        .iter()
                        .map(|&(_, index)| &pushed[index])
                        .filter(|draw| programs[draw.program].at[id].is_some_and(|(_, of)| same_block(of, block)));
                    let Some(&Pushed { program, blocks, .. }) = own.next() else { continue };
                    debug_assert!(
                        own.all(|other| other.program == program && other.blocks == blocks),
                        "two draws of a block of {}'s own",
                        block.name
                    );
                    if let Some((offset, _)) = programs[program].at[id] {
                        let at = blocks + offset;
                        buffers.write_uniform(gpu, id, &bytes[at..at + block.size], context.device());
                    }
                }
                BufferKind::Vertices(_) => {}
            }
        }
        projections.clear();
        if per_draw_projection {
            projections.extend(order.iter().map(|&(_, index)| pushed[index].projection));
        }
        if let Some(paint_params) = paint_params.filter(|_| reads_paint_params) {
            buffers.write_pod(gpu, PAINT_PARAMS_ID, paint_params, context.device());
        }
    }
}

/// A layer's draws of a frame in one place in the layers' order and depth,
/// which the engine writes, uploads and draws in each of the frame's
/// passes, and what they share.
pub struct Group {
    /// Tells the group apart in the layer composite.
    id: SimpleIdentity,
    /// The draws, in their order. A draw's index is the index of its
    /// entries in the storage buffers, which shaders read as `globalIndex`.
    draws: Vec<GroupDraw>,
    /// The buffers the draws bind, by id, and the bindings of the meshes
    /// they draw.
    buffers: DrawBuffers,
    /// The per-draw projections in drawing order, written to `PROJECTION_ID`
    /// during [`upload`](Self::upload) once the pass's layer depth is known.
    projections: Vec<ProjectionUBO>,
    /// Whether `projections` changed since the last [`upload`](Self::upload).
    projections_dirty: bool,
    /// The `clip_depth` that `PROJECTION_ID` was last uploaded with.
    uploaded_clip_depth: Option<ClipLayerDepth>,
    /// Whether `draws` changed since the last [`upload`](Self::upload) and
    /// needs its meshes uploaded.
    meshes_dirty: bool,
    /// Summary flags computed in [`finish`](Self::finish) so [`render`](Self::render)
    /// can skip passes with no matching draws and avoid volume scans on 2D groups.
    has_opaque: bool,
    has_translucent_only: bool,
    has_volume: bool,
    /// How the draws composite onto the frame in the translucent pass, as one
    /// surface, after they draw into a texture of their own; `None` where
    /// they draw straight onto the frame.
    composite: Option<Composite>,
    /// Applied to the layer's own color before blending when the ground
    /// below it needs a different shadow multiplier.
    pub(crate) ground_shadow: Option<Box<Group>>,
    /// Writes depth after the raised layers have drawn their colors.
    pub(crate) late_depth: Option<Box<Group>>,
    /// The tiles whose masks the stencil buffer holds when the draws draw:
    /// none where no draw clips.
    stencil_tiles: Vec<UnwrappedTileID>,
    /// Where `stencil_tiles` are more than the stencil has values, the runs
    /// of draws whose tiles the stencil masks at once, in the draws' order;
    /// empty otherwise.
    stencil_runs: Vec<StencilRun>,
    /// The draws pushed for the next frame, by the index they were pushed
    /// at, until [`finish`](Self::finish) makes them the frame's.
    pending: Vec<Option<GroupDraw>>,
    /// The pushed draws' orders, each with the draw's index in `pending`.
    order: Vec<(i64, usize)>,
    pushes: Pushes,
    /// Index of the first far draw when projected into a two-cascade shadow atlas.
    cascade_split: Option<usize>,
}

impl Default for Group {
    /// No draws, with an id of their own.
    fn default() -> Self {
        Group {
            id: SimpleIdentity::new(),
            draws: Vec::new(),
            buffers: DrawBuffers::default(),
            projections: Vec::new(),
            projections_dirty: false,
            uploaded_clip_depth: None,
            meshes_dirty: false,
            has_opaque: false,
            has_translucent_only: false,
            has_volume: false,
            composite: None,
            ground_shadow: None,
            late_depth: None,
            stencil_tiles: Vec::new(),
            stencil_runs: Vec::new(),
            pending: Vec::new(),
            order: Vec::new(),
            pushes: Pushes::default(),
            cascade_split: None,
        }
    }
}

impl Group {
    /// Adds a draw of `mesh`, not of a tile, to the next frame's, with
    /// `blocks`, the values of the draw's own of the blocks of each draw
    /// that the mesh's program reads, in its order. The draw's projection,
    /// where its program reads one, is zeros.
    pub fn push<B: DrawBlocks>(&mut self, mesh: &Mesh, draw: Draw, blocks: B) -> &mut Self {
        self.add(mesh, None, None, None, draw, blocks)
    }

    /// Adds a draw of `mesh` of the tile `tile` with `projection`, as
    /// [`push`](Self::push) does: the draw reads `projection` where its
    /// program reads a projection of each draw, and clips to `tile` where it
    /// clips.
    pub fn push_at<B: DrawBlocks>(
        &mut self,
        mesh: &Mesh,
        tile: OverscaledTileID,
        projection: &ProjectionUBO,
        draw: Draw,
        blocks: B,
    ) -> &mut Self {
        self.add(mesh, None, Some(tile), Some(projection), draw, blocks)
    }

    /// Adds a bounded shadow caster to the atlas cascade regions it can touch.
    pub fn push_caster_at<B: DrawBlocks>(
        &mut self,
        mesh: &Mesh,
        tile: OverscaledTileID,
        caster: &CasterProjection,
        draw: Draw,
        blocks: B,
    ) -> &mut Self {
        self.push_at(mesh, tile, &caster.projection, draw, blocks);
        if let Some(pushed) = self.pushes.pushed.last_mut() {
            pushed.cascades = (u8::from(caster.near) * CASCADE_NEAR) | (u8::from(caster.far) * CASCADE_FAR);
        }
        self
    }

    /// Adds a draw of the ranges `ranges` of `mesh`, by their index among
    /// its ranges, as [`push_at`](Self::push_at) does. Several draws of one
    /// mesh can draw its ranges apart, with draws of other meshes between
    /// them. A selection past the mesh's ranges draws none.
    pub fn push_ranges_at<B: DrawBlocks>(
        &mut self,
        mesh: &Mesh,
        ranges: Range<usize>,
        tile: OverscaledTileID,
        projection: &ProjectionUBO,
        draw: Draw,
        blocks: B,
    ) -> &mut Self {
        self.add(mesh, Some(ranges), Some(tile), Some(projection), draw, blocks)
    }

    fn add<B: DrawBlocks>(
        &mut self,
        mesh: &Mesh,
        ranges: Option<Range<usize>>,
        tile: Option<OverscaledTileID>,
        projection: Option<&ProjectionUBO>,
        draw: Draw,
        blocks: B,
    ) -> &mut Self {
        debug_assert!(
            !draw.clip || tile.is_some() || matches!(draw.depth, Depth::Volume { .. }),
            "a draw that clips without a tile"
        );
        let start = self.pushes.bytes.len();
        blocks.each_bytes(|block| self.pushes.bytes.extend_from_slice(block));
        self.pushes.push(mesh.program(), projection, start, B::BLOCKS);
        self.order.push((draw.order, self.pending.len()));
        self.pending.push(Some(GroupDraw {
            mesh: mesh.clone(),
            ranges,
            tile,
            passes: draw.passes(),
            depth: draw.depth,
            clip: draw.clip,
            clip_depth_patch: ClipDepthPatch::None,
        }));
        self
    }

    /// Makes `block` the value that the next frame's draws read of their
    /// programs' uniform block of its layout, the last given. A draw whose
    /// program has none ignores it.
    pub fn block<T: UniformBlock>(&mut self, block: &T) -> &mut Self {
        self.pushes.block(T::BLOCK, bytemuck::bytes_of(block));
        self
    }

    /// Adds a draw of `mesh`, not of a tile, with raw per-draw block byte
    /// slices matching `mesh.program()`'s per-draw `Storage`/`DrawUniform`
    /// blocks in order.
    pub fn push_raw(&mut self, mesh: &Mesh, draw: Draw, blocks: &[&[u8]]) -> Result<&mut Self, Error> {
        self.add_raw(mesh, None, None, draw, blocks)
    }

    /// Adds a draw of `mesh` of the tile `tile` with `projection` and raw
    /// per-draw block byte slices matching `mesh.program()`'s per-draw
    /// `Storage`/`DrawUniform` blocks in order.
    pub fn push_at_raw(
        &mut self,
        mesh: &Mesh,
        tile: OverscaledTileID,
        projection: &ProjectionUBO,
        draw: Draw,
        blocks: &[&[u8]],
    ) -> Result<&mut Self, Error> {
        self.add_raw(mesh, Some(tile), Some(projection), draw, blocks)
    }

    fn add_raw(
        &mut self,
        mesh: &Mesh,
        tile: Option<OverscaledTileID>,
        projection: Option<&ProjectionUBO>,
        draw: Draw,
        blocks: &[&[u8]],
    ) -> Result<&mut Self, Error> {
        if draw.clip && tile.is_none() && !matches!(draw.depth, Depth::Volume { .. }) {
            return Err(Error::invalid_argument("a non-volume draw that clips requires a tile"));
        }
        let program = mesh.program();
        if program.projection == Projection::Own {
            return Err(Error::invalid_argument(format!(
                "program '{}' uses Projection::Own and cannot be pushed through Group",
                program.name
            )));
        }
        let mut expected = program.buffers.iter().filter_map(|buffer| match buffer.kind {
            BufferKind::Storage { block, .. } | BufferKind::DrawUniform(block) => Some(block),
            _ => None,
        });
        let mut count = 0usize;
        for (i, &bytes) in blocks.iter().enumerate() {
            let Some(block) = expected.next() else {
                return Err(Error::invalid_argument(format!(
                    "program '{}' received too many per-draw blocks (unexpected block at index {i})",
                    program.name
                )));
            };
            if bytes.len() != block.size {
                return Err(Error::invalid_argument(format!(
                    "program '{}' per-draw block '{}' expects {} bytes, got {}",
                    program.name,
                    block.name,
                    block.size,
                    bytes.len()
                )));
            }
            count += 1;
        }
        if let Some(missing) = expected.next() {
            return Err(Error::invalid_argument(format!(
                "program '{}' missing per-draw block '{}' (got {count} blocks)",
                program.name, missing.name
            )));
        }
        let start = self.pushes.bytes.len();
        for &bytes in blocks {
            self.pushes.bytes.extend_from_slice(bytes);
        }
        self.pushes.push_unchecked(program, projection, start);
        self.order.push((draw.order, self.pending.len()));
        self.pending.push(Some(GroupDraw {
            mesh: mesh.clone(),
            ranges: None,
            tile,
            passes: draw.passes(),
            depth: draw.depth,
            clip: draw.clip,
            clip_depth_patch: ClipDepthPatch::None,
        }));
        Ok(self)
    }

    /// Validated raw-bytes counterpart to [`block`](Self::block).
    pub fn block_raw(&mut self, layout: &'static Block, bytes: &[u8]) -> Result<&mut Self, Error> {
        self.pushes.try_block(layout, bytes)?;
        Ok(self)
    }

    /// Makes the frame's draws composite onto the frame as `composite` says,
    /// or draw straight onto it for `None`, which each frame starts with.
    pub fn composite(&mut self, composite: Option<Composite>) -> &mut Self {
        self.composite = composite;
        self
    }

    /// Drops the draws, those pushed too, their composite, and the bindings
    /// of the meshes that dropped.
    pub(crate) fn clear(&mut self) {
        self.composite = None;
        self.ground_shadow = None;
        if let Some(depth) = &mut self.late_depth {
            depth.clear();
        }
        self.draws.clear();
        self.cascade_split = None;
        self.projections.clear();
        self.projections_dirty = false;
        self.uploaded_clip_depth = None;
        self.meshes_dirty = false;
        self.has_opaque = false;
        self.has_translucent_only = false;
        self.has_volume = false;
        self.clear_pushed();
        self.buffers.sweep();
    }

    fn clear_pushed(&mut self) {
        self.pending.clear();
        self.order.clear();
        self.pushes.clear();
    }

    /// Changes whenever the layer rebuilds shadow draws; retaining the group
    /// keeps this identity.
    pub(crate) fn caster_revision(&self) -> SimpleIdentity {
        self.id
    }

    /// Splits pending caster draws into contiguous near (`0..split`) and far
    /// (`split..len`) ranges projected into the two-region shadow atlas.
    pub(crate) fn project_cascades(&mut self, enabled: bool) {
        if !enabled {
            self.cascade_split = None;
            return;
        }
        if !self.order.is_sorted() {
            self.order.sort_unstable();
        }
        let n = self.order.len();
        let mut near_count = 0;
        for i in 0..n {
            let (key, index) = self.order[i];
            if self.pending[index].is_none() {
                continue;
            }
            let mask = self.pushes.pushed[index].cascades;
            if mask & CASCADE_FAR != 0 {
                let mut pushed = self.pushes.pushed[index];
                FrameShadow::atlas_projection(&mut pushed.projection, true);
                self.order.push((key, self.pending.len()));
                self.pushes.pushed.push(pushed);
                self.pending.push(self.pending[index].clone());
            }
            if mask & CASCADE_NEAR != 0 {
                FrameShadow::atlas_projection(&mut self.pushes.pushed[index].projection, false);
                self.order[near_count] = (key, index);
                near_count += 1;
            }
        }
        self.order.drain(near_count..n);
        self.cascade_split = Some(near_count);
    }

    /// Draws either the near (`far == false`) or far (`far == true`) shadow
    /// cascade slice of this group under the caller's active scissor rect.
    pub(crate) fn render_cascade(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        far: bool,
    ) -> bool {
        let range = match (far, self.cascade_split) {
            (false, Some(n)) => 0..n,
            (false, None) => 0..self.draws.len(),
            (true, Some(n)) => n..self.draws.len(),
            (true, None) => 0..0,
        };
        self.render_range(gpu, parameters, range)
    }

    /// Makes the pushed draws the frame's, in their order and in the order
    /// they were pushed among draws of the same order. Where there are any,
    /// it first writes the buffers they read, with `paint_params` where the
    /// frame has paint parameters of its own (a drape's). Where a draw
    /// clips, invokes `fill_clip` to populate the stencil masks' tile list.
    pub(crate) fn finish(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        paint_params: Option<&GlobalPaintParamsUBO>,
        fill_clip: Option<FillClipTiles<'_>>,
    ) {
        if let Some(depth) = &mut self.late_depth {
            depth.finish(gpu, context, paint_params, None);
            if !depth.draws() {
                self.late_depth = None;
            }
        }
        if self.cascade_split.is_none() && !self.order.is_sorted() {
            self.order.sort_unstable();
        }
        if self.order.is_empty() {
            self.projections.clear();
        } else {
            self.pushes.write(gpu, context, &self.order, paint_params, &mut self.buffers, &mut self.projections);
        }
        let Group { draws, pending, order, stencil_tiles, stencil_runs, .. } = self;
        draws.clear();
        let (mut any_clip, mut has_opaque, mut has_translucent_only, mut has_volume) = (false, false, false, false);
        for &(_, index) in order.iter() {
            if let Some(draw) = pending[index].take() {
                any_clip |= draw.clip;
                if draw.passes == Passes::ALL {
                    has_opaque = true;
                } else {
                    has_translucent_only = true;
                }
                has_volume |= matches!(draw.depth, Depth::Volume { .. });
                draws.push(draw);
            }
        }
        stencil_tiles.clear();
        stencil_runs.clear();
        if any_clip {
            if let Some(fill_clip) = fill_clip {
                fill_clip(stencil_tiles);
            }
            if stencil_tiles.len() > PaintParameters::MAX_STENCIL_VALUE {
                *stencil_runs = StencilRun::of(draws);
            }
        }
        self.has_opaque = has_opaque;
        self.has_translucent_only = has_translucent_only;
        self.has_volume = has_volume;
        self.projections_dirty = !self.projections.is_empty();
        self.uploaded_clip_depth = None;
        self.meshes_dirty = !self.draws.is_empty();
        self.buffers.sweep();
        self.clear_pushed();
    }

    /// Drops cached bindings of meshes that have been released.
    pub(crate) fn sweep_bindings(&mut self) {
        self.buffers.sweep();
        if let Some(depth) = &mut self.late_depth {
            depth.sweep_bindings();
        }
    }

    /// The tiles whose masks the stencil buffer holds when the group draws;
    /// `None` for a group that needs no masks.
    #[must_use]
    pub(crate) fn stencil_tiles(&self) -> Option<&[UnwrappedTileID]> {
        Some(&self.stencil_tiles[..]).filter(|tiles| !tiles.is_empty())
    }

    /// Whether the group draws anything.
    #[must_use]
    pub(crate) fn draws(&self) -> bool {
        !self.draws.is_empty()
    }

    /// Whether any draw in the group skips the depth test, so layers above it
    /// must not draw ahead of it in the opaque pass.
    #[must_use]
    pub(crate) fn bypasses_depth(&self) -> bool {
        self.draws.iter().any(|draw| matches!(draw.depth, Depth::Off))
    }

    /// How the draws composite onto the frame, with the id that tells them
    /// apart in the layer composite, if there are any and they composite.
    #[must_use]
    pub(crate) fn composited(&self) -> Option<(SimpleIdentity, Composite)> {
        if self.draws.is_empty() {
            return None;
        }
        let composite = self.composite.or(self.ground_shadow.is_some().then_some(Composite::NORMAL))?;
        Some((self.id, composite))
    }

    /// Composited groups already draw into an RGBA texture.
    pub(crate) fn needs_frame_alpha(&self, context: &Context) -> bool {
        self.composited().is_none()
            && self.draws.iter().any(|draw| context.mesh(&draw.mesh).is_some_and(DrawObjects::reads_destination_alpha))
    }

    /// The meshes of the draws, in drawing order.
    pub(crate) fn meshes(&self) -> impl Iterator<Item = &Mesh> {
        self.draws.iter().map(|draw| &draw.mesh)
    }

    /// Writes the per-draw projections (patching `depth_offset` for draws
    /// eligible for clip-space 2D layer depth) and uploads the meshes of the
    /// draws, in drawing order. Skips work when the group's draws and
    /// `clip_depth` haven't changed since the previous upload.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context, clip_depth: Option<ClipLayerDepth>) {
        for group in [&mut self.ground_shadow, &mut self.late_depth].into_iter().flatten() {
            group.upload(gpu, context, None);
        }
        if !self.projections.is_empty() && (self.projections_dirty || self.uploaded_clip_depth != clip_depth) {
            let mut changed = self.projections_dirty;
            for (draw, projection) in self.draws.iter_mut().zip(&mut self.projections) {
                let (patch, target_offset) = match (clip_depth, draw.depth) {
                    (Some(depth), Depth::Layer { sub_layer, mask: DepthMaskType::ReadOnly })
                        if draw.mesh.program().clip_layer_depth =>
                    {
                        (
                            ClipDepthPatch::FixedViewport,
                            PaintParameters::sublayer_depth(depth.depth_range_size, depth.current_layer, sub_layer),
                        )
                    }
                    // A 2D depth-writing layer keeps its per-layer viewport
                    // depth range `(d, d)` so overlapping geometry within the
                    // layer never self-z-fights from perspective `z / w`
                    // rounding, while flattening clip Z to 0 avoids both
                    // far-plane clipping artifacts on oversized pitched quads
                    // and Mali Vulkan's minimum viewport depth span (~3.8e-5)
                    // pushing `z_ndc ≈ 1` draws past the next layer's depth.
                    (Some(_), Depth::Layer { mask: DepthMaskType::ReadWrite, .. })
                        if draw.mesh.program().clip_layer_depth =>
                    {
                        (ClipDepthPatch::FlatZero, -1.0)
                    }
                    _ => (ClipDepthPatch::None, 0.0),
                };
                if patch != ClipDepthPatch::None {
                    if projection.depth_offset != target_offset {
                        projection.depth_offset = target_offset;
                        changed = true;
                    }
                } else if draw.clip_depth_patch != ClipDepthPatch::None {
                    projection.depth_offset = 0.0;
                    changed = true;
                }
                draw.clip_depth_patch = patch;
            }
            if changed {
                self.buffers.write_storage(
                    gpu,
                    PROJECTION_ID,
                    bytemuck::cast_slice(&self.projections),
                    context.device(),
                );
            }
            self.projections_dirty = false;
            self.uploaded_clip_depth = clip_depth;
        }
        if self.meshes_dirty {
            let dynamic_epoch = context.dynamic_upload_epoch();
            let static_epoch = context.static_upload_epoch();
            for draw in &self.draws {
                if !context.mesh(&draw.mesh).is_some_and(|objects| objects.is_upload_clean(dynamic_epoch, static_epoch))
                {
                    draw.mesh.upload(gpu, context);
                }
            }
            self.meshes_dirty = false;
        }
    }

    /// Starts compiling, through `gpu`, the pipelines that the group's draws
    /// draw with in the map's passes into `targets`, as
    /// [`render`](Self::render) decides their depth and stencil, those of
    /// 2D draws testing depth if `layer_depth_test`: the draws take what the
    /// compiles made ([`DrawObjects::prepare_pipeline`]). A group that
    /// composites draws into the layer composite's texture instead, and
    /// composites it onto the pass ([`LayerComposite::prepare_pipeline`]).
    /// Makes the draws' shaders, and returns the formats the draws draw
    /// into, which the masks of the tiles they clip to draw into too.
    ///
    /// [`LayerComposite::prepare_pipeline`]: crate::render::layer_composite::LayerComposite::prepare_pipeline
    ///
    /// [`DrawObjects::prepare_pipeline`]: crate::draw::objects::DrawObjects::prepare_pipeline
    pub(crate) fn prepare_pipelines(
        &self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        layer_composite: &mut LayerComposite,
        targets: TargetFormats,
        layer_depth_test: bool,
        spawn: &mut dyn FnMut(CompileJob),
    ) -> TargetFormats {
        if self.draws.is_empty() {
            return targets;
        }
        if let Some(depth) = &self.late_depth {
            depth.prepare_pipelines(gpu, context, layer_composite, targets, false, spawn);
        }
        let targets = if self.composited().is_some() && layer_composite.composites(self.id) {
            layer_composite.prepare_pipeline(gpu, context, self.id, targets, layer_depth_test, spawn);
            layer_composite.group_targets(self.id, targets)
        } else {
            targets
        };
        if let Some(shadow) = &self.ground_shadow {
            shadow.prepare_pipelines(gpu, context, layer_composite, targets, false, spawn);
        }
        let tests = |mask| DepthState::from(&DepthMode { func: CompareFunction::LessEqual, mask, range: (0.0, 1.0) });
        let disabled = StencilState::from(&StencilMode::disabled());
        for draw in &self.draws {
            let tile_stencil = if draw.clip && draw.tile.is_some() {
                StencilState::from(&PaintParameters::clipping_stencil(0))
            } else {
                disabled
            };
            let (depth, stencil) = match draw.depth {
                Depth::Layer { mask, .. } if layer_depth_test => (tests(mask), tile_stencil),
                Depth::Off | Depth::Layer { .. } => (DepthState::from(&DepthMode::disabled()), tile_stencil),
                Depth::Volume { mask } => {
                    let stencil =
                        if draw.clip { StencilState::from(&PaintParameters::volume_stencil(0)) } else { disabled };
                    (tests(mask), stencil)
                }
            };
            let Some(mut objects) = context.take_mesh(&draw.mesh) else { continue };
            // A compile that fails here fails again in the draw, which fails
            // the frame.
            let pass = PipelinePass { depth, stencil, targets };
            let _ = objects.prepare_pipeline(gpu, context, pass, draw.ranges.as_ref(), spawn);
            context.put_mesh(&draw.mesh, objects);
        }
        targets
    }

    /// Conservative upper bound on stencil IDs this group can consume across
    /// the opaque and translucent passes (used to decide whether
    /// `StencilClearMethod::NewPass` can clear stencil mid-pass).
    pub(crate) fn stencil_budget(&self) -> usize {
        if self.draws.is_empty() {
            return 0;
        }
        if !self.stencil_runs.is_empty() {
            return PaintParameters::MAX_STENCIL_VALUE + 1;
        }
        if !self.stencil_tiles.is_empty() {
            let shadow = self.ground_shadow.as_ref().map_or(0, |group| group.stencil_budget());
            return self.stencil_tiles.len().saturating_mul(2).saturating_add(shadow);
        }
        if self.draws.iter().any(|draw| matches!(draw.depth, Depth::Volume { .. }) && draw.clip) {
            return 2;
        }
        0
    }

    /// Draws the draws of `parameters`' pass into the open pass of `gpu`,
    /// the context's: into the layer composite's texture in the translucent
    /// pass where they composite, and onto the frame otherwise. Where none
    /// of the pass's draws is 3D, this draws the masks of the tiles that
    /// those that clip clip to: all of them first, or, for more tiles than
    /// the stencil has values, again before the first draw of each run
    /// ([`StencilRun`]). 3D draws that clip share one stencil value of their
    /// own. Returns whether no draw failed.
    pub(crate) fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) -> bool {
        self.render_range(gpu, parameters, 0..self.draws.len())
    }

    fn render_range(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, range: Range<usize>) -> bool {
        if range.is_empty() || parameters.pass_target().is_none() {
            return true;
        }
        // A draw for both the opaque and the translucent pass draws in one:
        // the opaque where its layer draws there, and the translucent
        // otherwise. Drawn in both, it would cover itself. Each pass decides
        // by the frame's pass, before a composite takes its place.
        let drawn_in = if self.ground_shadow.is_none() && parameters.opaque_pass_enabled_for_layer() {
            Pass::Opaque
        } else {
            Pass::Translucent
        };
        let pass = parameters.pass_state.pass;
        let has_pass_draws = match pass {
            Pass::Opaque => drawn_in == Pass::Opaque && self.has_opaque,
            Pass::Translucent => self.has_translucent_only || drawn_in == Pass::Translucent,
        };
        if !has_pass_draws && (pass != Pass::Translucent || self.composited().is_none()) {
            return true;
        }
        let composited = (self.composited().is_some() && pass == Pass::Translucent)
            .then(|| {
                parameters.begin_composited(gpu, self.id, self.stencil_budget() > PaintParameters::MAX_STENCIL_VALUE)
            })
            .flatten();
        let drawing = composited.as_ref().is_none_or(Composited::draws) && has_pass_draws;
        let first = range.start;
        let draws = if drawing { &self.draws[range] } else { &[] };
        let in_pass =
            |draw: &&GroupDraw| draw.passes.contains(pass) && (pass == drawn_in || draw.passes != Passes::ALL);
        let (volume, volume_clips) = if self.has_volume && drawing {
            draws.iter().filter(in_pass).fold((false, false), |(volume, clips), draw| match draw.depth {
                Depth::Volume { .. } => (true, clips || draw.clip),
                _ => (volume, clips),
            })
        } else {
            (false, false)
        };
        let in_runs = !volume && !self.stencil_runs.is_empty();
        let mut volume_stencil = None;
        if volume {
            volume_stencil = volume_clips.then(|| parameters.stencil_mode_for_3d(gpu));
        } else if drawing && !self.stencil_tiles.is_empty() && !in_runs {
            parameters.render_tile_clipping_masks(gpu, &self.stencil_tiles);
        }
        let mut drawn = true;
        if let Some(mut target) = drawing.then(|| parameters.draw_target()).flatten() {
            let all_in_pass = match pass {
                Pass::Opaque => !self.has_translucent_only,
                Pass::Translucent => drawn_in == Pass::Translucent || !self.has_opaque,
            };
            let mut masked_run = None;
            let mut bindings_cursor = 0usize;
            let mut last_clip_tile: Option<(UnwrappedTileID, StencilMode)> = None;
            for (index, draw) in draws.iter().enumerate() {
                if !all_in_pass && !in_pass(&draw) {
                    continue;
                }
                if in_runs && draw.clip && draw.tile.is_some() {
                    let run = self.stencil_runs.partition_point(|run| run.first_draw <= index).checked_sub(1);
                    if let Some(at) = run
                        && masked_run != run
                        && let Some(run) = self.stencil_runs.get(at)
                    {
                        parameters.render_tile_clipping_mask_run(gpu, &self.stencil_tiles, &run.tiles);
                        masked_run = Some(at);
                        last_clip_tile = None;
                        let Some(next) = parameters.draw_target() else {
                            break;
                        };
                        target = next;
                    }
                }
                let stencil = if matches!(draw.depth, Depth::Volume { .. }) {
                    volume_stencil.filter(|_| draw.clip).unwrap_or_else(StencilMode::disabled)
                } else if draw.clip
                    && let Some(tile) = draw.tile
                {
                    let unwrapped = tile.to_unwrapped();
                    match last_clip_tile {
                        Some((cached, mode)) if cached == unwrapped => mode,
                        _ => {
                            let mode = parameters.stencil_mode_for_clipping(&unwrapped);
                            last_clip_tile = Some((unwrapped, mode));
                            mode
                        }
                    }
                } else {
                    StencilMode::disabled()
                };
                let depth = match draw.depth {
                    Depth::Off => DepthMode::disabled(),
                    Depth::Layer { sub_layer, mask } => {
                        if draw.clip_depth_patch == ClipDepthPatch::FixedViewport {
                            parameters.depth_mode_for_clip_sublayer(mask)
                        } else {
                            parameters.depth_mode_for_sublayer(sub_layer, mask)
                        }
                    }
                    Depth::Volume { mask } => parameters.depth_mode_for_3d(mask),
                };
                let Some(mut objects) = parameters.context.take_mesh(&draw.mesh) else {
                    debug_assert!(false, "a draw of a mesh the context doesn't have");
                    continue;
                };
                let at = DrawAt { global_index: (first + index) as u32, ranges: draw.ranges.as_ref() };
                drawn &= objects.draw(
                    gpu,
                    parameters.context,
                    target,
                    &mut self.buffers,
                    &mut bindings_cursor,
                    depth,
                    stencil,
                    at,
                );
                parameters.context.put_mesh(&draw.mesh, objects);
            }
        }
        if let Some(composited) = composited {
            if drawing && let Some(shadow) = &mut self.ground_shadow {
                drawn &= shadow.render(gpu, parameters);
            }
            parameters.end_composited(gpu, composited);
        }
        drawn
    }
}

/// Draws of a group that clips to more tiles than the stencil has values,
/// which the stencil masks at once: those from `first_draw` to the next
/// run's first draw, which clip to at most
/// [`MAX_STENCIL_VALUE`](PaintParameters::MAX_STENCIL_VALUE) tiles.
#[derive(Debug, PartialEq, Eq)]
struct StencilRun {
    first_draw: usize,
    tiles: VecSet<UnwrappedTileID>,
}

impl StencilRun {
    /// The fewest runs that `draws` split into in their order: each run
    /// takes draws until the next would add a tile past the stencil's
    /// values.
    fn of(draws: &[GroupDraw]) -> Vec<StencilRun> {
        let tiles = draws.iter().map(|draw| draw.tile.filter(|_| draw.clip).map(OverscaledTileID::to_unwrapped));
        Self::of_tiles(tiles)
    }

    /// [`of`](Self::of) the draws that clip to `tiles`, by draw, `None` for
    /// a draw that doesn't clip to a tile.
    fn of_tiles(tiles: impl IntoIterator<Item = Option<UnwrappedTileID>>) -> Vec<StencilRun> {
        let mut runs = Vec::new();
        let mut run = StencilRun { first_draw: 0, tiles: VecSet::new() };
        for (index, tile) in tiles.into_iter().enumerate() {
            let Some(tile) = tile else { continue };
            if run.tiles.len() == PaintParameters::MAX_STENCIL_VALUE && !run.tiles.contains(&tile) {
                runs.push(std::mem::replace(&mut run, StencilRun { first_draw: index, tiles: VecSet::new() }));
            }
            run.tiles.insert(tile);
        }
        runs.push(run);
        runs
    }
}

/// When a frame lends a layer the backend's commands ([`Draws::lend`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LendAt {
    /// Before the frame's passes, after the layer drew into its targets
    /// ([`Draws::target`]): the frame's commands outside a pass.
    BeforePasses,
    /// In the frame's translucent pass, at the layer's place in the layers'
    /// order and depth, after the layer's draws there: the open pass.
    Pass,
}

/// What a frame lends a layer
/// ([`Layer::lend`](crate::layer::Layer::lend)).
pub struct Lent<'a> {
    /// The backend's commands, as its `Gpu` lends them
    /// ([`Gpu::lend`]): before the passes `mln_vulkan::CustomLayerEncoder`,
    /// `mln_mtl::CustomLayerEncoder`, `mln_gl::CustomLayerEncoder`,
    /// `mln_wgpu::CustomLayerEncoder`, `mln_webgpu::CustomLayerEncoder` or
    /// `mln_d3d12::CustomLayerEncoder`, and in a pass the same crate's
    /// `CustomLayerPass`, whose docs say what the layer may change.
    pub raw: &'a mut dyn Any,
    /// The frame.
    pub frame: &'a LayerFrame<'a>,
    /// Where the frame draws the map, and the depth it writes there.
    pub transform: &'a FrameTransform,
    /// The depth that the frame's 2D layers write at the layer's place in
    /// the layers' order, in a pass; `None` before the passes.
    pub layer_depth: Option<f64>,
    /// Where the layer queues what waits for the GPU to finish what it
    /// drew with the commands, such as the freeing of what it made with
    /// them. A clone stays usable for as long as the layer.
    pub after_gpu: &'a AfterGpu,
}

/// A layer's draws of a frame, the map's or a drape's, which the engine
/// keeps between frames: its main group, which takes a place in the layers'
/// order and depth while the layer has draws in the frame; a group of draws
/// into each target of the layer's that the frame draws into
/// ([`target`](Self::target)); and where the frame lends the layer the
/// backend's commands ([`lend`](Self::lend)).
#[derive(Default)]
pub struct Draws {
    main: Group,
    /// Draws cast into the frame's depth-only shadow map before the main pass.
    /// Boxed lazily because most layers and all terrain drapes never cast
    /// shadows, keeping `Draws` compact in per-drape layer arrays.
    shadow: Option<Box<Group>>,
    /// The groups of the draws into the layer's targets, each with its
    /// target: the frame's, in the order the layer first pushed into them,
    /// then those of the last frame that the frame hasn't drawn into yet,
    /// which keep their buffers for it until the draws are written.
    targets: Vec<(Target, Group)>,
    /// How many of `targets` are the frame's.
    frame_targets: usize,
    /// Whether the frame lends the layer the backend's commands, at each
    /// [`LendAt`].
    lends: [bool; 2],
    /// Whether a frame started the draws, from which the main group takes
    /// its place.
    started: bool,
}

impl Draws {
    /// The layer's main group, which draws in its place in the layers' order
    /// and depth.
    pub fn main(&mut self) -> &mut Group {
        &mut self.main
    }

    /// Depth-only draws for a raised layer. They run just before the next
    /// volume that tests their depth, with no clipping masks or composite.
    pub fn late_depth(&mut self) -> &mut Group {
        self.main.late_depth.get_or_insert_with(Box::default)
    }

    /// The group of the frame's shadow-caster draws into the shared depth-only
    /// shadow map, rendered before the main pass with full `[0, 1]` depth range.
    /// Shadow draws must not clip or composite.
    pub fn shadow(&mut self) -> &mut Group {
        self.shadow.get_or_insert_with(Box::default)
    }

    /// The group of the frame's draws into `target`, a target of the
    /// layer's own. Once the frame's draws are written, the engine clears
    /// the target and draws the group into it, before the frame's passes
    /// or, in a drape, the drape's: in the opaque pass and then the
    /// translucent one, without depth from the frame, and without clipping
    /// to tiles. A target the frame asks for draws, cleared, even without
    /// draws. The frame's draws sample what it drew.
    pub fn target(&mut self, target: &Target) -> &mut Group {
        let frame = self.frame_targets;
        let at = match self.targets.iter().position(|(given, _)| given == target) {
            Some(at) if at < frame => return &mut self.targets[at].1,
            Some(at) => at,
            None => {
                self.targets.push((target.clone(), Group::default()));
                self.targets.len() - 1
            }
        };
        self.targets.swap(at, frame);
        self.frame_targets += 1;
        &mut self.targets[frame].1
    }

    /// Makes the frame lend the layer the backend's commands `at` its time
    /// in the frame
    /// ([`Layer::lend`](crate::layer::Layer::lend)).
    pub fn lend(&mut self, at: LendAt) -> &mut Self {
        self.lends[at as usize] = true;
        self
    }

    /// Whether the frame lends the layer the backend's commands `at` its
    /// time in the frame.
    #[must_use]
    pub(crate) fn lends(&self, at: LendAt) -> bool {
        self.lends[at as usize]
    }

    /// Whether a frame has started these draws.
    #[must_use]
    pub(crate) fn is_started(&self) -> bool {
        self.started
    }

    /// Whether the draws include any offscreen targets of the layer's own.
    #[must_use]
    pub(crate) fn has_targets(&self) -> bool {
        self.frame_targets > 0
    }

    /// Whether the draws lend backend commands at any point in the frame.
    #[must_use]
    pub(crate) fn lends_any(&self) -> bool {
        self.lends[0] || self.lends[1]
    }

    /// Starts the draws of a frame the layer has something to draw in: none
    /// yet, and the main group from now on takes its place.
    pub(crate) fn begin(&mut self) {
        self.started = true;
        self.reset();
    }

    /// Drops the frame's draws, the groups of the draws into targets, and the
    /// main group's place in the layers' order and depth.
    pub(crate) fn clear(&mut self) {
        if !self.started && self.targets.is_empty() && self.shadow.is_none() {
            return;
        }
        self.started = false;
        self.reset();
        self.targets.clear();
        self.shadow = None;
    }

    /// Drops cached bindings of meshes that have been released across all groups.
    pub(crate) fn sweep_bindings(&mut self) {
        self.main.sweep_bindings();
        for (_, group) in &mut self.targets {
            group.sweep_bindings();
        }
        if let Some(shadow) = &mut self.shadow {
            shadow.sweep_bindings();
        }
    }

    /// Drops the frame's draws and lends.
    fn reset(&mut self) {
        for (_, group) in &mut self.targets {
            group.clear();
        }
        self.frame_targets = 0;
        self.lends = [false; 2];
        self.main.clear();
        if let Some(shadow) = &mut self.shadow {
            shadow.clear();
        }
    }

    pub(crate) fn project_cascades(&mut self) {
        if let Some(group) = &mut self.shadow {
            group.project_cascades(true);
        }
    }

    /// See [`Group::finish`], for every group: the draws into the frame's
    /// targets, which don't clip, first, whose targets then hold what the
    /// draws draw ([`Context::declare_target`]). The groups of the targets
    /// the frame doesn't draw into go.
    pub(crate) fn finish(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        paint_params: Option<&GlobalPaintParamsUBO>,
        fill_clip: Option<FillClipTiles<'_>>,
    ) {
        self.finish_targets(gpu, context, paint_params);
        if let Some(shadow) = &mut self.shadow {
            debug_assert!(shadow.composite.is_none(), "shadow draws cannot composite");
            // Only retained draws reuse the previous shadow depth; rebuilding
            // allocates a new revision because mutable buffers may have changed.
            shadow.id = SimpleIdentity::new();
            shadow.finish(gpu, context, paint_params, None);
            if !shadow.draws() {
                self.shadow = None;
            }
        }
        self.main.finish(gpu, context, paint_params, fill_clip);
    }

    /// The targets' part of [`finish`](Self::finish), which doesn't depend
    /// on the type of the tiles.
    fn finish_targets(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        paint_params: Option<&GlobalPaintParamsUBO>,
    ) {
        self.targets.truncate(self.frame_targets);
        for (target, group) in &mut self.targets {
            debug_assert!(group.composite.is_none(), "draws into a target that composite");
            group.finish(gpu, context, paint_params, None);
            context.declare_target(target);
        }
    }

    pub(crate) fn uses_texture(&self, context: &Context, texture: &crate::draw::store::Texture) -> bool {
        let uses =
            |group: &Group| group.meshes().any(|mesh| context.mesh(mesh).is_some_and(|obj| obj.uses_texture(texture)));
        self.started
            && (uses(&self.main)
                || self.shadow.as_deref().is_some_and(uses)
                || self.targets[..self.frame_targets].iter().any(|(_, group)| uses(group)))
    }

    /// Visits the groups that take a place in the layers' order and depth,
    /// in drawing order.
    pub(crate) fn visit_groups<'a>(&'a self, visit: &mut dyn FnMut(&'a Group)) {
        if self.started {
            visit(&self.main);
        }
    }

    /// Visits the layer's shadow-caster group if it has shadow draws.
    pub(crate) fn visit_shadow_group<'a>(&'a self, visit: &mut dyn FnMut(&'a Group)) {
        if self.started
            && let Some(shadow) = &self.shadow
            && shadow.draws()
        {
            visit(shadow);
        }
    }

    /// Uploads the meshes of the groups' draws: those into the frame's
    /// targets, the shadow-caster group, then the main group's.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context, clip_depth: Option<ClipLayerDepth>) {
        if self.started {
            for (_, group) in &mut self.targets[..self.frame_targets] {
                group.upload(gpu, context, None);
            }
            if let Some(shadow) = &mut self.shadow {
                shadow.upload(gpu, context, None);
            }
            self.main.upload(gpu, context, clip_depth);
        }
    }

    /// Draws the layer's shadow-caster draws for one cascade into the open shadow pass.
    pub(crate) fn render_shadows(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>, far: bool) {
        if self.started
            && let Some(shadow) = &mut self.shadow
            && shadow.draws()
        {
            shadow.render_cascade(gpu, parameters, far);
        }
    }

    /// Clears each of the frame's targets and draws the draws into it
    /// ([`Target::render`]), outside any pass of `gpu`, the context's.
    pub(crate) fn render_targets(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) {
        for (target, group) in &mut self.targets[..self.frame_targets] {
            target.render(gpu, parameters, |gpu, parameters| group.render(gpu, parameters));
        }
    }

    /// Draws the pass's draws of the groups into the open pass of `gpu`,
    /// the context's, each at its depth, in `order`; `in_pass`, if any, runs
    /// where the main group draws, after it, before the depth steps on.
    pub(crate) fn render(
        &mut self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        order: DrawOrder,
        in_pass: Option<&mut InPass<'_>>,
    ) {
        if self.started {
            self.main.render(gpu, parameters);
            if let Some(in_pass) = in_pass {
                in_pass(gpu, parameters);
            }
            order.step(parameters);
        }
    }
}

impl Draws {
    /// Moves `parameters` past the depth that [`render`](Self::render)
    /// would draw the groups at, in `order`, without drawing them.
    pub(crate) fn skip(&self, parameters: &mut PaintParameters<'_>, order: DrawOrder) {
        if self.started {
            order.step(parameters);
        }
    }
}

/// What [`Draws::render`] runs where the main group draws, in the open pass.
pub(crate) type InPass<'a> = dyn FnMut(&mut dyn Gpu, &mut PaintParameters<'_>) + 'a;

/// One mesh and a frame's draw of it, with the buffers it binds: a draw of
/// the engine's own.
pub(crate) struct SingleDraw {
    pub(crate) mesh: Mesh,
    /// How the draw draws.
    draw: Draw,
    group: Group,
}

impl SingleDraw {
    /// A draw of `mesh`, as `draw` draws, which draws once its blocks are
    /// written ([`write`](Self::write)).
    #[must_use]
    pub(crate) fn new(mesh: Mesh, draw: Draw) -> SingleDraw {
        SingleDraw { mesh, draw, group: Group::default() }
    }

    /// Makes `block` the value the draw reads of its program's uniform
    /// block of its layout, as [`Group::block`] does, from the next
    /// [`write`](Self::write).
    pub(crate) fn block<T: UniformBlock>(&mut self, block: &T) -> &mut Self {
        self.group.block(block);
        self
    }

    /// Writes the buffers the draw reads, with `blocks`, its values of its
    /// program's blocks of each draw, as [`Group::finish`] does.
    pub(crate) fn write<B: DrawBlocks>(&mut self, gpu: &mut dyn Gpu, context: &mut Context, blocks: B) {
        let SingleDraw { mesh, draw, group } = self;
        group.push(mesh, *draw, blocks);
        group.finish(gpu, context, None, None);
    }

    /// Uploads the mesh, if the draw's blocks were written.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) {
        self.group.upload(gpu, context, None);
    }

    /// Draws the draw, if it draws in the pass, into the open pass of `gpu`,
    /// the context's. Returns whether it didn't fail.
    pub(crate) fn render(&mut self, gpu: &mut dyn Gpu, parameters: &mut PaintParameters<'_>) -> bool {
        self.group.render(gpu, parameters)
    }
}

/// What a frame's groups, or a drape's, need of the passes: their number,
/// which sets the passes' depth range; the masks of the tiles they clip to;
/// and the groups drawn as a whole, each into the layer composite's texture
/// and then onto the frame.
#[derive(Default)]
pub(crate) struct DrawGroups {
    pub(crate) count: usize,
    pub(crate) clip_tiles: Vec<UnwrappedTileID>,
    pub(crate) composited: Vec<(SimpleIdentity, Composite)>,
}

impl DrawGroups {
    /// The groups that `visit_groups` visits, in drawing order. Groups of
    /// one source clip to the same tiles, which are added once.
    pub(crate) fn of<'a>(visit_groups: impl FnOnce(&mut dyn FnMut(&'a Group))) -> DrawGroups {
        let mut groups = DrawGroups::default();
        let mut last: Option<&[UnwrappedTileID]> = None;
        visit_groups(&mut |group| {
            groups.count += 1;
            if let Some(tiles) = group.stencil_tiles()
                && last.is_none_or(|last| last != tiles)
            {
                groups.clip_tiles.extend(tiles.iter().copied());
                last = Some(tiles);
            }
            groups.composited.extend(group.composited());
        });
        if !groups.clip_tiles.is_sorted() {
            groups.clip_tiles.sort_unstable();
        }
        groups.clip_tiles.dedup();
        groups
    }
}

/// The depth range of the 3D draws of passes of `groups` draw groups, from
/// 0, below the depths of the groups' 2D draws.
#[must_use]
pub(crate) fn depth_range_size(groups: usize) -> f32 {
    1.0 - ((groups + 2) * PaintParameters::NUM_SUBLAYERS as usize) as f32 * PaintParameters::DEPTH_EPSILON
}

/// The order the frame draws the layers' groups in, each at the depth of
/// [`PaintParameters::current_layer`], which [`DrawOrder::step`] moves to
/// the next group's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawOrder {
    /// The layers' order, bottom to top, with the depth going down by one
    /// after each group, to 0.
    BottomUp,
    /// The reverse order, top to bottom, with the depth going up by one
    /// after each group.
    TopDown,
}

impl DrawOrder {
    /// Moves `parameters` to the depth of the group after the one it is at.
    pub(crate) fn step(self, parameters: &mut PaintParameters<'_>) {
        match self {
            DrawOrder::BottomUp => {
                parameters.pass_state.current_layer = parameters.pass_state.current_layer.saturating_sub(1);
            }
            DrawOrder::TopDown => parameters.pass_state.current_layer += 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use mln_gfx::projection_variant::ProjectionVariant;
    use mln_gfx::shaders::program::{ProgramBuffer, Stages};
    use mln_gfx::shaders::source::Sources;
    use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DrawMode};

    use super::*;
    use crate::draw::POS;
    use crate::draw::indexes::DrawIndexes;
    use crate::draw::objects::{DrawGeometry, Textures};
    use crate::draw::range::DrawRange;
    use crate::draw::vertex_attribute::{SharedAttribute, Uniforms, VertexAttributeArray};
    use crate::shaders::ubo::{LayerCompositeUBO, SkyPropsUBO};
    use crate::tests::with_context;

    static TEST_RAW_PROGRAM: Program = Program {
        name: "TestRawProgram",
        buffers: &[
            ProgramBuffer::storage::<LayerCompositeUBO>("per_draw", Stages::Both),
            ProgramBuffer::uniform::<SkyPropsUBO>("group_block", 0, Stages::Fragment),
        ],
        paint_params: None,
        projection: Projection::PerDraw,
        clip_layer_depth: false,
        attributes: &[POS],
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        defines: &[],
        sources: Sources::NONE,
    };

    static TEST_OWN_PROJ_PROGRAM: Program = Program {
        name: "TestOwnProjProgram",
        buffers: &[],
        paint_params: None,
        projection: Projection::Own,
        clip_layer_depth: false,
        attributes: &[POS],
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        defines: &[],
        sources: Sources::NONE,
    };

    fn test_mesh(context: &mut Context, program: &'static Program) -> Mesh {
        let shader = context.shader_key(program, Uniforms::default(), ProjectionVariant::Mercator);
        let verts = context.add_vertices(vec![[0i16, 0], [1, 0], [0, 1]]);
        let mut attrs = VertexAttributeArray::new();
        attrs.set_shared("pos", SharedAttribute::new(verts, AttributeDataType::Short2, 0, 4));
        let geometry = DrawGeometry {
            vertices: attrs,
            vertex_count: 3,
            mode: DrawMode::Triangles(),
            indexes: DrawIndexes::new(vec![0, 1, 2]),
            ranges: vec![DrawRange::indexes(0)],
            instances: None,
        };
        Mesh::new(context, shader, ColorMode::alpha_blended(), CullFaceMode::disabled(), geometry, Textures::default())
    }

    #[test]
    fn raw_draw_and_block_validation_checks_errors_and_accepts_valid_inputs() {
        with_context(|gpu, context| {
            let raw_mesh = test_mesh(context, &TEST_RAW_PROGRAM);
            let own_proj_mesh = test_mesh(context, &TEST_OWN_PROJ_PROGRAM);
            let tile = OverscaledTileID::new(0, 0, mln_style::tile_id::CanonicalTileID::new(0, 0, 0));
            let proj = ProjectionUBO::default();
            let draw = Draw::DEFAULT;
            let clipped = Draw { clip: true, ..Draw::DEFAULT };

            let mut group = Group::default();

            // Projection::Own rejected.
            assert!(group.push_raw(&own_proj_mesh, draw, &[]).is_err());

            // Clip without tile rejected.
            let per_draw = vec![0u8; size_of::<LayerCompositeUBO>()];
            assert!(group.push_raw(&raw_mesh, clipped, &[&per_draw]).is_err());

            // Wrong per-draw block count rejected.
            assert!(group.push_raw(&raw_mesh, draw, &[]).is_err());
            assert!(group.push_raw(&raw_mesh, draw, &[&per_draw, &per_draw]).is_err());

            // Wrong per-draw block byte length rejected.
            let wrong_len = [0u8; 4];
            assert!(group.push_raw(&raw_mesh, draw, &[&wrong_len]).is_err());

            // Group block same name with different byte length rejected.
            let block_ok = vec![1u8; size_of::<SkyPropsUBO>()];
            let block_wrong = [2u8; 8];
            assert!(group.block_raw(SkyPropsUBO::BLOCK, &block_ok).is_ok());
            assert!(group.block_raw(SkyPropsUBO::BLOCK, &block_wrong).is_err());
            // Updating same name with same length succeeds.
            let block_ok_2 = vec![3u8; size_of::<SkyPropsUBO>()];
            assert!(group.block_raw(SkyPropsUBO::BLOCK, &block_ok_2).is_ok());

            // Valid push_raw and push_at_raw succeed and finish cleanly.
            assert!(group.push_raw(&raw_mesh, draw, &[&per_draw]).is_ok());
            assert!(group.push_at_raw(&raw_mesh, tile, &proj, clipped, &[&per_draw]).is_ok());
            group.finish(gpu, context, None, Some(&mut |out| out.push(tile.to_unwrapped())));
            group.upload(gpu, context, None);
            assert_eq!(group.draws.len(), 2);
            assert_eq!(group.stencil_tiles, vec![tile.to_unwrapped()]);
        });
    }

    #[test]
    fn mesh_bind_vertices_replaces_bound_vertices_and_uploads() {
        with_context(|gpu, context| {
            let mesh = test_mesh(context, &TEST_RAW_PROGRAM);
            let extra = context.add_vertices(vec![[10i16, 20], [30, 40], [50, 60]]);
            let mut res = crate::draw::Resources::new(gpu, context);
            let binding = crate::draw::vertex::VertexBinding::new(
                &extra,
                4,
                vec![crate::draw::vertex::VertexAttribute {
                    name: "pos",
                    format: AttributeDataType::Short2,
                    offset: 0,
                }],
            );
            mesh.bind_vertices(&mut res, &binding);
            mesh.upload(res.gpu, res.context);
            assert!(res.context.vertices(&extra).is_some_and(|stored| !stored.needs_upload()));
        });
    }

    static TEST_CLIP_DEPTH_PROGRAM: Program = Program {
        name: "TestClipDepthProgram",
        buffers: &[],
        paint_params: None,
        projection: Projection::PerDraw,
        clip_layer_depth: true,
        attributes: &[POS],
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        defines: &[],
        sources: Sources::NONE,
    };

    #[test]
    fn clip_layer_depth_patches_eligible_2d_draws() {
        with_context(|gpu, context| {
            let opt_in = test_mesh(context, &TEST_CLIP_DEPTH_PROGRAM);
            let opt_out = test_mesh(context, &TEST_RAW_PROGRAM);
            let tile = OverscaledTileID::new(0, 0, mln_style::tile_id::CanonicalTileID::new(0, 0, 0));
            let proj = ProjectionUBO::default();
            let depth = ClipLayerDepth { depth_range_size: 0.9, current_layer: 4 };

            let mut group = Group::default();
            // 0: ReadOnly on opt-in program -> clip-space layer depth with fixed [0, 1] viewport.
            group.push_at(
                &opt_in,
                tile,
                &proj,
                Draw {
                    order: 0,
                    depth: Depth::Layer { sub_layer: SubLayer::L2, mask: DepthMaskType::ReadOnly },
                    ..Draw::DEFAULT
                },
                (),
            );
            // 1: ReadWrite on opt-in program -> keeps viewport depth range (avoids self-z-fighting)
            //    with negative depth_offset sentinel to flatten clip Z to 0.
            group.push_at(
                &opt_in,
                tile,
                &proj,
                Draw {
                    order: 1,
                    depth: Depth::Layer { sub_layer: SubLayer::L1, mask: DepthMaskType::ReadWrite },
                    ..Draw::DEFAULT
                },
                (),
            );
            // 2: ReadOnly on non-opt-in program -> untouched.
            let per_draw = vec![0u8; size_of::<LayerCompositeUBO>()];
            group
                .push_at_raw(
                    &opt_out,
                    tile,
                    &proj,
                    Draw {
                        order: 2,
                        depth: Depth::Layer { sub_layer: SubLayer::L0, mask: DepthMaskType::ReadOnly },
                        ..Draw::DEFAULT
                    },
                    &[&per_draw],
                )
                .unwrap();
            group.block(&SkyPropsUBO::default());

            group.finish(gpu, context, None, None);
            group.upload(gpu, context, Some(depth));

            let expected_z = PaintParameters::sublayer_depth(depth.depth_range_size, depth.current_layer, SubLayer::L2);
            assert_eq!(group.draws[0].clip_depth_patch, ClipDepthPatch::FixedViewport);
            assert_eq!(group.projections[0].depth_offset, expected_z);
            assert_eq!(group.draws[1].clip_depth_patch, ClipDepthPatch::FlatZero);
            assert_eq!(group.projections[1].depth_offset, -1.0);
            assert_eq!(group.draws[2].clip_depth_patch, ClipDepthPatch::None);
            assert_eq!(group.projections[2].depth_offset, 0.0);

            // Retained group without a new finish(): changing clip_depth
            // re-patches depth_offset and resets both ReadOnly and ReadWrite to 0 when disabled.
            let depth2 = ClipLayerDepth { depth_range_size: 0.9, current_layer: 7 };
            group.upload(gpu, context, Some(depth2));
            let expected_z2 =
                PaintParameters::sublayer_depth(depth2.depth_range_size, depth2.current_layer, SubLayer::L2);
            assert_eq!(group.draws[0].clip_depth_patch, ClipDepthPatch::FixedViewport);
            assert_eq!(group.projections[0].depth_offset, expected_z2);
            assert_eq!(group.draws[1].clip_depth_patch, ClipDepthPatch::FlatZero);
            assert_eq!(group.projections[1].depth_offset, -1.0);

            group.upload(gpu, context, None);
            assert_eq!(group.draws[0].clip_depth_patch, ClipDepthPatch::None);
            assert_eq!(group.projections[0].depth_offset, 0.0);
            assert_eq!(group.draws[1].clip_depth_patch, ClipDepthPatch::None);
            assert_eq!(group.projections[1].depth_offset, 0.0);

            // Without ClipLayerDepth (e.g. globe, horizon, terrain), caller-supplied
            // depth_offset (such as a globe layer offset) stays untouched.
            let globe_proj = ProjectionUBO { depth_offset: 0.25, ..ProjectionUBO::default() };
            group.push_at(
                &opt_in,
                tile,
                &globe_proj,
                Draw {
                    order: 0,
                    depth: Depth::Layer { sub_layer: SubLayer::L0, mask: DepthMaskType::ReadOnly },
                    ..Draw::DEFAULT
                },
                (),
            );
            group.finish(gpu, context, None, None);
            group.upload(gpu, context, None);
            assert_eq!(group.draws[0].clip_depth_patch, ClipDepthPatch::None);
            assert_eq!(group.projections[0].depth_offset, 0.25);
        });
    }

    #[test]
    fn sub_layers_of_a_layer_stay_below_the_next_layers() {
        let range = 0.5;
        for layer in 0..4 {
            let depths = [SubLayer::L0, SubLayer::L1, SubLayer::L2]
                .map(|sub_layer| PaintParameters::sublayer_depth(range, layer, sub_layer));
            let next = PaintParameters::sublayer_depth(range, layer + 1, SubLayer::L0);
            assert!(depths[0] < depths[1] && depths[1] < depths[2] && depths[2] < next, "layer {layer}: {depths:?}");
        }
    }

    #[test]
    fn horizon_depth_layout_keeps_sublayer_intervals_disjoint() {
        use crate::render::paint_parameters::LayerDepthLayout;

        for groups in [1usize, 8, 60, 300] {
            let layout = LayerDepthLayout::for_groups(groups, true);
            assert!(layout.range_size >= 0.74 && layout.range_size < 1.0, "groups={groups}: {layout:?}");
            assert!(layout.span > 0.0 && layout.span < layout.step, "groups={groups}: {layout:?}");

            // Topmost 2D sub-layer interval stays strictly behind 3D volumes `[0, range_size]`.
            let top_hi = layout.sublayer_depth(0, SubLayer::L0);
            assert!(top_hi - layout.span > layout.range_size, "groups={groups}");

            // Every consecutive sub-layer interval `[d - span, d]` is strictly disjoint.
            let mut prev_hi = layout.range_size;
            for layer in 0..groups as u32 {
                for sub_layer in [SubLayer::L0, SubLayer::L1, SubLayer::L2] {
                    let hi = layout.sublayer_depth(layer, sub_layer);
                    let lo = hi - layout.span;
                    assert!(
                        prev_hi < lo && lo < hi && hi < 1.0,
                        "groups={groups} layer={layer}: {prev_hi}..{lo}..{hi}"
                    );
                    prev_hi = hi;
                }
            }

            // Sky sits behind the bottommost map layer and clamps cleanly at 1.0.
            let sky_hi = layout.sublayer_depth(groups as u32 + 1, SubLayer::L0);
            assert!(sky_hi - layout.span > prev_hi, "groups={groups}");
            assert!((sky_hi - 1.0).abs() <= 1e-6, "groups={groups} sky_hi={sky_hi}");
        }
    }

    /// The first draw and the number of tiles of each run of draws that
    /// clip, one after another, to the tiles at `xs` on zoom 9's first row.
    fn runs_of_tiles(xs: impl IntoIterator<Item = i64>) -> Vec<(usize, usize)> {
        let tiles = xs.into_iter().map(|x| Some(UnwrappedTileID::new(9, x, 0)));
        StencilRun::of_tiles(tiles).iter().map(|run| (run.first_draw, run.tiles.len())).collect()
    }

    #[test]
    fn stencil_runs_split_only_where_a_tile_would_pass_the_stencils_values() {
        assert_eq!(runs_of_tiles(0..255), [(0, 255)]);
        assert_eq!(runs_of_tiles(0..362), [(0, 255), (255, 107)]);
    }

    #[test]
    fn stencil_runs_keep_a_draw_in_the_run_that_masks_its_tile() {
        // Fills of 300 tiles and then their outlines: three runs, where
        // masks of 255 tiles at a time in the tiles' order would take four.
        assert_eq!(runs_of_tiles((0..300).chain(0..300)), [(0, 255), (255, 255), (510, 90)]);
        // Draws that alternate between tiles far apart in the tiles' order.
        assert_eq!(runs_of_tiles((0..200).flat_map(|x| [x, x + 200])), [(0, 255), (255, 145)]);
    }

    #[test]
    fn stencil_runs_skip_draws_that_dont_clip() {
        let tiles = (0..300).map(|x| (x % 2 == 0).then_some(UnwrappedTileID::new(9, x, 0)));
        let runs = StencilRun::of_tiles(tiles);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].tiles.len(), 150);
    }
}
