//! Frames that every [`Gpu`] draws alike, for each backend's tests.
//!
//! [`clip_mask_and_background`] draws a clipping mask into the stencil
//! buffer as an ordinary draw, then the background shader tested against
//! it. The mask covers the left half, so the background colors only that
//! half; [`prepared_shaders`] draws it with shaders compiled ahead.
//! [`stored_stencil`] draws the mask in one pass and the background
//! in the next, and [`stencil_cleared_in_pass`] clears the stencil inside
//! a pass, on a backend that clears it there. [`invalid_calls`] checks the
//! calls that every backend rejects, and
//! [`foreign_ids`] that a backend takes no other backend's ids,
//! [`readbacks`] what a readback copies, [`custom_layers`] what a custom
//! layer is lent, [`imported_textures`] textures made elsewhere, and
//! [`resources_in_use`] what destroying a resource that pipelines, bindings
//! or geometry were made of does.
//! [`instanced_walls`] draws fill extrusion walls over the left half, and
//! [`wall_quads`] draws them again from quads of their own, as
//! [`pulled_walls`] does from a vertex buffer it reads by vertex index.
//! [`written_vertex_texels`] and [`drawn_vertex_texels`] draw each quarter of
//! the target in the color of a texel that the vertex stage reads, of a
//! texture written or drawn into just before. [`mipmapped_targets`] samples
//! the mips of a texture drawn into, minified, and [`mipmapped_writes`]
//! those of a texture written. The other cases draw one color
//! over the whole target, as [`transparent_replace`] does to check that
//! `Replace` doesn't blend, and [`max_blend`] twice, to check that `Max`
//! keeps the greater. On wasm, `host_writes` checks writes from JS
//! arrays, and `memory_growth` writes and a read while the instance's
//! memory grows. [`terrain_heights`] reads back the heights that the terrain's
//! height rule reads on the GPU, against the CPU's, and [`depth_compare`]
//! verifies hardware comparison sampling of a `Depth16Unorm` depth map.
//!
//! [`checks`] lists the checks that take a backend alone, and
//! [`assert_checks_pass`] runs them with a backend's own. [`logs`] catches
//! what a backend logs.

mod cases;
#[rustfmt::skip]
mod glsl;
mod hlsl;
#[cfg(not(target_family = "wasm"))]
pub mod logs;
#[rustfmt::skip]
mod msl;
pub mod programs;
mod terrain;
mod wgsl;

use mln_engine::shaders::programs::CLIPPING_MASK;
use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::depth_mode::DepthMode;
use mln_gfx::gfx_types::{AttributeDataType, DrawModeType};
use mln_gfx::gpu::{
    BindGroupEntry, BindingsDesc, BindingsId, BufferDesc, BufferId, BufferSlice, BufferUsage, ColorAttachment,
    DepthState, DepthStencilAttachment, Draw, DynamicState, FixedState, GeometryDesc, GeometryId, Gpu, GpuError,
    LoadOp, PassDesc, PipelineDesc, PipelineId, ResourceId, Scissor, ShaderId, ShaderKey, StencilState, StoreOp,
    TargetFormats, TextureDesc, TextureFormat, TextureId, TextureUsage, VertexAttribute, VertexBufferBinding,
    VertexBufferLayout, VertexStep, Wait,
};
use mln_gfx::shaders::bindings::{BufferBinding, PAINT_PARAMS_ID, PROJECTION_ID};
use mln_gfx::shaders::layer_ubo::{GlobalPaintParamsUBO, ProjectionUBO};
use mln_gfx::shaders::program::Program;
use mln_gfx::stencil_mode::{StencilMode, Test};
use mln_gfx::types::StencilOpType;
use mln_gfx::{Rgba, Size};

pub use self::cases::*;
pub use self::terrain::terrain_heights;
use crate::layers::background::programs::BACKGROUND;
use crate::layers::background::ubo::BackgroundPropsUBO;

/// A conformance check of a backend alone.
pub type Check<G> = fn(&mut G) -> Result<(), GpuError>;

/// The checks that take a backend alone and that every backend passes, by
/// name. [`wall_quads`] is not one: its program draws the walls of devices
/// that rasterize on the CPU (`Caps::cpu_rasterizer`), which Metal never
/// does, so it has no MSL; each other backend runs it as its own.
#[must_use]
pub fn checks<G: Gpu>() -> [(&'static str, Check<G>); 21] {
    [
        ("clip_mask_and_background", clip_mask_and_background),
        ("prepared_shaders", prepared_shaders),
        ("stored_stencil", stored_stencil),
        ("stencil_cleared_in_pass", stencil_cleared_in_pass),
        ("invalid_calls", invalid_calls),
        ("transparent_replace", transparent_replace),
        ("max_blend", max_blend),
        ("topologies", topologies),
        ("depth_only", depth_only),
        ("depth_compare", depth_compare),
        ("written_vertex_texels", written_vertex_texels),
        ("drawn_vertex_texels", drawn_vertex_texels),
        ("terrain_heights", terrain_heights),
        ("mipmapped_targets", mipmapped_targets),
        ("mipmapped_writes", mipmapped_writes),
        ("vertex_layouts", vertex_layouts),
        ("readbacks", readbacks),
        ("resources_in_use", resources_in_use),
        ("instanced_walls", instanced_walls),
        ("pulled_walls", pulled_walls),
        ("msaa_resolve", msaa_resolve),
    ]
}

/// Runs [`checks`] and then `own`, each on a backend that `new` makes for
/// it, and panics with every check that returned an error. `None` for the
/// first check skips them all, where the machine has no device; `None` for
/// a later one fails with the errors so far.
///
/// # Panics
///
/// Where a check fails, or a device that the first check had goes.
pub fn assert_checks_pass<G: Gpu>(own: &[(&'static str, Check<G>)], mut new: impl FnMut() -> Option<G>) {
    let mut failures = Vec::new();
    for (index, (name, check)) in checks().iter().chain(own).enumerate() {
        let Some(mut gpu) = new() else {
            assert_eq!(index, 0, "no device for {name} after earlier checks had one: {failures:#?}");
            return;
        };
        if let Err(error) = check(&mut gpu) {
            failures.push(format!("{name}: {error}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The size of the frame's color texture.
pub const SIZE: Size = Size { width: 64, height: 32 };
const EXTENT: f32 = 8192.0;

/// A column-major matrix that maps tile x `0..EXTENT` to clip x
/// `-1..x_max` and tile y `0..EXTENT` to clip y `-1..1`.
fn tile_matrix(x_max: f32) -> [f32; 16] {
    let sx = (x_max + 1.0) / EXTENT;
    let sy = 2.0 / EXTENT;
    [sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0]
}

fn buffer(gpu: &mut (impl Gpu + ?Sized), usage: BufferUsage, data: &[u8]) -> Result<BufferId, GpuError> {
    let buffer = gpu.create_buffer(&BufferDesc { label: "test", usage, size: data.len() as u64 })?;
    gpu.write_buffer(buffer, 0, data)?;
    Ok(buffer)
}

fn paint_params(gpu: &mut (impl Gpu + ?Sized)) -> Result<BindGroupEntry, GpuError> {
    let params = GlobalPaintParamsUBO::default();
    let bytes = bytemuck::bytes_of(&params);
    Ok(whole(PAINT_PARAMS_ID, buffer(gpu, BufferUsage::Uniform, bytes)?, bytes))
}

fn whole(id: impl Into<BufferBinding>, buffer: BufferId, data: &[u8]) -> BindGroupEntry {
    BindGroupEntry::Buffer { id: id.into(), buffer, offset: 0, size: data.len() as u64 }
}

/// The location of `program`'s attribute `name`.
fn location(program: &Program, name: &str) -> u32 {
    program.location(name) as u32
}

/// A vertex buffer slot of geometry, reading `buffer` from `offset` with
/// `layout`.
fn vertex_buffer(layout: &VertexBufferLayout, buffer: BufferId, offset: u64) -> VertexBufferBinding<'_> {
    VertexBufferBinding { layout, slice: BufferSlice { buffer, offset } }
}

/// The layout of a buffer of `program`'s attribute `pos`, alone.
fn position_layout(program: &Program) -> VertexBufferLayout {
    let location = location(program, "pos");
    VertexBufferLayout {
        stride: 4,
        step: VertexStep::Vertex,
        attributes: vec![VertexAttribute { location, format: AttributeDataType::Short2, offset: 0 }],
    }
}

/// The dynamic state of a draw over the whole of a target of [`SIZE`].
fn dynamic() -> DynamicState {
    DynamicState {
        depth_range: (0.0, 1.0),
        scissor: Scissor { x: 0, y: 0, width: SIZE.width, height: SIZE.height },
        stencil_reference: 0,
        blend_constant: Rgba::new(0.0, 0.0, 0.0, 0.0),
        line_width: 1.0,
    }
}

/// A draw of `index_count` indices, the first instance and global index 0.
fn draw(pipeline: PipelineId, bindings: BindingsId, geometry: GeometryId, index_count: u32) -> Draw {
    Draw {
        pipeline,
        bindings,
        geometry,
        first_index: 0,
        index_count,
        base_vertex: 0,
        first_instance: 0,
        instance_count: 1,
        global_index: 0,
        dynamic: dynamic(),
    }
}

/// The quad over the tile, as two triangles.
fn quad(gpu: &mut (impl Gpu + ?Sized)) -> Result<(BufferId, BufferId), GpuError> {
    quad_with_extent(gpu, EXTENT as i16)
}

fn quad_with_extent(gpu: &mut (impl Gpu + ?Sized), e: i16) -> Result<(BufferId, BufferId), GpuError> {
    let quad: [[i16; 2]; 4] = [[0, 0], [e, 0], [0, e], [e, e]];
    let vertices = buffer(gpu, BufferUsage::Vertex, bytemuck::cast_slice(&quad))?;
    let indices = buffer(gpu, BufferUsage::Index, bytemuck::cast_slice(&[0u16, 1, 2, 1, 2, 3]))?;
    Ok((vertices, indices))
}

/// The state of a pipeline that draws triangles with `color`, the depth
/// test off and `stencil`.
fn fixed(color: ColorMode, stencil: StencilState) -> FixedState {
    FixedState {
        primitive: DrawModeType::Triangles,
        cull: CullFaceMode::disabled(),
        blend: color.blend_function,
        color_mask: color.mask,
        depth: DepthState::from(&DepthMode::disabled()),
        stencil,
    }
}

/// Draws the frame through `gpu` into an [`Rgba8Unorm`](TextureFormat)
/// texture of [`SIZE`], and checks the texels it reads back. Then checks
/// that bindings missing what their shader reads fail. Returns the error of
/// a call that should succeed.
///
/// # Panics
///
/// Where a check doesn't hold.
pub fn clip_mask_and_background(gpu: &mut impl Gpu) -> Result<(), GpuError> {
    let frame = draw_clipped(gpu)?;
    let unbound = gpu.create_bindings(&BindingsDesc {
        label: "mask's",
        shader: frame.background_shader,
        entries: &frame.mask_entries,
    });
    assert!(
        matches!(unbound, Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_))),
        "bindings without the shader's buffers"
    );
    Ok(())
}

/// Draws [`clip_mask_and_background`]'s frame with shaders and pipelines
/// prepared ahead ([`Gpu::prepare_shader`], [`Gpu::prepare_pipeline`]):
/// the mask's, whose jobs ran on another thread, and the background's,
/// whose jobs were dropped unrun. Each draws as one compiled at once.
/// Returns the error of a call that should succeed.
///
/// # Panics
///
/// Where a check doesn't hold.
pub fn prepared_shaders(gpu: &mut impl Gpu) -> Result<(), GpuError> {
    if let Some(job) = gpu.prepare_shader(&ShaderKey::new(&CLIPPING_MASK)) {
        assert!(gpu.prepares_shaders(), "prepare_shader returned a job while prepares_shaders is false");
        std::thread::spawn(job).join().map_err(|_| GpuError::invalid("the mask's job panicked"))?;
    }
    drop(gpu.prepare_shader(&ShaderKey::new(&BACKGROUND)));
    draw_clipped_with(gpu, Prepare::Pipelines).map(drop)
}

/// Whether [`clipped_frame`] prepares its pipelines before it makes them:
/// the mask's, whose job runs on another thread, and the background's,
/// whose job it drops.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prepare {
    Nothing,
    Pipelines,
}

/// Prepares the pipeline of `desc` as `prepare` says, running its job on
/// another thread if `run`, and makes it.
fn pipeline(gpu: &mut impl Gpu, desc: &PipelineDesc<'_>, prepare: Prepare, run: bool) -> Result<PipelineId, GpuError> {
    if prepare == Prepare::Pipelines
        && let Some(job) = gpu.prepare_pipeline(desc)
    {
        assert!(gpu.prepares_pipelines(), "prepare_pipeline returned a job while prepares_pipelines is false");
        if run {
            std::thread::spawn(job).join().map_err(|_| GpuError::invalid("a pipeline's job panicked"))?;
        }
    }
    gpu.create_pipeline(desc)
}

/// Draws [`clip_mask_and_background`]'s frame into textures of its own and
/// checks it, and returns it.
fn draw_clipped(gpu: &mut impl Gpu) -> Result<ClippedFrame, GpuError> {
    draw_clipped_with(gpu, Prepare::Nothing)
}

/// [`draw_clipped`], its pipelines prepared as `prepare` says.
fn draw_clipped_with(gpu: &mut impl Gpu, prepare: Prepare) -> Result<ClippedFrame, GpuError> {
    let color = gpu.create_texture(&TextureDesc {
        label: "color",
        size: SIZE,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
        mipmapped: false,
        sample_count: 1,
    })?;
    let depth_stencil = gpu.create_texture(&TextureDesc {
        label: "depth-stencil",
        size: SIZE,
        format: TextureFormat::Depth24PlusStencil8,
        usage: TextureUsage { render_target: true, ..TextureUsage::default() },
        mipmapped: false,
        sample_count: 1,
    })?;
    let frame = clipped_frame_with(gpu, prepare)?;
    frame.draw(gpu, frame_pass(color, depth_stencil), true)?;
    check_clipped(&read(gpu, color)?);
    Ok(frame)
}

/// Checks what a pass does with its depth and stencil as it ends: one that
/// stores the mask's stencil leaves it for a pass that loads it, whose
/// background draws over the left half alone. One that discards it draws and
/// stores its color as one that stores it, and a pass that clears the
/// stencil after it tests the clear, where the background draws nowhere.
/// Returns the error of a call that should succeed.
///
/// # Panics
///
/// Where a check doesn't hold.
pub fn stored_stencil(gpu: &mut impl Gpu) -> Result<(), GpuError> {
    let (frame, color, depth_stencil) = draw_stored_stencil(gpu)?;
    check_clipped(&read(gpu, color)?);

    let discard = PassDesc {
        depth_stencil: Some(DepthStencilAttachment::cleared(depth_stencil, StoreOp::Discard)),
        ..frame_pass(color, depth_stencil)
    };
    frame.draw(gpu, discard, true)?;
    check_clipped(&read(gpu, color)?);
    frame.draw(gpu, frame_pass(color, depth_stencil), false)?;
    let pixels = read(gpu, color)?;
    for y in [0, SIZE.height - 1] {
        for x in [0, SIZE.width - 1] {
            assert_eq!(texel(&pixels, x, y), [0, 0, 0, 255], "the cleared stencil hides the background at ({x}, {y})");
        }
    }
    Ok(())
}

/// Starts a readback of the mask stored by one pass and loaded by the next
/// for a browser to check with [`check_clipped`] after the GPU finishes.
#[cfg(target_family = "wasm")]
pub fn stored_stencil_readback(gpu: &mut impl Gpu) -> Result<mln_gfx::gpu::ReadbackId, GpuError> {
    let (_, color, _) = draw_stored_stencil(gpu)?;
    gpu.read_texture(color, mln_gfx::gpu::TextureRegion::whole(SIZE))
}

fn draw_stored_stencil(gpu: &mut impl Gpu) -> Result<(ClippedFrame, TextureId, TextureId), GpuError> {
    let color = gpu.create_texture(&TextureDesc {
        label: "color",
        size: SIZE,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
        mipmapped: false,
        sample_count: 1,
    })?;
    let depth_stencil = gpu.create_texture(&TextureDesc {
        label: "depth-stencil",
        size: SIZE,
        format: TextureFormat::Depth24PlusStencil8,
        usage: TextureUsage { render_target: true, ..TextureUsage::default() },
        mipmapped: false,
        sample_count: 1,
    })?;
    let frame = clipped_frame(gpu)?;
    let with =
        |depth_stencil| PassDesc { depth_stencil: Some(depth_stencil), ..frame_pass(color, depth_stencil.texture) };

    // Independent aspect store ops: discard depth while storing stencil, then
    // clear depth and load the stored stencil in the next pass.
    let store_stencil_only = DepthStencilAttachment {
        texture: depth_stencil,
        depth: LoadOp::Clear(1.0),
        depth_store: StoreOp::Discard,
        stencil: LoadOp::Clear(0),
        stencil_store: StoreOp::Store,
    };
    let load_stencil_clear_depth = DepthStencilAttachment {
        texture: depth_stencil,
        depth: LoadOp::Clear(1.0),
        depth_store: StoreOp::Discard,
        stencil: LoadOp::Load,
        stencil_store: StoreOp::Discard,
    };
    // A texture that discarded both aspects may need ordinary backing
    // when a later pass stores even one of them.
    frame.draw(gpu, with(DepthStencilAttachment::cleared(depth_stencil, StoreOp::Discard)), true)?;
    frame.draw(gpu, with(store_stencil_only), true)?;
    frame.draw(gpu, with(load_stencil_clear_depth), false)?;
    Ok((frame, color, depth_stencil))
}

/// The pass of [`clip_mask_and_background`]'s frame over `color` and
/// `depth_stencil`, which it clears, and stores.
fn frame_pass(color: TextureId, depth_stencil: TextureId) -> PassDesc<'static> {
    PassDesc {
        label: "frame",
        color: Some(ColorAttachment::stored(color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
        depth_stencil: Some(DepthStencilAttachment::cleared(depth_stencil, StoreOp::Store)),
    }
}

/// What [`clip_mask_and_background`]'s frame draws with: a mask, stencil 1
/// over the left half and no color, and the background, where the stencil
/// is 1.
struct ClippedFrame {
    mask: (PipelineId, BindingsId, GeometryId),
    background: (PipelineId, BindingsId, GeometryId),
    background_shader: ShaderId,
    /// The entries of the mask's bindings.
    mask_entries: Vec<BindGroupEntry>,
}

impl ClippedFrame {
    /// Draws `pass`: the mask if `mask`, then the background, whose layer's
    /// entries are at global index 1.
    fn draw(&self, gpu: &mut impl Gpu, pass: PassDesc<'_>, mask: bool) -> Result<(), GpuError> {
        gpu.begin_pass(&pass)?;
        let with_reference = |(pipeline, bindings, geometry), global_index| Draw {
            global_index,
            dynamic: DynamicState { stencil_reference: 1, ..dynamic() },
            ..draw(pipeline, bindings, geometry, 6)
        };
        if mask {
            gpu.draw(&with_reference(self.mask, 0))?;
        }
        gpu.draw(&with_reference(self.background, 1))?;
        gpu.end_pass()
    }
}

/// The resources of [`clip_mask_and_background`]'s frame, which draws into
/// an [`Rgba8Unorm`](TextureFormat) color texture and a
/// [`Depth24PlusStencil8`](TextureFormat) one, of [`SIZE`].
fn clipped_frame(gpu: &mut impl Gpu) -> Result<ClippedFrame, GpuError> {
    clipped_frame_with(gpu, Prepare::Nothing)
}

/// [`clipped_frame`], its pipelines prepared as `prepare` says.
fn clipped_frame_with(gpu: &mut impl Gpu, prepare: Prepare) -> Result<ClippedFrame, GpuError> {
    let targets = TargetFormats::single(Some(TextureFormat::Rgba8Unorm), Some(TextureFormat::Depth24PlusStencil8));
    let (quad, indices) = quad(gpu)?;

    let mask_shader = gpu.create_shader(&ShaderKey::new(&CLIPPING_MASK))?;
    let mask_layouts = [position_layout(&CLIPPING_MASK)];
    let mask_pipeline = pipeline(
        gpu,
        &PipelineDesc {
            shader: mask_shader,
            vertex_buffers: &mask_layouts,
            state: fixed(
                ColorMode::disabled(),
                StencilState {
                    test: Test::Always,
                    write_mask: 0xFF,
                    fail: StencilOpType::Keep,
                    depth_fail: StencilOpType::Keep,
                    pass: StencilOpType::Replace,
                },
            ),
            targets,
        },
        prepare,
        true,
    )?;
    let clip = ProjectionUBO { matrix: tile_matrix(0.0), ..ProjectionUBO::default() };
    let clip_buffer = buffer(gpu, BufferUsage::Storage, bytemuck::bytes_of(&clip))?;
    let mask_entries = vec![whole(PROJECTION_ID, clip_buffer, bytemuck::bytes_of(&clip))];
    let mask_bindings =
        gpu.create_bindings(&BindingsDesc { label: "clip", shader: mask_shader, entries: &mask_entries })?;
    let mask_geometry = gpu.create_geometry(&GeometryDesc {
        shader: mask_shader,
        vertex_buffers: &[vertex_buffer(&mask_layouts[0], quad, 0)],
        index_buffer: indices,
    })?;

    let background_shader = gpu.create_shader(&ShaderKey::new(&BACKGROUND))?;
    let background_layouts = [position_layout(&BACKGROUND)];
    let background_pipeline = pipeline(
        gpu,
        &PipelineDesc {
            shader: background_shader,
            vertex_buffers: &background_layouts,
            state: fixed(
                ColorMode::unblended(),
                StencilState::from(&StencilMode {
                    test: Test::Equal { mask: 0xFF },
                    ref_: 0,
                    mask: 0,
                    fail: StencilOpType::Keep,
                    depth_fail: StencilOpType::Keep,
                    pass: StencilOpType::Keep,
                }),
            ),
            targets,
        },
        prepare,
        false,
    )?;
    let projections =
        [ProjectionUBO::default(), ProjectionUBO { matrix: tile_matrix(1.0), ..ProjectionUBO::default() }];
    let props = BackgroundPropsUBO { color: [1.0, 0.0, 0.0, 1.0], opacity: 1.0, ..BackgroundPropsUBO::default() };
    let projections = bytemuck::cast_slice(&projections);
    let props = bytemuck::bytes_of(&props);
    let paint = paint_params(gpu)?;
    let projection_buffer = buffer(gpu, BufferUsage::Storage, projections)?;
    let props_buffer = buffer(gpu, BufferUsage::Uniform, props)?;
    let background_bindings = gpu.create_bindings(&BindingsDesc {
        label: "background layer",
        shader: background_shader,
        entries: &[
            paint,
            whole(PROJECTION_ID, projection_buffer, projections),
            whole(const { BACKGROUND.buffer_id("props") }, props_buffer, props),
        ],
    })?;
    let background_geometry = gpu.create_geometry(&GeometryDesc {
        shader: background_shader,
        vertex_buffers: &[vertex_buffer(&background_layouts[0], quad, 0)],
        index_buffer: indices,
    })?;
    Ok(ClippedFrame {
        mask: (mask_pipeline, mask_bindings, mask_geometry),
        background: (background_pipeline, background_bindings, background_geometry),
        background_shader,
        mask_entries,
    })
}

/// Checks the texels of [`clip_mask_and_background`]'s frame: the
/// background over the left half, which the mask covers, and the clear
/// color over the right.
///
/// # Panics
///
/// If the frame does not have the expected mask.
pub fn check_clipped(pixels: &[u8]) {
    let pixel = |x, y| texel(pixels, x, y);
    for y in [0, SIZE.height / 2, SIZE.height - 1] {
        assert_eq!(pixel(0, y), [255, 0, 0, 255], "the mask's half has the background");
        assert_eq!(pixel(SIZE.width / 2 - 1, y), [255, 0, 0, 255]);
        assert_eq!(pixel(SIZE.width / 2, y), [0, 0, 0, 255], "the other half keeps the clear color");
        assert_eq!(pixel(SIZE.width - 1, y), [0, 0, 0, 255]);
    }
}

/// Checks textures that `gpu` imports, as a backend takes a surface's or a
/// host's: `import` makes a texture of `gpu` of the native texture of a
/// texture that `gpu` made, and its format, size and usage. The frame of
/// [`clip_mask_and_background`] draws into an imported color texture and
/// depth-stencil texture alike. Destroying an imported texture leaves its
/// native texture, whose color an import of it again reads back, and whose
/// stencil a pass that loads it tests against. Returns the error of a call
/// that should succeed.
///
/// # Panics
///
/// Where a check doesn't hold.
pub fn imported_textures<G: Gpu>(
    gpu: &mut G,
    mut import: impl FnMut(&mut G, TextureId) -> Result<TextureId, GpuError>,
) -> Result<(), GpuError> {
    let color = gpu.create_texture(&TextureDesc {
        label: "native color",
        size: SIZE,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
        mipmapped: false,
        sample_count: 1,
    })?;
    let depth_stencil = gpu.create_texture(&TextureDesc {
        label: "native depth-stencil",
        size: SIZE,
        format: TextureFormat::Depth24PlusStencil8,
        usage: TextureUsage { render_target: true, ..TextureUsage::default() },
        mipmapped: false,
        sample_count: 1,
    })?;
    let (imported_color, imported_depth_stencil) = (import(gpu, color)?, import(gpu, depth_stencil)?);
    let frame = clipped_frame(gpu)?;
    frame.draw(gpu, frame_pass(imported_color, imported_depth_stencil), true)?;
    check_clipped(&read(gpu, imported_color)?);
    gpu.destroy(ResourceId::Texture(imported_color))?;
    gpu.destroy(ResourceId::Texture(imported_depth_stencil))?;
    gpu.flush(Wait::UntilDone)?;
    let gone = gpu.begin_pass(&frame_pass(imported_color, imported_depth_stencil));
    assert!(
        matches!(gone, Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::UnknownId("texture"))),
        "a pass into destroyed imports"
    );

    let (color, depth_stencil) = (import(gpu, color)?, import(gpu, depth_stencil)?);
    check_clipped(&read(gpu, color)?);
    // The background over a cleared color, where the loaded stencil is 1.
    let reloaded = PassDesc {
        depth_stencil: Some(DepthStencilAttachment::loaded(depth_stencil)),
        ..frame_pass(color, depth_stencil)
    };
    frame.draw(gpu, reloaded, false)?;
    check_clipped(&read(gpu, color)?);
    Ok(())
}
