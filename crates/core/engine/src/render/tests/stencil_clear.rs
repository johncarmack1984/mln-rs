//! The stencil clear on a GPU: it zeroes the stencil over the whole target,
//! whatever the projection.

use mln_gfx::color_mode::Rgba;
use mln_gfx::gpu::{
    BindGroupEntry, BindingsDesc, BufferSlice, BufferUsage, ColorAttachment, DepthStencilAttachment, Draw,
    DynamicState, FixedState, GeometryDesc, Gpu, GpuError, LoadOp, PipelineKey, Scissor, StencilState, StoreOp,
    TargetFormats, TextureDesc, TextureFormat, TextureRegion, TextureUsage, VertexAttribute, VertexBufferBinding,
    VertexBufferLayout, VertexStep, read_texels,
};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::PROJECTION_ID;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::stencil_mode::Test;
use mln_gfx::types::StencilOpType;
use mln_gfx::{AttributeDataType, ColorMode, CullFaceMode, DepthMode, DrawModeType, StencilMode};
use mln_style::geo::LatLng;

use crate::camera::transform::Transform;
use crate::camera::{CameraOptions, ConstrainMode, ViewProjection};
use crate::draw::context::Context;
use crate::draw::vertex_attribute::Uniforms;
use crate::render::clip_masks::ClipMasks;
use crate::render::frame::Frame;
use crate::render::layer_composite::LayerComposite;
use crate::render::paint_parameters::{OpenPass, PaintParameters, PaintTarget};
use crate::shaders::programs;

const SIZE: mln_gfx::Size = mln_gfx::Size::new(256, 256);
const DEPTH_STENCIL: TextureFormat = TextureFormat::Depth24PlusStencil8;
const TARGETS: TargetFormats =
    TargetFormats { color: Some(TextureFormat::Rgba8Unorm), depth_stencil: Some(DEPTH_STENCIL) };
/// The color the target starts with, which the probe covers where the
/// stencil is zero.
const BACKDROP: [u8; 4] = [51, 102, 153, 255];

/// On the globe at street zoom, pitched toward the horizon, where the
/// sphere's coarse tiles sag below the ground and behind the horizon's
/// clipping plane, clearing the stencil still zeroes every pixel's.
#[test]
fn clearing_the_stencil_zeroes_every_pixel_on_the_globe() {
    use mln_gfx::RendererBackend as _;
    let requested = std::env::var("MLN_RENDER_BACKEND").is_ok_and(|backend| backend.eq_ignore_ascii_case("webgpu"));
    let device = match mln_webgpu::Device::new(None) {
        Ok(device) => device,
        Err(error) if error.kind == mln_gfx::ErrorKind::Unsupported && !requested => {
            eprintln!("skipped: {error}");
            return;
        }
        Err(error) => panic!("WebGPU device: {error}"),
    };
    let mut backend = mln_webgpu::RendererBackend::new(&device);
    let gpu = backend.gpu();
    let mut context = Context::new(*gpu.caps());
    let pixels = cleared_and_probed(gpu, &mut context);
    context.tear_down(gpu);
    let pixels = pixels.unwrap();
    let uncleared = pixels.as_chunks::<4>().0.iter().filter(|&&pixel| pixel == BACKDROP).count();
    assert_eq!(uncleared, 0, "pixels of {} whose stencil the clear left", SIZE.width * SIZE.height);
}

/// The target's pixels after its stencil, all ones, is cleared at the view
/// of the test, and the probe covers the pixels whose stencil is zero.
fn cleared_and_probed(gpu: &mut dyn Gpu, context: &mut Context) -> Result<Vec<u8>, GpuError> {
    let mut transform = Transform::new(ConstrainMode::HeightOnly);
    transform.resize(mln_style::size::Size::new(SIZE.width, SIZE.height)).unwrap();
    transform.set_projection(ViewProjection::vertical_perspective());
    transform.jump_to(&CameraOptions {
        // The middle of a cell of the zoom 0 tile's mesh.
        center: Some(LatLng::new(44.0876, 1.40625).unwrap()),
        zoom: Some(14.0),
        pitch: Some(60.0),
        ..CameraOptions::default()
    });
    assert!(transform.view().is_globe());
    let frame = Frame::new(transform.view(), false, None);
    let (mut clip_masks, mut layer_composite) = (ClipMasks::default(), LayerComposite::default());
    let target = PaintTarget {
        pixel_ratio: 1.0,
        renderable_size: SIZE,
        scissor_rect: Scissor::whole(SIZE),
        composites_with_frame_depth: false,
    };
    let mut parameters = PaintParameters::new(context, &mut clip_masks, &mut layer_composite, &frame, target);
    parameters.clip_masks.update(gpu, parameters.context, true, &[], |_| ProjectionUBO::default());

    let texture = |format, copy_src| TextureDesc {
        label: "stencil clear",
        size: SIZE,
        format,
        usage: TextureUsage { render_target: true, copy_src, ..TextureUsage::default() },
        mipmapped: false,
    };
    let color = gpu.create_texture(&texture(TextureFormat::Rgba8Unorm, true))?;
    let depth_stencil = gpu.create_texture(&texture(DEPTH_STENCIL, false))?;
    let [r, g, b, a] = BACKDROP.map(|channel| f32::from(channel) / 255.0);
    let pass = OpenPass {
        label: "stencil clear",
        color: Some(ColorAttachment { texture: color, load: LoadOp::Clear(Rgba::new(r, g, b, a)) }),
        depth_stencil: Some(DepthStencilAttachment {
            stencil: LoadOp::Clear(0xFF),
            ..DepthStencilAttachment::cleared(depth_stencil, StoreOp::Discard)
        }),
        size: SIZE,
        targets: TARGETS,
    };
    let state = crate::render::paint_parameters::PassState::new(
        crate::render::pass::Pass::Opaque,
        crate::render::paint_parameters::LayerDepthLayout::default(),
        Scissor::whole(SIZE),
    );
    let probed = parameters.with_pass(gpu, pass, state, |gpu, parameters| {
        parameters.clear_stencil(gpu);
        probe(gpu, parameters.context)
    })?;
    probed?;
    assert_eq!(parameters.context.device().take_failure(), None, "the clear failed");
    let pixels = read_texels(gpu, color, TextureRegion::whole(SIZE));
    gpu.destroy(color.into())?;
    gpu.destroy(depth_stencil.into())?;
    pixels
}

/// Draws over the whole target of the open pass where its stencil is zero,
/// in a color other than [`BACKDROP`].
fn probe(gpu: &mut dyn Gpu, context: &mut Context) -> Result<(), GpuError> {
    let key = context.shader_key(&programs::CLIPPING_MASK, Uniforms::default(), ProjectionVariant::Mercator);
    let shader = context.shader(gpu, &key)?;
    let layout = VertexBufferLayout {
        stride: 4,
        step: VertexStep::Vertex,
        attributes: vec![VertexAttribute {
            location: programs::CLIPPING_MASK.location("pos") as u32,
            format: AttributeDataType::Short2,
            offset: 0,
        }],
    };
    // Clip space's corners, which the identity projection keeps.
    let corners: [[i16; 2]; 4] = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
    let indices: [u16; 6] = [0, 1, 2, 1, 3, 2];
    let projection = ProjectionUBO { matrix: glam::Mat4::IDENTITY.to_cols_array(), ..ProjectionUBO::default() };
    let device = context.device();
    let vertices = device.buffer(gpu, BufferUsage::Vertex, bytemuck::cast_slice(&corners))?;
    let indices = device.buffer(gpu, BufferUsage::Index, bytemuck::cast_slice(&indices))?;
    let uniforms = device.buffer(gpu, BufferUsage::Uniform, bytemuck::bytes_of(&projection))?;
    let geometry = gpu.create_geometry(&GeometryDesc {
        shader,
        vertex_buffers: &[VertexBufferBinding {
            layout: &layout,
            slice: BufferSlice { buffer: vertices.id(), offset: 0 },
        }],
        index_buffer: indices.id(),
    })?;
    let entries = [BindGroupEntry::Buffer {
        id: PROJECTION_ID.into(),
        buffer: uniforms.id(),
        offset: 0,
        size: size_of::<ProjectionUBO>() as u64,
    }];
    let bindings = gpu.create_bindings(&BindingsDesc { label: "probe", shader, entries: &entries })?;
    // What the draw reads goes once the pass is done, with the context.
    let (geometry, bindings) = (context.own(geometry, Vec::new()), context.own(bindings, Vec::new()));
    let zero = StencilMode {
        test: Test::Equal { mask: 0xFF },
        ref_: 0,
        mask: 0,
        fail: StencilOpType::Keep,
        depth_fail: StencilOpType::Keep,
        pass: StencilOpType::Keep,
    };
    let unblended = ColorMode::unblended();
    let pipeline = context.pipeline(
        gpu,
        &PipelineKey {
            shader,
            vertex_buffers: vec![layout],
            state: FixedState {
                primitive: DrawModeType::Triangles,
                cull: CullFaceMode::disabled(),
                blend: unblended.blend_function,
                color_mask: unblended.mask,
                depth: (&DepthMode::disabled()).into(),
                stencil: StencilState::from(&zero),
            },
            targets: TARGETS,
        },
    )?;
    gpu.draw(&Draw {
        pipeline,
        bindings: bindings.id(),
        geometry: geometry.id(),
        first_index: 0,
        index_count: 6,
        base_vertex: 0,
        first_instance: 0,
        instance_count: 1,
        global_index: 0,
        dynamic: DynamicState {
            depth_range: DepthMode::disabled().range,
            scissor: Scissor::whole(SIZE),
            stencil_reference: 0,
            blend_constant: unblended.blend_color,
            line_width: 1.0,
        },
    })
}
