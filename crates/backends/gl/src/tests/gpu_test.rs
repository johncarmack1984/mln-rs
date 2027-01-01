use glow::HasContext as _;
use mln_builtins::conformance::{assert_checks_pass, custom_layers, foreign_ids, imported_textures, wall_quads};
use mln_builtins::layers::background::programs::BACKGROUND;
use mln_builtins::layers::background::ubo::BackgroundPropsUBO;
use mln_gfx::color_mode::ColorMode;
use mln_gfx::cull_face_mode::CullFaceMode;
use mln_gfx::depth_mode::DepthMode;
use mln_gfx::gfx_types::{AttributeDataType, DrawModeType};
use mln_gfx::gpu::{
    BindGroupEntry, BindingsDesc, BindingsId, BufferDesc, BufferId, BufferSlice, BufferUsage, ColorAttachment,
    DepthState, DepthStencilAttachment, Draw, DynamicState, FixedState, GeometryDesc, GeometryId, Gpu, GpuError,
    LoadOp, PassDesc, PipelineDesc, PipelineId, ResourceId, Scissor, ShaderId, ShaderKey, StencilState, StoreOp,
    TargetFormats, TextureDesc, TextureFormat, TextureId, TextureRegion, TextureUsage, VertexAttribute,
    VertexBufferBinding, VertexBufferLayout, VertexStep, Wait, read_texels,
};
use mln_gfx::shaders::bindings::{BufferBinding, PAINT_PARAMS_ID, PROJECTION_ID};
use mln_gfx::shaders::layer_ubo::{GlobalPaintParamsUBO, ProjectionUBO};
use mln_gfx::shaders::program::{Attribute, Program, ProgramBuffer, Projection, Stages, Variants};
use mln_gfx::shaders::source::{GlslEsDeclarations, GlslEsSource, GlslSection, Sources};
use mln_gfx::stencil_mode::StencilMode;
use mln_gfx::types::CompareFunction;
use mln_gfx::{Rgba, Size};

use crate::gpu::GlGpu;
use crate::shaders::shader_source::StorageWindows;
use crate::{Api, Device, DeviceOptions};

/// The API that `MLN_RENDER_BACKEND` asks for: desktop OpenGL for
/// `gl-desktop`, and otherwise the platform's.
fn api() -> Api {
    if knob().is_some_and(|backend| backend.eq_ignore_ascii_case("gl-desktop")) { Api::Gl } else { Api::default() }
}

fn knob() -> Option<String> {
    std::env::var("MLN_RENDER_BACKEND").ok()
}

/// A backend on a device of its own, or none where there is no EGL to make
/// a context of [`api`] with: the test is skipped there, unless
/// `MLN_RENDER_BACKEND` asks for this backend (`gl` or `gl-desktop`).
fn gpu() -> Option<GlGpu> {
    with_device(GlGpu::new)
}

/// What `make` makes on a device of its own, or none where there is no EGL
/// to make a context of [`api`] with, as for [`gpu`].
pub(super) fn with_device<T>(make: impl FnOnce(&Device) -> Result<T, mln_gfx::Error>) -> Option<T> {
    let made =
        Device::with_options(DeviceOptions { api: api(), ..DeviceOptions::default() }).and_then(|device| make(&device));
    match made {
        Ok(made) => Some(made),
        Err(error)
            if knob().is_some_and(|backend| {
                backend.eq_ignore_ascii_case("gl") || backend.eq_ignore_ascii_case("gl-desktop")
            }) =>
        {
            panic!("{error}")
        }
        Err(error) => {
            eprintln!("skipped: {error}");
            None
        }
    }
}

/// Each check passes on a backend of its own: a fresh device each, so that
/// losing one partway fails with the failures already recorded.
#[test]
fn the_backend_passes_the_conformance_checks() {
    assert_checks_pass(&[("wall_quads", wall_quads)], gpu);
}

#[test]
fn a_backend_rejects_another_backends_ids() {
    let (Some(mut first), Some(mut second)) = (gpu(), gpu()) else {
        return;
    };
    foreign_ids(&mut first, &mut second).expect("the valid calls");
}

fn buffer(gpu: &mut GlGpu, usage: BufferUsage, data: &[u8]) -> BufferId {
    let buffer = gpu.create_buffer(&BufferDesc { label: "test", usage, size: data.len() as u64 }).unwrap();
    gpu.write_buffer(buffer, 0, data).unwrap();
    buffer
}

fn whole(id: BufferBinding, buffer: BufferId, data: &[u8]) -> BindGroupEntry {
    BindGroupEntry::Buffer { id, buffer, offset: 0, size: data.len() as u64 }
}

/// The background shader's vertex buffer layout.
fn layouts() -> [VertexBufferLayout; 1] {
    [VertexBufferLayout {
        stride: 4,
        step: VertexStep::Vertex,
        attributes: vec![VertexAttribute {
            location: const { BACKGROUND.location("pos") as u32 },
            format: AttributeDataType::Short2,
            offset: 0,
        }],
    }]
}

/// The state of the background shader, unblended, drawing triangles.
fn background_state() -> FixedState {
    FixedState {
        primitive: DrawModeType::Triangles,
        cull: CullFaceMode::disabled(),
        blend: ColorMode::unblended().blend_function,
        color_mask: ColorMode::unblended().mask,
        depth: DepthState::from(&DepthMode::disabled()),
        stencil: StencilState::from(&StencilMode::disabled()),
    }
}

/// A quad over the whole target, and what the background shader reads to
/// draw it in `props`' color, through the projection at each global index.
struct Background {
    shader: ShaderId,
    props_buffer: BufferId,
    projection_buffer: BufferId,
    bindings: BindingsId,
    geometry: GeometryId,
}

/// The projection that draws the quad over the whole target.
const SHOWN: ProjectionUBO = ProjectionUBO {
    matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    fallback_matrix: [0.0; 16],
    tile_mercator_coords: [0.0; 4],
    clipping_plane: [0.0; 4],
    projection_transition: 0.0,
    depth_offset: 0.0,
    translate: [0.0; 2],
    anchor: [0.0; 4],
    anchor_angles: [0.0; 4],
};

impl Background {
    /// A draw of the quad with `pipeline`.
    fn draw(&self, pipeline: PipelineId, size: Size) -> Draw {
        Draw {
            pipeline,
            bindings: self.bindings,
            geometry: self.geometry,
            first_index: 0,
            index_count: 6,
            base_vertex: 0,
            first_instance: 0,
            instance_count: 1,
            global_index: 0,
            dynamic: DynamicState {
                depth_range: (0.0, 1.0),
                scissor: Scissor { x: 0, y: 0, width: size.width, height: size.height },
                stencil_reference: 0,
                blend_constant: Rgba::new(0.0, 0.0, 0.0, 1.0),
                line_width: 1.0,
            },
        }
    }
}

/// The background, of `props`, whose draw at each index projects the quad
/// with the projection there of `projections`.
fn background(gpu: &mut GlGpu, props: &BackgroundPropsUBO, projections: &[ProjectionUBO]) -> Background {
    let shader = gpu.create_shader(&ShaderKey::new(&BACKGROUND)).unwrap();
    let quad = buffer(gpu, BufferUsage::Vertex, bytemuck::cast_slice(&[[-1i16, -1], [1, -1], [-1, 1], [1, 1]]));
    let indices = buffer(gpu, BufferUsage::Index, bytemuck::cast_slice(&[0u16, 1, 2, 1, 2, 3]));
    let projection = bytemuck::cast_slice(projections);
    let projection_buffer = buffer(gpu, BufferUsage::Storage, projection);
    let paint = GlobalPaintParamsUBO::default();
    let paint_buffer = buffer(gpu, BufferUsage::Uniform, bytemuck::bytes_of(&paint));
    let props_buffer = buffer(gpu, BufferUsage::Uniform, bytemuck::bytes_of(props));
    let bindings = gpu
        .create_bindings(&BindingsDesc {
            label: "background layer",
            shader,
            entries: &[
                whole(PAINT_PARAMS_ID.into(), paint_buffer, bytemuck::bytes_of(&paint)),
                whole(PROJECTION_ID.into(), projection_buffer, projection),
                whole(const { BACKGROUND.buffer_id("props") }, props_buffer, bytemuck::bytes_of(props)),
            ],
        })
        .unwrap();
    let geometry = gpu
        .create_geometry(&GeometryDesc {
            shader,
            vertex_buffers: &[VertexBufferBinding {
                layout: &layouts()[0],
                slice: BufferSlice { buffer: quad, offset: 0 },
            }],
            index_buffer: indices,
        })
        .unwrap();
    Background { shader, props_buffer, projection_buffer, bindings, geometry }
}

// A draw reads its elements of the storage buffers it binds, and a draw's
// base vertex moves its attribute pointers, so a draw at a global index past
// the bound elements, or from a vertex before the buffer, fails. A write
// after a flush reaches the next draws.
#[test]
fn draws_read_only_what_is_bound() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    let size = Size { width: 4, height: 4 };
    let color = gpu
        .create_texture(&TextureDesc {
            label: "color",
            size,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    let red = BackgroundPropsUBO { color: [1.0, 0.0, 0.0, 1.0], opacity: 1.0, ..BackgroundPropsUBO::default() };
    let background = background(&mut gpu, &red, &[SHOWN]);
    let targets = TargetFormats::single(Some(TextureFormat::Rgba8Unorm), None);
    let layouts = layouts();
    let desc = PipelineDesc { shader: background.shader, vertex_buffers: &layouts, state: background_state(), targets };
    let pipeline = gpu.create_pipeline(&desc).unwrap();
    // A pipeline without its shader's attributes isn't made.
    assert!(
        matches!(gpu.create_pipeline(&PipelineDesc { vertex_buffers: &[], ..desc }), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_)))
    );

    let pass = PassDesc {
        label: "frame",
        color: Some(ColorAttachment::stored(color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
        depth_stencil: None,
    };
    let frame = |gpu: &mut GlGpu, draw: Draw| -> Result<(), GpuError> {
        gpu.begin_pass(&pass)?;
        let drawn = gpu.draw(&draw);
        gpu.end_pass()?;
        drawn
    };
    // Clamped to the widths the context draws, which a triangle ignores.
    let mut draw = background.draw(pipeline, size);
    draw.dynamic.line_width = 1000.0;
    frame(&mut gpu, draw).unwrap();
    assert_eq!(read_texels(&mut gpu, color, TextureRegion::whole(size)).unwrap()[..4], [255, 0, 0, 255]);

    let green = BackgroundPropsUBO { color: [0.0, 1.0, 0.0, 1.0], ..red };
    gpu.write_buffer(background.props_buffer, 0, bytemuck::bytes_of(&green)).unwrap();
    frame(&mut gpu, draw).unwrap();
    assert_eq!(read_texels(&mut gpu, color, TextureRegion::whole(size)).unwrap()[..4], [0, 255, 0, 255]);

    assert!(
        matches!(frame(&mut gpu, Draw { global_index: 1, ..draw }), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_)))
    );
}

/// A draw at each global index reads the element there of a storage buffer
/// of more elements than a uniform block holds, and a write of an element
/// reaches the next draw that reads it.
#[test]
fn draws_read_the_element_at_their_global_index() {
    for windows in [StorageWindows::Single, StorageWindows::DefaultUniforms] {
        let Some(mut gpu) = gpu() else {
            return;
        };
        gpu.set_storage_windows(windows);
        let size = Size { width: 4, height: 4 };
        let color = gpu
            .create_texture(&TextureDesc {
                label: "color",
                size,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
                mipmapped: false,
                sample_count: 1,
            })
            .unwrap();
        let red = BackgroundPropsUBO { color: [1.0, 0.0, 0.0, 1.0], opacity: 1.0, ..BackgroundPropsUBO::default() };
        // A projection of zeros draws nothing.
        let count = 300;
        let background = background(&mut gpu, &red, &vec![ProjectionUBO::default(); count]);
        let targets = TargetFormats::single(Some(TextureFormat::Rgba8Unorm), None);
        let layouts = layouts();
        let desc =
            PipelineDesc { shader: background.shader, vertex_buffers: &layouts, state: background_state(), targets };
        let pipeline = gpu.create_pipeline(&desc).unwrap();
        let pass = PassDesc {
            label: "frame",
            color: Some(ColorAttachment::stored(color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
            depth_stencil: None,
        };
        let draw = background.draw(pipeline, size);
        // The texel that draws at `indexes` leave, in one pass.
        let drawn = |gpu: &mut GlGpu, indexes: &[usize]| {
            gpu.begin_pass(&pass).unwrap();
            for &index in indexes {
                gpu.draw(&Draw { global_index: index as u32, ..draw }).unwrap();
            }
            gpu.end_pass().unwrap();
            read_texels(gpu, color, TextureRegion::whole(size)).unwrap()[..4].to_vec()
        };
        let element = size_of::<ProjectionUBO>();
        for shown in [0, 1, 63, 64, 65, 150, count - 1] {
            let at = (shown * element) as u64;
            gpu.write_buffer(background.projection_buffer, at, bytemuck::bytes_of(&SHOWN)).unwrap();
            let others: Vec<usize> = (0..count).filter(|&index| index != shown).collect();
            assert_eq!(drawn(&mut gpu, &others), [0, 0, 0, 255], "the draws but at {shown} ({windows:?})");
            assert_eq!(drawn(&mut gpu, &[shown]), [255, 0, 0, 255], "the draw at {shown} ({windows:?})");
            gpu.write_buffer(background.projection_buffer, at, bytemuck::bytes_of(&ProjectionUBO::default())).unwrap();
        }
    }
}

/// Draws red through the projection that its draw binds.
static OWN_PROJECTION: Program = Program {
    name: "OwnProjectionShader",
    buffers: &[],
    paint_params: None,
    projection: Projection::Own,
    clip_layer_depth: false,
    attributes: &[Attribute { name: "pos", format: AttributeDataType::Short2, variants: Variants::All }],
    instance_attributes: &[],
    textures: &[],
    properties: &[],
    defines: &[],
    sources: Sources::NONE.glsl_es(&GlslEsSource {
        vertex: &[GlslSection::from_es(
            "\nvoid main() { gl_Position = MLN_PROJECTION_matrix * vec4(a_pos, 0.0, 1.0); }\n",
        )],
        fragment: &[GlslSection::from_es("\nvoid main() { fragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n")],
        declarations: &GlslEsDeclarations::DEFAULT,
    }),
};

/// A program with a projection of its own, as a plugin's can have, draws
/// through the one its draw binds, and a write of it reaches the next draw,
/// under both UBOs and default-block uniforms.
#[test]
fn draws_read_their_own_projection() {
    for windows in [StorageWindows::Single, StorageWindows::DefaultUniforms] {
        let Some(mut gpu) = gpu() else {
            return;
        };
        gpu.set_storage_windows(windows);
        let size = Size { width: 4, height: 4 };
        let color = gpu
            .create_texture(&TextureDesc {
                label: "color",
                size,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
                mipmapped: false,
                sample_count: 1,
            })
            .unwrap();
        let shader = gpu.create_shader(&ShaderKey::new(&OWN_PROJECTION)).unwrap();
        let quad =
            buffer(&mut gpu, BufferUsage::Vertex, bytemuck::cast_slice(&[[-1i16, -1], [1, -1], [-1, 1], [1, 1]]));
        let indices = buffer(&mut gpu, BufferUsage::Index, bytemuck::cast_slice(&[0u16, 1, 2, 1, 2, 3]));
        let projection = buffer(&mut gpu, BufferUsage::Uniform, bytemuck::bytes_of(&SHOWN));
        let bindings = gpu
            .create_bindings(&BindingsDesc {
                label: "own projection",
                shader,
                entries: &[whole(PROJECTION_ID.into(), projection, bytemuck::bytes_of(&SHOWN))],
            })
            .unwrap();
        let layouts = layouts();
        let geometry = gpu
            .create_geometry(&GeometryDesc {
                shader,
                vertex_buffers: &[VertexBufferBinding {
                    layout: &layouts[0],
                    slice: BufferSlice { buffer: quad, offset: 0 },
                }],
                index_buffer: indices,
            })
            .unwrap();
        let targets = TargetFormats::single(Some(TextureFormat::Rgba8Unorm), None);
        let pipeline = gpu
            .create_pipeline(&PipelineDesc { shader, vertex_buffers: &layouts, state: background_state(), targets })
            .unwrap();
        let pass = PassDesc {
            label: "own",
            color: Some(ColorAttachment::stored(color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
            depth_stencil: None,
        };
        let draw = Draw {
            pipeline,
            bindings,
            geometry,
            first_index: 0,
            index_count: 6,
            base_vertex: 0,
            first_instance: 0,
            instance_count: 1,
            global_index: 0,
            dynamic: DynamicState {
                depth_range: (0.0, 1.0),
                scissor: Scissor { x: 0, y: 0, width: size.width, height: size.height },
                stencil_reference: 0,
                blend_constant: Rgba::new(0.0, 0.0, 0.0, 1.0),
                line_width: 1.0,
            },
        };
        // A projection of zeros draws nothing.
        for (written, expected) in [(SHOWN, [255, 0, 0, 255]), (ProjectionUBO::default(), [0, 0, 0, 255])] {
            gpu.write_buffer(projection, 0, bytemuck::bytes_of(&written)).unwrap();
            gpu.begin_pass(&pass).unwrap();
            gpu.draw(&draw).unwrap();
            gpu.end_pass().unwrap();
            assert_eq!(read_texels(&mut gpu, color, TextureRegion::whole(size)).unwrap()[..4], expected, "{windows:?}");
        }
    }
}

mln_gfx::uniform_block! {
    /// A storage block mixing signed/unsigned integers, floats, vectors, a
    /// matrix, a `Vec4Array`, and a trailing pad to exercise every member type
    /// across UBO and flat default-block uniform lowering.
    struct MixedStorageUBO {
        pub matrix: [f32; 16],
        pub color: [f32; 3],
        pub signed_val: i32,
        pub pair_lo: [f32; 2],
        pub pair_hi: [f32; 2],
        pub unsigned_val: u32,
        pub scalar: f32,
        pub pad1: [f32; 2],
        pub frames: [[f32; 4]; 2],
        pub bits: [u32; 4],
    }
}

static MIXED_STORAGE: Program = Program {
    name: "MixedStorageShader",
    buffers: &[ProgramBuffer::storage::<MixedStorageUBO>("mixed", Stages::Both)],
    paint_params: None,
    projection: Projection::None,
    clip_layer_depth: false,
    attributes: &[Attribute { name: "pos", format: AttributeDataType::Short2, variants: Variants::All }],
    instance_attributes: &[],
    textures: &[],
    properties: &[],
    defines: &[],
    sources: Sources::NONE.glsl_es(&GlslEsSource {
        vertex: &[GlslSection::from_es(
            "
void main() {
    gl_Position = MLN_mixed_matrix * vec4(a_pos, 0.0, 1.0);
}
",
        )],
        fragment: &[GlslSection::from_es(
            "
void main() {
    bool floats_ok =
        abs(MLN_mixed_matrix[2][2] - 0.5) < 0.001
        && all(lessThan(abs(MLN_mixed_color - vec3(0.2, 0.4, 0.6)), vec3(0.001)))
        && all(lessThan(abs(MLN_mixed_pair_lo - vec2(0.25, 0.5)), vec2(0.001)))
        && all(lessThan(abs(MLN_mixed_pair_hi - vec2(0.125, 0.875)), vec2(0.001)))
        && abs(MLN_mixed_scalar - 0.75) < 0.001
        && all(lessThan(abs(MLN_mixed_frames(0) - vec4(1.0, 2.0, 3.0, 4.0)), vec4(0.001)))
        && all(lessThan(abs(MLN_mixed_frames(1) - vec4(5.0, 6.0, 7.0, 8.0)), vec4(0.001)))
        && MLN_mixed_bits == uvec4(0x12345678u, 0x9abcdef0u, 0x00000001u, 0xffffffffu);
    highp uint expected_large = 67890u;
    if (floats_ok && MLN_mixed_signed_val == -7 && MLN_mixed_unsigned_val == 7u) {
        fragColor = vec4(0.0, 1.0, 0.0, 1.0);
    } else if (floats_ok && MLN_mixed_signed_val == -12345 && MLN_mixed_unsigned_val == expected_large) {
        fragColor = vec4(0.0, 0.0, 1.0, 1.0);
    } else {
        fragColor = vec4(1.0, 0.0, 0.0, 1.0);
    }
}
",
        )],
        declarations: &GlslEsDeclarations::DEFAULT,
    }),
};

/// A storage block with integer and float members uploads `Int` (including
/// negative values), `Uint`, `Float`, `Vec2`, `Vec3`, `Mat4`, `Vec4Array`, and
/// `UVec4` accurately at non-zero global indices under both UBOs and flat
/// default-block uniforms.
#[test]
fn storage_blocks_upload_integers_and_floats_accurately() {
    // Maps `[0, 2] x [0, 2]` to `[-1, 1] x [-1, 1]` and puts `0.5` in column 2
    // so all four `Mat4` columns are verified.
    const MATRIX: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, -1.0, -1.0, 0.0, 1.0];
    let make_entry = |signed_val: i32, unsigned_val: u32| MixedStorageUBO {
        matrix: MATRIX,
        color: [0.2, 0.4, 0.6],
        signed_val,
        pair_lo: [0.25, 0.5],
        pair_hi: [0.125, 0.875],
        unsigned_val,
        scalar: 0.75,
        pad1: [99.0, -99.0],
        frames: [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
        bits: [0x1234_5678, 0x9abc_def0, 0x0000_0001, 0xffff_ffff],
    };

    for windows in [StorageWindows::Single, StorageWindows::DefaultUniforms] {
        let Some(mut gpu) = gpu() else {
            return;
        };
        gpu.set_storage_windows(windows);
        let size = Size { width: 4, height: 4 };
        let color = gpu
            .create_texture(&TextureDesc {
                label: "color",
                size,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
                mipmapped: false,
                sample_count: 1,
            })
            .unwrap();
        let shader = gpu.create_shader(&ShaderKey::new(&MIXED_STORAGE)).unwrap();
        let quad = buffer(&mut gpu, BufferUsage::Vertex, bytemuck::cast_slice(&[[0i16, 0], [2, 0], [0, 2], [2, 2]]));
        let indices = buffer(&mut gpu, BufferUsage::Index, bytemuck::cast_slice(&[0u16, 1, 2, 1, 2, 3]));
        let count = 160;
        let mut entries = vec![MixedStorageUBO::default(); count];
        let checked = [0usize, 1, 13, 14, 15, 112, 113, 114, count - 1];
        for (case, &index) in checked.iter().enumerate() {
            entries[index] = if case % 2 == 0 { make_entry(-7, 7) } else { make_entry(-12345, 67890) };
        }
        let storage_bytes = bytemuck::cast_slice(&entries);
        let storage_buffer = buffer(&mut gpu, BufferUsage::Storage, storage_bytes);
        let bindings = gpu
            .create_bindings(&BindingsDesc {
                label: "mixed storage",
                shader,
                entries: &[whole(const { MIXED_STORAGE.buffer_id("mixed") }, storage_buffer, storage_bytes)],
            })
            .unwrap();
        let layouts = [VertexBufferLayout {
            stride: 4,
            step: VertexStep::Vertex,
            attributes: vec![VertexAttribute {
                location: const { MIXED_STORAGE.location("pos") as u32 },
                format: AttributeDataType::Short2,
                offset: 0,
            }],
        }];
        let geometry = gpu
            .create_geometry(&GeometryDesc {
                shader,
                vertex_buffers: &[VertexBufferBinding {
                    layout: &layouts[0],
                    slice: BufferSlice { buffer: quad, offset: 0 },
                }],
                index_buffer: indices,
            })
            .unwrap();
        let targets = TargetFormats::single(Some(TextureFormat::Rgba8Unorm), None);
        let pipeline = gpu
            .create_pipeline(&PipelineDesc { shader, vertex_buffers: &layouts, state: background_state(), targets })
            .unwrap();
        let pass = PassDesc {
            label: "mixed",
            color: Some(ColorAttachment::stored(color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
            depth_stencil: None,
        };
        let base_draw = Draw {
            pipeline,
            bindings,
            geometry,
            first_index: 0,
            index_count: 6,
            base_vertex: 0,
            first_instance: 0,
            instance_count: 1,
            global_index: 0,
            dynamic: DynamicState {
                depth_range: (0.0, 1.0),
                scissor: Scissor { x: 0, y: 0, width: size.width, height: size.height },
                stencil_reference: 0,
                blend_constant: Rgba::new(0.0, 0.0, 0.0, 1.0),
                line_width: 1.0,
            },
        };
        for (case, &index) in checked.iter().enumerate() {
            gpu.begin_pass(&pass).unwrap();
            gpu.draw(&Draw { global_index: index as u32, ..base_draw }).unwrap();
            gpu.end_pass().unwrap();
            let expected = if case % 2 == 0 { [0, 255, 0, 255] } else { [0, 0, 255, 255] };
            assert_eq!(
                read_texels(&mut gpu, color, TextureRegion::whole(size)).unwrap()[..4],
                expected,
                "mixed storage draw at index {index} ({windows:?})"
            );
        }
    }
}

#[test]
fn custom_layers_get_the_backends_encoder_and_pass() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    custom_layers(
        &mut gpu,
        |lent| assert!(lent.is::<crate::CustomLayerEncoder>()),
        |lent| {
            let lent = lent.downcast_mut::<crate::CustomLayerPass>().expect("a GL pass");
            assert!(lent.framebuffer.is_some());
            // SAFETY: the lent context is current, and the query writes one
            // integer.
            let vertex_array = unsafe { glow::HasContext::get_parameter_i32(lent.gl(), glow::VERTEX_ARRAY_BINDING) };
            assert_eq!(vertex_array, 0, "the host starts with vertex array 0");
        },
    )
    .expect("the frames");
}

#[test]
fn imported_textures_draw_like_the_backends_own() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    imported_textures(&mut gpu, |gpu, texture| {
        gpu.import_again(texture).ok_or_else(|| GpuError::unknown_id("texture"))
    })
    .expect("the frames");
}

// A framebuffer made elsewhere is drawn into as it is, or one attachment of
// it alone, which leaves the other alone, read back, and left alive when its
// textures go; its color with another framebuffer's
// depth makes no framebuffer.
#[test]
fn imported_framebuffers_draw_as_they_are() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    let size = Size { width: 4, height: 4 };
    // SAFETY: the objects are new, of a size GL ES 3.0 takes.
    let (framebuffer, color, depth_stencil) = gpu.with_gl(|gl| unsafe {
        let color = gl.create_texture().unwrap();
        gl.bind_texture(glow::TEXTURE_2D, Some(color));
        gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA8, 4, 4);
        let depth_stencil = gl.create_renderbuffer().unwrap();
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(depth_stencil));
        gl.renderbuffer_storage(glow::RENDERBUFFER, glow::DEPTH24_STENCIL8, 4, 4);
        let framebuffer = gl.create_framebuffer().unwrap();
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(color), 0);
        let depth = glow::DEPTH_STENCIL_ATTACHMENT;
        gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, depth, glow::RENDERBUFFER, Some(depth_stencil));
        assert_eq!(gl.check_framebuffer_status(glow::FRAMEBUFFER), glow::FRAMEBUFFER_COMPLETE);
        (framebuffer, color, depth_stencil)
    });
    let imported = gpu.import_framebuffer(
        Some(framebuffer),
        size,
        Some(TextureFormat::Rgba8Unorm),
        Some(TextureFormat::Depth24PlusStencil8),
    );
    let (color_id, depth_id) = (imported.color.unwrap(), imported.depth_stencil.unwrap());
    let red = Rgba::new(1.0, 0.0, 0.0, 1.0);
    let pass = |color: Option<TextureId>, depth_stencil: Option<TextureId>| PassDesc {
        label: "imported",
        color: color.map(|texture| ColorAttachment::stored(texture, LoadOp::Clear(red))),
        depth_stencil: depth_stencil.map(|texture| DepthStencilAttachment::cleared(texture, StoreOp::Discard)),
    };
    // A green quad into the depth alone, with a pipeline that would write
    // color: the framebuffer's color keeps the clear.
    let green = BackgroundPropsUBO { color: [0.0, 1.0, 0.0, 1.0], opacity: 1.0, ..BackgroundPropsUBO::default() };
    let background = background(&mut gpu, &green, &[SHOWN]);
    let state =
        FixedState { depth: DepthState { compare: CompareFunction::Always, write: true }, ..background_state() };
    let targets = TargetFormats::single(None, Some(TextureFormat::Depth24PlusStencil8));
    let layouts = layouts();
    let depth_only = gpu
        .create_pipeline(&PipelineDesc { shader: background.shader, vertex_buffers: &layouts, state, targets })
        .unwrap();
    gpu.begin_pass(&pass(Some(color_id), Some(depth_id))).unwrap();
    gpu.end_pass().unwrap();
    gpu.begin_pass(&pass(None, Some(depth_id))).unwrap();
    gpu.draw(&background.draw(depth_only, size)).unwrap();
    gpu.end_pass().unwrap();
    // SAFETY: no preconditions.
    let error = gpu.with_gl(|gl| unsafe { gl.get_error() });
    assert_eq!(error, glow::NO_ERROR, "the passes discard the framebuffer's depth and stencil without an error");
    assert_eq!(read_texels(&mut gpu, color_id, TextureRegion::whole(size)).unwrap(), [255, 0, 0, 255].repeat(16));
    let own_depth = gpu
        .create_texture(&TextureDesc {
            label: "depth",
            size,
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsage { render_target: true, ..TextureUsage::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    assert!(
        matches!(gpu.begin_pass(&pass(Some(color_id), Some(own_depth))), Err(ref e) if matches!(e.kind(), mln_gfx::gpu::GpuErrorKind::Invalid(_)))
    );
    gpu.destroy(ResourceId::Texture(color_id)).expect("the destroy");
    gpu.destroy(ResourceId::Texture(depth_id)).expect("the destroy");
    // SAFETY: the objects are the test's, which the backend forgot.
    gpu.with_gl(|gl| unsafe {
        assert!(gl.is_framebuffer(framebuffer), "the framebuffer stays");
        gl.delete_framebuffer(framebuffer);
        gl.delete_renderbuffer(depth_stencil);
        gl.delete_texture(color);
    });
}

// A fence that the backend makes signals once the commands before it are
// done, and a wait for one is the GPU's.
#[test]
fn fences_order_the_share_groups_commands() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    let fence = gpu.fence_sync().unwrap();
    // SAFETY: the fence is alive.
    let status =
        gpu.with_gl(|gl| unsafe { gl.client_wait_sync(fence, glow::SYNC_FLUSH_COMMANDS_BIT, u64::MAX as i32) });
    assert!(matches!(status, glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED));
    gpu.delete_sync(fence);
    let host = gpu.fence_sync().unwrap();
    gpu.wait_sync(host);
    gpu.flush(Wait::UntilDone).unwrap();
}

#[test]
fn reads_mesa_versions_from_gl_version_strings() {
    use crate::gpu::mesa_version;
    assert_eq!(mesa_version("Mesa 22.2.5"), Some((22, 2)));
    assert_eq!(mesa_version("(Core Profile) Mesa 26.1.0-devel (git-1234abcd)"), Some((26, 1)));
    assert_eq!(mesa_version("NVIDIA 580.65.06"), None);
}

/// A program of `source` that reads no buffers, textures or attributes.
const fn program(name: &'static str, source: &'static GlslEsSource) -> Program {
    Program {
        name,
        buffers: &[],
        paint_params: None,
        projection: Projection::None,
        clip_layer_depth: false,
        attributes: &[],
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        defines: &[],
        sources: Sources::NONE.glsl_es(source),
    }
}

const VERTEX: GlslSection = GlslSection::from_es(
    "
void main() {
    gl_Position = vec4(0.0);
}
",
);

/// A program whose fragment shader reads a name that nothing declares.
static UNCOMPILED: Program = program(
    "UncompiledShader",
    &GlslEsSource {
        vertex: &[VERTEX],
        fragment: &[GlslSection::from_es(
            "
void main() {
    fragColor = undeclared;
}
",
        )],
        declarations: &GlslEsDeclarations::DEFAULT,
    },
);

/// A program whose stages compile, and whose fragment shader reads as a
/// `vec3` what its vertex shader writes as a `vec2`.
static UNLINKED: Program = program(
    "UnlinkedShader",
    &GlslEsSource {
        vertex: &[GlslSection::from_es(
            "
out vec2 v_mismatched;

void main() {
    v_mismatched = vec2(0.0);
    gl_Position = vec4(0.0);
}
",
        )],
        fragment: &[GlslSection::from_es(
            "
in vec3 v_mismatched;

void main() {
    fragColor = vec4(v_mismatched, 1.0);
}
",
        )],
        declarations: &GlslEsDeclarations::DEFAULT,
    },
);

/// Why a backend refuses the shader of `program`, which it builds at once
/// or, if `ahead`, started to build ahead where its context builds ahead.
fn refusal(program: &'static Program, ahead: bool) -> Option<String> {
    let mut gpu = gpu()?;
    let key = ShaderKey::new(program);
    if ahead {
        drop(gpu.prepare_shader(&key));
    }
    match gpu.create_shader(&key) {
        Err(error) => match error.kind() {
            mln_gfx::gpu::GpuErrorKind::Invalid(message) => Some(message.to_string()),
            _ => panic!("{error}"),
        },
        Ok(_) => panic!("the backend made the shader of {}", program.name),
    }
}

#[test]
fn a_program_that_does_not_build_is_refused_with_the_log_of_the_step_that_failed() {
    if gpu().is_none() {
        return;
    }
    let starts = |program, ahead, start| refusal(program, ahead).is_some_and(|message| message.starts_with(start));
    assert!(starts(&UNCOMPILED, false, "UncompiledShader doesn't compile: "));
    assert!(starts(&UNCOMPILED, true, "UncompiledShader doesn't compile: "));
    assert!(starts(&UNLINKED, false, "UnlinkedShader doesn't link: "));
    assert!(starts(&UNLINKED, true, "UnlinkedShader doesn't link: "));
}

#[test]
fn dynamic_images_match_the_row_order_of_static_uploads() {
    let Some(mut gpu) = gpu() else { return };
    let size = Size::new(2, 2);
    let bytes = [1, 2, 3, 4, 11, 22, 33, 44, 55, 66, 77, 88, 91, 92, 93, 255];
    let desc = TextureDesc {
        label: "image",
        size,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { sampled: true, copy_src: true, ..Default::default() },
        mipmapped: false,
        sample_count: 1,
    };
    // SAFETY: the current context owns this new RGBA8 texture. Its
    // storage stays intact until the readback completes.
    let texture = gpu.with_gl(|gl| unsafe {
        let name = gl.create_texture().unwrap();
        gl.bind_texture(glow::TEXTURE_2D, Some(name));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA8 as i32,
            2,
            2,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(Some(&bytes)),
        );
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
        name
    });
    // SAFETY: `texture` is a valid RGBA8 texture in the current context and
    // stays intact until the readback finishes.
    let image = unsafe { crate::GlImage::new(texture.0, size) };
    let source = mln_gfx::gpu::GpuImage::new(image);
    let dest = gpu.create_texture(&desc).unwrap();
    let copy = mln_gfx::gpu::TextureCopy { source: TextureRegion::whole(size), x: 0, y: 0 };
    gpu.write_texture_from_gpu(dest, &source, &[copy]).unwrap();
    drop(source);
    // GL readback flips framebuffer rows. Compare in that coordinate
    // system with the ordinary top-down style image upload.
    let reference = gpu.create_texture(&desc).unwrap();
    gpu.write_texture(reference, TextureRegion::whole(size), &bytes).unwrap();
    let expected = read_texels(&mut gpu, reference, TextureRegion::whole(size)).unwrap();
    assert_eq!(expected, [&bytes[8..], &bytes[..8]].concat());
    assert_eq!(read_texels(&mut gpu, dest, TextureRegion::whole(size)).unwrap(), expected);
    // SAFETY: all reads of this texture have finished.
    gpu.with_gl(|gl| unsafe { gl.delete_texture(texture) });
}

#[test]
fn allocated_gl_texture_with_ready_fence_and_owner_release() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let Some((device, mut gpu)) = with_device(|device| GlGpu::new(device).map(|gpu| (device.clone(), gpu))) else {
        return;
    };
    let size = Size::new(2, 2);
    let bytes = [10u8, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255];
    let allocated = device.allocate_texture(size).unwrap();
    let fence = gpu.with_gl(|gl| {
        // SAFETY: the allocated texture belongs to this device's share group.
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(glow::NativeTexture(allocated.texture())));
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                size.width as i32,
                size.height as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(&bytes)),
            );
            gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap()
        }
    });

    let released = Arc::new(AtomicBool::new(false));
    // SAFETY: `fence` is a live `GLsync` in this share group until deleted below.
    let source = unsafe { allocated.as_frame(Some(fence)) }.with_owner(Arc::new(DropFlag(Arc::clone(&released))));

    let desc = TextureDesc {
        label: "dst",
        size,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage { sampled: true, copy_src: true, ..Default::default() },
        mipmapped: false,
        sample_count: 1,
    };
    let dest = gpu.create_texture(&desc).unwrap();
    let copy = mln_gfx::gpu::TextureCopy { source: TextureRegion::whole(size), x: 0, y: 0 };
    gpu.write_texture_from_gpu(dest, &source, &[copy]).unwrap();
    drop(source);
    gpu.flush(Wait::UntilDone).unwrap();
    assert!(released.load(Ordering::Acquire), "owner drops once GPU copy completes");
    // Host retains ownership of `fence` and deletes it after release.
    // SAFETY: `fence` is no longer waited on by the GPU.
    gpu.with_gl(|gl| unsafe { gl.delete_sync(fence) });

    let reference = gpu.create_texture(&desc).unwrap();
    gpu.write_texture(reference, TextureRegion::whole(size), &bytes).unwrap();
    let expected = read_texels(&mut gpu, reference, TextureRegion::whole(size)).unwrap();
    assert_eq!(read_texels(&mut gpu, dest, TextureRegion::whole(size)).unwrap(), expected);
}

#[test]
fn owned_gl_image_deletes_its_texture_after_its_final_reference_drops() {
    let Some((device, mut gpu)) = with_device(|device| GlGpu::new(device).map(|gpu| (device.clone(), gpu))) else {
        return;
    };
    let size = Size::new(2, 2);
    // SAFETY: the context is current and owns this fresh RGBA8 texture.
    let texture = gpu.with_gl(|gl| unsafe {
        let name = gl.create_texture().unwrap();
        gl.bind_texture(glow::TEXTURE_2D, Some(name));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA8 as i32,
            2,
            2,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(None),
        );
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
        name
    });
    // SAFETY: `texture` is a fresh RGBA8 texture in `device`'s share group.
    let source = mln_gfx::gpu::GpuImage::new(unsafe { crate::GlImage::owned(&device, texture.0, size) });
    gpu.end_frame();
    // SAFETY: `is_texture` accepts any texture name on a current context.
    assert!(gpu.with_gl(|gl| unsafe { gl.is_texture(texture) }));
    drop(source);
    gpu.end_frame();
    // SAFETY: `is_texture` accepts any texture name on a current context.
    assert!(!gpu.with_gl(|gl| unsafe { gl.is_texture(texture) }));
}

#[test]
fn buffers_draw_after_partial_writes_and_before_any_write() {
    let Some(mut gpu) = gpu() else {
        return;
    };
    let size = Size { width: 4, height: 4 };
    let color = gpu
        .create_texture(&TextureDesc {
            label: "color",
            size,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage { render_target: true, copy_src: true, ..TextureUsage::default() },
            mipmapped: false,
            sample_count: 1,
        })
        .unwrap();
    let shader = gpu.create_shader(&ShaderKey::new(&BACKGROUND)).unwrap();
    let targets = TargetFormats::single(Some(TextureFormat::Rgba8Unorm), None);
    let layouts = layouts();
    let pipeline = gpu
        .create_pipeline(&PipelineDesc { shader, vertex_buffers: &layouts, state: background_state(), targets })
        .unwrap();

    // Partial first write on vertex and uniform buffers, full first write on index buffer.
    let vertices: [[i16; 2]; 4] = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
    let vertex_bytes: &[u8] = bytemuck::cast_slice(&vertices);
    let quad = gpu
        .create_buffer(&BufferDesc { label: "partial-vb", usage: BufferUsage::Vertex, size: vertex_bytes.len() as u64 })
        .unwrap();
    gpu.write_buffer(quad, 0, &vertex_bytes[..8]).unwrap();
    gpu.write_buffer(quad, 8, &vertex_bytes[8..]).unwrap();

    let indices = buffer(&mut gpu, BufferUsage::Index, bytemuck::cast_slice(&[0u16, 1, 2, 1, 2, 3]));
    let projection = bytemuck::bytes_of(&SHOWN);
    let projection_buffer = buffer(&mut gpu, BufferUsage::Storage, projection);

    // Paint buffer left unwritten until draw (lazy allocation path).
    let paint_size = size_of::<GlobalPaintParamsUBO>() as u64;
    let paint_buffer = gpu
        .create_buffer(&BufferDesc { label: "unwritten-ubo", usage: BufferUsage::Uniform, size: paint_size })
        .unwrap();
    let green = BackgroundPropsUBO { color: [0.0, 1.0, 0.0, 1.0], opacity: 1.0, ..BackgroundPropsUBO::default() };
    let props_bytes = bytemuck::bytes_of(&green);
    let props_buffer = gpu
        .create_buffer(&BufferDesc {
            label: "partial-ubo",
            usage: BufferUsage::Uniform,
            size: props_bytes.len() as u64,
        })
        .unwrap();
    gpu.write_buffer(props_buffer, 0, &props_bytes[..16]).unwrap();
    gpu.write_buffer(props_buffer, 16, &props_bytes[16..]).unwrap();

    let bindings = gpu
        .create_bindings(&BindingsDesc {
            label: "partial",
            shader,
            entries: &[
                BindGroupEntry::Buffer {
                    id: PAINT_PARAMS_ID.into(),
                    buffer: paint_buffer,
                    offset: 0,
                    size: paint_size,
                },
                whole(PROJECTION_ID.into(), projection_buffer, projection),
                whole(const { BACKGROUND.buffer_id("props") }, props_buffer, props_bytes),
            ],
        })
        .unwrap();
    let geometry = gpu
        .create_geometry(&GeometryDesc {
            shader,
            vertex_buffers: &[VertexBufferBinding {
                layout: &layouts[0],
                slice: BufferSlice { buffer: quad, offset: 0 },
            }],
            index_buffer: indices,
        })
        .unwrap();

    // Also create a geometry with unwritten vertex & index buffers and draw 0 instances to exercise lazy allocation.
    let unwritten_vb = gpu
        .create_buffer(&BufferDesc {
            label: "unwritten-vb",
            usage: BufferUsage::Vertex,
            size: vertex_bytes.len() as u64,
        })
        .unwrap();
    let unwritten_ib =
        gpu.create_buffer(&BufferDesc { label: "unwritten-ib", usage: BufferUsage::Index, size: 12 }).unwrap();
    let unwritten_geo = gpu
        .create_geometry(&GeometryDesc {
            shader,
            vertex_buffers: &[VertexBufferBinding {
                layout: &layouts[0],
                slice: BufferSlice { buffer: unwritten_vb, offset: 0 },
            }],
            index_buffer: unwritten_ib,
        })
        .unwrap();

    let pass = PassDesc {
        label: "frame",
        color: Some(ColorAttachment::stored(color, LoadOp::Clear(Rgba::new(0.0, 0.0, 0.0, 1.0)))),
        depth_stencil: None,
    };
    let dynamic = DynamicState {
        depth_range: (0.0, 1.0),
        scissor: Scissor { x: 0, y: 0, width: size.width, height: size.height },
        stencil_reference: 0,
        blend_constant: Rgba::new(0.0, 0.0, 0.0, 1.0),
        line_width: 1.0,
    };
    gpu.begin_pass(&pass).unwrap();
    gpu.draw(&Draw {
        pipeline,
        bindings,
        geometry: unwritten_geo,
        first_index: 0,
        index_count: 6,
        base_vertex: 0,
        first_instance: 0,
        instance_count: 0,
        global_index: 0,
        dynamic,
    })
    .unwrap();
    gpu.draw(&Draw {
        pipeline,
        bindings,
        geometry,
        first_index: 0,
        index_count: 6,
        base_vertex: 0,
        first_instance: 0,
        instance_count: 1,
        global_index: 0,
        dynamic,
    })
    .unwrap();
    gpu.end_pass().unwrap();

    let pixels = read_texels(&mut gpu, color, TextureRegion::whole(size)).unwrap();
    assert_eq!(&pixels[..4], &[0, 255, 0, 255]);
    // SAFETY: `get_error` has no preconditions on a current context.
    assert_eq!(gpu.with_gl(|gl| unsafe { gl.get_error() }), glow::NO_ERROR);
}
