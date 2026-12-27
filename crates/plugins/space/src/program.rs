use core::mem::offset_of;

use bytemuck::{Pod, Zeroable};
#[cfg(feature = "glsl-es")]
use mln_plugin::GlslEsSource;
#[cfg(target_vendor = "apple")]
use mln_plugin::MslSource;
#[cfg(feature = "wgsl")]
use mln_plugin::WgslSource;
use mln_plugin::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMember, BlockMemberType, BufferDesc, BufferKind, ColorMode,
    CullFaceMode, DepthMode, DrawMode, DrawOptions, DrawRange, Draws, Error, Host, Mesh, MeshDesc, PrepareCx, Program,
    ProgramDesc, ProjectionUniforms, ProjectionVariant, Result, ShaderStages, TextureDesc, TextureRead, Variants,
    VertexAttribute, VertexBinding,
};

use crate::shaders;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Stars {
    pub projection: [f32; 16],
    pub color: [f32; 4],
    /// Pole direction and inverse angular width (zero for uniform).
    pub band: [f32; 4],
    /// Diameter in clip units, blur, size variation.
    pub shape: [f32; 4],
    /// Target population, seed, brightness variation, twinkle amplitude.
    pub population: [f32; 4],
    /// Twinkle phase, sprite mode, aspect ratio and density map flag.
    pub appearance: [f32; 4],
}

pub(crate) fn starfield(host: &Host<'_>) -> Result<Program> {
    let members = [
        BlockMember::new("projection", BlockMemberType::Mat4, offset_of!(Stars, projection) as u32),
        BlockMember::new("color", BlockMemberType::Vec4, offset_of!(Stars, color) as u32),
        BlockMember::new("band", BlockMemberType::Vec4, offset_of!(Stars, band) as u32),
        BlockMember::new("shape", BlockMemberType::Vec4, offset_of!(Stars, shape) as u32),
        BlockMember::new("population", BlockMemberType::Vec4, offset_of!(Stars, population) as u32),
        BlockMember::new("appearance", BlockMemberType::Vec4, offset_of!(Stars, appearance) as u32),
    ];
    let block = BlockDesc { name: "StarfieldUBO", byte_size: size_of::<Stars>() as u32, members: &members };
    create(
        host,
        "StarfieldShader",
        block,
        &[AttributeDesc::new("slot", AttributeFormat::Float)],
        &[
            TextureDesc {
                name: "sprite_tex",
                read: TextureRead::Filtered,
                stages: ShaderStages::Fragment,
                variants: Variants::All,
            },
            TextureDesc {
                name: "density_tex",
                read: TextureRead::Filtered,
                stages: ShaderStages::Vertex,
                variants: Variants::All,
            },
        ],
        &shaders::STARS,
        mln_plugin::include_spirv!("starfield.br"),
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Backdrop {
    pub rays: [f32; 16],
    pub color: [f32; 4],
    pub end_color: [f32; 4],
    /// Screen-space axis, gradient kind and first stop.
    pub axis: [f32; 4],
    /// Inverse stop interval and panorama opacity.
    pub params: [f32; 4],
}

pub(crate) fn backdrop(host: &Host<'_>) -> Result<Program> {
    let block = BlockDesc {
        name: "BackdropUBO",
        byte_size: size_of::<Backdrop>() as u32,
        members: &[
            BlockMember::new("rays", BlockMemberType::Mat4, offset_of!(Backdrop, rays) as u32),
            BlockMember::new("color", BlockMemberType::Vec4, offset_of!(Backdrop, color) as u32),
            BlockMember::new("end_color", BlockMemberType::Vec4, offset_of!(Backdrop, end_color) as u32),
            BlockMember::new("axis", BlockMemberType::Vec4, offset_of!(Backdrop, axis) as u32),
            BlockMember::new("params", BlockMemberType::Vec4, offset_of!(Backdrop, params) as u32),
        ],
    };
    let texture = TextureDesc {
        name: "sky_tex",
        read: TextureRead::Filtered,
        stages: ShaderStages::Fragment,
        variants: Variants::All,
    };
    create(
        host,
        "BackdropShader",
        block,
        &[],
        &[texture],
        &shaders::BACKDROP,
        mln_plugin::include_spirv!("backdrop.br"),
    )
}

fn create(
    host: &Host<'_>,
    name: &str,
    block: BlockDesc<'_>,
    instances: &[AttributeDesc<'_>],
    textures: &[TextureDesc<'_>],
    sources: &shaders::Sources,
    spirv: Option<&[u8]>,
) -> Result<Program> {
    let _ = sources;
    host.create_program(&ProgramDesc {
        name,
        buffers: &[BufferDesc {
            name: "props",
            kind: BufferKind::Uniform,
            slot: 0,
            stages: ShaderStages::Both,
            variants: Variants::All,
            block: Some(block),
            storage_stride: 0,
        }],
        paint_params: None,
        projection: ProjectionUniforms::None,
        clip_layer_depth: false,
        attributes: &[AttributeDesc::new("corner", AttributeFormat::Short2)],
        instance_attributes: instances,
        textures,
        properties: &[],
        #[cfg(feature = "wgsl")]
        wgsl: Some(WgslSource { vertex: sources.wgsl_vertex, fragment: sources.wgsl_fragment, prelude: "" }),
        #[cfg(not(feature = "wgsl"))]
        wgsl: None,
        #[cfg(target_vendor = "apple")]
        msl: Some(MslSource {
            vertex_main_function: "vertexMain",
            fragment_main_function: "fragmentMain",
            source: sources.msl,
            fast_math: true,
        }),
        #[cfg(not(target_vendor = "apple"))]
        msl: None,
        #[cfg(windows)]
        hlsl: Some(sources.hlsl),
        #[cfg(not(windows))]
        hlsl: None,
        spirv,
        #[cfg(feature = "glsl-es")]
        glsl_es: Some(GlslEsSource {
            vertex: sources.glsl_vertex,
            fragment: sources.glsl_fragment,
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &[],
        }),
        #[cfg(not(feature = "glsl-es"))]
        glsl_es: None,
    })
}

/// Reuse one mesh across frames, including density changes within its capacity.
#[derive(Default)]
pub(crate) struct Quad(Option<(ProjectionVariant, Option<u32>, Mesh)>);

impl Quad {
    pub(crate) fn mesh(&mut self, cx: &mut PrepareCx<'_, ()>, program: &Program, count: Option<u32>) -> Result<&Mesh> {
        let variant = cx.projection_variant();
        if !matches!(self.0, Some((v, n, _)) if v == variant && n == count) {
            let mut res = cx.resources();
            let corners: [[i16; 2]; 4] = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
            let vertices = res.create_vertices(bytemuck::cast_slice(&corners), 4, 4)?;
            let indexes = res.quad_indexes()?;
            let slots;
            let binding;
            let attributes = [VertexAttribute::new("slot", AttributeFormat::Float, 0)];
            let instances = if let Some(n) = count {
                let ranks: Vec<_> = (0..n).map(|i| i as f32).collect();
                slots = res.create_vertices(bytemuck::cast_slice(&ranks), ranks.len(), 4)?;
                binding = [VertexBinding { buffer: &slots, stride: 4, first_vertex: 0, attributes: &attributes }];
                &binding[..]
            } else {
                &[]
            };
            let mesh = res.create_mesh(&MeshDesc {
                program,
                projection_variant: variant,
                extra_defines: &[],
                paint_attributes: None,
                color_mode: ColorMode::DestinationOver,
                cull_face_mode: CullFaceMode::DISABLED,
                draw_mode: DrawMode::Triangles,
                vertex_bindings: &[VertexBinding {
                    buffer: &vertices,
                    stride: 4,
                    first_vertex: 0,
                    attributes: &[VertexAttribute::new("corner", AttributeFormat::Short2, 0)],
                }],
                vertex_count: 4,
                instance_bindings: instances,
                indexes: &indexes,
                ranges: &[DrawRange { instance_count: count.unwrap_or(1), ..DrawRange::indexes(6) }],
                textures: &[],
            })?;
            self.0 = Some((variant, count, mesh));
        }
        self.0.as_ref().map(|(_, _, m)| m).ok_or_else(|| Error::invalid_state("missing space mesh"))
    }
}

pub(crate) fn draw(draws: &mut Draws<'_>, program: &Program, mesh: &Mesh, props: &[u8]) -> Result<()> {
    let mut main = draws.main();
    main.set_block(program, "props", props)?;
    main.push(mesh, DrawOptions { depth: DepthMode::Off, ..DrawOptions::default() }, &[])
}
