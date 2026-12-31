//! Portable animated [`SpritePlugin`] for the Forecast showcase.
//!
//! Renders each requested WMO weather condition icon and the seamlessly
//! tileable ocean wave pattern on demand via [`PreparedSprite::Render`] across
//! every backend (Metal, Vulkan, D3D12, OpenGL/WebGL2, wgpu, and browser
//! WebGPU).

#[cfg(feature = "glsl-es")]
use mln_plugin::GlslEsSource;
#[cfg(windows)]
use mln_plugin::HlslSource;
#[cfg(target_vendor = "apple")]
use mln_plugin::MslSource;
#[cfg(feature = "wgsl")]
use mln_plugin::WgslSource;
use mln_plugin::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMember, BlockMemberType, BufferDesc, BufferKind, ColorMode,
    CullFaceMode, DrawMode, DrawRange, Error, Mesh, MeshDesc, PreparedSprite, Program, ProgramDesc, ProjectionUniforms,
    ProjectionVariant, Result, ShaderStages, SpriteInstance, SpritePlugin, SpriteRenderCx, SpriteRequest,
    StyleImageInfo, Variants, VertexAttribute, VertexBinding,
};

pub(crate) const SPRITE_TYPE: &str = "forecast";
const LOGICAL_SIDE: u32 = 64;
/// Wrap clock nanoseconds once per hour so `f32` keeps sub-millisecond phase
/// precision while all sprites stay synchronized to the map clock.
const CLOCK_PERIOD_NS: i64 = 3_600_000_000_000;

const F_SUN: u32 = 1 << 0;
const F_MOON: u32 = 1 << 1;
const F_BACK: u32 = 1 << 2;
const F_BACK_CLOUD: u32 = 1 << 3;
const F_CLOUD: u32 = 1 << 4;
const F_DARK: u32 = 1 << 5;
const F_RAIN: u32 = 1 << 6;
const F_DRIZZLE: u32 = 1 << 7;
const F_SNOW: u32 = 1 << 8;
const F_HAIL: u32 = 1 << 9;
const F_BOLT: u32 = 1 << 10;
const F_FOG: u32 = 1 << 11;
const F_OCEAN: u32 = 1 << 12;

fn sprite_flags(name: &str) -> Option<u32> {
    Some(match name {
        "clear-day" => F_SUN,
        "clear-night" => F_MOON,
        "mostly-clear-day" => F_SUN | F_BACK | F_CLOUD,
        "mostly-clear-night" => F_MOON | F_BACK | F_CLOUD,
        "partly-cloudy-day" => F_SUN | F_BACK | F_BACK_CLOUD | F_CLOUD,
        "partly-cloudy-night" => F_MOON | F_BACK | F_BACK_CLOUD | F_CLOUD,
        "overcast" => F_BACK_CLOUD | F_CLOUD,
        "fog" => F_CLOUD | F_FOG,
        "drizzle" => F_CLOUD | F_DRIZZLE,
        "rain" => F_CLOUD | F_RAIN,
        "sleet" => F_CLOUD | F_RAIN | F_SNOW,
        "snow" => F_CLOUD | F_SNOW,
        "partly-cloudy-day-rain" => F_SUN | F_BACK | F_CLOUD | F_RAIN,
        "partly-cloudy-night-rain" => F_MOON | F_BACK | F_CLOUD | F_RAIN,
        "partly-cloudy-day-snow" => F_SUN | F_BACK | F_CLOUD | F_SNOW,
        "partly-cloudy-night-snow" => F_MOON | F_BACK | F_CLOUD | F_SNOW,
        "thunderstorms-rain" => F_DARK | F_RAIN | F_BOLT,
        "thunderstorms-hail" => F_DARK | F_HAIL | F_BOLT,
        "water-pattern" => F_OCEAN,
        _ => return None,
    })
}

pub(crate) fn create_program(create: impl FnOnce(&ProgramDesc<'_>) -> Result<Program>) -> Result<Program> {
    let members = [
        BlockMember::new("time", BlockMemberType::Float, 0),
        BlockMember::new("flags", BlockMemberType::Uint, 4),
        BlockMember::new("pad0", BlockMemberType::Float, 8),
        BlockMember::new("pad1", BlockMemberType::Float, 12),
    ];
    let buffers = [BufferDesc {
        name: "props",
        kind: BufferKind::DrawUniform,
        slot: 0,
        stages: ShaderStages::Fragment,
        variants: Variants::All,
        block: Some(BlockDesc { name: "ForecastSpriteUBO", byte_size: 16, members: &members }),
        storage_stride: 0,
    }];
    let attributes = [AttributeDesc::new("corner", AttributeFormat::Short2)];

    create(&ProgramDesc {
        name: "ForecastSpriteShader",
        buffers: &buffers,
        paint_params: None,
        projection: ProjectionUniforms::None,
        clip_layer_depth: false,
        attributes: &attributes,
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        #[cfg(feature = "wgsl")]
        wgsl: Some(WgslSource {
            vertex: include_str!("sprite.vert.wgsl"),
            fragment: include_str!("sprite.frag.wgsl"),
            prelude: "",
        }),
        #[cfg(not(feature = "wgsl"))]
        wgsl: None,
        #[cfg(target_vendor = "apple")]
        msl: Some(MslSource {
            vertex_main_function: "vertexMain",
            fragment_main_function: "fragmentMain",
            source: include_str!("sprite.metal"),
            fast_math: true,
        }),
        #[cfg(not(target_vendor = "apple"))]
        msl: None,
        #[cfg(windows)]
        hlsl: Some(HlslSource {
            shared: include_str!("sprite.shared.hlsl"),
            vertex: include_str!("sprite.vert.hlsl"),
            fragment: include_str!("sprite.frag.hlsl"),
        }),
        #[cfg(not(windows))]
        hlsl: None,
        spirv: mln_plugin::include_spirv!("shader.br"),
        #[cfg(feature = "glsl-es")]
        glsl_es: Some(GlslEsSource {
            vertex: include_str!("sprite.vert.glsl"),
            fragment: include_str!("sprite.frag.glsl"),
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &[],
        }),
        #[cfg(not(feature = "glsl-es"))]
        glsl_es: None,
    })
}

/// Animated weather icon and ocean wave pattern sprite provider.
pub(crate) struct ForecastSprites;

impl SpritePlugin for ForecastSprites {
    fn name(&self) -> &'static str {
        SPRITE_TYPE
    }

    fn prepare(&self, request: SpriteRequest<'_>) -> Result<PreparedSprite> {
        let flags = sprite_flags(request.name)
            .ok_or_else(|| Error::invalid_argument(format!("unknown forecast sprite '{}'", request.name)))?;
        let ratio = request.density.ceil().clamp(1.0, 4.0) as u32;
        let side = LOGICAL_SIDE * ratio;
        let info = StyleImageInfo { width: side, height: side, pixel_ratio: ratio as f32, sdf: false };
        Ok(PreparedSprite::Render { info, recipe: flags.to_le_bytes().to_vec() })
    }

    fn create_instance(&self, _info: StyleImageInfo, recipe: &[u8]) -> Result<Box<dyn SpriteInstance>> {
        let bytes: [u8; 4] =
            recipe.try_into().map_err(|_| Error::invalid_argument("invalid forecast sprite recipe"))?;
        Ok(Box::new(WeatherSprite { flags: u32::from_le_bytes(bytes), mesh: None }))
    }
}

struct WeatherSprite {
    flags: u32,
    mesh: Option<Mesh>,
}

impl SpriteInstance for WeatherSprite {
    fn render(&mut self, cx: &mut SpriteRenderCx<'_>) -> Result<()> {
        let time = (cx.time_point_ns().unwrap_or(0).rem_euclid(CLOCK_PERIOD_NS) as f64 * 1e-9) as f32;
        let mesh = if let Some(mesh) = &self.mesh {
            mesh
        } else {
            let res = cx.resources();
            let program = create_program(|desc| res.create_program(desc))?;
            let corners: [i16; 8] = [-1, -1, 1, -1, -1, 1, 1, 1];
            let mut vertex_bytes = [0u8; 16];
            for (i, c) in corners.iter().enumerate() {
                vertex_bytes[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
            }
            let vb = res.create_vertices(&vertex_bytes, 4, 4)?;
            let indexes = res.quad_indexes()?;
            let attributes = [VertexAttribute::new("corner", AttributeFormat::Short2, 0)];
            let mesh = res.create_mesh(&MeshDesc {
                program: &program,
                projection_variant: ProjectionVariant::Mercator,
                extra_defines: &[],
                paint_attributes: None,
                color_mode: ColorMode::AlphaBlended,
                cull_face_mode: CullFaceMode::DISABLED,
                draw_mode: DrawMode::Triangles,
                vertex_bindings: &[VertexBinding { buffer: &vb, stride: 4, first_vertex: 0, attributes: &attributes }],
                vertex_count: 4,
                instance_bindings: &[],
                indexes: &indexes,
                ranges: &[DrawRange::indexes(6)],
                textures: &[],
            })?;
            self.mesh.insert(mesh)
        };
        let mut props = [0u8; 16];
        props[0..4].copy_from_slice(&time.to_le_bytes());
        props[4..8].copy_from_slice(&self.flags.to_le_bytes());
        cx.draw(mesh, &[&props])?;
        cx.request_repaint();
        Ok(())
    }
}
