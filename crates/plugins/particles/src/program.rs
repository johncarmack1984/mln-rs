//! Shader program descriptor and std140 uniform block layout for
//! `org.maplibre.mlnrs.plugin.particle-overlay`.

use core::mem::offset_of;

use bytemuck::{Pod, Zeroable};
#[cfg(feature = "glsl-es")]
use mln_plugin::GlslEsSource;
#[cfg(target_vendor = "apple")]
use mln_plugin::MslSource;
#[cfg(feature = "wgsl")]
use mln_plugin::WgslSource;
#[cfg(feature = "glsl-es")]
use mln_plugin::shaders::GROUND_VISIBILITY_GLSL;
#[cfg(target_vendor = "apple")]
use mln_plugin::shaders::GROUND_VISIBILITY_MSL;
#[cfg(feature = "wgsl")]
use mln_plugin::shaders::GROUND_VISIBILITY_WGSL;
use mln_plugin::{
    AttributeDesc, AttributeFormat, BlockDesc, BlockMember, BlockMemberType, BufferDesc, BufferKind, Host, Program,
    ProgramDesc, ProjectionUniforms, Result, ShaderStages, TextureDesc, TextureRead, Variants,
};

use crate::camera::{CameraBasis, VolumeLattice};
#[cfg(feature = "glsl-es")]
use crate::glsl;
#[cfg(target_vendor = "apple")]
use crate::msl;
use crate::schema::OverlayProps;
use crate::sprite::SpriteBinding;
use crate::travel::Totals;
#[cfg(feature = "wgsl")]
use crate::wgsl;

/// Single std140 uniform block for `org.maplibre.mlnrs.plugin.particle-overlay`
/// (16 `vec4` lanes = 256 bytes, strictly 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct ParticleOverlayUbo {
    /// Camera-relative clip-space origin and ENU basis columns `(C, X, Y, Z)`.
    pub(crate) frame_c: [f32; 4],
    pub(crate) frame_x: [f32; 4],
    pub(crate) frame_y: [f32; 4],
    pub(crate) frame_z: [f32; 4],
    /// `(pixels_to_gl_units.x, pixels_to_gl_units.y, camera_to_center_distance, pixel_ratio)`.
    pub(crate) screen: [f32; 4],
    /// `(forward_enu.x, forward_enu.y, forward_enu.z, box_px)`.
    pub(crate) volume_eye: [f32; 4],
    /// Pool 0: `(phase_east, phase_north, phase_up, scale0)`.
    pub(crate) pool0: [f32; 4],
    /// Pool 1: `(phase_east, phase_north, phase_up, scale1)`.
    pub(crate) pool1: [f32; 4],
    /// `(weight0, weight1, target_count, ground_clip_z)`.
    /// `ground_clip_z < 0` disables sea-level clipping when 3D terrain `ground_depth` is active.
    pub(crate) volume_ctrl: [f32; 4],
    /// Premultiplied `particle-color` scaled by `particle-opacity`.
    pub(crate) color: [f32; 4],
    /// `(axis_east, axis_north, axis_up, scatter)` velocities in px/s, for
    /// streak tails ([`Totals::rates`]).
    pub(crate) motion: [f32; 4],
    /// `(turbulence_px, spin_turns, stretch_s, wander_s)`, the spin and
    /// turbulence clock wrapped as [`Totals`] describes.
    pub(crate) dynamics: [f32; 4],
    /// `(size_px, blur, seed, m_per_px)`.
    pub(crate) look: [f32; 4],
    /// `(sprite_mode, sprite_aspect, spin_settle, 0)`.
    pub(crate) sprite: [f32; 4],
    /// Globe tile anchor: `(eye_tile_x, eye_tile_y, eye_alt_m, tu_per_px)`.
    pub(crate) anchor_geo: [f32; 4],
    /// `(axis_east, axis_north, axis_up, scatter)` distances travelled, in
    /// lattice boxes ([`Totals`]).
    pub(crate) travel: [f32; 4],
}

impl ParticleOverlayUbo {
    /// Packs camera state, volume lattice, and evaluated properties into the
    /// uniform block.
    #[must_use]
    pub(crate) fn build(
        basis: &CameraBasis,
        lattice: &VolumeLattice,
        screen: [f32; 4],
        target_count: f32,
        props: &OverlayProps,
        totals: &Totals,
        sprite: &SpriteBinding,
    ) -> Self {
        let premul = props.color.to_premultiplied();
        let op = props.opacity;
        Self {
            frame_c: basis.c,
            frame_x: basis.x,
            frame_y: basis.y,
            frame_z: basis.z,
            screen,
            volume_eye: lattice.eye,
            pool0: lattice.pool0,
            pool1: lattice.pool1,
            volume_ctrl: [lattice.weights[0], lattice.weights[1], target_count, basis.ground_clip_z],
            color: [premul[0] * op, premul[1] * op, premul[2] * op, premul[3] * op],
            motion: [
                totals.rates.axis_px_s[0] as f32,
                totals.rates.axis_px_s[1] as f32,
                totals.rates.axis_px_s[2] as f32,
                totals.rates.scatter_px_s as f32,
            ],
            dynamics: [props.turbulence, totals.spin_turns as f32, props.stretch, totals.wander_s as f32],
            look: [props.size, props.blur, props.seed, basis.m_per_px],
            sprite: [f32::from(sprite.mode as u8), sprite.aspect, totals.spin_settle as f32, 0.0],
            anchor_geo: basis.anchor_geo,
            travel: [
                totals.axis_box[0] as f32,
                totals.axis_box[1] as f32,
                totals.axis_box[2] as f32,
                totals.scatter_box as f32,
            ],
        }
    }
}

/// Registers the multi-backend shader program for
/// `org.maplibre.mlnrs.plugin.particle-overlay`.
pub(crate) fn create_program(host: &Host<'_>) -> Result<Program> {
    let members = [
        BlockMember::new("frame_c", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, frame_c) as u32),
        BlockMember::new("frame_x", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, frame_x) as u32),
        BlockMember::new("frame_y", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, frame_y) as u32),
        BlockMember::new("frame_z", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, frame_z) as u32),
        BlockMember::new("screen", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, screen) as u32),
        BlockMember::new("volume_eye", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, volume_eye) as u32),
        BlockMember::new("pool0", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, pool0) as u32),
        BlockMember::new("pool1", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, pool1) as u32),
        BlockMember::new("volume_ctrl", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, volume_ctrl) as u32),
        BlockMember::new("color", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, color) as u32),
        BlockMember::new("motion", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, motion) as u32),
        BlockMember::new("dynamics", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, dynamics) as u32),
        BlockMember::new("look", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, look) as u32),
        BlockMember::new("sprite", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, sprite) as u32),
        BlockMember::new("anchor_geo", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, anchor_geo) as u32),
        BlockMember::new("travel", BlockMemberType::Vec4, offset_of!(ParticleOverlayUbo, travel) as u32),
    ];
    let buffers = [BufferDesc {
        name: "props",
        kind: BufferKind::Uniform,
        slot: 0,
        stages: ShaderStages::Both,
        variants: Variants::All,
        block: Some(BlockDesc {
            name: "ParticleOverlayUBO",
            byte_size: size_of::<ParticleOverlayUbo>() as u32,
            members: &members,
        }),
        storage_stride: 0,
    }];
    let attributes = [AttributeDesc::new("corner", AttributeFormat::Short2)];
    let instance_attributes = [AttributeDesc::new("slot", AttributeFormat::Float)];
    let textures = [
        TextureDesc {
            name: "sprite_tex",
            read: TextureRead::Filtered,
            stages: ShaderStages::Fragment,
            variants: Variants::All,
        },
        TextureDesc {
            name: "ground_depth",
            read: TextureRead::Texels,
            stages: ShaderStages::Fragment,
            variants: Variants::Standing,
        },
    ];
    #[cfg(feature = "glsl-es")]
    let highp_samplers = ["ground_depth"];

    #[cfg(feature = "wgsl")]
    let wgsl_frag = format!("{GROUND_VISIBILITY_WGSL}{}", wgsl::FRAGMENT);
    #[cfg(target_vendor = "apple")]
    let msl_src = format!("{GROUND_VISIBILITY_MSL}{}{}", msl::VERTEX, msl::FRAGMENT);
    #[cfg(windows)]
    let hlsl_fragment = format!("{}{}", mln_plugin::shaders::GROUND_VISIBILITY_HLSL, crate::hlsl::PARTICLES.fragment);
    #[cfg(feature = "glsl-es")]
    let glsl_frag = format!("{GROUND_VISIBILITY_GLSL}{}", glsl::FRAGMENT);

    host.create_program(&ProgramDesc {
        name: "ParticleOverlayShader",
        buffers: &buffers,
        paint_params: Some(ShaderStages::Fragment),
        projection: ProjectionUniforms::PerDraw,
        clip_layer_depth: false,
        attributes: &attributes,
        instance_attributes: &instance_attributes,
        textures: &textures,
        properties: &[],
        #[cfg(feature = "wgsl")]
        wgsl: Some(WgslSource { vertex: wgsl::VERTEX, fragment: &wgsl_frag, prelude: "" }),
        #[cfg(not(feature = "wgsl"))]
        wgsl: None,
        #[cfg(target_vendor = "apple")]
        msl: Some(MslSource {
            vertex_main_function: "vertexMain",
            fragment_main_function: "fragmentMain",
            source: &msl_src,
            fast_math: true,
        }),
        #[cfg(not(target_vendor = "apple"))]
        msl: None,
        #[cfg(windows)]
        hlsl: Some(mln_plugin::HlslSource { fragment: &hlsl_fragment, ..crate::hlsl::PARTICLES }),
        #[cfg(not(windows))]
        hlsl: None,
        spirv: mln_plugin::include_spirv!("shader.br"),
        #[cfg(feature = "glsl-es")]
        glsl_es: Some(GlslEsSource {
            vertex: glsl::VERTEX,
            fragment: &glsl_frag,
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &highp_samplers,
        }),
        #[cfg(not(feature = "glsl-es"))]
        glsl_es: None,
    })
}
