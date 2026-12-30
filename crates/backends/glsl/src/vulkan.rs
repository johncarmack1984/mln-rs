//! Vulkan shader composition and variant enumeration.

use mln_gfx::gpu::ShaderKey;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::program::{BufferKind, Define, Program, PropertySet, Stage};
use mln_gfx::shaders::source::GlslSource;
use mln_gfx::shaders::spirv;
use sha2::{Digest, Sha256};

/// Adreno 6xx drivers can lose the device on implicit-LOD sampling. An
/// explicit bias of zero picks the same level. Only fragments support it.
pub fn compose(source: &GlslSource, program: &Program, stage: Stage, defines: &str) -> Result<String, String> {
    match stage {
        Stage::Vertex => crate::compose(source, program, stage, defines),
        Stage::Fragment => crate::compose(
            source,
            program,
            stage,
            &format!("#define texture(sampler, uv) texture(sampler, uv, 0.0)\n{defines}"),
        ),
    }
}

/// Identifies the composed stages, variant defines and paint bit order for
/// freshness checks that run without the Vulkan SDK.
pub fn fingerprint(program: &Program) -> Result<[u8; 32], String> {
    let source = program.sources.glsl.ok_or("missing GLSL")?;
    let mut digest = Sha256::new();
    for stage in [Stage::Vertex, Stage::Fragment] {
        digest.update(compose(source, program, stage, "")?.replace("\r\n", "\n"));
        digest.update([0]);
    }
    digest.update([u8::from(program.clip_layer_depth)]);
    for name in program.variant_defines() {
        digest.update(name);
        digest.update([0]);
    }
    digest.update([0]);
    for property in program.properties {
        digest.update(property.name);
        digest.update([0]);
    }
    if spirv::has_uniform_variant(program) {
        digest.update(b"uniform variant");
    }
    Ok(digest.finalize().into())
}

/// The keys that need distinct pairs of stages in the program's pack.
pub fn variants(program: &'static Program, projections: &[ProjectionVariant]) -> Result<Vec<ShaderKey>, String> {
    let switches = program.variant_defines();
    if switches.len() > Define::CAPACITY {
        return Err("too many variant defines".into());
    }
    let depth_only = switches.iter().position(|&name| name == "DEPTH_ONLY").map(|i| 1usize << i);
    let wall_occlusion = switches.iter().position(|&name| name == "WALL_OCCLUSION").map(|i| 1usize << i);
    let color_only: usize = switches
        .iter()
        .enumerate()
        .filter(|&(_, &name)| matches!(name, "SHADOWS" | "ELEVATION_COLOR"))
        .fold(0, |mask, (i, _)| mask | (1 << i));
    let pulls_vertices = program.buffers.iter().any(|b| matches!(b.kind, BufferKind::Vertices(_)));
    let mut keys = Vec::new();
    for bits in 0..1 << switches.len() {
        let is_depth_only = depth_only.is_some_and(|bit| bits & bit != 0);
        // Depth-only variants never sample shadow maps or elevation colors.
        if is_depth_only && bits & color_only != 0 {
            continue;
        }
        let has_wall_occlusion = wall_occlusion.is_some_and(|bit| bits & bit != 0);
        for &projection in projections {
            // Only pulled shaders over terrain need `WALL_OCCLUSION` in depth-only
            // passes (to read stride-2 height records).
            if is_depth_only && has_wall_occlusion && !(pulls_vertices && projection.stands()) {
                continue;
            }
            let mut key = program.variant_key([], projection);
            for (i, name) in switches.iter().enumerate() {
                if bits & (1 << i) != 0 {
                    key = key.with_named_define(name, "").map_err(|e| e.to_string())?;
                }
            }
            if spirv::has_uniform_variant(program) {
                keys.push(key.clone().with_uniforms(PropertySet::of(program, |_| true)));
            }
            keys.push(key);
        }
    }
    Ok(keys)
}
