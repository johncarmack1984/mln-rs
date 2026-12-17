//! Vulkan shader composition and variant enumeration.

use mln_gfx::gpu::ShaderKey;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::program::{Define, Program, Stage};
use mln_gfx::shaders::source::GlslSource;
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
    Ok(digest.finalize().into())
}

/// The keys that need distinct pairs of stages in the program's pack.
pub fn variants(program: &'static Program, projections: &[ProjectionVariant]) -> Result<Vec<ShaderKey>, String> {
    let switches = program.variant_defines();
    if switches.len() > Define::CAPACITY {
        return Err("too many variant defines".into());
    }
    let mut keys = Vec::new();
    for bits in 0..1 << switches.len() {
        for &projection in projections {
            let mut key = program.variant_key([], projection);
            for (i, name) in switches.iter().enumerate() {
                if bits & (1 << i) != 0 {
                    key = key.with_named_define(name, "").map_err(|e| e.to_string())?;
                }
            }
            keys.push(key);
        }
    }
    Ok(keys)
}
