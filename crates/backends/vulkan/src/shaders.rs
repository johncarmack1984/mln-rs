//! The Vulkan shaders: `mln_glsl`'s GLSL, which naga writes as SPIR-V when a
//! program is first used.

use std::sync::Arc;

use mln_gfx::gpu::OnceCache;
use mln_gfx::shaders::program::Program;
use mln_gfx::shaders::source::GlslSource;
use mln_glsl::{Module, Stage};
use naga::back::spv;

/// Makes a fragment stage's `texture(sampler, uv)` sample with an explicit
/// LOD bias of 0, which picks the same level as the implicit form: Adreno 6xx
/// drivers can lose the device on implicit-LOD sampling. Other stages have no
/// bias form.
const FRAGMENT_DEFINES: &str = "#define texture(sampler, uv) texture(sampler, uv, 0.0)\n";

/// `mln_glsl::compose` for Vulkan: the source of `stage` of `program`, with
/// `defines` and the backend's own.
pub(crate) fn compose(source: &GlslSource, program: &Program, stage: Stage, defines: &str) -> Result<String, String> {
    match stage {
        Stage::Vertex => mln_glsl::compose(source, program, stage, defines),
        Stage::Fragment => mln_glsl::compose(source, program, stage, &format!("{FRAGMENT_DEFINES}{defines}")),
    }
}

/// Compiles Vulkan GLSL, whose clip space is y-down, to SPIR-V 1.0, with the
/// entry point `main`.
pub fn compile(stage: Stage, source: &str) -> Result<Vec<u32>, String> {
    write(stage, &Module::parse(stage, source)?, spv::WriterFlags::empty())
}

/// A program's stage compiled to SPIR-V.
pub(crate) struct Compiled {
    pub(crate) spirv: Vec<u32>,
}

/// Compiles a `ShaderSource::compose`d stage, whose clip space is y-up, once a
/// process: SPIR-V doesn't depend on the device, and every renderer compiles
/// the same stages. A call for a stage that another thread is compiling waits
/// for that compile; one that failed compiles again.
pub(crate) fn compile_program(stage: Stage, source: &str) -> Result<Arc<Compiled>, String> {
    /// A stage's source, and whether the stage is the vertex stage.
    static COMPILED: OnceCache<(bool, String), Compiled> = OnceCache::new();
    let key = (stage == Stage::Vertex, source.to_owned());
    COMPILED.get_or_try_init(&key, || {
        let module = Module::parse(stage, source)?;
        let spirv = write(stage, &module, spv::WriterFlags::ADJUST_COORDINATE_SPACE)?;
        Ok(Compiled { spirv })
    })
}

fn write(stage: Stage, module: &Module, flags: spv::WriterFlags) -> Result<Vec<u32>, String> {
    let options = spv::Options {
        lang_version: (1, 0),
        // The shaders write no fragment depth.
        flags: flags | spv::WriterFlags::LABEL_VARYINGS,
        // No checks added around loops, indexes and integer divisions.
        force_loop_bounding: false,
        emit_int_div_checks: false,
        ..spv::Options::default()
    };
    let pipeline_options =
        spv::PipelineOptions { shader_stage: mln_glsl::naga_stage(stage), entry_point: "main".to_owned() };
    spv::write_vec(&module.module, &module.info, &options, Some(&pipeline_options))
        .map_err(|error| format!("{error:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_program_caches_success_and_retries_failure() {
        const VALID: &str = "#version 450\nvoid main() { gl_Position = vec4(0.0); }\n";
        const INVALID: &str = "#version 450\nvoid main() { broken; }\n";
        let first = compile_program(Stage::Vertex, VALID).unwrap();
        let second = compile_program(Stage::Vertex, VALID).unwrap();
        assert!(Arc::ptr_eq(&first, &second));

        assert!(compile_program(Stage::Vertex, INVALID).is_err());
        assert!(compile_program(Stage::Vertex, INVALID).is_err());
    }
}
