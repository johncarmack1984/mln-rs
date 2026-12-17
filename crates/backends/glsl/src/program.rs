use mln_gfx::shaders::glsl;
use mln_gfx::shaders::program::{Program, Stage};
use mln_gfx::shaders::source::GlslSource;

use crate::prelude;

/// The source of `stage` of `program`, whose GLSL `source` is, with `defines` (`#define` lines): the version, the
/// defines, the engine's declarations, the stage's prelude, the
/// declarations of what the stage reads of the program, and the stage.
/// Fails for an attribute of a format that no GLSL type reads, and for a
/// buffer whose id has no binding of its kind in the
/// [`layout`](mln_gfx::shaders::layout), which the
/// [`ProgramBuffer`](mln_gfx::shaders::program::ProgramBuffer) constructors
/// give none.
pub fn compose(source: &GlslSource, program: &Program, stage: Stage, defines: &str) -> Result<String, String> {
    let text = match stage {
        Stage::Vertex => source.vertex,
        Stage::Fragment => source.fragment,
    };
    let engine = crate::declarations::engine(program, stage)?;
    let declarations = crate::declarations::program(program, stage)?;
    Ok(stage_source(stage, defines, &engine, &declarations, text))
}

/// The source of a stage: the version, the program's defines (`#define`
/// lines), the engine's declarations, the program's declarations, the stage's
/// prelude (which reads them), and the stage's source.
fn stage_source(stage: Stage, defines: &str, engine: &str, declarations: &str, source: &str) -> String {
    let (prefix, helpers, extra) = match stage {
        Stage::Vertex => (prelude::VERTEX, glsl::VERTEX, prelude::UNPACK),
        Stage::Fragment => (prelude::FRAGMENT, glsl::FRAGMENT, ""),
    };
    format!("#version 450\n{defines}\n{engine}{declarations}{prefix}{helpers}{extra}\n{source}")
}
