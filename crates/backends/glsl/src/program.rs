use mln_gfx::shaders::glsl;
use mln_gfx::shaders::program::{Program, Stage};
use mln_gfx::shaders::source::GlslSource;

use crate::prelude;

/// The source of `stage` of `program`, whose GLSL `source` is, with `defines` (`#define` lines): the version, the
/// defines, the engine's declarations, the program's declarations,
/// the stage's prelude and the stage itself.
/// Fails for an attribute of a format that no GLSL type reads, and for a
/// buffer whose id has no binding of its kind in the
/// [`layout`](mln_gfx::shaders::layout), which the
/// [`ProgramBuffer`](mln_gfx::shaders::program::ProgramBuffer) constructors
/// give none.
pub fn compose(source: &GlslSource, program: &Program, stage: Stage, defines: &str) -> Result<String, String> {
    let sections = match stage {
        Stage::Vertex => source.vertex,
        Stage::Fragment => source.fragment,
    };
    let engine = crate::declarations::engine(program, stage)?;
    let declarations = crate::declarations::program(program, stage)?;
    let (prefix, helpers, extra) = match stage {
        Stage::Vertex => (prelude::VERTEX, glsl::VERTEX, prelude::UNPACK),
        Stage::Fragment => {
            let fog = if program.fragment_reads_paint_params() { glsl::FOG } else { "" };
            (prelude::FRAGMENT, glsl::FRAGMENT, fog)
        }
    };
    let vertex = if stage == Stage::Vertex { program.sources.vertex_prelude.glsl } else { "" };
    let mut out = format!("#version 450\n{defines}\n{engine}{declarations}{prefix}{helpers}{extra}\n{vertex}");
    for section in sections {
        out.push_str(section.glsl());
    }
    Ok(out)
}
