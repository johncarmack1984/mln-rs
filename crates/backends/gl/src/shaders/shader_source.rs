// Each shader's GLSL reads what the program's GL ES declarations name
// (`declarations`). A uniform block binds at the id of the program's buffer
// of its block, or of the engine's (`uniform_block`). Every block a stage
// declares binds there, the projection block too: WebGL2 rejects a draw
// whose program has a block without a buffer, whether or not the shader
// reads it. A program without a projection declares no projection block.

use mln_gfx::gpu::ShaderKey;
#[cfg(not(target_family = "wasm"))]
use mln_gfx::shaders::bindings::{BlockBinding, BufferBinding};
#[cfg(not(target_family = "wasm"))]
use mln_gfx::shaders::block::UniformBlock;
use mln_gfx::shaders::glsl;
#[cfg(not(target_family = "wasm"))]
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
#[cfg(not(target_family = "wasm"))]
use mln_gfx::shaders::program::{BufferKind, PROJECTION, Program, Projection};
use mln_gfx::shaders::source::GlslEsSource;

use super::declarations::{self, Stage};
use super::prelude;

/// How a GL context passes uniform and storage blocks to shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StorageWindows {
    /// One element per `std140` uniform block (native OpenGL / OpenGL ES,
    /// where per-draw `glBindBufferRange` is cheap and dynamic UBO array
    /// indexing inhibits shader constant-register promotion).
    #[cfg(not(target_family = "wasm"))]
    Single,
    /// Default-block GLSL uniforms with zero UBOs (WebGL2, avoiding ANGLE
    /// Metal's per-draw `std140` UBO conversion overhead, Adreno 3xx UBO
    /// window limits, and `bufferSubData` + `bindBufferRange` churn).
    #[cfg_attr(
        not(any(target_family = "wasm", test)),
        expect(dead_code, reason = "constructed on wasm and in native tests")
    )]
    DefaultUniforms,
}

impl StorageWindows {
    /// Whether uniform and storage blocks are lowered to default-block GLSL
    /// uniforms instead of `std140` UBOs.
    pub(crate) fn uses_default_uniforms(self) -> bool {
        matches!(self, Self::DefaultUniforms)
    }
}

/// The byte stride between elements of a storage buffer when each element is
/// bound individually as a `std140` uniform block at multiples of `alignment`.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn element_stride(element_size: usize, alignment: usize) -> Result<usize, String> {
    if element_size == 0 || !element_size.is_multiple_of(16) {
        return Err(format!("a storage buffer of elements of {element_size} bytes, which std140 doesn't lay out"));
    }
    let alignment = alignment.max(1);
    element_size
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| format!("a storage buffer of elements of {element_size} bytes overflows alignment"))
}

const GLSL_VERTEX: &str = mln_gfx::minify_glsl_es!(glsl::VERTEX);
const GLSL_FRAGMENT: &str = mln_gfx::minify_glsl_es!(glsl::FRAGMENT);
const GLSL_FOG: &str = mln_gfx::minify_glsl_es!(glsl::FOG);

/// The source of `stage` of `key`'s program, whose GLSL ES `source` is,
/// after `header`, the `#version` and the defines: the extension of the
/// external textures that the stage samples, if any, the engine's
/// declarations, the stage's prelude, the declarations of what the stage
/// reads of the program, and the stage. GL binds windows of storage buffers
/// at multiples of `alignment` bytes. Fails where the program has what GL ES
/// can't declare ([`declarations::program`]).
pub(crate) fn compose(
    source: &GlslEsSource,
    key: &ShaderKey,
    stage: Stage,
    header: &str,
    windows: StorageWindows,
) -> Result<String, String> {
    let (prefix, helpers, sections) = match stage {
        Stage::Vertex => (prelude::VERTEX, GLSL_VERTEX, source.vertex),
        Stage::Fragment => (prelude::FRAGMENT, GLSL_FRAGMENT, source.fragment),
    };
    let program = key.program();
    #[cfg(not(target_family = "wasm"))]
    let defines = key.define_values();
    #[cfg(not(target_family = "wasm"))]
    let external = |name: &str| defines.iter().any(|(define, _)| define.strip_prefix("EXTERNAL_u_") == Some(name));
    #[cfg(target_family = "wasm")]
    let external = |_name: &str| false;
    let engine = declarations::engine(program, stage, windows);
    let declarations = declarations::program(program, source.declarations, stage, windows, &external)?;
    // An extension goes before anything but the preprocessor's lines.
    #[cfg(not(target_family = "wasm"))]
    let extension = {
        let samples_external = program
            .textures
            .iter()
            .any(|texture| !texture.is_unused() && stage.reads(texture.stages) && external(texture.name));
        if samples_external { EXTERNAL_EXTENSION } else { "" }
    };
    #[cfg(target_family = "wasm")]
    let extension = "";
    let vertex = if stage == Stage::Vertex { program.sources.vertex_prelude.glsl_es } else { "" };
    let fog = if stage == Stage::Fragment && program.fragment_reads_paint_params() { GLSL_FOG } else { "" };
    let mut out = [header, extension, &engine, prefix, helpers, &declarations, vertex, fog].concat();
    if !out.ends_with('\n') {
        out.push('\n');
    }
    for section in sections {
        out.push_str(section.glsl_es());
        out.push('\n');
    }
    Ok(out)
}

/// The extension that `samplerExternalOES` is GLSL ES 3.00's with.
#[cfg(not(target_family = "wasm"))]
const EXTERNAL_EXTENSION: &str = "#extension GL_OES_EGL_image_external_essl3 : require\n";

/// Where a uniform block of a program's GLSL binds.
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UniformBlockInfo {
    /// The id of the buffer the block reads, which is its binding point.
    pub(crate) id: BlockBinding,
    /// The size of the block.
    pub(crate) size: usize,
    /// Where the block holds one element of a storage buffer: the element's
    /// byte size and the aligned stride between elements in the GL buffer.
    pub(crate) elements: Option<(usize, usize)>,
}

/// Where `program`'s uniform block `name` binds, where GL binds single
/// elements of storage buffers at multiples of `alignment` bytes.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn uniform_block(program: &Program, name: &str, alignment: usize) -> Option<UniformBlockInfo> {
    let (buffer, block, element_size) = if name == ProjectionUBO::BLOCK.name {
        let block = ProjectionUBO::BLOCK;
        let element_size = (program.projection == Projection::PerDraw).then_some(block.size);
        (&PROJECTION, block, element_size)
    } else {
        let (buffer, _) =
            declarations::blocks(program).find(|(buffer, _)| buffer.block().is_some_and(|block| block.name == name))?;
        let element_size = match buffer.kind {
            BufferKind::Storage { stride, .. } => Some(stride),
            _ => None,
        };
        (buffer, buffer.block()?, element_size)
    };
    let BufferBinding::Block(id) = buffer.id else { return None };
    let Some(element_size) = element_size else {
        return Some(UniformBlockInfo { id, size: block.size, elements: None });
    };
    let stride = element_stride(element_size, alignment).ok()?;
    Some(UniformBlockInfo { id, size: block.size, elements: Some((element_size, stride)) })
}
