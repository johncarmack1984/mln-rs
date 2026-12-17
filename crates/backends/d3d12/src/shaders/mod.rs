//! The D3D12 shaders: `mln_glsl`'s GLSL, which naga writes as HLSL for the
//! root signature (`hlsl`) and DXC compiles to DXIL (`dxc`), when a program
//! is first used.

mod dxc;
pub(crate) mod hlsl;

use std::fmt::Write as _;
use std::sync::Arc;

use mln_gfx::disk_cache::DiskCache;
use mln_gfx::gpu::{CompileJob, GpuError, OnceCache, ShaderKey};
use mln_gfx::shaders::program::{Program, Stage};
use mln_gfx::shaders::source::GlslSource;
use mln_glsl::Module;

use self::dxc::Dxc;

/// Compiles programs to DXIL, which it keeps in the disk cache
/// (`mln_gfx::disk_cache`) for the next process.
pub struct ShaderCompiler {
    dxc: Dxc,
    cache: Option<DiskCache>,
}

/// A program compiled to DXIL.
#[derive(Debug)]
pub struct CompiledProgram {
    pub name: &'static str,
    /// The program it is compiled from.
    pub program: &'static Program,
    pub vertex: Vec<u8>,
    pub fragment: Vec<u8>,
    /// Whether the vertex stage reads the vertex or instance index, which
    /// include the base vertex and the first instance in naga's special
    /// constants.
    pub reads_draw_offsets: bool,
}

static PROGRAMS: OnceCache<ShaderKey, CompiledProgram> = OnceCache::new();

/// The program of `key`, which `compile` compiles once a process. A failure
/// isn't kept: the next compile of `key` tries again, as does a caller that
/// waited for another's compile that failed, with its own `compile`.
fn compile_once(
    key: &ShaderKey,
    compile: impl FnOnce() -> Result<CompiledProgram, String>,
) -> Result<Arc<CompiledProgram>, GpuError> {
    PROGRAMS.get_or_try_init(key, compile).map_err(GpuError::Invalid)
}

impl ShaderCompiler {
    /// Loads DXC. Without `dxcompiler.dll` beside the executable or DLL that
    /// holds this crate or on the DLL search path, it fails with
    /// `GpuError::Unsupported`.
    pub fn new() -> Result<ShaderCompiler, GpuError> {
        let dxc = Dxc::load().map_err(|error| GpuError::Unsupported(format!("DXC: {error}")))?;
        Ok(ShaderCompiler { dxc, cache: DiskCache::open("d3d12") })
    }

    /// The program of `key` with its defines, compiled from `source` once a
    /// process: it doesn't depend on the device, and every renderer compiles
    /// the same. A call for a program that another thread is compiling waits
    /// for that compile; one that failed compiles again.
    pub fn compile(&self, key: &ShaderKey, source: &'static GlslSource) -> Result<Arc<CompiledProgram>, GpuError> {
        compile_once(key, || self.compile_uncached(key, source))
    }

    /// The work of [`compile`](Self::compile) for `key`, for another thread
    /// to run: it compiles with a DXC compiler of its own, since a DXC
    /// compiler stays on the thread that made it, and only where no other
    /// compile of `key` came first. `None` when `key` is already compiled in
    /// this process.
    pub(crate) fn prepare(&self, key: &ShaderKey, source: &'static GlslSource) -> Option<CompileJob> {
        if PROGRAMS.contains(key) {
            return None;
        }
        let key = key.clone();
        let cache = self.cache.clone();
        Some(Box::new(move || {
            // A compile that fails or panics here fails as the shader's
            // compile again, on the thread that makes it.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_once(&key, || ShaderCompiler { dxc: Dxc::load()?, cache }.compile_uncached(&key, source))
            }))
            .is_err()
            {
                tracing::error!(
                    target: crate::log_target::RENDER,
                    program = key.program().name,
                    "A prepared D3D12 shader compile panicked; create_shader compiles it"
                );
            }
        }))
    }

    fn compile_uncached(&self, key: &ShaderKey, source: &'static GlslSource) -> Result<CompiledProgram, String> {
        let program = key.program();
        let mut defines = String::new();
        for (name, value) in &key.define_values() {
            let _ = writeln!(defines, "#define {name} {value}");
        }
        self.compile_source(program, source, &defines).map_err(|error| format!("{}: {error}", program.name))
    }

    /// Compiles the HLSL `source` of a `stage`, whose entry point is
    /// `entry_point`, to DXIL for shader model 6.0: a host's own shaders, such
    /// as an overlay's, which bind through a root signature of the host's.
    pub fn compile_hlsl(&self, stage: Stage, source: &str, entry_point: &str) -> Result<Vec<u8>, GpuError> {
        let hlsl = hlsl::Hlsl { source: source.to_owned(), entry_point: entry_point.to_owned() };
        self.dxc.compile(stage, &hlsl, self.cache.as_ref()).map_err(GpuError::Invalid)
    }

    /// Compiles `program` from `source` with `defines` (`#define` lines).
    pub(crate) fn compile_source(
        &self,
        program: &'static Program,
        source: &'static GlslSource,
        defines: &str,
    ) -> Result<CompiledProgram, String> {
        let mut reads_draw_offsets = false;
        let mut compile = |stage| -> Result<Vec<u8>, String> {
            let module = Module::parse(stage, &mln_glsl::compose(source, program, stage, defines)?)?;
            reads_draw_offsets |= module.module.entry_points.iter().any(|entry_point| {
                entry_point.function.arguments.iter().any(|argument| {
                    matches!(
                        argument.binding,
                        Some(naga::Binding::BuiltIn(naga::BuiltIn::VertexIndex | naga::BuiltIn::InstanceIndex))
                    )
                })
            });
            let hlsl = hlsl::write(stage, &module)?;
            self.dxc.compile(stage, &hlsl, self.cache.as_ref()).map_err(|error| format!("{stage:?}: {error}"))
        };
        let vertex = compile(Stage::Vertex)?;
        let fragment = compile(Stage::Fragment)?;
        Ok(CompiledProgram { name: program.name, program, vertex, fragment, reads_draw_offsets })
    }
}
