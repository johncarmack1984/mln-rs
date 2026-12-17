//! D3D12 compiles each program variant from HLSL to DXIL at first use.

mod dxc;
pub(crate) mod hlsl;
mod prelude;

use std::sync::Arc;

use mln_gfx::disk_cache::DiskCache;
use mln_gfx::gpu::{CompileJob, GpuError, OnceCache, ShaderKey};
use mln_gfx::shaders::program::{Program, Stage};
use mln_gfx::shaders::source::HlslSource;

use self::dxc::{Dxc, EntryPoint};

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
    /// Whether the vertex stage reads the draw's offsets.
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

    /// Compiles the variant's HLSL once per process. Concurrent requests for
    /// the same key share a successful compile and retry a failed one.
    pub fn compile(&self, key: &ShaderKey) -> Result<Arc<CompiledProgram>, GpuError> {
        let program = key.program();
        let source =
            program.sources.hlsl.ok_or_else(|| GpuError::Unsupported(format!("{} has no HLSL", program.name)))?;
        compile_once(key, || self.compile_uncached(key, source))
    }

    /// The work of [`compile`](Self::compile) for `key`, for another thread
    /// to run: it loads a DXC compiler of its own only on a disk-cache miss,
    /// since a DXC compiler stays on the thread that made it, and only where
    /// no other compile of `key` came first. `None` when `key` is already
    /// compiled in this process.
    pub(crate) fn prepare(&self, key: &ShaderKey) -> Option<CompileJob> {
        let source = key.program().sources.hlsl?;
        if PROGRAMS.contains(key) {
            return None;
        }
        let key = key.clone();
        let cache = self.cache.clone();
        let dxc_versions = self.dxc.versions().to_vec();
        Some(Box::new(move || {
            // A compile that fails or panics here fails as the shader's
            // compile again, on the thread that makes it.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_once(&key, || {
                    let mut dxc = DxcProvider::Lazy(None);
                    compile_program(&key, source, &dxc_versions, cache.as_ref(), &mut dxc)
                })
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

    fn compile_uncached(&self, key: &ShaderKey, source: &HlslSource) -> Result<CompiledProgram, String> {
        let mut dxc = DxcProvider::Loaded(&self.dxc);
        compile_program(key, source, self.dxc.versions(), self.cache.as_ref(), &mut dxc)
    }

    /// Compiles the HLSL `source` of a `stage`, whose entry point is
    /// `entry_point`, to DXIL for shader model 6.0: a host's own shaders, such
    /// as an overlay's, which bind through a root signature of the host's.
    pub fn compile_hlsl(&self, stage: Stage, source: &str, entry_point: &str) -> Result<Vec<u8>, GpuError> {
        self.dxc.compile(stage, source, EntryPoint::Host(entry_point), self.cache.as_ref()).map_err(GpuError::Invalid)
    }
}

enum DxcProvider<'a> {
    Loaded(&'a Dxc),
    Lazy(Option<Dxc>),
    #[cfg(test)]
    Unavailable,
}

impl DxcProvider<'_> {
    fn get(&mut self) -> Result<&Dxc, String> {
        match self {
            DxcProvider::Loaded(dxc) => Ok(dxc),
            DxcProvider::Lazy(slot) => match slot {
                Some(dxc) => Ok(dxc),
                None => Ok(slot.insert(Dxc::load()?)),
            },
            #[cfg(test)]
            DxcProvider::Unavailable => Err("DXC should not be invoked on a cache hit".to_owned()),
        }
    }
}

fn compile_program(
    key: &ShaderKey,
    source: &HlslSource,
    dxc_versions: &[u8],
    cache: Option<&DiskCache>,
    dxc: &mut DxcProvider<'_>,
) -> Result<CompiledProgram, String> {
    let program = key.program();
    let mut compile = |stage| {
        let hlsl = hlsl::compose(key, stage, source)?;
        if let Some(cache) = cache {
            let (name, cache_key) = dxc::cache_entry(dxc_versions, stage, &hlsl, EntryPoint::Program);
            if let Some(dxil) = cache.load(&name, &cache_key) {
                return Ok(dxil);
            }
            let dxil = dxc
                .get()?
                .compile_stage(stage, &hlsl, EntryPoint::Program)
                .map_err(|error| format!("{} {stage:?}: {error}", program.name))?;
            cache.store(&name, &cache_key, &dxil);
            return Ok(dxil);
        }
        dxc.get()?
            .compile_stage(stage, &hlsl, EntryPoint::Program)
            .map_err(|error| format!("{} {stage:?}: {error}", program.name))
    };
    let vertex = compile(Stage::Vertex)?;
    let fragment = compile(Stage::Fragment)?;
    Ok(CompiledProgram {
        name: program.name,
        program,
        vertex,
        fragment,
        reads_draw_offsets: hlsl::uses_draw_offsets(source.vertex),
    })
}

#[cfg(test)]
mod tests {
    use mln_builtins::layers::background::programs::BACKGROUND;
    use mln_builtins::layers::fill::programs::FILL_OUTLINE_PULLED;
    use mln_gfx::projection_variant::ProjectionVariant;

    use super::*;

    #[test]
    fn primed_hlsl_disk_cache_hits_without_dxc() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = DiskCache::at(dir.path().to_owned());
        let compiler =
            ShaderCompiler::new().unwrap_or_else(|error| panic!("{error}: put DXC's dxcompiler.dll on PATH"));

        for (program, expect_offsets) in [(&BACKGROUND, false), (&FILL_OUTLINE_PULLED, true)] {
            let key = program.variant_key([], ProjectionVariant::Mercator);
            let source = program.sources.hlsl.expect("HLSL source");
            let mut loaded = DxcProvider::Loaded(&compiler.dxc);
            let compiled =
                compile_program(&key, source, compiler.dxc.versions(), Some(&cache), &mut loaded).expect("compile");
            assert_eq!(compiled.reads_draw_offsets, expect_offsets, "{}", program.name);

            let mut unavailable = DxcProvider::Unavailable;
            let cached = compile_program(&key, source, compiler.dxc.versions(), Some(&cache), &mut unavailable)
                .expect("disk cache hit");
            assert_eq!(cached.vertex, compiled.vertex, "{} vertex DXIL", program.name);
            assert_eq!(cached.fragment, compiled.fragment, "{} fragment DXIL", program.name);
            assert_eq!(cached.reads_draw_offsets, expect_offsets, "{} draw offsets", program.name);
        }
    }
}
