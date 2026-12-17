//! The D3D12 shaders: `mln_glsl`'s GLSL, which naga writes as HLSL for the
//! root signature (`hlsl`) and DXC compiles to DXIL (`dxc`), when a program
//! is first used.

mod dxc;
pub(crate) mod hlsl;

use std::fmt::Write as _;
use std::sync::Arc;

use mln_gfx::disk_cache::{self, DiskCache};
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
    /// to run: it loads a DXC compiler of its own only on a disk-cache miss,
    /// since a DXC compiler stays on the thread that made it, and only where
    /// no other compile of `key` came first. `None` when `key` is already
    /// compiled in this process.
    pub(crate) fn prepare(&self, key: &ShaderKey, source: &'static GlslSource) -> Option<CompileJob> {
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
                    compile_key(&key, source, &dxc_versions, cache.as_ref(), &mut dxc)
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

    fn compile_uncached(&self, key: &ShaderKey, source: &'static GlslSource) -> Result<CompiledProgram, String> {
        let mut dxc = DxcProvider::Loaded(&self.dxc);
        compile_key(key, source, self.dxc.versions(), self.cache.as_ref(), &mut dxc)
    }

    /// Compiles the HLSL `source` of a `stage`, whose entry point is
    /// `entry_point`, to DXIL for shader model 6.0: a host's own shaders, such
    /// as an overlay's, which bind through a root signature of the host's.
    pub fn compile_hlsl(&self, stage: Stage, source: &str, entry_point: &str) -> Result<Vec<u8>, GpuError> {
        let hlsl = hlsl::Hlsl { source: source.to_owned(), entry_point: entry_point.to_owned() };
        self.dxc.compile(stage, &hlsl, self.cache.as_ref()).map_err(GpuError::Invalid)
    }

    /// Compiles `program` from `source` with `defines` (`#define` lines).
    #[cfg(test)]
    pub(crate) fn compile_source(
        &self,
        program: &'static Program,
        source: &'static GlslSource,
        defines: &str,
    ) -> Result<CompiledProgram, String> {
        let mut dxc = DxcProvider::Loaded(&self.dxc);
        compile_program(program, source, defines, self.dxc.versions(), self.cache.as_ref(), &mut dxc)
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

fn compile_key(
    key: &ShaderKey,
    source: &'static GlslSource,
    dxc_versions: &[u8],
    cache: Option<&DiskCache>,
    dxc: &mut DxcProvider<'_>,
) -> Result<CompiledProgram, String> {
    let program = key.program();
    let mut defines = String::new();
    for (name, value) in &key.define_values() {
        let _ = writeln!(defines, "#define {name} {value}");
    }
    compile_program(program, source, &defines, dxc_versions, cache, dxc)
        .map_err(|error| format!("{}: {error}", program.name))
}

fn compile_program(
    program: &'static Program,
    source: &'static GlslSource,
    defines: &str,
    dxc_versions: &[u8],
    cache: Option<&DiskCache>,
    dxc: &mut DxcProvider<'_>,
) -> Result<CompiledProgram, String> {
    let (vertex, vertex_offsets) = compile_stage(program, source, Stage::Vertex, defines, dxc_versions, cache, dxc)?;
    let (fragment, fragment_offsets) =
        compile_stage(program, source, Stage::Fragment, defines, dxc_versions, cache, dxc)?;
    Ok(CompiledProgram {
        name: program.name,
        program,
        vertex,
        fragment,
        reads_draw_offsets: vertex_offsets || fragment_offsets,
    })
}

/// Compiles one GLSL stage to DXIL, checking the disk cache on the composed
/// GLSL before parsing with naga or invoking DXC.
fn compile_stage(
    program: &'static Program,
    source: &'static GlslSource,
    stage: Stage,
    defines: &str,
    dxc_versions: &[u8],
    cache: Option<&DiskCache>,
    dxc: &mut DxcProvider<'_>,
) -> Result<(Vec<u8>, bool), String> {
    let composed = mln_glsl::compose(source, program, stage, defines)?;
    let cache_lookup = cache.map(|cache| {
        let key = glsl_cache_key(dxc_versions, stage, &composed);
        let name = disk_cache::entry_name("dxil-glsl", &key);
        (cache, name, key)
    });
    if let Some((cache, name, key)) = &cache_lookup
        && let Some(cached) = cache.load(name, key)
        && let Some((&flags, dxil)) = cached.split_first()
        && flags <= 1
        && !dxil.is_empty()
    {
        return Ok((dxil.to_vec(), flags != 0));
    }

    let module = Module::parse(stage, &composed)?;
    let reads_draw_offsets = stage == Stage::Vertex
        && module.module.entry_points.iter().any(|entry_point| {
            entry_point.function.arguments.iter().any(|argument| {
                matches!(
                    argument.binding,
                    Some(naga::Binding::BuiltIn(naga::BuiltIn::VertexIndex | naga::BuiltIn::InstanceIndex))
                )
            })
        });
    let hlsl = hlsl::write(stage, &module)?;
    let dxil = dxc.get()?.compile_stage(stage, &hlsl).map_err(|error| format!("{stage:?}: {error}"))?;

    if let Some((cache, name, key)) = &cache_lookup {
        let mut entry = Vec::with_capacity(1 + dxil.len());
        entry.push(u8::from(reads_draw_offsets));
        entry.extend_from_slice(&dxil);
        cache.store(name, key, &entry);
    }
    Ok((dxil, reads_draw_offsets))
}

fn glsl_cache_key(dxc_versions: &[u8], stage: Stage, composed_glsl: &str) -> Vec<u8> {
    let tag = hlsl::cache_tag();
    let mut key = Vec::with_capacity(dxc_versions.len() + tag.len() + composed_glsl.len() + 128);
    key.extend_from_slice(dxc_versions);
    dxc::append_stage_arguments(stage, &mut key);
    key.extend_from_slice(tag);
    key.extend_from_slice(composed_glsl.as_bytes());
    key
}

#[cfg(test)]
mod tests {
    use mln_builtins::layers::background::programs::BACKGROUND;
    use mln_builtins::layers::fill::programs::FILL_OUTLINE_PULLED;

    use super::*;

    #[test]
    fn primed_glsl_disk_cache_hits_without_dxc_and_preserves_draw_offsets() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let cache = DiskCache::at(dir.path().to_owned());
        let compiler =
            ShaderCompiler::new().unwrap_or_else(|error| panic!("{error}: put DXC's dxcompiler.dll on PATH"));

        for (program, expect_offsets) in [(&BACKGROUND, false), (&FILL_OUTLINE_PULLED, true)] {
            let source = program.sources.glsl.expect("GLSL source");
            let mut loaded = DxcProvider::Loaded(&compiler.dxc);
            let compiled = compile_program(program, source, "", compiler.dxc.versions(), Some(&cache), &mut loaded)
                .expect("initial compile");
            assert_eq!(compiled.reads_draw_offsets, expect_offsets, "{}", program.name);

            let mut unavailable = DxcProvider::Unavailable;
            let cached = compile_program(program, source, "", compiler.dxc.versions(), Some(&cache), &mut unavailable)
                .expect("disk cache hit");
            assert_eq!(cached.vertex, compiled.vertex, "{} vertex DXIL", program.name);
            assert_eq!(cached.fragment, compiled.fragment, "{} fragment DXIL", program.name);
            assert_eq!(cached.reads_draw_offsets, expect_offsets, "{} draw offsets", program.name);
        }

        // A damaged entry falls back to recompiling and rewrites valid bytes.
        let entry = std::fs::read_dir(dir.path())
            .expect("cache directory")
            .next()
            .expect("at least one entry")
            .expect("entry path")
            .path();
        std::fs::write(&entry, b"damaged").expect("damaged entry");
        let source = BACKGROUND.sources.glsl.expect("GLSL source");
        let mut loaded = DxcProvider::Loaded(&compiler.dxc);
        let recompiled = compile_program(&BACKGROUND, source, "", compiler.dxc.versions(), Some(&cache), &mut loaded)
            .expect("recompile after damage");
        assert!(recompiled.vertex.starts_with(b"DXBC"));
        assert!(recompiled.fragment.starts_with(b"DXBC"));
    }
}
