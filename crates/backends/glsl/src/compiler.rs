//! Generate versioned Vulkan shader packs with the Vulkan SDK tools.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use mln_gfx::gpu::ShaderKey;
use mln_gfx::shaders::program::{Program, Stage, UNIFORM_DEFINE_PREFIX};
use mln_gfx::shaders::source::{GlslSection, GlslSource};
use mln_gfx::shaders::spirv;

use crate::vulkan;

/// Compile a plugin's Vulkan GLSL for the exact sets of `extra_defines`
/// its meshes use. Pass `&[&[]]` for a program without defines. Run in
/// a build tool, where program layouts live until process exit.
pub fn compile_plugin(
    desc: &mln_plugin::ProgramDesc<'_>,
    vertex: &str,
    fragment: &str,
    variants: &[&[&str]],
) -> Result<Vec<u8>, String> {
    let program = plugin_program(desc, vertex, fragment).map_err(|e| e.to_string())?;
    let mut keys = Vec::new();
    for defines in variants {
        for &projection in mln_engine::shaders::projection_variants(true) {
            let mut key = program.variant_key([], projection);
            for define in *defines {
                let (name, value) = define.split_once('=').unwrap_or((define, ""));
                key = key.with_named_define(name, value).map_err(|e| e.to_string())?;
            }
            keys.push(key);
        }
    }
    pack(program, &keys)
}

/// The program used for offline generation and freshness checks.
pub fn plugin_program(
    desc: &mln_plugin::ProgramDesc<'_>,
    vertex: &str,
    fragment: &str,
) -> mln_plugin::Result<&'static Program> {
    let source = Box::leak(Box::new(GlslSource {
        vertex: Box::leak(Box::new([GlslSection::from_glsl(String::from(vertex).leak())])),
        fragment: Box::leak(Box::new([GlslSection::from_glsl(String::from(fragment).leak())])),
    }));
    mln_engine::plugin::program_with_source(desc, Some(source))
}

/// A table of variant indices to vertex and fragment word ranges, then the
/// distinct modules. For example, two projections often share a fragment.
pub fn pack(program: &'static Program, keys: &[ShaderKey]) -> Result<Vec<u8>, String> {
    let mut ids = std::collections::BTreeSet::new();
    if keys.is_empty()
        || keys.iter().any(|key| {
            key.program() != program
                || (key.uniform_mask() != 0 && spirv::specializes_paint(key))
                || !ids.insert(spirv::variant(key))
        })
    {
        return Err("expected distinct module variants of one program".into());
    }
    let temp = tempfile::tempdir().map_err(|e| e.to_string())?;
    let mut modules = BTreeMap::new();
    let mut code = Vec::new();
    let mut table = Vec::new();
    for key in keys {
        table.extend(spirv::variant(key).as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes));
        for stage in [Stage::Vertex, Stage::Fragment] {
            let module = compile(key, stage, temp.path())?;
            let len = module.len() as u32 / 4;
            let offset = *modules.entry(module).or_insert_with_key(|bytes| {
                let offset = code.len() as u32 / 4;
                code.extend_from_slice(bytes);
                offset
            });
            table.extend([offset, len]);
        }
    }
    let mut output = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut output, 65536, 5, 22);
        let mut words = std::iter::once(table.len() as u32).chain(table);
        words.try_for_each(|word| writer.write_all(&word.to_le_bytes())).map_err(|e| e.to_string())?;
        writer.write_all(&code).map_err(|e| e.to_string())?;
    }
    let mut pack = spirv::MAGIC.to_vec();
    pack.extend(vulkan::fingerprint(program)?);
    pack.extend(spirv::checksum(program, &output));
    pack.extend(output);
    Ok(pack)
}

/// Locates a Vulkan SDK CLI tool (`glslc`, `spirv-opt`, `spirv-val`).
///
/// Checks `VULKAN_SDK` (`Bin` / `bin`), then Windows's default `C:\VulkanSDK`
/// install root (so tools work in an existing shell right after `winget`
/// installs the SDK), falling back to `PATH`.
#[must_use]
pub fn tool(name: &str) -> PathBuf {
    let exe = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let sdk = PathBuf::from(sdk);
        for dir in ["Bin", "bin"] {
            let candidate = sdk.join(dir).join(&exe);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    #[cfg(windows)]
    if let Ok(entries) = fs::read_dir(r"C:\VulkanSDK") {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path().join("Bin").join(&exe))
            .filter(|path| path.is_file())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return latest;
        }
    }
    PathBuf::from(name)
}

fn compile(key: &ShaderKey, stage: Stage, temp: &Path) -> Result<Vec<u8>, String> {
    let program = key.program();
    let output = temp.join("shader.spv");
    let mut defines = String::new();
    for (name, value) in key.define_values() {
        writeln!(defines, "#define {name} {value}").map_err(|e| e.to_string())?;
    }
    let run = |command: &mut Command| -> Result<(), String> {
        let result = command.output().map_err(|e| format!("{command:?}: {e}"))?;
        if !result.status.success() {
            return Err(format!("{command:?} {stage:?} {defines}\n{}", String::from_utf8_lossy(&result.stderr)));
        }
        Ok(())
    };
    let source = program.sources.glsl.ok_or("missing GLSL")?;
    let mut header = format!("#extension GL_EXT_samplerless_texture_functions : require\n{defines}");
    if spirv::specializes_paint(key) {
        header.push_str("layout(constant_id = 0) const uint mln_uniforms = 0u;\n");
    }
    if stage == Stage::Vertex {
        // The default gl_PerVertex also declares gl_PointSize. Some drivers
        // take a slower path even when the shader never writes it.
        header.push_str("out gl_PerVertex { vec4 gl_Position; };\n#define main mln_main\n");
    }
    let mut text = vulkan::compose(source, program, stage, &header)?;
    if spirv::specializes_paint(key) {
        text = specialize(program, &text)?;
    }
    // Vulkan's Y axis points down. The wrapper also flips early returns.
    if stage == Stage::Vertex {
        text.push_str("\n#undef main\nvoid main() { mln_main(); gl_Position.y = -gl_Position.y; }\n");
    }
    let input = temp.join(if stage == Stage::Vertex { "shader.vert" } else { "shader.frag" });
    fs::write(&input, text).map_err(|e| e.to_string())?;
    run(Command::new(tool("glslc")).args(["--target-env=vulkan1.0", "-O"]).arg(input).arg("-o").arg(&output))?;
    // Stable IDs let Brotli share more code across variants.
    run(Command::new(tool("spirv-opt"))
        .args(["--target-env=vulkan1.0", "--canonicalize-ids"])
        .arg(&output)
        .arg("-o")
        .arg(&output))?;
    run(Command::new(tool("spirv-val")).args(["--target-env", "vulkan1.0"]).arg(&output))?;
    fs::read(output).map_err(|e| e.to_string())
}

/// Keep every property input and varying in the interface. Inside main,
/// turn the GLSL paint guards into branches on the specialization mask.
/// A variable assigned in both arms must be declared before the guard.
fn specialize(program: &Program, source: &str) -> Result<String, String> {
    let (head, body) = source.split_once("void main()").ok_or("no main")?;
    let mut out = format!("{head}void main()");
    let mut paint = false;
    for line in body.lines() {
        let directive = line.trim();
        let conditional = ["#if defined(", "#if !defined(", "#ifdef ", "#ifndef "].into_iter().find_map(|prefix| {
            directive
                .strip_prefix(prefix)?
                .trim_end_matches(')')
                .strip_prefix(UNIFORM_DEFINE_PREFIX)
                .map(|name| (prefix, name))
        });
        if let Some((prefix, name)) = conditional {
            if paint {
                return Err(format!("nested property guard: {line}"));
            }
            let bit = program.property_index(name).ok_or_else(|| format!("unknown property {name}"))?;
            let op = if prefix.contains('!') || prefix == "#ifndef " { "==" } else { "!=" };
            writeln!(out, "if ((mln_uniforms & {}u) {op} 0u) {{", 1u32 << bit).map_err(|e| e.to_string())?;
            paint = true;
        } else if paint && directive == "#else" {
            out.push_str("} else {\n");
        } else if paint && directive == "#endif" {
            out.push_str("}\n");
            paint = false;
        } else if (paint && directive.starts_with('#')) || directive.contains(UNIFORM_DEFINE_PREFIX) {
            return Err(format!("unsupported property guard: {line}"));
        } else {
            writeln!(out, "{line}").map_err(|e| e.to_string())?;
        }
    }
    if paint {
        return Err("unfinished property guard".into());
    }
    Ok(out)
}
