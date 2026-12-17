use mln_builtins::shaders::{every_program, projection_variants};
use mln_gfx::shaders::program::Stage;

use crate::ShaderCompiler;

/// The first bytes of a DXIL container.
const DXIL_MAGIC: &[u8] = b"DXBC";

/// A compiler without the disk cache, so that every program compiles.
fn compiler() -> ShaderCompiler {
    mln_gfx::disk_cache::set_directory(None);
    ShaderCompiler::new().unwrap_or_else(|error| panic!("{error}: put DXC's dxcompiler.dll on the DLL search path"))
}

#[test]
fn every_program_compiles_to_dxil() {
    let compiler = compiler();
    let mut failures = Vec::new();
    for program in every_program() {
        for &projection in projection_variants(program) {
            let per_vertex = program.variant_key([], projection);
            let mut keys = vec![per_vertex.clone(), program.variant_key(program.properties, projection)];
            keys.extend(program.properties.iter().map(|property| program.variant_key([property], projection)));
            for name in program.variant_defines() {
                keys.push(per_vertex.clone().with_named_define(name, "").unwrap());
            }
            for key in keys {
                match compiler.compile(&key) {
                    Ok(compiled) => {
                        assert!(compiled.vertex.starts_with(DXIL_MAGIC));
                        assert!(compiled.fragment.starts_with(DXIL_MAGIC));
                    }
                    Err(error) => {
                        failures.push(format!("{} {projection:?} {:?}: {error}", program.name, key.define_values()));
                        break;
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

// Only the pulled programs, and the symbols' SDF programs, which tell a
// halo from a fill by its instance, read the draw offsets.
#[test]
fn only_the_pulled_and_sdf_symbol_programs_read_the_draw_offsets() {
    let compiler = compiler();
    for program in every_program() {
        for &projection in projection_variants(program) {
            for uniforms in [&[][..], program.properties] {
                let key = program.variant_key(uniforms, projection);
                let compiled = compiler.compile(&key).expect("the program");
                let reads = program.name.contains("Pulled")
                    || ["SymbolSDFShader", "SymbolTextAndIconShader"].contains(&program.name);
                assert_eq!(compiled.reads_draw_offsets, reads, "{} {projection:?}", program.name);
            }
        }
    }
}

#[test]
fn host_shaders_accept_hlsl_2018_vector_conditionals() {
    let source = r"
        float4 overlay(float4 color : COLOR) : SV_Target {
            return color > 0.5 ? color : 0.0;
        }
    ";
    let dxil = compiler().compile_hlsl(Stage::Fragment, source, "overlay").expect("HLSL 2018 overlay");
    assert!(dxil.starts_with(DXIL_MAGIC));
}

// What a compiler compiles is in the disk cache, which the compilers of the
// next process load the same DXIL from, and a damaged entry compiles again.
#[test]
fn dxil_is_kept_in_the_disk_cache() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    mln_gfx::disk_cache::set_directory(Some(dir.path().to_owned()));
    let source = "float4 main(uint id : SV_VertexID) : SV_Position { return float4(id, 0, 0, 1); }";
    let compile = || {
        ShaderCompiler::new()
            .and_then(|compiler| compiler.compile_hlsl(Stage::Vertex, source, "main"))
            .expect("the DXIL")
    };
    let entries = || -> Vec<_> {
        std::fs::read_dir(dir.path().join("d3d12"))
            .expect("the cache's directory")
            .map(|entry| entry.expect("an entry").path())
            .collect()
    };
    let compiled = compile();
    assert!(compiled.starts_with(DXIL_MAGIC));
    let [entry] = &entries()[..] else { panic!("one entry: {:?}", entries()) };
    assert_eq!(compile(), compiled, "loaded");

    std::fs::write(entry, b"damaged").expect("the damaged entry");
    assert_eq!(compile(), compiled, "compiled again");
    assert_ne!(std::fs::read(entry).expect("the entry"), b"damaged");
}

#[test]
fn compiled_dxil_strips_reflection_metadata() {
    let source = "cbuffer B : register(b0) { float4 c; }; float4 main() : SV_Position { return c; }";
    let dxil = compiler().compile_hlsl(Stage::Vertex, source, "main").expect("the DXIL");
    assert!(dxil.starts_with(DXIL_MAGIC));
    let parts = dxbc_part_fourccs(&dxil);
    assert!(parts.contains(b"DXIL"), "missing DXIL chunk: {parts:?}");
    assert!(!parts.contains(b"STAT"), "unexpected STAT reflection chunk: {parts:?}");
}

fn dxbc_part_fourccs(dxbc: &[u8]) -> Vec<[u8; 4]> {
    let count = u32::from_le_bytes(dxbc[28..32].try_into().expect("header")) as usize;
    (0..count)
        .map(|i| {
            let off = u32::from_le_bytes(dxbc[32 + i * 4..36 + i * 4].try_into().expect("offset")) as usize;
            dxbc[off..off + 4].try_into().expect("fourcc")
        })
        .collect()
}
