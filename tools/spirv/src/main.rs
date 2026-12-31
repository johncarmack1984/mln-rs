//! Generate the Vulkan modules distributed with each crate.
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::{fs, thread};

use mln_builtins::shaders::{every_program, projection_variants};
use mln_glsl::{compiler, vulkan};
use mln_plugin::{Host, LayerPlugin, ProgramDesc};
use parking_lot::Mutex;

fn main() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    plugins(&root, true).map_err(|e| e.to_string())?;
    let overlay = root.join("examples/desktop/src");
    for name in ["overlay.vert", "overlay.frag"] {
        let output = overlay.join(format!("{name}.spv"));
        for command in [
            Command::new(compiler::tool("glslc"))
                .args(["--target-env=vulkan1.0", "-O"])
                .arg(overlay.join(name))
                .arg("-o")
                .arg(&output),
            Command::new(compiler::tool("spirv-val")).args(["--target-env", "vulkan1.0"]).arg(&output),
        ] {
            if !command.status().map_err(|e| e.to_string())?.success() {
                return Err(format!("{command:?} failed"));
            }
        }
    }
    let mut unique = BTreeMap::new();
    for program in every_program()
        .chain([&mln_builtins::conformance::programs::DEPTH_COMPARE])
        .filter(|p| p.sources.glsl.is_some())
    {
        let owner = if mln_engine::shaders::PROGRAMS.contains(&program) { "engine" } else { "builtins" };
        let path = root.join(format!("crates/core/{owner}/src/spirv/{}.br", program.name));
        unique.entry(vulkan::fingerprint(program)?).or_insert((program, path));
    }
    let workers = thread::available_parallelism().map_or(1, usize::from).min(unique.len());
    let programs = Mutex::new(unique.into_values());
    let packs = thread::scope(|scope| {
        let mut jobs = Vec::new();
        for _ in 0..workers {
            jobs.push(scope.spawn(|| {
                let mut packs = Vec::new();
                loop {
                    let Some((program, path)) = programs.lock().next() else { break };
                    let name = program.name;
                    let keys = vulkan::variants(program, projection_variants(program))?;
                    let bytes = compiler::pack(program, &keys).map_err(|e| format!("{name}: {e}"))?;
                    packs.push((path, bytes));
                }
                Ok::<_, String>(packs)
            }));
        }
        let mut packs = Vec::new();
        for job in jobs {
            packs.extend(job.join().unwrap()?);
        }
        Ok::<_, String>(packs)
    })?;

    for (path, bytes) in packs {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(path, bytes).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The example plugins use the same GLSL for GL and Vulkan. Capture the
/// actual layouts through init so the build tool never duplicates them.
struct PluginHost<'a> {
    root: &'a Path,
    file: &'a str,
    generate: bool,
    defines: &'a [&'a [&'a str]],
}

impl mln_plugin::backend::HostBackend for PluginHost<'_> {
    fn create_program(&self, desc: &ProgramDesc<'_>) -> mln_plugin::Result<mln_plugin::Program> {
        let src = desc.glsl_es.ok_or_else(|| mln_plugin::Error::invalid_argument("missing GLSL"))?;
        if self.generate {
            let pack = compiler::compile_plugin(desc, src.vertex, src.fragment, self.defines)
                .map_err(|e| mln_plugin::Error::native(format!("{}: {e}", desc.name)))?;
            let dest = self.root.join(self.file);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| mln_plugin::Error::native(e.to_string()))?;
            }
            fs::write(dest, pack).map_err(|e| mln_plugin::Error::native(e.to_string()))?;
        } else {
            let program = compiler::plugin_program(desc, src.vertex, src.fragment)?;
            let stamp = vulkan::fingerprint(program).map_err(mln_plugin::Error::native)?;
            let pack = desc.spirv.ok_or_else(|| mln_plugin::Error::invalid_argument("missing Vulkan pack"))?;
            mln_gfx::shaders::spirv::payload(program, pack).map_err(mln_plugin::Error::invalid_argument)?;
            if pack.get(4..36) != Some(stamp.as_slice()) {
                return Err(mln_plugin::Error::invalid_argument(format!(
                    "{} needs mise run generate:spirv",
                    desc.name
                )));
            }
        }
        mln_engine::plugin::create_program(&ProgramDesc { spirv: None, ..*desc })
    }
}

fn plugins(root: &Path, generate: bool) -> mln_plugin::Result<()> {
    let host = |file| PluginHost { root, file, generate, defines: &[&[]] };
    mln_debug_overlays::CollisionBoxesPlugin::new()
        .init(&Host::from_backend(&host("crates/plugins/debug-overlays/src/shader.br")))?;
    mln_debug_overlays::TileBoundariesPlugin::new()
        .init(&Host::from_backend(&host("crates/plugins/debug-overlays/src/shader.br")))?;
    mln_image_process::ImageProcessPlugin::new().init(&Host::from_backend(&PluginHost {
        defines: &[
            &[],
            &["HAS_OPS"],
            &["HAS_OPS", "HAS_NOISE"],
            &["KERNEL_BLUR"],
            &["KERNEL_BLUR", "HAS_OPS"],
            &["KERNEL_BLUR", "HAS_OPS", "HAS_NOISE"],
            &["KERNEL_CONVOLVE"],
            &["KERNEL_CONVOLVE", "HAS_OPS"],
            &["KERNEL_CONVOLVE", "HAS_OPS", "HAS_NOISE"],
            &["KERNEL_MORPH"],
            &["KERNEL_MORPH", "HAS_OPS"],
            &["KERNEL_MORPH", "HAS_OPS", "HAS_NOISE"],
        ],
        ..host("crates/plugins/image-process/src/shader.br")
    }))?;
    mln_location_puck::LocationPuckPlugin::new()
        .init(&Host::from_backend(&host("crates/plugins/location-puck/src/shader.br")))?;
    mln_ngon::NgonPlugin::new().init(&Host::from_backend(&host("crates/plugins/ngon/src/shader.br")))?;
    mln_particles::ParticleOverlayPlugin::new()
        .init(&Host::from_backend(&host("crates/plugins/particles/src/shader.br")))?;
    mln_space::StarfieldPlugin::default().init(&Host::from_backend(&host("crates/plugins/space/src/starfield.br")))?;
    mln_space::BackdropPlugin::default().init(&Host::from_backend(&host("crates/plugins/space/src/backdrop.br")))?;
    mln_example_common::init_forecast_sprite_program(&Host::from_backend(&host(
        "examples/common/src/app/demos/forecast/shader.br",
    )))?;
    mln_gltf::GltfPlugin::new().init(&Host::from_backend(&PluginHost {
        defines: &[
            &[],
            &["SHADOWS"],
            &["ALPHA_MASK"],
            &["HAS_TEXTURE"],
            &["SHADOWS", "ALPHA_MASK"],
            &["SHADOWS", "HAS_TEXTURE"],
            &["ALPHA_MASK", "HAS_TEXTURE"],
            &["SHADOWS", "ALPHA_MASK", "HAS_TEXTURE"],
            &["DEPTH_ONLY"],
        ],
        ..host("crates/plugins/gltf/src/shader.br")
    }))?;
    let file = "ffi/plugin-c/examples/quad.br";
    let quad = ProgramDesc {
        name: "quad",
        buffers: &[],
        paint_params: Some(mln_plugin::ShaderStages::Vertex),
        projection: mln_plugin::ProjectionUniforms::None,
        clip_layer_depth: false,
        attributes: &[
            mln_plugin::AttributeDesc::new("pos", mln_plugin::AttributeFormat::Float2),
            mln_plugin::AttributeDesc::new("color", mln_plugin::AttributeFormat::Float4),
        ],
        instance_attributes: &[],
        textures: &[],
        properties: &[],
        wgsl: None,
        msl: None,
        hlsl: None,
        spirv: {
            #[cfg(not(mln_generate_spirv))]
            {
                Some(include_bytes!("../../../ffi/plugin-c/examples/quad.br"))
            }
            #[cfg(mln_generate_spirv)]
            {
                None
            }
        },
        glsl_es: Some(mln_plugin::GlslEsSource {
            vertex: include_str!("../../../ffi/plugin-c/examples/quad.vert"),
            fragment: include_str!("../../../ffi/plugin-c/examples/quad.frag"),
            member_precisions: &[],
            attribute_precisions: &[],
            highp_samplers: &[],
        }),
    };
    Host::from_backend(&host(file)).create_program(&quad)?;
    Ok(())
}

#[test]
fn plugin_modules_match_their_sources() {
    plugins(Path::new("."), false).unwrap();
}
