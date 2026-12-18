//! Translates `forecast/sheet.wgsl` into every backend's shader format at build
//! time using `naga`, keeping a single shader source of truth.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::PathBuf;
use std::{env, fs};

use naga::back::{glsl, hlsl, msl, spv};
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{ResourceBinding, ShaderStage};

const SHEET_PATH: &str = "src/lab/probes/forecast/sheet.wgsl";

const COMPUTE_UNIFORM_ENTRY: &str = r"
struct Params { time: f32, _p0: f32, _p1: f32, _p2: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < 640u && gid.y < 512u) {
        textureStore(out_tex, vec2<i32>(gid.xy), shade_sheet(vec2<f32>(gid.xy) + 0.5, params.time));
    }
}
";

const COMPUTE_PUSH_ENTRY: &str = r"
struct Params { time: f32 }
var<immediate> params: Params;
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < 640u && gid.y < 512u) {
        textureStore(out_tex, vec2<i32>(gid.xy), shade_sheet(vec2<f32>(gid.xy) + 0.5, params.time));
    }
}
";

const FRAGMENT_HLSL_ENTRY: &str = r"
struct Params { time: f32, _p0: f32, _p1: f32, _p2: f32 }
@group(0) @binding(0) var<uniform> params: Params;

@vertex
fn vs_main(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let x = f32((id << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(id & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, -y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return shade_sheet(pos.xy, params.time);
}
";

const FRAGMENT_ENTRY: &str = r"
var<immediate> u_params: vec4<f32>;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return shade_sheet(pos.xy, u_params.x);
}
";

fn parse(source: &str, caps: Capabilities) -> Result<(naga::Module, naga::valid::ModuleInfo), Box<dyn Error>> {
    let module = wgsl::parse_str(source)?;
    let info = Validator::new(ValidationFlags::all(), caps).validate(&module)?;
    Ok((module, info))
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed={SHEET_PATH}");
    let out = PathBuf::from(env::var("OUT_DIR")?);
    let body = fs::read_to_string(SHEET_PATH)?;

    // 1. WGSL compute (wgpu + browser WebGPU), MSL compute (Metal), HLSL compute (D3D12).
    let wgsl_compute = format!("{body}\n{COMPUTE_UNIFORM_ENTRY}");
    let (compute_mod, compute_info) = parse(&wgsl_compute, Capabilities::empty())?;
    fs::write(out.join("forecast_sheet.wgsl"), &wgsl_compute)?;

    let mut msl_bindings = msl::BindingMap::default();
    msl_bindings
        .insert(ResourceBinding { group: 0, binding: 0 }, msl::BindTarget { buffer: Some(0), ..Default::default() });
    msl_bindings
        .insert(ResourceBinding { group: 0, binding: 1 }, msl::BindTarget { texture: Some(0), ..Default::default() });
    let msl_opts = msl::Options {
        lang_version: (2, 1),
        per_entry_point_map: BTreeMap::from([(
            "cs_main".to_owned(),
            msl::EntryPointResources { resources: msl_bindings, ..Default::default() },
        )]),
        ..Default::default()
    };
    let (msl_src, _) = msl::write_string(&compute_mod, &compute_info, &msl_opts, &msl::PipelineOptions::default())?;
    fs::write(out.join("forecast_sheet.metal"), msl_src)?;

    let mut hlsl_bindings = hlsl::BindingMap::default();
    hlsl_bindings.insert(
        ResourceBinding { group: 0, binding: 0 },
        hlsl::BindTarget {
            space: 0,
            register: 0,
            binding_array_size: None,
            dynamic_storage_buffer_offsets_index: None,
            restrict_indexing: false,
        },
    );
    let hlsl_wgsl = format!("{body}\n{FRAGMENT_HLSL_ENTRY}");
    let (hlsl_mod, hlsl_info) = parse(&hlsl_wgsl, Capabilities::empty())?;
    let hlsl_opts =
        hlsl::Options { shader_model: hlsl::ShaderModel::V6_0, binding_map: hlsl_bindings, ..Default::default() };
    let mut hlsl_src = String::new();
    hlsl::Writer::new(&mut hlsl_src, &hlsl_opts, &hlsl::PipelineOptions::default())
        .write(&hlsl_mod, &hlsl_info, None)?;
    fs::write(out.join("forecast_sheet.hlsl"), hlsl_src)?;

    // 2. Vulkan SPIR-V compute (push constant + storage image).
    let spv_compute = format!("{body}\n{COMPUTE_PUSH_ENTRY}");
    let (spv_mod, spv_info) = parse(&spv_compute, Capabilities::IMMEDIATES)?;
    let words = spv::write_vec(&spv_mod, &spv_info, &spv::Options::default(), None)?;
    let spv_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(out.join("forecast_sheet.spv"), spv_bytes)?;

    // 3. GLSL fragment (WebGL 2 / GL ES 3.0 and desktop GL 3.3).
    let wgsl_frag = format!("{body}\n{FRAGMENT_ENTRY}");
    let (frag_mod, frag_info) = parse(&wgsl_frag, Capabilities::IMMEDIATES)?;
    let pipe = glsl::PipelineOptions {
        shader_stage: ShaderStage::Fragment,
        entry_point: "fs_main".to_owned(),
        multiview: None,
    };
    for (file, version) in [
        ("forecast_sheet_es300.frag", glsl::Version::Embedded { version: 300, is_webgl: true }),
        ("forecast_sheet_gl330.frag", glsl::Version::Desktop(330)),
    ] {
        let mut src = String::new();
        let opts = glsl::Options { version, writer_flags: glsl::WriterFlags::empty(), ..Default::default() };
        glsl::Writer::new(&mut src, &frag_mod, &frag_info, &opts, &pipe, naga::proc::BoundsCheckPolicies::default())?
            .write()?;
        fs::write(out.join(file), src)?;
    }

    Ok(())
}
