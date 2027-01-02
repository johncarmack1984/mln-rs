//! Sets cfg aliases for the backends available on the target platform and
//! enabled by this crate's Cargo features.
//!
//! - `has_metal`: Metal, on Apple platforms.
//! - `has_vulkan`: Vulkan, everywhere except non-macOS Apple platforms and wasm.
//! - `has_d3d12`: D3D12, on Windows.
//! - `has_native_webgpu`: WebGPU (wgpu) outside wasm.
//! - `has_wasm_webgpu`: WebGPU in the browser (wasm).
//! - `has_native_gl`: OpenGL (EGL / WGL) outside wasm.
//! - `has_webgl`: WebGL2 in the browser (wasm).
//! - `has_gl_device`: OpenGL device creation (EGL / WGL; excludes non-macOS
//!   Apple platforms and wasm).
//! - `has_gl_window`: OpenGL window surfaces and overlays (Windows and
//!   non-Apple Unix).
//! - `has_gl_exported`: OpenGL exported rings (Windows and non-Apple Unix).
//! - `has_cache_database`: the SQLite cache database, with the ambient cache
//!   and offline regions (the `sqlite-cache` feature, outside wasm).
//! - `has_memory_cache`: the in-memory ambient cache (`memory-cache` without
//!   `sqlite-cache`, outside wasm).
//! - `has_ambient_cache`: either ambient cache (`sqlite-cache` or
//!   `memory-cache` outside wasm).
//! - `has_any_backend`: at least one graphics backend is available for this
//!   target and feature set.

use std::fmt::Write as _;
use std::path::PathBuf;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    emit_opt_speed_cfg();
    generate_bidi_tables();

    let feature = |name: &str| std::env::var_os(format!("CARGO_FEATURE_{}", name.to_uppercase())).is_some();
    let cfg = |name: &str| std::env::var(format!("CARGO_CFG_{}", name.to_uppercase())).unwrap_or_default();

    let family = cfg("target_family");
    let families: Vec<&str> = family.split(',').collect();
    let apple = cfg("target_vendor") == "apple";
    let macos = cfg("target_os") == "macos";
    let wasm = families.contains(&"wasm");
    let windows = families.contains(&"windows");
    let unix = families.contains(&"unix");

    let non_mobile_apple = !apple || macos;
    let default_non_apple = feature("default_backends") && !apple;

    println!(
        "cargo::rustc-check-cfg=cfg(\
            has_metal, \
            has_vulkan, \
            has_d3d12, \
            has_native_webgpu, \
            has_wasm_webgpu, \
            has_gl, \
            has_native_gl, \
            has_webgl, \
            has_gl_device, \
            has_gl_window, \
            has_gl_exported, \
            has_cache_database, \
            has_memory_cache, \
            has_ambient_cache, \
            has_any_backend\
        )"
    );

    let has_metal = feature("metal") && apple;
    let has_vulkan = ((feature("vulkan") && non_mobile_apple) || default_non_apple) && !wasm;
    let has_d3d12 = feature("d3d12") && windows;
    let has_native_webgpu = feature("webgpu") && !wasm;
    let has_wasm_webgpu = feature("webgpu") && wasm;
    let has_native_gl = ((feature("gl") && non_mobile_apple) || default_non_apple) && !wasm;
    let has_webgl = (feature("gl") || feature("default_backends")) && wasm;
    let has_gl = has_native_gl || has_webgl;

    if has_metal {
        println!("cargo::rustc-cfg=has_metal");
    }
    if has_vulkan {
        println!("cargo::rustc-cfg=has_vulkan");
    }
    if has_d3d12 {
        println!("cargo::rustc-cfg=has_d3d12");
    }
    if has_native_webgpu {
        println!("cargo::rustc-cfg=has_native_webgpu");
    }
    if has_wasm_webgpu {
        println!("cargo::rustc-cfg=has_wasm_webgpu");
    }
    if has_gl {
        println!("cargo::rustc-cfg=has_gl");
    }
    if has_native_gl {
        println!("cargo::rustc-cfg=has_native_gl");
        println!("cargo::rustc-cfg=has_gl_device");
    }
    if has_webgl {
        println!("cargo::rustc-cfg=has_webgl");
    }
    if (feature("gl") || default_non_apple) && (windows || (unix && !apple)) {
        println!("cargo::rustc-cfg=has_gl_window");
        println!("cargo::rustc-cfg=has_gl_exported");
    }
    if feature("sqlite_cache") && !wasm {
        println!("cargo::rustc-cfg=has_cache_database");
    }
    if feature("memory_cache") && !feature("sqlite_cache") && !wasm {
        println!("cargo::rustc-cfg=has_memory_cache");
    }
    if (feature("sqlite_cache") || feature("memory_cache")) && !wasm {
        println!("cargo::rustc-cfg=has_ambient_cache");
    }
    if has_metal || has_vulkan || has_d3d12 || has_native_webgpu || has_wasm_webgpu || has_gl {
        println!("cargo::rustc-cfg=has_any_backend");
    }
}

/// Generates compact `Bidi_Class` (Structure-of-Arrays `[u32]` starts +
/// `[BidiClass]` values) and `Bidi_Mirroring_Glyph` (`[(u16, u16)]`) tables
/// into `OUT_DIR/bidi_tables.rs` from `unicode-bidi` and
/// `unicode-bidi-mirroring`, avoiding their larger upstream tables in targets.
fn generate_bidi_tables() {
    let mut starts = Vec::new();
    let mut values = Vec::new();
    let mut last = None;
    let mut mirrors: Vec<(u16, u16)> = Vec::new();
    for cp in 0_u32..=0x10_FFFF {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let cls = unicode_bidi::bidi_class(c);
        if last != Some(cls) {
            starts.push(cp);
            values.push(cls);
            last = Some(cls);
        }
        if let Some(mirrored) = unicode_bidi_mirroring::get_mirrored(c) {
            let from = u16::try_from(cp).expect("Bidi_Mirroring_Glyph source fits in BMP");
            let to = u16::try_from(u32::from(mirrored)).expect("Bidi_Mirroring_Glyph target fits in BMP");
            // unicode-bidi-mirroring's reverse lookup binary-searches an unsorted
            // column, so symmetrize from its sorted forward pairs.
            mirrors.push((from, to));
            mirrors.push((to, from));
        }
    }
    mirrors.sort_unstable();
    mirrors.dedup();

    let mut out = String::from(
        "use unicode_bidi::BidiClass::{\n\
         \x20   AL, AN, B, BN, CS, EN, ES, ET, FSI, L, LRE, LRI, LRO, NSM, ON, PDF, PDI, R, RLE, RLI, RLO, S, WS,\n\
         };\n\n",
    );
    let _ = writeln!(out, "static BIDI_CLASS_STARTS: [u32; {}] = [", starts.len());
    for &cp in &starts {
        if cp > 0xFFFF {
            let _ = writeln!(out, "    0x{:02x}_{:04x},", cp >> 16, cp & 0xFFFF);
        } else {
            let _ = writeln!(out, "    0x{cp:04x},");
        }
    }
    let _ = writeln!(out, "];\n\nstatic BIDI_CLASS_VALUES: [BidiClass; {}] = [", values.len());
    for cls in &values {
        let _ = writeln!(out, "    {cls:?},");
    }
    let _ = writeln!(out, "];\n\npub(super) static BIDI_MIRRORING_GLYPH: [(u16, u16); {}] = [", mirrors.len());
    for (from, to) in mirrors {
        let _ = writeln!(out, "    (0x{from:04x}, 0x{to:04x}),");
    }
    out.push_str("];\n");

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set by Cargo"));
    std::fs::write(out_dir.join("bidi_tables.rs"), out).expect("write bidi_tables.rs");
}

/// Enables `cfg(mln_opt_speed)` under `opt-level = "s" | "z"` on `rustc` 1.101+,
/// where `#[optimize(speed)]` is stable.
fn emit_opt_speed_cfg() {
    println!("cargo::rustc-check-cfg=cfg(mln_opt_speed)");
    println!("cargo::rerun-if-env-changed=OPT_LEVEL");
    if !matches!(std::env::var("OPT_LEVEL").as_deref(), Ok("s" | "z")) {
        return;
    }
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let Ok(out) = std::process::Command::new(rustc).arg("--version").output() else {
        return;
    };
    let ver = String::from_utf8_lossy(&out.stdout);
    let mut nums = ver.split_whitespace().nth(1).unwrap_or_default().split('.').filter_map(|p| p.parse::<u32>().ok());
    if let (Some(major), Some(minor)) = (nums.next(), nums.next())
        && (major, minor) >= (1, 101)
    {
        println!("cargo::rustc-cfg=mln_opt_speed");
    }
}
