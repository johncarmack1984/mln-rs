//! Links the browser build's module with a stack the size of the threads'
//! that other builds parse on (`mln_engine::exec::thread::STACK_SIZE`): JSON and the
//! expressions built from it recurse as deep as their input nests, and the
//! browser's instance parses on its one thread (`src/parse_thread.rs`).
//!
//! Also sets the cfgs of the capabilities that the build carries on its target:
//!
//! - `backend_metal`: Metal, on Apple platforms.
//! - `backend_vulkan`: Vulkan, everywhere but Apple platforms other than macOS
//!   and the browser.
//! - `backend_d3d12`: D3D12, on Windows.
//! - `backend_gl`: OpenGL through EGL on Linux, FreeBSD, macOS (via ANGLE),
//!   Android and `OpenHarmony`, and through WGL on Windows.
//! - `backend_webgl`: WebGL2 in the browser.
//! - `backend_webgpu`: WebGPU in the browser.
//! - `has_cache_database`: SQLite cache database and offline regions.
//! - `has_unix_window`: Xlib and Wayland window targets on Unix desktops.
//! - `has_window_surface`: platform window or layer targets (`CAMetalLayer`,
//!   Win32, Xlib, Wayland, Android, or `OpenHarmony`).
//! - `has_borrowed_rings`: borrowed host texture ring targets.
//! - `has_exported_rings`: library-allocated exported texture ring targets.
//! - `has_acquired_frames`: frame acquisition from borrowed or exported rings.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");

    let feature =
        |name: &str| std::env::var_os(format!("CARGO_FEATURE_{}", name.to_uppercase().replace('-', "_"))).is_some();
    let cfg = |name: &str| std::env::var(format!("CARGO_CFG_{}", name.to_uppercase())).unwrap_or_default();
    let family = cfg("target_family");
    let families: Vec<&str> = family.split(',').collect();
    let os = cfg("target_os");
    let env = cfg("target_env");
    let apple = cfg("target_vendor") == "apple";
    let macos = os == "macos";
    let wasm = families.contains(&"wasm");
    let windows = families.contains(&"windows");
    let unix = families.contains(&"unix");
    let ptr64 = cfg("target_pointer_width") == "64";
    let non_mobile_apple = !apple || macos;
    let default_non_apple = feature("default-backends") && !apple;

    let backend_metal = feature("metal") && apple;
    let backend_vulkan = ((feature("vulkan") && non_mobile_apple) || default_non_apple) && !wasm;
    let backend_d3d12 = feature("d3d12") && windows;
    let backend_gl = ((feature("gl") && (windows || (unix && non_mobile_apple)))
        || (default_non_apple && (windows || unix)))
        && !wasm;
    let backend_webgl = (feature("gl") || feature("default-backends")) && wasm;
    let backend_webgpu = feature("webgpu") && wasm;
    let has_cache_database = feature("sqlite-cache") && !wasm;
    let has_unix_window = unix && !apple && os != "android" && env != "ohos";
    let has_window_surface = backend_metal || has_unix_window || (windows && ptr64) || os == "android" || env == "ohos";
    let has_borrowed_rings = backend_metal || backend_vulkan || backend_d3d12 || backend_gl || backend_webgl;
    let has_exported_rings = !wasm && (backend_metal || backend_vulkan || backend_d3d12 || backend_gl);
    let has_acquired_frames = has_borrowed_rings || has_exported_rings;

    let cfgs = [
        ("backend_metal", backend_metal),
        ("backend_vulkan", backend_vulkan),
        ("backend_d3d12", backend_d3d12),
        ("backend_gl", backend_gl),
        ("backend_webgl", backend_webgl),
        ("backend_webgpu", backend_webgpu),
        ("has_cache_database", has_cache_database),
        ("has_unix_window", has_unix_window),
        ("has_window_surface", has_window_surface),
        ("has_borrowed_rings", has_borrowed_rings),
        ("has_exported_rings", has_exported_rings),
        ("has_acquired_frames", has_acquired_frames),
    ];
    let names: Vec<&str> = cfgs.iter().map(|(name, _)| *name).collect();
    println!("cargo::rustc-check-cfg=cfg({})", names.join(", "));
    for (name, enabled) in cfgs {
        if enabled {
            println!("cargo::rustc-cfg={name}");
        }
    }
    if wasm {
        println!("cargo::rustc-link-arg-cdylib=-zstack-size=2097152");
    }
}
