//! Links the browser build's module with a stack the size of the threads'
//! that other builds parse on (`mln_engine::exec::thread::STACK_SIZE`): JSON and the
//! expressions built from it recurse as deep as their input nests, and the
//! browser's instance parses on its one thread (`src/parse_thread.rs`).
//!
//! Also sets the cfgs of the native backends that the build draws with: a
//! backend's feature, on a platform that has the backend.
//!
//! - `backend_metal`: Metal, on Apple platforms.
//! - `backend_vulkan`: Vulkan, everywhere but Apple platforms other than macOS
//!   and the browser.
//! - `backend_d3d12`: D3D12, on Windows.
//! - `backend_gl`: OpenGL through EGL on Linux, FreeBSD, macOS (via ANGLE),
//!   Android and `OpenHarmony`, and through WGL on Windows.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");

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
    println!("cargo::rustc-check-cfg=cfg(backend_metal, backend_vulkan, backend_d3d12, backend_gl, backend_webgl)");
    if feature("metal") && apple {
        println!("cargo::rustc-cfg=backend_metal");
    }
    if ((feature("vulkan") && non_mobile_apple) || default_non_apple) && !wasm {
        println!("cargo::rustc-cfg=backend_vulkan");
    }
    if feature("d3d12") && windows {
        println!("cargo::rustc-cfg=backend_d3d12");
    }
    if ((feature("gl") && (windows || (unix && non_mobile_apple))) || (default_non_apple && (windows || unix))) && !wasm
    {
        println!("cargo::rustc-cfg=backend_gl");
    }
    if (feature("gl") || feature("default_backends")) && wasm {
        println!("cargo::rustc-cfg=backend_webgl");
    }
    if wasm {
        println!("cargo::rustc-link-arg-cdylib=-zstack-size=2097152");
    }
}
