# mln-rs-glsl

Offline Vulkan shader compiler for [mln-rs](https://github.com/maplibre/mln-rs).
Plugin build tools can call `mln_glsl::compiler::compile_plugin` with the
plugin's program descriptor, GLSL stages and sets of mesh defines. The
[generator guide](../../../tools/spirv/README.md) describes the SDK tools and
how to bundle the resulting SPIR-V. Use the same release as the plugin SDK.

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
