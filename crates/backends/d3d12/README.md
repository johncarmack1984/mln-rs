# mln-rs-d3d12

> **Warning: this is an internal crate of
> [mln-rs](https://crates.io/crates/mln-rs).** It is published only because
> mln-rs depends on it, and its API can change in any release without notice.
> Depend on [`mln-rs`](https://crates.io/crates/mln-rs) instead: it re-exports
> this crate as `mln_rs::mln_d3d12`.

This Windows backend implements mln-rs's GPU interface through the `windows`
crate. For each shader variant it generates HLSL declarations from the program's
bindings and vertex layout, prepends the variant's defines, and compiles the
HLSL 2021 stages to Shader Model 6.0 DXIL with DXC. Compiled programs are shared
across devices in the process. With a disk cache enabled, later runs can load
each stage by source, compiler arguments and DXC versions.

Ship `dxcompiler.dll` 1.8.2502 or later for built-in DXIL signing. Older
versions need `dxil.dll` alongside the compiler. The backend looks beside the
executable or DLL containing mln-rs first, then on the DLL search path.

Plugins targeting D3D12 must supply `hlsl` in their program descriptors. See
`mln_plugin::HlslSource` for the generated shader interface. Hosts that compile
their own overlay shaders through `ShaderCompiler::compile_hlsl` use HLSL 2018
and supply their own declarations and entry points.

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
