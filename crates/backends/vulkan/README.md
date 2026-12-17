# mln-rs-vulkan

> **Warning: this is an internal crate of
> [mln-rs](https://crates.io/crates/mln-rs).** It is published only because
> mln-rs depends on it, and its API can change in any release without notice.
> Depend on [`mln-rs`](https://crates.io/crates/mln-rs) instead: it re-exports
> this crate as `mln_rs::mln_vulkan`.

The Vulkan backend: mln-rs's GPU interface on Vulkan through `ash`, its shaders,
and the targets that frames are drawn into. It is empty on Apple platforms other
than macOS and in the browser build.

Map programs and plugins supply SPIR-V compiled offline. Published crates ship
their compiled packs so downstream builds need no shader tools; in a checkout of
the repository, `mise bootstrap packages apply` installs `glslc`, `spirv-opt`,
and `spirv-val` and `mise` generates the gitignored packs automatically
([generator guide](../../../tools/spirv/README.md)).

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
