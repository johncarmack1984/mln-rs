# mln-rs-webgpu

> **Warning: this is an internal crate of
> [mln-rs](https://crates.io/crates/mln-rs).** It is published only because
> mln-rs depends on it, and its API can change in any release without notice.
> Depend on [`mln-rs`](https://crates.io/crates/mln-rs) instead: it re-exports
> this crate as `mln_rs::mln_webgpu`.

The browser backend sends batches of rendering commands to WebGPU from Wasm. It
draws to canvases and offscreen textures. Repeated draws can replay as render
bundles. Shaders read the draw index from immediate data when both pass and
bundle encoders support it, or from a dynamic uniform otherwise.

A renderer can use transient storage for its own depth and stencil attachments
while passes clear and discard them. A pass that needs to keep either aspect
switches the attachment to persistent storage. Textures lent by a host must
support storing the frame.

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
