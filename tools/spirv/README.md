# Vulkan shader generation

Vulkan loads precompiled SPIR-V from the program descriptor. Each published
crate ships its own packs inside its `.crate` archive (`package.include`); in
the repository, the generated `.br` and `.spv` files are gitignored and built
locally by `mise` (`deps:spirv`).

Install the SPIR-V toolchain (`glslc`, `spirv-opt`, `spirv-val`) once with
`mise bootstrap packages apply`. Any `mise run` or `mise exec` command then
builds and refreshes the packs automatically when GLSL sources or program
layouts change. To regenerate manually and run the freshness checks:

```sh
mise run generate:spirv
cargo nextest run -p mln-rs-spirv -p mln-rs-vulkan -p mln-rs-glsl
```

The generator targets Vulkan 1.0, canonicalizes IDs so similar stages compress
together, and validates each module. Each driver compiles the portable modules
for its GPU when building pipelines. Device-specific pipeline caches stay local.

## Plugin SDK

`ProgramDesc.spirv` replaces `glsl` for Vulkan. Rebuild native and WebAssembly
plugins with the matching SDK. The JSON descriptor carries the pack as a
base64-encoded string. `glsl_es` still supplies OpenGL and WebGL.

Add `mln-rs-glsl` at the SDK's version to your build tool. Pass the program
descriptor with `spirv: None`, the Vulkan GLSL stages, and every combination of
`MeshDesc.extra_defines` the plugin will request. The compiler generates
Mercator and globe modules with and without terrain. For example, a plugin with
an optional shadow pass and a depth pass can generate its pack with

```rust
let pack = mln_glsl::compiler::compile_plugin(
    &desc,
    vertex,
    fragment,
    &[&[], &["SHADOWS"], &["DEPTH_ONLY"]],
)?;
std::fs::write("src/shader.br", pack)?;
```

Use `&[&[]]` for a program without defines. A valued define such as `"MODE=2"`
must match the value requested at runtime. Pass
`spirv: mln_plugin::program::vulkan_pack(include_bytes!("shader.br"))` in the
plugin's descriptor. The in-tree plugins share their GLSL with OpenGL, so the
generator takes their stages from `glsl_es` during layer initialization.

Ship only validated packs from trusted build tools. A pack binds the compressed
stages to the program's resource layout, input locations and property order. The
loader checks its version, checksum, requested variant, SPIR-V framing,
capabilities and stage entry points. Missing or incompatible modules return a
shader error. A checksum detects accidental changes and does not authenticate
plugin code.

## Variants

Projection, terrain and program defines can change the stage interfaces. Each
combination gets a pair of modules. Paint properties share that pair unless
uniform paint removes a vertex input or resource from the layout. In that case a
separate pair omits those inputs for draws with all properties uniform.
Specialization constant 0 is a 32-bit mask with one bit per property in
declaration order. A set bit selects the uniform. The pipeline supplies a
zero-stride vertex binding for inputs that are still declared but unused by the
specialization.

Keep property guards outside `void main()` for declarations only. Inside `main`,
use a single `#if defined(HAS_UNIFORM_u_color)` or its negation, optionally with
`#else`. The generator also accepts `#ifdef` and `#ifndef`. Declare shared
locals before the guard and assign them in each arm. Put other preprocessor
conditions around the guard. The generator turns these guards into ordinary GLSL
branches for specialization.
