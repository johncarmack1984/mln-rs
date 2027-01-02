# mln-rs in the browser

A demo page that runs mln-rs compiled to `wasm32-unknown-unknown`, with Web
Workers in place of threads. The build uses no atomics or shared memory, so it
needs no COOP/COEP headers. Browsers need `OffscreenCanvas` (Safari 16.4+,
Chromium, Firefox).

## Build and run

.config/mise/config.toml pins the tools: wasm-bindgen-cli, binaryen's
`wasm-opt`, wasm-reshape, Node and pnpm.

```sh
mise install
mise run web:build  # build into dist/
mise run web:dev    # Vite's dev server, from the sources
```

`web:build` builds the wasm modules into web/pkg, then Vite bundles the page
(web/, TypeScript) into dist/. The default `dev-opt` profile builds optimized
code with debug checks and keeps symbol names for debugging and profiling. Use
`--profile dev` for unoptimized debugging, or `--profile release` for the
size-optimized build GitHub Pages deploys. Release builds use the pinned Rust
nightly to rebuild the standard library for size. `mise install` installs that
toolchain and its `rust-src` component.

`pnpm -C examples/web typecheck` checks the page's TypeScript, and
`pnpm -C examples/web test` checks how it tells a mouse wheel from a trackpad
(web/wheel.ts) against each browser's events. No one has tried that with real
mice and trackpads in each browser yet.

Serve dist/ over HTTP and open `index.html`. It takes these URL parameters
(web/url-state.ts):

| Parameter                                | Effect                                                                                                                            |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `style=<key or URL>`                     | a style from [examples/styles.json](../styles.json), or any style URL (default: OpenFreeMap Liberty)                              |
| `probe=<id>`                             | open the Showcases sheet directly on a showcase (e.g. `live-location`, `image-effects`, `true-width`, `open-now`, `roof-gallery`) |
| `lat`, `lon`, `zoom`, `bearing`, `pitch` | the starting camera, unless the URL hash has one (`#zoom/lat/lon[/bearing/pitch]`)                                                |
| `roll`, `fov`                            | camera roll (`-45` to `45` degrees) and vertical field of view (`20` to `70` degrees)                                             |
| `backend=webgpu` or `webgl2`             | the renderer (default: WebGPU where the browser has it)                                                                           |
| `workers=<n>`                            | the number of tile workers (default: up to 4)                                                                                     |
| `width`, `height`, `ratio`               | a fixed map size in CSS pixels, and pixel ratio                                                                                   |
| `compare`                                | overlay MapLibre GL JS's map of the same style, right of a draggable divider                                                      |
| `debug`                                  | the performance strip: frame rate, frame time by phase, draw calls, memory, requests                                              |
| `drape-cap`                              | enable the optional terrain drape GPU memory cap                                                                                  |
| `projection=flat` or `globe`             | Mercator or the globe (handing off to Mercator at zoom 11–12), over the style's                                                   |
| `freeBearing`                            | free bearing on the globe                                                                                                         |
| `label-boxes`, `inspect`                 | label collision boxes and feature inspection on hover or tap                                                                      |
| `tile-borders`, `tile-colors`            | tile boundary outlines and per-zoom tile color overlays                                                                           |
| `lod=gl-js`, `by-size`, or `one-zoom`    | level-of-detail zoom tolerance preset                                                                                             |
| `zoom-tolerance=<n>`, `zoom-shift=<n>`   | custom LOD zoom tolerance (`0`–`8`) and zoom shift (`-3`–`3`)                                                                     |
| `localIdeographFontFamily=false`         | download CJK glyphs rather than draw them with the browser's fonts                                                                |
| `fallbackFontFaces=<json>`               | font files that every font stack falls back to, as a style's `font-faces` entry, unnamed                                          |
| `panic=map` or `panic=tile`              | make the map's or the first tile worker's wasm instance panic at startup, for the check (requires `web:build --gpu-check`)        |

The page draws a React + Tailwind v4 + Radix UI shell over the map: a top-left
Dock that expands into a two-tab Sheet (`Showcases` driven by the shared Rust
definitions in [examples/common](../common), and `Styles` with live map previews
that follow the viewport while open), a top-right instrument column (one-click
Flat / Globe projection icons, a Tools popover for label boxes, inspection,
side-by-side GL JS compare, performance telemetry, and renderer switching, a
Camera popover for the camera's angles, a Level of detail popover for the zoom
tolerance, its presets and the zoom shift, and for tile borders and colors, plus
zoom buttons and a compass), a bottom-left renderer and performance strip, a
collapsible attribution pill, and anchored map popups on taps. Its Satellite 3D
and Liberty 3D are VersaTiles' Satellite and OpenFreeMap's Liberty with
[Mapterhorn](https://mapterhorn.com)'s terrain added once they load, and Liberty
3D with a hillshade of it and a sky (web/styles.ts). Its Blue Marble and Arctic
styles draw NASA GIBS's imagery in `EPSG:4326` and `EPSG:3413`, projections that
the demo registers ([examples/common](../common)). The camera tilts up to 85°,
past the map's default of 60°, to look across terrain.

With **Tools → Inspect** on, hover over a feature to preview it. Click or tap to
pin its details and coordinates. Dismiss the popup to resume live inspection.

## How it runs

```
page (main thread): WebMap: a context, its map and `<canvas>` target
 ├─ shaper module, loaded on demand
 ├─ tile worker 0: TileWorkerHost: parses, lays out and decodes tiles
 ├─ tile worker 1
 ├─ ...
 └─ while the style picker is open:
     └─ preview worker: a WebMap per style, each for its preview's canvas
         └─ tile workers of the previews' own, up to two
```

- The page compiles the wasm module once, instantiates `WebMap` on the main
  thread against its `<canvas>` (so input delivery, `requestAnimationFrame`, and
  canvas presentation stay locked to display VSync), and sends the compiled
  module to its tile workers and the style picker's preview worker. Pointer,
  wheel, keyboard and focus events go straight to `WebMap`'s gesture recognizer
  (`mln_engine::gestures`).
- The map runtime ([web/map-runtime.ts](web/map-runtime.ts)) drives the map
  directly through `mln_engine`: a `Context`, its `Map`, and a canvas render
  target. Work runs in short tasks as it arrives, and each animation frame
  renders when the map has something new to draw.
- Each worker runs its queues and pool tasks in a pump in place of threads, and
  finished fetches, tile replies and tasks are handled as they arrive, and
  retries and revalidations once they're due
  ([crates/core/engine/src/web/pump.rs](../../crates/core/engine/src/web/pump.rs)).
- The map sends work to the tile workers as serialized messages multiplexed over
  `Worker.postMessage` (the map and preview workers spawn their own nested tile
  workers). Large arrays, such as pixels and vertices, are transferred rather
  than copied.
- The style picker's previews are maps like the page's, one per style, in a Web
  Worker of their own (web/preview-worker.ts). The page starts it when the
  picker opens (it spawns its own nested tile workers) and terminates it when it
  closes, so the map's thread does none of their work and a closed picker holds
  no memory. A browser gives a Web Worker only a few WebGL2 contexts (Chromium
  four), so with WebGL2 the previews' maps draw with one, a whole frame at a
  time, and each frame goes to its preview's canvas as a bitmap.
- The module comes in two builds, and a browser downloads only one: WebGPU
  (mln_webgpu), or WebGL2 (mln_gl, the `webgl` feature without the default ones)
  for browsers without a working WebGPU.
- Shaping font faces (complex scripts, right-to-left text) needs HarfRust,
  skrifa and the glyph rasterizer, a large share of the code, so it lives in a
  second module, [ffi/web-shaper](../../ffi/web-shaper). The map loads it the
  first time a style declares `font-faces`. A panic there drops the affected
  text instead of stopping the map.
- Images decode with the browser's decoders, so the module carries none.
- Video sources play in `<video>` elements on the page's thread
  ([web/video.ts](web/video.ts)). The map's players (mln_builtins' `WebPlayers`)
  open each video and receive its frames as ImageBitmaps, which the backend
  copies on the GPU. The `<video>` loads the video itself, from the URLs after
  the runtime's resource transform, so request headers, resource providers and
  the cache don't apply to video, and a video from another origin needs CORS. A
  video that none of its URLs plays fails with a message.
- CJK glyphs are drawn locally with an OffscreenCanvas instead of downloaded, as
  GL JS does with `localIdeographFontFamily`, and so are the glyphs of a style
  without glyph PBFs and those its PBFs lack: in the font stack's families, then
  the browser's `sans-serif` font.
- Resources go through `fetch` and the browser's HTTP cache. The build has no
  SQLite, so there's no cache database, no offline packs and no `mbtiles://`.
- A panic traps the wasm instance it happens in. If that's the map's or a tile
  worker's, the map stops and the page shows the panic message.
- When the browser loses the map's WebGPU device, as when its GPU process
  restarts, the page loads again at the same camera. A second loss within a
  minute counts as no working WebGPU, and the page loads again with WebGL2.

## Size

`mise run web:size` reports how much of the C library's browser package
(`mise run c-web:build`) each crate and function takes, and the module's total
with brotli, and `mise run web:size main` how that changed from another commit.
The package exports the whole C API, so all of it is linked, as for a host that
ships it. `--json <path>` writes a JSON snapshot that can be opened or compared
in the browser demo's size inspector (`size.html`), which published builds
populate with `maplibre_native_c` and `mln_web_shaper`. The task builds the
module as the release build does, keeping the function names that
tools/binary-size reads, and leaves out the name section, which the shipped
module doesn't have. `--module` picks the package's WebGL2 build, the shaper, or
this demo's modules instead.

## Check

`mise run web:check` tests the browser build against the native renderer:

1. It loads views of the render test suite in headless Chromium, through
   Playwright, offline, with every fixture served from the suite's cache
   database.
2. The page reads each frame back from the canvas, in the task that drew it. A
   screenshot won't do, because headless Chromium composites WebGPU canvases as
   white.
3. The native render-test runner renders the same views and compares them with
   the page's frames.

It fails when a frame differs too much, when the page or a worker logs an error,
or when a view's tiles get no worker replies. Two views also drag and pinch the
map over a slow network first, and log the URLs it fetches again
(`crates/core/engine/src/source/tests/fast_camera.rs` tests the gestures' tile
requests on a modeled network). It also runs mln_builtins's conformance cases of
writes from JS arrays, and of writes while the instance's memory grows, on a GPU
of the map's backend, and checks that a panic stops the page, that the GL JS
comparison lines up, and that a video source plays, right side up. The page's
WebGPU frames come from SwiftShader, its WebGL2 ones from the first device
ANGLE's Vulkan finds, and the native ones from lavapipe, which match in most
views. Where lavapipe isn't installed
(`/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`) and `VK_DRIVER_FILES` isn't set,
the native runner draws on the machine's default device, and the check says so.
check/check.mjs documents the options (run `mise run web:build --gpu-check`
first if invoking it directly), and check/views.mjs lists the views.

Last, the check crashes Chromium's GPU process under a map drawn with WebGPU,
and fails unless the page loads again by itself and draws the same frame with
WebGPU, then crashes it again and fails unless the page loads again with WebGL2.

`--browser firefox` or `webkit` runs the check in Playwright's Firefox or WebKit
(`playwright-core install firefox webkit`), and `--channel chrome`, `msedge` or
`moz-firefox` in an installed browser, with `--executable` where Playwright
doesn't find it. Those draw on the machine's GPU, as Chromium does with `--gpu`.
Where the browser has no WebGPU, use `--backend webgl2`.

Before the first run, install the Chromium that the lockfile's playwright-core
pins, and on Linux keep lavapipe installed for the native runner, or point
`VK_DRIVER_FILES` at a Vulkan driver file:

```sh
pnpm -C examples/web install
pnpm -C examples/web exec playwright-core install --no-shell chromium
mise run web:check --filter real-world  # or no filter for every view
```

That install also deletes the browsers in Playwright's cache that no installed
Playwright version uses. `MLN_WEB_CHECK_LOG=1` prints the page's and workers'
consoles. CI runs the check with `--profile release`, once per backend.
