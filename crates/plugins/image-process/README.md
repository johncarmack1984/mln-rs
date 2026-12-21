# mln-rs-image-process

The `org.maplibre.mlnrs.plugin.image-process` layer type for
[mln-rs](https://crates.io/crates/mln-rs), and the style members that feed it: a
style declares shared targets at its root and draws layers of any type into one
instead of the map, and an image-process layer reads a target through spatial
filters, color/coverage operations, procedural gradients/noise, and combinations
with other targets, and draws the result over the map in its place, or into a
target of its own.

The host enables experimental style features to use core shared targets and
registers this plugin for the image-process layer, its source and operations. It
passes the registry to `mln_rs::Context::with_registry`.

```rust,ignore
let mut builder = mln_rs::mln_engine::RegistryBuilder::new();
mln_rs::mln_builtins::register_builtins(&mut builder)?;
builder.enable_experimental_style();
mln_image_process::register(&mut builder)?;
let registry = builder.build();
```

This style draws a glow under its roads.

```json
{
  "org.maplibre.mlnrs:targets": [{ "id": "roads" }],
  "layers": [
    {
      "id": "roads-glow-source",
      "type": "line",
      "source": "roads",
      "org.maplibre.mlnrs:destination-target": "roads",
      "paint": { "line-width": 6 }
    },
    {
      "id": "roads-glow",
      "type": "org.maplibre.mlnrs.plugin.image-process",
      "org.maplibre.mlnrs.plugin:source-target": "roads",
      "org.maplibre.mlnrs.plugin:operations": [
        { "type": "blur", "size": 5 },
        { "type": "color", "color": "#ffd040" }
      ]
    }
  ]
}
```

## Members

| member                                    | where                  | value                                                                                                                                                                                                                                                      |
| ----------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `org.maplibre.mlnrs:targets`              | the style's root       | `[{"id": <name>, "precision": "standard" \| "high", "max-scale": <number >= 0.125>}, ...]`: offscreen targets (default `standard` 8-bit, uncapped at native device resolution; `max-scale` caps texels per logical pixel to `min(pixel_ratio, max-scale)`) |
| `org.maplibre.mlnrs:destination-target`   | any layer              | the target it draws into instead of the map                                                                                                                                                                                                                |
| `org.maplibre.mlnrs.plugin:source-target` | an image-process layer | the target it reads (optional when `org.maplibre.mlnrs.plugin:operations` begins with `gradient`)                                                                                                                                                          |
| `org.maplibre.mlnrs.plugin:operations`    | an image-process layer | what it does to what it reads, in order                                                                                                                                                                                                                    |

A target holds what the layers drawn into it draw in the frame, wherever they
are among the layers. A layer of 3D geometry, one whose blend reads what is
behind it, and one whose route would make a target read what it draws draw on
the map instead, with a warning. Over terrain, a layer drawn into a target draws
flat, without draping. A `high` target is of 8 bits a channel where the device
can't draw into half floats.

## Operations

Each operation is an object with a `type` and its parameters. Numeric, color,
and 2D vector (`[x, y]`) parameters accept camera/zoom/global-state expressions
(evaluated once per frame). Operations act on premultiplied colors whose alpha
is their coverage; coverage and factor parameters are in `0–1`, and sizes and
offsets are in logical pixels. Pixels outside the viewport clamp to its edges.

### Spatial filters

| type        | parameters                      | effect                                                                                                          |
| ----------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `blur`      | `size` (0–512)                  | separable Gaussian blur with standard deviation `size`; wide blurs halve iteratively with variance compensation |
| `sharpen`   | `size`, `amount` (default `1`)  | unsharp mask pushing each pixel `amount` away from its Gaussian blur of standard deviation `size`               |
| `high-pass` | `size`                          | coverage beyond a Gaussian blur of standard deviation `size` (inner edge highlight)                             |
| `convolve`  | `kernel` (9, 25, or 49 numbers) | 3×3, 5×5, or 7×7 row-major convolution in logical pixel steps                                                   |
| `dilate`    | `size` (0–64)                   | separable square morphological dilation growing shapes by `size`                                                |
| `erode`     | `size` (0–64)                   | separable square morphological erosion shrinking shapes by `size`                                               |
| `offset`    | `translate` (`[x, y]`)          | shifts the image by `[x, y]` right and down                                                                     |

### Pointwise operations

Consecutive pointwise operations fuse into a single GPU pass (up to 8 per pass,
with at most one `ramp` and one `combine` target per pass).

| type        | parameters                                                                                                                                                       | effect                                                                                                                                                                                                          |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `threshold` | `cutoff` (0–1, default `0.5`)                                                                                                                                    | coverage above `cutoff` made whole and below it none, antialiased over an edge centered on `cutoff`                                                                                                             |
| `invert`    | —                                                                                                                                                                | replaces coverage with `1 - a`                                                                                                                                                                                  |
| `color`     | `color` (color)                                                                                                                                                  | paints every pixel `color`, keeping its coverage                                                                                                                                                                |
| `opacity`   | `value` (0–1)                                                                                                                                                    | scales coverage by `value`                                                                                                                                                                                      |
| `luminance` | —                                                                                                                                                                | sets coverage from Rec.709 luminance, painted white                                                                                                                                                             |
| `ramp`      | `stops` (1–8 `[coverage, color]` pairs)                                                                                                                          | maps coverage through ordered premultiplied color stops                                                                                                                                                         |
| `bands`     | `count`, `width` (0–1, default `0.5`)                                                                                                                            | turns coverage into `count` antialiased contour stripes of duty cycle `width`                                                                                                                                   |
| `gradient`  | `kind` (`"linear"` \| `"radial"`, default `"linear"`), `center` (`[x, y]`, default `[0, 0]`), `angle` / `length` (linear), `radius` (radial)                     | replaces coverage with a viewport-space linear or radial gradient; when `gradient` is the first operation, `org.maplibre.mlnrs.plugin:source-target` may be omitted (starting from solid white)                 |
| `noise`     | `size`, `amount` (0–1), `speed` (default `0`), `anchor` (`"adaptive"` \| `"map"` \| `"viewport"`, default `"adaptive"`), `reference-zoom` (required for `"map"`) | perturbs coverage with gradient noise anchored to the map (`adaptive` cross-fading octaves across zooms, or `map` fixed at `reference-zoom`) or `viewport`; positive `speed` animates via the map's frame clock |
| `combine`   | `target`, `mode` (default `"multiply"`)                                                                                                                          | combines with another shared target: `multiply`, `subtract`, `max`, `min`, `over`, or `under`                                                                                                                   |

Without operations, a layer draws its source target as it is.

With experimental features disabled, the renderer warns and skips target
declarations and destinations when loading a style. Layers draw on the map. With
the flag enabled, the renderer honors destinations even without this plugin. A
missing plugin leaves out the image-process layers that read them.

Its code is under the root license ([LICENSE.md](LICENSE.md)).

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
