# Sprite providers

Register a sprite plugin to use its collections in a style. Only the built-in
`font` collection requires
[experimental style extensions](experimental-style.md).

A name identifies one image with one layout box. A thousand features using
`status:live` share a picture and animation phase. Adding an image with that
name overrides the collection. Removing the override reveals the collection
again.

For cameras, video and other externally clocked sources, use the
[map's image frame API](../crates/core/engine/src/map/map.rs). It accepts CPU
pixels and native GPU image regions and can publish images and geographic
sources together. Only dynamic images registered by the app accept these
updates.

## Style

Ordinary sheets and typed collections share the same list. Use unqualified names
for the `default` collection. This example assumes the app has registered the
`svg` and `pulse` plugins and enabled experimental styles for `font`.

```json
{
  "font-faces": { "Signs": "https://example.org/signs.woff2" },
  "sprite": [
    { "id": "default", "url": "https://example.org/sheet" },
    {
      "id": "routes",
      "org.maplibre.mlnrs:type": "font",
      "org.maplibre.mlnrs:font": "Signs",
      "org.maplibre.mlnrs:assets": { "express": "A12", "rail": "train" }
    },
    {
      "id": "places",
      "org.maplibre.mlnrs:type": "svg",
      "url": "https://example.org/icons/{name}.svg",
      "org.maplibre.mlnrs:options": { "size": 32 },
      "org.maplibre.mlnrs:assets": {
        "park": { "url": "https://example.org/tree.svg" }
      }
    },
    {
      "id": "status",
      "org.maplibre.mlnrs:type": "pulse",
      "org.maplibre.mlnrs:assets": { "live": { "period-ms": 1200 } }
    }
  ]
}
```

Use `"icon-image": "routes:express"`, `["image", "status:live"]` or a
data-driven name as usual. A collection ID has one owner. An unknown type
produces a diagnostic and the entry is skipped. Its URL is never tried as a
sheet.

The host indexes the names once. For plugin entries, each named asset is an
object with an optional `url` and provider-specific options. An optional
`org.maplibre.mlnrs:options` object on the collection supplies default options
for template-resolved names and merges beneath per-asset options. A named entry
completely replaces the template. An unmatched name can use the collection URL
with `{name}` escaped as one safe path component. The host rejects traversal
components. No URL means no fetch. This gives the host enough information to
apply resource policy, share downloads and enumerate explicit URLs for offline
use. Template expansions require actual names.

## Font images

A font collection shapes a single line of text, up to 256 UTF-8 bytes, as one
icon. Provide `org.maplibre.mlnrs:assets` to map explicit alias names to text,
or omit it to shape any requested local name directly (for example,
`"shields:shield|US:I|90"` with a data-driven `icon-image` expression). The
renderer shapes the whole string using the named family's declared faces,
ranges, font settings and language. A ligature, a combining sequence or several
glyphs can all form one icon. A missing glyph or a run with no ink leaves the
image missing. No system font substitutes for an undeclared face.

The icon uses 24 logical pixels per em at `icon-size: 1`. Monochrome glyphs form
a single distance field for tint and halo. Runs with color glyphs use RGBA with
the face palette, its static overrides and black for foreground.

## Example SVG plugin

Register `mln_vector_sprites::register(&mut builder)?` or load the
[standalone SVG module](../ffi/plugin-c/examples/vector_sprites.rs). An asset
takes a `url` or an `inline` SVG document, and an optional `size` (`1..=1024`)
that scales the SVG's longest side to that logical pixel size while preserving
its aspect ratio. Documents are static, limited to 1 MiB, and cannot fetch other
images. The plugin rasterizes at the requested density, up to 8× and 1024 pixels
per side.

## Writing a provider

Register a [`SpritePlugin`](../crates/plugin-sdk/src/sprite.rs) with
`RegistryBuilder::add_sprite_plugin` or through the standalone plugin registrar.
The [SVG provider](../crates/plugins/vector-sprites/src/lib.rs) returns pixels.
The [animated marker example](../ffi/plugin-c/examples/dynamic_test_plugin.rs)
shows both GPU and CPU animation.

`prepare` runs on a worker. It receives the local name, JSON options without the
URL, optional file bytes and the requested density. The renderer uses display
scale and drawn size, including fitted icons. A provider can cap density. Return
the actual pixel ratio and keep the logical dimensions (physical size divided by
pixel ratio) and SDF mode stable across densities. The host keeps the higher
resolution until eviction. File inputs and options are limited to 4 MiB each.
Outputs must be nonempty, at most 4096 pixels on each side, with at most 64 MiB
of pixels or recipe bytes.

- `PreparedSprite::Pixels` supplies top-first premultiplied RGBA8 with distance
  in alpha for an SDF.
- `PreparedSprite::Render` supplies a portable recipe for `create_instance`. The
  worker and renderer may be separate Wasm instances. The host can recreate the
  renderer instance from this recipe after device loss.

A `SpriteInstance` lives on one renderer. Each successful `render` records draws
or writes one complete pixel buffer. Use `cx.resources()` to create programs,
buffers, textures and meshes. `cx.draw` draws in image-local clip space (+Y up),
in order over transparent black, with depth and clipping off. Use interpolated
coordinates for effects. The private single-sample RGBA8 target feeds all atlas
pages and standalone bindings by GPU copies. `cx.write_pixels` supplies the CPU
equivalent.

Use `cx.time_point_ns().unwrap_or(0)` to sample the map clock. Call
`request_repaint()` for the next display frame or `request_repaint_after_ns` for
a deadline. The earliest request wins. A still capture ignores future wakeups.
Offscreen sprites stop scheduling frames. The renderer samples overdue
animations when they return. With no repaint request, the last picture remains
available to new consumers. A failed render stops the animation and keeps the
last good picture, or resolves as missing if there is none.

A layer's `style_image_info`, `style_image_pixels` and `style_image_texture`
lookups create demand and return `None` while loading. The host remembers a
layer's requested images across frames until `style_image_version` changes or
the layer is hidden or removed, so layers may cache both missing lookups and
resolved textures keyed by `(name, style_image_version)`. Reacquire a cached
texture when `style_image_version` changes. Frame updates preserve the
registration and version. `style_image_pixels` returns `None` for dynamic images
even while paused.

The [standalone ABI](../ffi/c/include/maplibre_plugin_abi.h) uses the same
worker and renderer split. Register a provider with `REGISTER_SPRITE` and
implement `SPRITE_PREPARE`. Recipes also require `SPRITE_CREATE_INSTANCE`,
`SPRITE_RENDER` and `SPRITE_DESTROY_INSTANCE`. Draw and resource handles
borrowed by a render are valid only during that call.
