# Experimental style extensions

mln-rs extends the
[MapLibre Style Spec](https://maplibre.org/maplibre-style-spec/) with optional
properties and values that may change or disappear. The demo apps enable them.

In your app, call `RegistryBuilder::enable_experimental_style()` in Rust or
`mln_registry_builder_enable_experimental_style()` in C before building the
registry. This enables the extensions for every map that uses the registry.
Register plugins separately.

Without opt-in, the renderer warns and skips experimental properties when
loading a style. Adding a layer with one of those properties or setting one
through the API returns an error.

## Font sprites

The built-in [`font` sprite collection](sprite-providers.md#font-images) shapes
a string as one icon. Plugin sprite collections work independently of this
opt-in once the app registers the plugin.

## Label fonts

Set font options alongside `url` in a `font-faces` file entry. This example
requests equal-width digits (`tnum`), a slashed zero (`zero`) and a weight of
550 (`wght`) from a variable font.

```json
{
  "font-faces": {
    "Numbers": [
      {
        "url": "https://example.com/numbers.woff2",
        "org.maplibre.mlnrs:font-feature-settings": { "tnum": 1, "zero": 1 },
        "org.maplibre.mlnrs:font-variation-settings": { "wght": 550 }
      }
    ]
  }
}
```

Use `"text-font": ["Numbers"]` in the symbol layer's `layout`. OpenType feature
and variation tags are case-sensitive and four characters long. Set a feature to
`0` to disable it or omit it to keep its default. For variable fonts, the
renderer clamps each axis to the font's range and ignores unsupported axes.

For color fonts, `org.maplibre.mlnrs:base-palette` selects a palette by
zero-based index (default `0`) or by background (`"light"` or `"dark"`). Use
`org.maplibre.mlnrs:override-colors` on a font face to set static defaults.
`text-color` supplies the OpenType foreground (`0xFFFF`, opaque black by
default). It affects only the parts of a color glyph that use that foreground.

A symbol layer can override individual CPAL entries with color expressions in
`org.maplibre.mlnrs:text-override-colors`. A `format` section can replace an
entry for its own text. Omitted entries inherit from the layer, then the face,
then the selected palette. In this example the route determines the border,
hover changes the cap, and the second shield has a gold border.

```json
{
  "font-faces": {
    "Shields": [
      {
        "url": "https://example.com/shields.ttf",
        "org.maplibre.mlnrs:override-colors": { "0": "#fffbd2" }
      }
    ]
  },
  "layers": [
    {
      "id": "routes",
      "type": "symbol",
      "source": "routes",
      "layout": {
        "text-font": ["Shields"],
        "text-field": [
          "format",
          ["get", "route"],
          {},
          ["get", "connection"],
          { "org.maplibre.mlnrs:text-override-colors": { "2": "#ffb321" } }
        ]
      },
      "paint": {
        "text-color": "#1b2448",
        "org.maplibre.mlnrs:text-override-colors": {
          "1": [
            "case",
            ["boolean", ["feature-state", "hover"], false],
            "#ffb321",
            "#e0375c"
          ],
          "2": ["get", "route_color"]
        },
        "org.maplibre.mlnrs:text-override-colors-transition": {
          "duration": 300
        }
      }
    }
  ]
}
```

Keys are zero-based entries in the selected palette. Use decimal `0` through
`65534` without leading zeros on faces, layers and sections. A layer and all its
sections can override up to three distinct indices in total, excluding static
face defaults and the foreground. A fourth index invalidates the property being
set. Loading a style skips that property with a warning. A live edit returns an
error and keeps the previous value. Section expressions evaluate with
`text-field` during layout. Layer paint supports feature state and transitions.
Changing a color reuses rasterized coverage. Adding or removing a key changes
layout immediately. Only keys present on both sides of a paint edit interpolate.

COLR glyphs that need more than 15 image planes or isolated compositing of
dynamic colors retain the selected palette, static face overrides and a black
foreground. Embedded bitmap strikes keep their own colors.

## Label language

Set `org.maplibre.mlnrs:text-language` in a symbol layer's `layout` to the BCP
47 language tag of the label. For example, a font can draw the same character
differently for Japanese (`ja`) and Simplified Chinese (`zh-Hans`).

```json
{
  "text-field": ["get", "name"],
  "org.maplibre.mlnrs:text-language": ["get", "language"]
}
```

Omit the property or use an empty string to inherit the map's text language. The
tag selects localized forms in shaped text and in glyphs drawn individually from
local fonts. It doesn't translate the label. Glyph PBFs already contain the
rendered forms, so the tag has no effect on them.

## Symbol collisions

To let pins overlap street names while keeping the pins apart, set
`org.maplibre.mlnrs:symbol-collision-groups` to `["pins"]` in the pin layer's
`layout`. Leave street names in the default group.

Symbols can collide only if they share a group. Layers that omit the property
belong to `["default"]`. Use `["pins", "default"]` to check against both groups
or `[]` to disable collisions. The list applies to the whole layer and can vary
with `zoom` or `global-state`.

## Elevated lines

For a steep or vertical track with heights from GeoJSON or MLT, set
`org.maplibre.mlnrs:line-pitch-alignment` to `"viewport"` in the line layer's
`layout`. This keeps the line facing the screen. The default, `"map"`, keeps its
width in the map plane.

GeoJSON ignores Z coordinates by default. Set `heightMode` on the source to
`"ground"` for heights above terrain or `"absolute"` for heights above zero,
both in meters.

## Roofs

In a `fill-extrusion` layer's `layout`, `fill-extrusion-roof-shape` also accepts
`side_hipped`, `side_half_hipped`, `double_saltbox`, `quadruple_saltbox`, `cone`
and `onion`. You can read these directly from a feature with
`["get", "roof_shape"]`. Without opt-in, the renderer treats them as unknown
shapes and falls back to a flat roof unless you supply another default.

For `side_hipped` and `side_half_hipped`, point `fill-extrusion-roof-direction`
toward the hipped end. If you omit the direction, both ends are hipped or
half-hipped.

To orient the ridge relative to the building footprint, set
`org.maplibre.mlnrs:fill-extrusion-roof-orientation` in the same `layout`. Use
`"across"` for the short axis or `"along"` (the default) for the long axis. On
non-rectangular gabled and gambrel roofs, `"along"` follows each wing. If you
read the orientation from a feature, unknown values fall back to `"along"` or
the default you set in a legacy function. An explicit numeric
`fill-extrusion-roof-direction` takes precedence.

## Ground lighting

Set `org.maplibre.mlnrs:ground-lighting-mix` in the style's `light` object to
control how strongly the light affects the ground, from `0` (off, the default)
to `1` (full strength). Lighting follows the slope of the terrain or the
curvature of the globe.

- `background`, `fill`, `line`, `raster`, `hillshade` and `color-relief` layers
  inherit the ground setting.
- `circle`, `heatmap` and `symbol` layers default to `0`.

Override either default in the layer's `paint` with
`org.maplibre.mlnrs:<type>-lighting-mix`. For example, set
`org.maplibre.mlnrs:line-lighting-mix` to `0` to keep a route bright on shaded
slopes.

When a blend mode other than `normal` combines terrain layers with different
lighting mixes, the renderer lights each layer as flat ground before blending.

## Globe lighting and atmosphere

Set `light.anchor` to `"org.maplibre.mlnrs:planet"` to keep the sun fixed
relative to Earth as the camera moves. Specify `light.position` as seen from 0°
latitude, 0° longitude. The renderer also uses the corresponding local light
direction in Mercator.

To give the globe a bright rim and a blue halo while keeping haze over the map
faint, set `sky` at the style root.

```json
{
  "sky": {
    "atmosphere-blend": 0.25,
    "org.maplibre.mlnrs:atmosphere-rim-blend": 1,
    "org.maplibre.mlnrs:atmosphere-halo-color": "rgba(96, 168, 255, 0.5)",
    "org.maplibre.mlnrs:atmosphere-halo-size": 0.1
  }
}
```

The rim inherits `atmosphere-blend` unless you override it. The halo is
transparent by default. Its size is a fraction of the globe's radius, from `0`
to `0.5` (default `0.08`).

## Shared render targets

To let a plugin process several layers together, declare a named target at the
style root with `"org.maplibre.mlnrs:targets": [{"id": "roads"}]`. Set
`"org.maplibre.mlnrs:destination-target": "roads"` directly on each layer that
should draw into it.

Those layers draw offscreen even if no plugin reads the target. See the
[image processing example](../crates/plugins/image-process/README.md) for a
style that blurs the roads and draws the result back onto the map.
