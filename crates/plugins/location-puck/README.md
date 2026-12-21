# mln-rs-location-puck

The `org.maplibre.mlnrs.plugin.location-puck` layer type for
[mln-rs](https://crates.io/crates/mln-rs): a layer without a source that draws a
device's location at one geographic position, a puck with a border, an arrow and
a sector for its heading, a circle for its accuracy in meters, and a shadow.
Every default shape is drawn in its fragment shader, so it needs no images and
stays crisp at any pixel ratio; the center puck and bearing arrow can also be
replaced with style images (RGBA, SDF, or dynamic GPU textures).

An app adds it to the registry it starts its context with
(`mln_rs::Context::with_registry`):

```rust,ignore
let mut builder = mln_rs::mln_engine::RegistryBuilder::new();
mln_rs::mln_builtins::register_builtins(&mut builder)?;
builder.add_layer_plugin(mln_location_puck::LocationPuckPlugin::new())?;
let registry = builder.build();
```

then adds the layer and sets its paint properties as fixes come in:

```json
{
  "id": "puck",
  "type": "org.maplibre.mlnrs.plugin.location-puck",
  "paint": {
    "puck-position": [-122.4194, 37.7749],
    "puck-bearing": 35,
    "puck-bearing-visible": true,
    "puck-accuracy-radius": 80
  }
}
```

## Properties

Each is a paint property, the same for the whole layer, and (except for the
image names) transitions: the bearing turns, and the position moves, the shorter
way around, across the antimeridian where that is shorter. Sizes are logical
pixels except for `puck-accuracy-radius` (meters) and `*-image-size` (scale
factors on the image's intrinsic logical size). A size of 0 hides its part. The
parts draw from the bottom up: the accuracy circle, the bearing's sector, the
shadow, the bearing indicator and the puck.

| property                                                      | default              |                                                                                                  |
| ------------------------------------------------------------- | -------------------- | ------------------------------------------------------------------------------------------------ |
| `puck-position`                                               | `[0, 0]`             | `[longitude, latitude]`                                                                          |
| `puck-bearing`                                                | 0                    | the heading, degrees clockwise from north                                                        |
| `puck-bearing-visible`                                        | `false`              | whether the bearing indicator and sector show                                                    |
| `puck-bearing-radius`, `puck-bearing-color`                   | 18, white            | the procedural arrow (and tint for an SDF `puck-bearing-image`)                                  |
| `puck-bearing-image`, `puck-bearing-image-size`               | `""`, 1              | style image replacing the arrow, map-aligned and rotated with `puck-bearing`                     |
| `puck-bearing-accuracy`                                       | 0                    | the sector's half width, degrees                                                                 |
| `puck-bearing-accuracy-radius`, `puck-bearing-accuracy-color` | 64, translucent blue | the sector, which fades outward                                                                  |
| `puck-accuracy-radius`                                        | 0                    | the accuracy circle's radius, meters                                                             |
| `puck-accuracy-color`                                         | translucent blue     | its fill                                                                                         |
| `puck-accuracy-border-width`, `puck-accuracy-border-color`    | 0, translucent blue  | its border                                                                                       |
| `puck-radius`, `puck-color`                                   | 8, blue              | the procedural puck's fill (and tint for an SDF `puck-image`)                                    |
| `puck-border-width`, `puck-border-color`                      | 2, white             | its border, outside the fill                                                                     |
| `puck-image`, `puck-image-size`                               | `""`, 1              | non-directional style image replacing the puck disc                                              |
| `puck-image-pitch-alignment`                                  | `"viewport"`         | `"viewport"` billboards `puck-image` upright toward the camera; `"map"` lays it flat on ground   |
| `puck-shadow-radius`, `puck-shadow-color`                     | 0, translucent black | a soft shadow                                                                                    |
| `puck-perspective-compensation`                               | 0.85                 | from 0, the puck shrinks with distance as the map does, to 1, it keeps its size                  |
| `puck-tilt-displacement`                                      | 0                    | under pitch, how far the puck and arrow lift up the screen and the shadow drops, pixels a radian |

Every procedural part and `puck-bearing-image` lies on the ground, so pitch
foreshortens it, and the bearing indicator and shadow turn with `puck-bearing`.
`puck-image` ignores `puck-bearing`; with `"viewport"` alignment (the default)
it stands upright facing the camera, and with `"map"` alignment it lies flat on
the ground oriented to the camera's bearing. When either image property is set
to a name not in the style image store, that part draws nothing rather than
falling back to its procedural shape. It draws in every world copy, on Mercator
and on the globe, and once on a map in a registered projection, where the map's
meters per pixel at the position size the accuracy circle. The puck fades into
the sky's fog. Over terrain, it stands on the ground under the position and
hides behind the ground in front of it. A rendered-feature query that hits the
puck or the bearing indicator where they show returns a point at the position.

Its code is under the root license ([LICENSE.md](LICENSE.md)).

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
