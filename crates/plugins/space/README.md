# mln-rs-space

Two sourceless layer plugins draw behind the sky. `org.maplibre.starfield` puts
stars at infinity that turn with the globe. `org.maplibre.backdrop` fills the
space behind them. The regular `background` layer still colors the map surface.
Try **Night sky** in the desktop or web demo.

Register both layers with `mln_space::register(&mut builder)?` on the registry
builder, or pass either `StarfieldPlugin::default()` or
`BackdropPlugin::default()` to `add_layer_plugin`.

List the stars first, then the backdrop, then your map layers. Each space layer
draws behind the pixels already there, so an opaque backdrop hides any stars
listed after it. The sky's own opacity and altitude fade control how much of the
stars you see.

```json
{
  "version": 8,
  "projection": { "type": "globe" },
  "sky": { "atmosphere-blend": 0.8 },
  "sources": {},
  "layers": [
    {
      "id": "stars",
      "type": "org.maplibre.starfield",
      "paint": { "star-twinkle": 0.2, "star-size-variation": 0.5 }
    },
    {
      "id": "milky-way",
      "type": "org.maplibre.starfield",
      "paint": {
        "star-distribution": "band",
        "star-band-pole": [90, 52],
        "star-band-width": 5,
        "star-density": 16000,
        "star-color": "#afcaff",
        "star-brightness-variation": 0.7,
        "star-seed": 17
      }
    },
    {
      "id": "space",
      "type": "org.maplibre.backdrop",
      "paint": { "backdrop-color": "#07091e" }
    },
    {
      "id": "planet",
      "type": "background",
      "paint": { "background-color": "#102f54" }
    }
  ]
}
```

## Paint properties

The backdrop takes `backdrop-color`, transparent by default. The starfield takes
the properties below. Each applies to the entire layer. Numbers, colors and the
band pole support camera expressions and transitions. Seed and time changes take
effect immediately.

| Property                    | Default   | Meaning                                                                                                                                                 |
| --------------------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `star-density`              | 4000      | Stars per steradian, 0–32768. For a band this is the peak density.                                                                                      |
| `star-distribution`         | `uniform` | `uniform` over the sphere or `band` around a great circle.                                                                                              |
| `star-band-pole`            | [0, 90]   | Longitude and latitude in degrees of the normal to the band's plane.                                                                                    |
| `star-band-width`           | 10        | Standard deviation of the Gaussian falloff from the great circle, 0.1–90 degrees.                                                                       |
| `star-density-image`        | empty     | Equirectangular grayscale style image. Black removes all stars, white keeps them. North is up, longitude 0 is in the center and the edges meet at 180°. |
| `star-color`                | white     | Tint, including alpha.                                                                                                                                  |
| `star-opacity`              | 1         | Opacity, 0–1.                                                                                                                                           |
| `star-size`                 | 2         | Diameter in logical pixels, 0–512. For a sprite this is its height.                                                                                     |
| `star-blur`                 | 0.4       | Edge softness of procedural discs, 0–1.                                                                                                                 |
| `star-image`                | empty     | RGBA or SDF style image in place of the disc, preserving aspect ratio.                                                                                  |
| `star-size-variation`       | 0         | Fraction of the diameter a star can lose, 0–1.                                                                                                          |
| `star-brightness-variation` | 0         | Fraction of the brightness a star can lose, 0–1, favoring faint stars.                                                                                  |
| `star-twinkle`              | 0         | Maximum dimming, 0–1, with independent phases.                                                                                                          |
| `star-twinkle-speed`        | 1         | Cycles per second, 0–60.                                                                                                                                |
| `star-seed`                 | 0         | Integer from 0 to 65535. Use different seeds for independent populations.                                                                               |
| `star-time`                 | -1        | Negative follows the frame clock. A nonnegative value fixes the animation at that many seconds.                                                         |

Changing density fades stars in or out without moving the rest. Changing the
seed replaces the pattern. A named image must be available for the layer to
draw. With no live clock the animation uses time zero unless given a fixed time.
