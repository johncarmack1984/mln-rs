# mln-rs-space

Two sourceless layer plugins draw behind the sky.
`org.maplibre.mlnrs.plugin.starfield` puts stars at infinity that turn with the
globe. `org.maplibre.mlnrs.plugin.backdrop` fills the space behind them. The
regular `background` layer still colors the map surface. Try **Night sky** in
the desktop or web demo.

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
      "type": "org.maplibre.mlnrs.plugin.starfield",
      "paint": { "star-twinkle": 0.2, "star-size-variation": 0.5 }
    },
    {
      "id": "milky-way",
      "type": "org.maplibre.mlnrs.plugin.starfield",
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
      "type": "org.maplibre.mlnrs.plugin.backdrop",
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

## Panoramas and star density

Use a 2:1 equirectangular style image for the skybox. Supply it through a sprite
or add it to the style from the app. Its top edge is north, the center is [0°,
0°] and longitude increases to the right. The left and right edges meet at 180°.
The image turns with the globe and stays at infinity.

The **Night sky** demo uses two
[adaptations of ESO/S. Brunier's Milky Way panorama](../../../examples/common/assets/starfield/README.md).
One shows the photo. The other uses its brightness to decide where to keep
stars. Set **Panorama opacity** to zero to see the sampled stars alone. Switch
**Milky Way** to **Band** to compare them with a smooth great circle.

Give the panorama and the starfield the same center and roll to align them. The
center sets the longitude and latitude of the image midpoint. Positive roll
turns the image clockwise when looking toward that point from inside the sphere.
For example, these two layers use the demo's style images.

```json
[
  {
    "id": "milky-way",
    "type": "org.maplibre.mlnrs.plugin.starfield",
    "paint": {
      "star-density": 20000,
      "star-density-image": "milky-way-density",
      "star-center": [140, -13],
      "star-roll": 25
    }
  },
  {
    "id": "space",
    "type": "org.maplibre.mlnrs.plugin.backdrop",
    "paint": {
      "backdrop-image": "milky-way",
      "backdrop-image-opacity": 0.65,
      "backdrop-center": [140, -13],
      "backdrop-roll": 25,
      "backdrop-color": "#07091e"
    }
  }
]
```

## Twilight over a globe

For a quieter map, fade the blue of the globe's sunlit rim into midnight and use
a sparse layer of steady stars. This example needs no images. In **Night sky**,
set **Panorama opacity**, **Milky Way density** and **Twinkle** to zero, choose
**Linear** and set **Star density** to 800.

```json
[
  {
    "id": "stars",
    "type": "org.maplibre.mlnrs.plugin.starfield",
    "paint": {
      "star-density": 800,
      "star-size": 3.6,
      "star-size-variation": 0.65,
      "star-brightness-variation": 0.7,
      "star-color": "#fff5e3",
      "star-seed": 42
    }
  },
  {
    "id": "space",
    "type": "org.maplibre.mlnrs.plugin.backdrop",
    "paint": {
      "backdrop-color": "#1a4a77",
      "backdrop-gradient": "linear",
      "backdrop-gradient-color": "#07091e",
      "backdrop-gradient-angle": 15,
      "backdrop-gradient-stops": [0, 0.65]
    }
  }
]
```

## Paint properties

Each property applies to an entire layer. Numbers, colors, positions, angles and
gradient stops support camera expressions and transitions. Seed, time, image and
mode changes take effect immediately.

### Backdrop

The image draws over a solid color or a two-color gradient. Transparent pixels
and missing images reveal the base. The gradient stays fixed to the viewport as
the camera moves. Colors interpolate with premultiplied alpha.

| Property                  | Default     | Meaning                                                                                          |
| ------------------------- | ----------- | ------------------------------------------------------------------------------------------------ |
| `backdrop-color`          | transparent | Solid fill or first gradient color.                                                              |
| `backdrop-gradient`       | `none`      | `linear` across the viewport or `radial` from its center to its corners.                         |
| `backdrop-gradient-color` | transparent | Second gradient color.                                                                           |
| `backdrop-gradient-angle` | 0           | Linear direction in degrees. 0 runs down and 90 runs to the right.                               |
| `backdrop-gradient-stops` | [0, 1]      | Start and end fractions, clamped to 0–1. An end at or before the start gives a sharp edge there. |
| `backdrop-image`          | empty       | Equirectangular RGBA style image.                                                                |
| `backdrop-image-opacity`  | 1           | Image opacity, 0–1.                                                                              |
| `backdrop-center`         | [0, 0]      | Image center as [longitude, latitude] in degrees.                                                |
| `backdrop-roll`           | 0           | Rotation around the image center in degrees.                                                     |

### Starfield

| Property                    | Default   | Meaning                                                                                                                                                 |
| --------------------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `star-density`              | 4000      | Stars per steradian, 0–32768. For a band this is the peak density.                                                                                      |
| `star-distribution`         | `uniform` | `uniform` over the sphere or `band` around a great circle.                                                                                              |
| `star-band-pole`            | [0, 90]   | Longitude and latitude in degrees of the normal to the band's plane.                                                                                    |
| `star-band-width`           | 10        | Standard deviation of the Gaussian falloff from the great circle, 0.1–90 degrees.                                                                       |
| `star-density-image`        | empty     | Equirectangular grayscale style image. Black removes all stars, white keeps them. North is up, longitude 0 is in the center and the edges meet at 180°. |
| `star-center`               | [0, 0]    | Position of the population’s local origin as [longitude, latitude] in degrees. Moves the stars, band and density image together.                        |
| `star-roll`                 | 0         | Rotation around the population’s center in degrees.                                                                                                     |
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
seed replaces the pattern. A named sprite or density image must be available for
the starfield to draw. The density image multiplies the distribution by its red
channel, so a mask can also thin a band. With no live clock the animation uses
time zero unless given a fixed time.
