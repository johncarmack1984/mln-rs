# mln-rs-particles

The `org.maplibre.mlnrs.plugin.particle-overlay` layer type for
[mln-rs](https://crates.io/crates/mln-rs): a layer without a source that draws
GPU-instanced volumetric particles over the viewport for weather and ambient
effects such as rain, snow, ash, and embers. Particles move inside a dual-octave
world-locked 3D lattice around the camera, crossfading across zoom levels
without popping. Terrain occludes particles on both Mercator and globe
projections. On pitched Mercator maps, distant particles fade into sky fog.

An app adds it to the registry it starts its context with
(`mln_rs::Context::with_registry`):

```rust,ignore
let mut builder = mln_rs::mln_engine::RegistryBuilder::new();
mln_rs::mln_builtins::register_builtins(&mut builder)?;
mln_particles::register(&mut builder)?;
let registry = builder.build();
```

then adds one or more layers to the style, such as rain:

```json
{
  "id": "rain",
  "type": "org.maplibre.mlnrs.plugin.particle-overlay",
  "paint": {
    "particle-density": 14,
    "particle-color": "rgba(210, 228, 255, 0.55)",
    "particle-size": 2.2,
    "particle-blur": 0.25,
    "particle-direction": 165,
    "particle-elevation": -78,
    "particle-spread": 4,
    "particle-speed": 520,
    "particle-stretch": 0.045
  }
}
```

or falling snow with wind turbulence:

```json
{
  "id": "snow",
  "type": "org.maplibre.mlnrs.plugin.particle-overlay",
  "paint": {
    "particle-density": 10,
    "particle-color": "#ffffff",
    "particle-opacity": 0.85,
    "particle-size": 6,
    "particle-blur": 0.65,
    "particle-direction": 110,
    "particle-elevation": -72,
    "particle-spread": 18,
    "particle-speed": 65,
    "particle-turbulence": 28,
    "particle-spin": 90
  }
}
```

## Properties

Each is a paint property for the whole layer. Numeric, color, and rotation
properties support camera/zoom expressions and style transitions unless noted
below. Sizes and speeds are in logical pixels. Setting `particle-density`,
`particle-opacity`, `particle-size`, or `particle-color`'s alpha to `0` hides
the layer and stops continuous repaints.

| property               | default     |                                                                                                                                                                                                                 |
| ---------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `particle-density`     | `2.0`       | particles per 100×100 logical px of viewport (per zoom octave); `0` hides the layer                                                                                                                             |
| `particle-color`       | `"#ffffff"` | particle color (also tints `particle-image`)                                                                                                                                                                    |
| `particle-opacity`     | `1.0`       | layer opacity in `[0, 1]`; `0` hides the layer                                                                                                                                                                  |
| `particle-layer-blend` | `"normal"`  | compositing blend mode (`normal`, `multiply`, `screen`, `overlay`, `plus-lighter`, …); does not transition                                                                                                      |
| `particle-size`        | `6.0`       | particle diameter in logical pixels (`0..=512`); `0` hides the layer                                                                                                                                            |
| `particle-blur`        | `0.5`       | edge softness in `[0, 1]` for procedural discs and capsules                                                                                                                                                     |
| `particle-image`       | `""`        | style image name (RGBA or SDF) drawn instead of procedural shapes; hidden while missing; does not transition                                                                                                    |
| `particle-direction`   | `0.0`       | horizontal travel azimuth, degrees clockwise from north                                                                                                                                                         |
| `particle-elevation`   | `-90.0`     | vertical travel pitch in degrees (`-90` straight down, `0` horizontal, `90` straight up)                                                                                                                        |
| `particle-spread`      | `10.0`      | random angular half-width around the travel direction, degrees (`0..=180`); particles that point away from it move slower, and `180` scatters them in every direction                                           |
| `particle-speed`       | `80.0`      | travel speed in logical pixels per second (`0..=10000`)                                                                                                                                                         |
| `particle-stretch`     | `0.0`       | velocity-aligned streak duration in seconds (`0..=2`), stretching particles into capsules                                                                                                                       |
| `particle-turbulence`  | `0.0`       | sinusoidal flutter amplitude in logical pixels (`0..=2000`)                                                                                                                                                     |
| `particle-spin`        | `0.0`       | per-particle rotation speed in degrees per second (`0..=3600`); particles stay upright until the layer spins, then take on random angles over its first turn                                                    |
| `particle-seed`        | `0.0`       | hash seed (`0..=65535`); layers with the same seed and motion move the same particles in step, so they can stack into one effect (see below), and different seeds give independent effects; does not transition |
| `particle-time`        | `-1.0`      | simulation time override in seconds (`< 0` follows the frame clock; `>= 0` freezes); does not transition                                                                                                        |

A change to a motion property, by a transition or a zoom or camera expression,
changes how particles move on from where they are. Layers with the same seed
stay in step only while their motion changes in the same frames, so change them
before the same frame renders: in one handler, or from the C API between
`mln_map_begin_command_group()` and `mln_map_end_command_group()`.

Its code is under the root license ([LICENSE.md](LICENSE.md)).

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
