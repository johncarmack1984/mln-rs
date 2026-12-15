# mln-rs-clip

The `org.maplibre.clip` feature-transform plugin for `mln-rs`. It clips other
layers' geometry (polygons, line strings, and points) during tile layout using
polygons from a geometry source — useful for clearing footprints under 3D
models, cutting merged MultiPolygon building layers, or masking basemap layers
to an area of interest.

## Registration

```rust
mln_clip::register(&mut builder)?;
```

`register` accepts any `mln_plugin::PluginRegistrar` (either in-process
`mln_engine::RegistryBuilder` or C Plugin ABI `mln_plugin_c::PluginRegistrar`)
and registers:

- Layer type `org.maplibre.clip` (a data-only geometry layer that draws nothing
  of its own).
- Layer member `org.maplibre:clip-layers`: non-empty array of target layer IDs.
- Layer member `org.maplibre:clip-mode`: optional `"exclude"` (default, removes
  geometry inside the clip shapes) or `"include"` (keeps only geometry inside
  the clip shapes).
- Feature transform `org.maplibre.clip`.

## Style JSON

```json
{
  "id": "clear-for-landmark",
  "type": "org.maplibre.clip",
  "source": "clip-footprints",
  "org.maplibre:clip-layers": ["buildings-3d", "building-labels"],
  "org.maplibre:clip-mode": "exclude"
}
```

Standard layer fields (`source`, `source-layer`, `filter`, `minzoom`, `maxzoom`,
`layout.visibility`) control which clip polygons apply and when.
