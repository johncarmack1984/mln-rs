# mln-rs-clip

The `org.maplibre.mlnrs.plugin.clip` feature-transform plugin for `mln-rs`. It
clips other layers' geometry (polygons, line strings, and points) during tile
layout using polygons from a geometry source — useful for clearing footprints
under 3D models, cutting merged MultiPolygon building layers, or masking basemap
layers to an area of interest.

## Registration

```rust
mln_clip::register(&mut builder)?;
```

`register` accepts any `mln_plugin::PluginRegistrar` (either in-process
`mln_engine::RegistryBuilder` or C Plugin ABI `mln_plugin_c::PluginRegistrar`)
and registers:

- Layer type `org.maplibre.mlnrs.plugin.clip` (a data-only geometry layer that
  draws nothing of its own).
- Layer member `org.maplibre.mlnrs.plugin:clip-layers`: non-empty array of
  target layer IDs.
- Layer member `org.maplibre.mlnrs.plugin:clip-mode`: optional `"exclude"`
  (default, removes geometry inside the clip shapes) or `"include"` (keeps only
  geometry inside the clip shapes).
- Feature transform `org.maplibre.mlnrs.plugin.clip`.

## Style JSON

```json
{
  "id": "clear-for-landmark",
  "type": "org.maplibre.mlnrs.plugin.clip",
  "source": "clip-footprints",
  "org.maplibre.mlnrs.plugin:clip-layers": ["buildings-3d", "building-labels"],
  "org.maplibre.mlnrs.plugin:clip-mode": "exclude"
}
```

Standard layer fields (`source`, `source-layer`, `filter`, `minzoom`, `maxzoom`,
`layout.visibility`) control which clip polygons apply and when.
