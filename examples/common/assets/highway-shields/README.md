# Highway shields font

`americana-shields.woff2` (gitignored, built automatically by
`mise run deps:highway-shields`) compiles all highway shield and POI/airport
icon definitions from
[OpenStreetMap Americana](https://github.com/osm-americana/openstreetmap-americana)
and
[`@americana/maplibre-shield-generator`](https://github.com/osm-americana/trailblazer)
(both licensed under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)) together with
condensed bold numerals and letters from
[Noto Sans](https://github.com/notofonts/latin-greek-cyrillic) (licensed under
the [SIL Open Font License 1.1](https://scripts.sil.org/OFL)).

- `render_shapes.mjs` invokes `@americana/maplibre-shield-generator` via `pnpm`
  to emit exact SVGs for every geometric `shapeBlank` definition.
- `generate.py` compiles the SVG sprites, geometric shapes, fallback shield,
  POI/airport icons (using OpenType `CPAL` `0xFFFF` foreground tinting from
  `text-color`), and condensed Noto Sans outlines into one OpenType
  `COLR`/`CPAL` + `GSUB`/`GPOS` WOFF2 font via `uv`, `picosvg`, and `fontTools`
  (`feaLib`).
