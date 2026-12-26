# mln-rs-builtins

> **Warning: this is an internal crate of
> [mln-rs](https://crates.io/crates/mln-rs).** It is published only because
> mln-rs depends on it, and its API can change in any release without notice.
> Depend on [`mln-rs`](https://crates.io/crates/mln-rs) instead: it re-exports
> this crate as `mln_rs::mln_builtins`.

The style specification's source types, through the engine's source type
contract: vector, raster and raster-dem tilesets, GeoJSON sources, which it cuts
into tiles or clusters, and image sources, and how they load.
`register_builtins` fills a registry with them and the built-in layer types.

Its code is under the root license ([LICENSE.md](LICENSE.md)); the symbol
layout's label points follow Mapbox's polylabel
([LICENSE-ISC-polylabel](LICENSE-ISC-polylabel)) and GeoJSON sources' tiling and
clustering follow Mapbox's geojson-vt and supercluster
([LICENSE-ISC-geojson-vt](LICENSE-ISC-geojson-vt)), all under the ISC License;
and the fill-extrusion roof builder's straight-skeleton solver is adapted from
geo-straight-skeleton, under the MIT License ([LICENSE-MIT](LICENSE-MIT)).

Part of [mln-rs](https://github.com/maplibre/mln-rs), a MapLibre map renderer
written in Rust. All its crates are released together, at the same version.
