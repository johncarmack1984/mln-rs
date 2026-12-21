<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/user-attachments/assets/cee8376b-9812-40ff-91c6-2d53f9581b83">
    <img src="https://github.com/user-attachments/assets/7ff2cda8-f564-4e70-a971-d34152f969f0" alt="MapLibre Logo" width="200">
  </picture>
</p>

# mln-rs

[![CI](https://github.com/maplibre/mln-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/maplibre/mln-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/mln-rs)](https://crates.io/crates/mln-rs)
[![docs.rs](https://img.shields.io/docsrs/mln-rs)](https://docs.rs/mln-rs)
[![Codecov](https://img.shields.io/codecov/c/github/maplibre/mln-rs)](https://app.codecov.io/gh/maplibre/mln-rs)
[![](https://img.shields.io/badge/Slack-%23maplibre--native--rust--port-2EB67D?logo=slack)](https://slack.openstreetmap.us/)

An experimental [MapLibre](https://maplibre.org) map renderer written in Rust
([demo](https://maplibre.org/mln-rs)). It implements the
[MapLibre Style Spec](https://maplibre.org/maplibre-style-spec/) across native
platforms and the browser, usable as a Rust crate or through its
[C API](ffi/c/README.md).

## Getting Started

You need [rustup](https://rustup.rs) and [mise](https://mise.jdx.dev), which
installs the other tools and runs the dev tasks:

```sh
mise install       # the tools that .config/mise/config.toml pins
mise run desktop   # run the desktop demo app
mise run web:dev   # serve the browser demo at http://localhost:5173/
mise run test      # every test, including the render suite
```

`mise run desktop` and `mise run web:dev` default to the optimized `dev-opt`
profile with incremental compilation and debug checks. Use `--profile dev` for
unoptimized debugging or `--profile release` for shipping optimizations.

`mise tasks` lists every task.

## Experimental style features

To opt in for all maps on a runtime, call
`RegistryBuilder::enable_experimental_style()` or
`mln_registry_builder_enable_experimental_style()` before building its registry.
Experimental features can change or disappear. Registering plugins is
independent of this setting.

With the default registry, loading a style warns and skips experimental
properties. Adding a layer or setting a property explicitly returns an error.

- `org.maplibre.mlnrs:symbol-collision-groups` in a symbol layer's layout lists
  the groups it belongs to (or computes them with `zoom` and `global-state`
  expressions). Symbols collide with those in any group they share. Omitting the
  property defaults to `["default"]`, so layers can include `"default"`
  alongside named groups to collide with unmodified layers too. An empty list
  disables collisions.
- `org.maplibre.mlnrs:fill-extrusion-roof-orientation` in a fill-extrusion
  layer's layout accepts `"along"` (default) or `"across"`, including from a
  feature expression, to orient directional roof shapes relative to the
  footprint when `fill-extrusion-roof-direction` is omitted. `"along"` matches
  the default behavior (following each wing on non-rectangular gabled and
  gambrel footprints, and the longest axis of the minimum-area bounding
  rectangle otherwise); `"across"` aligns the ridge with the shorter axis.
  Unknown values fall back to `"along"` (or a legacy function's default), and an
  explicit numeric `fill-extrusion-roof-direction` takes precedence.
- `org.maplibre.mlnrs:targets` at the style root declares shared render targets.
  A layer's `org.maplibre.mlnrs:destination-target` names the target it draws
  into. Plugins can read these targets, as in the
  [image processing example](crates/plugins/image-process/README.md).
