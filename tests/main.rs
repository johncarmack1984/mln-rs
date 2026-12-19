// Integration tests of `mln-rs` (`mln_engine::Map` assembled with
// `mln_builtins`), in one binary rather than one per file.

mod support;

// Tests that exercise GPU-backend-specific behavior (shared render targets,
// target resize reallocation, and pixel-ratio/shader lifetime). CI's backend
// jobs select only this module from `mln-rs::integration`.
mod backend;

// The map's clear color behind uncovered pixels, translucent backgrounds, and globes.
mod clear_color;
// The tiles of a source that are empty or that its tileset doesn't have.
mod empty_tiles;
mod feature_state;
// The fallback font faces of a map's options.
mod font_faces;
// The style's global state, as layers draw it.
mod global_state;
// Maps drawn as a globe: their tiles and symbols.
mod globe;
// The work a hillshade does across a continuous map's frames.
mod hillshade;
// Image sources: where they draw, and those without an image yet.
mod image_sources;
// Layers that change after they drew.
mod layer_updates;
// Rendered and source queries through filters, global state and zoom, and
// in the style's projection.
mod queries;
// Maps that load one style after another.
mod recycle_map;
// GeoJSON sources tiled again when the style's registered projection changes.
mod registered_projection_geojson;
// The images that layers ask for, and the names that are no image.
mod requested_images;
// The built-in source types' tiles as a map sees them load.
mod source_tiles;
// The style's images, as icons.
mod style_images;
// Styles from the cache and the network, and what they report and request.
#[cfg(feature = "sqlite-cache")]
mod style_loading;
// Symbol placement and its fades in continuous maps.
mod symbol_placement;
// Maps over terrain whose DEM tiles are missing or let go of.
mod terrain_dem_tiles;
// The tiles that a map loads for its view, and what it draws meanwhile.
mod tile_loading;
// What layers hold and draw as they leave their zoom range.
mod tile_release;
// Tile and glyph requests, and maps whose requests fail.
mod tile_requests;
