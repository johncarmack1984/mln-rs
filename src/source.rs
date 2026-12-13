//! Register a [`TileSourceType`] to supply tiles from a callback. For
//! example, to serve raster tiles from memory:
//!
//! ```no_run
//! use mln_rs::mln_style::layer::SourceKind;
//! use mln_rs::source::{RegistryBuilder, TileSourceType, TileReply, TileRequest};
//! use mln_rs::{Context, ContextOptions, MapOptions};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let images = std::collections::HashMap::<mln_rs::mln_style::tile_id::CanonicalTileID, mln_rs::mln_engine::storage::Data>::new();
//! let mut builder = RegistryBuilder::new();
//! mln_rs::mln_builtins::register_builtins(&mut builder)?;
//! let photos = TileSourceType::register(&mut builder, "photos", SourceKind::Raster)?;
//! let context = Context::with_registry(&ContextOptions::default(), builder.build())?;
//! let mut map = context.create_map(MapOptions::default())?;
//! # map.set_style_json(r#"{"version":8,"sources":{},"layers":[]}"#).unwrap();
//! let (source, tiles) = photos.source("aerial", Default::default(), move |request: TileRequest| {
//!     let image = images.get(&request.id()).cloned();
//!     request.respond(Ok(image.map_or(TileReply::Empty, TileReply::Raster)));
//! })?;
//! map.add_source(source)?;
//! # Ok(())
//! # }
//! ```
//!
//! A provider can also move the request to a worker and use
//! [`TileRequest::on_cancel`] to stop work. Call [`TileInvalidator::invalidate`]
//! or [`TileInvalidator::invalidate_all`] when the underlying data changes.
//!
//! Use [`TileSourceType::register_json`] for sources declared in a style.
//! [`mln_builtins::sources::custom`] handles style options, encoded tiles
//! and cutting GeoJSON features into tiles.
//!
//! For a source type with its own loading policy, implement the engine half
//! ([`SourceType`], with its description's [`Load`], its [`Supply`] of
//! tiles from a [`DataOrigin`] or of an image, and the kinds of data it
//! supplies: [`GeometryTiles`], [`RasterTiles`] and [`DemTiles`]), the style
//! half ([`StyleSourceType`] and its [`SourceTypeInfo`]), and the
//! registration ([`RegistryBuilder::add_source_type`]).
//!
//! `mln_engine::source` describes the contract. What an origin fetches with
//! and the tiles it delivers are [`mln_engine::storage`]'s
//! and [`mln_engine::tile`]'s.

pub use mln_engine::source::*;
pub use mln_engine::{Registry, RegistryBuilder};
pub use mln_style::expression::functions::RegisterError;
pub use mln_style::source::{ErasedDescription, SourceCommon, SourceData, SourceTypeInfo, StyleSourceType};
