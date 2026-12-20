//! The style specification's source types: their engine halves, whose style
//! halves are `mln_style::sources`'. Each type's module ([`tileset`],
//! [`geojson`], [`image`], [`video`]) says how its sources' descriptions
//! load, what they report and what they supply the renderer.

pub mod custom;
pub mod geojson;
pub mod image;
pub mod tileset;
#[cfg(feature = "video")]
pub mod video;

pub use geojson::{ClusterQueries, GeoJSONData, GeoJsonSource, Page};
pub use image::ImageSource;
use mln_engine::RegistryBuilder;
use mln_style::expression::functions::RegisterError;
pub use tileset::{RasterDemSource, RasterSource, TilesetSource, VectorSource};
#[cfg(feature = "video")]
pub use video::VideoSource;

/// Adds the style specification's source types. Fails for a name that an
/// earlier call took.
pub fn register_source_types(builder: &mut RegistryBuilder) -> Result<(), RegisterError> {
    builder.add_source_type::<VectorSource>()?;
    builder.add_source_type::<RasterSource>()?;
    builder.add_source_type::<RasterDemSource>()?;
    builder.add_source_type::<GeoJsonSource>()?;
    builder.add_source_type::<ImageSource>()?;
    #[cfg(feature = "video")]
    builder.add_source_type::<VideoSource>()?;
    Ok(())
}

#[cfg(test)]
mod tests;
