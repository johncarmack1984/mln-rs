use super::{Converter, Convertible, Error};
use crate::feature::geojson::GeoJson;

/// Converts a GeoJSON value directly from any [`Convertible`] front end.
impl Converter for GeoJson {
    fn convert(value: &Convertible<'_>, error: &mut Error) -> Option<Self> {
        value.to_geojson(error)
    }
}
