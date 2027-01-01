use std::sync::Arc;

use super::geojson_options::convert_geojson_options;
use super::{Converter, Convertible, Error};
use crate::expression::Functions;
use crate::feature::geojson::GeoJson;
use crate::source::SourceData;
use crate::sources::geojson::{GeoJSONOptions, GeoJsonInput, GeoJsonSourceOptions, GeoJsonSourceType};
use crate::sources::image::{ImageSourceOptions, ImageSourceType};
use crate::sources::video::{VideoSourceOptions, VideoSourceType};

/// A GeoJSON source's data from its style JSON: its options, and its
/// GeoJSON or the URL it loads it from, if the JSON gives either.
pub(crate) fn convert_geojson_source(
    value: &Convertible<'_>,
    functions: &Arc<Functions>,
    error: &mut Error,
) -> Option<SourceData<GeoJsonSourceType>> {
    let mut options = GeoJSONOptions::default_options();
    if let Some(converted) = convert_geojson_options(value, functions, error) {
        options = Arc::new(converted);
    }

    let mut options = GeoJsonSourceOptions::new(options);

    // A source without data starts empty, until it gets data or a URL.
    let Some(data_value) = value.object_member("data") else {
        return Some(SourceData::new(options));
    };

    if data_value.is_object() {
        // GeoJSON that doesn't convert fails the source as it loads, not
        // the style.
        let mut geojson_error = Error::default();
        let geojson = GeoJson::convert(&data_value, &mut geojson_error).ok_or(geojson_error.message);
        options.input = Some(GeoJsonInput::Inline(Arc::new(geojson)));
        Some(SourceData::new(options))
    } else if let Some(url) = data_value.to_string() {
        options.input = Some(GeoJsonInput::Url(url));
        Some(SourceData::new(options))
    } else {
        error.message = "GeoJSON data must be a URL or an object".to_owned();
        None
    }
}

/// An image source's data from its style JSON.
pub(crate) fn convert_image_source(value: &Convertible<'_>, error: &mut Error) -> Option<SourceData<ImageSourceType>> {
    // A source without a url starts empty, until it gets an image or a url.
    let url_string = match value.object_member("url") {
        Some(url_value) => {
            let Some(url_string) = url_value.to_string() else {
                error.message = "Image url must be a URL string".to_owned();
                return None;
            };
            Some(url_string)
        }
        None => None,
    };

    let coordinates = convert_corners(value, "Image", error)?;
    Some(SourceData::new(ImageSourceOptions { url: url_string, coordinates }))
}

/// A video source's data from its style JSON: its URLs, in the order a
/// player tries them, and its corners.
pub(crate) fn convert_video_source(value: &Convertible<'_>, error: &mut Error) -> Option<SourceData<VideoSourceType>> {
    let Some(urls_value) = value.object_member("urls") else {
        error.message = "Video source must have urls".to_owned();
        return None;
    };
    let urls = urls_value
        .is_array()
        .then(|| (0..urls_value.array_length()).map(|i| urls_value.array_member(i).to_string()).collect())
        .flatten()
        .filter(|urls: &Vec<String>| !urls.is_empty());
    let Some(urls) = urls else {
        error.message = "Video urls must be an array of URL strings".to_owned();
        return None;
    };
    let coordinates = convert_corners(value, "Video", error)?;
    Some(SourceData::new(VideoSourceOptions { urls: urls.into(), coordinates }))
}

/// The four corners of an image or video source, its `coordinates`: top
/// left, top right, bottom right, bottom left. `kind` names the source in
/// the errors.
fn convert_corners(value: &Convertible<'_>, kind: &str, error: &mut Error) -> Option<[crate::geo::LatLng; 4]> {
    let Some(coordinates_value) = value.object_member("coordinates") else {
        error.message = format!("{kind} source must have a coordinates values");
        return None;
    };

    if !coordinates_value.is_array() || coordinates_value.array_length() != 4 {
        error.message = format!("{kind} coordinates must be an array of four longitude latitude pairs");
        return None;
    }

    let mut coordinates = [crate::geo::LatLng::default(); 4];
    for (i, coordinate) in coordinates.iter_mut().enumerate() {
        let lat_lng = super::convert::<crate::geo::LatLng>(&coordinates_value.array_member(i), error)?;
        *coordinate = lat_lng;
    }
    Some(coordinates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_urls_must_be_a_nonempty_list_of_strings() {
        let rejects = |urls: &str| {
            let source =
                mln_wire::json::parse_str(&format!(r#"{{"urls":{urls},"coordinates":[[0,1],[1,1],[1,0],[0,0]]}}"#))
                    .unwrap();
            convert_video_source(&Convertible::from(&source), &mut Error::default()).is_none()
        };
        assert!(rejects(r#""clip.webm""#));
        assert!(rejects("[]"));
        assert!(rejects(r#"["clip.webm", 42]"#));
    }
}
