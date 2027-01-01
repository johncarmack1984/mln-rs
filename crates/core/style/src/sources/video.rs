//! Video sources: a video, from the first of the source's URLs that a player
//! plays, drawn between four corner coordinates, as an image source's image
//! is.
//!
//! The style only describes the video. The engine's map opens a player of
//! it, whose frames raster layers draw.

use std::sync::Arc;

use crate::Edit;
use crate::conversion::{Convertible, Error};
use crate::expression::Functions;
use crate::geo::LatLng;
use crate::layer::SourceKind;
use crate::source::{Source, SourceData, SourceTypeInfo, StyleSourceType};

/// The video source type.
pub struct VideoSourceType;

/// A video source's options.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoSourceOptions {
    /// The video's URLs, in the order a player tries them: it plays the
    /// first it can, such as the first of a format it decodes.
    pub urls: Arc<[String]>,
    /// The video's corners: top left, top right, bottom right, bottom left.
    pub coordinates: [LatLng; 4],
}

impl StyleSourceType for VideoSourceType {
    const INFO: SourceTypeInfo = SourceTypeInfo::borrowed("video", SourceKind::Raster, true);

    type Options = VideoSourceOptions;

    fn serialize(options: &Self::Options, out: &mut crate::source::JsonObject) {
        out.insert("urls".into(), mln_wire::json::Value::from(&*options.urls));
        let corners = options.coordinates.map(|p| mln_wire::json::Value::from([p.longitude(), p.latitude()]));
        out.insert("coordinates".into(), corners.into());
    }

    fn from_json(value: &Convertible<'_>, _functions: &Arc<Functions>, error: &mut Error) -> Option<SourceData<Self>> {
        crate::conversion::source::convert_video_source(value, error)
    }
}

impl VideoSourceType {
    /// The edit that moves the corners of the video source `id`: top left,
    /// top right, bottom right, bottom left. The video keeps playing.
    pub fn set_coordinates(id: impl Into<String>, coordinates: [LatLng; 4]) -> Edit {
        Edit::update_source::<Self>(id, "a video source", move |data| {
            data.options.coordinates = coordinates;
            true
        })
    }
}

/// A video source of the video at the first of `urls` a player plays, with
/// its corners at `coordinates`: top left, top right, bottom right, bottom
/// left.
#[must_use]
pub fn video_source(id: &str, urls: Vec<String>, coordinates: [LatLng; 4]) -> Source {
    Source::new(id, SourceData::<VideoSourceType>::new(VideoSourceOptions { urls: urls.into(), coordinates }))
}
