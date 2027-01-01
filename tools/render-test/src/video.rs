//! The runner's video player, which shows a video source's first URL as a
//! still image: the suite's video tests compare a frame of the video, which
//! the suite has beside it as a PNG of the same name.

use std::sync::Arc;
use std::time::Duration;

use mln_engine::storage::{FileSourceExt, Request, Resource};
use mln_engine::video::{OpenRequest, VideoFrame, VideoPixels, VideoPlayer, VideoPlayers};

/// Opens each video as its still, which never changes.
#[derive(Debug)]
struct StillVideos;

/// A still video, whose request goes with it.
struct Still {
    _request: Request,
}

impl VideoPlayer for Still {
    fn play(&mut self) {}
    fn pause(&mut self) {}
    fn seek(&mut self, _position: Duration) {}
}

/// The URL of the still of the video at `url`: the URL with its extension
/// replaced by `png`.
fn still_url(url: &str) -> String {
    let stem = url.rsplit_once('.').filter(|(_, extension)| !extension.contains('/')).map_or(url, |(stem, _)| stem);
    format!("{stem}.png")
}

impl VideoPlayers for StillVideos {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        let file_source = request.file_source.ok_or("the map has no file source")?;
        let url = request.urls.first().ok_or("the video has no URLs")?;
        let frames = request.frames;
        let mut frames = Some(frames);
        let pending = file_source.request(&Resource::image(&still_url(url)), move |response| {
            let Some(frames) = frames.take() else { return };
            let image = match (response.error_ref(), response.data()) {
                (Some(error), _) => Err(error.message.clone()),
                (None, Some(data)) => {
                    mln_engine::image::decode_image(data).map_err(mln_style::error::Error::into_message)
                }
                (None, None) => Err("an empty response".to_owned()),
            };
            match image {
                Ok(image) => {
                    let size = mln_gfx::Size::new(image.size.width, image.size.height);
                    frames.push(VideoFrame { size, pixels: VideoPixels::Image(image.into()), time: Some(0.0) });
                }
                Err(error) => frames.fail(error),
            }
        });
        Ok(Box::new(Still { _request: pending }))
    }
}

/// The players of the runner's maps.
pub(crate) fn players() -> Arc<dyn VideoPlayers> {
    Arc::new(StillVideos)
}
