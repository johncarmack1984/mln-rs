//! Video sources: a video at four coordinates, which a player plays
//! ([`platform_players`]), and raster layers draw as an image source's image.
//!
//! A source's description is the engine's [`Video`]: the map opens a player
//! for it and drops it with the source, and the renderer draws the newest
//! frame that the player pushed.

#[cfg(any(target_family = "wasm", test))]
mod urls;
#[cfg(target_family = "wasm")]
mod web;

use std::sync::Arc;

use mln_engine::source::{Load, SourceImage, SourcePixels, SourceType, Supply};
use mln_engine::video::{Video, VideoPlayers};
use mln_style::Source;
use mln_style::source::SourceData;
use mln_style::sources::VideoSourceType;
#[cfg(target_family = "wasm")]
pub use web::{VideoHost, WebPlayers};

/// The engine half of the video source type, whose style half is
/// `mln_style`'s [`VideoSourceType`].
pub struct VideoSource;

impl SourceType for VideoSource {
    type Style = VideoSourceType;
    type Description = Video;

    /// A video of the source's URLs, which the map opens a player of. The
    /// player loads the video, so nothing loads here, and offline regions
    /// download nothing of it.
    fn load(source: &SourceData<VideoSourceType>) -> Load<Video> {
        Load::Ready(Video::new(Arc::clone(&source.options.urls), platform_players()))
    }

    fn supply(_source: &Source) -> Supply {
        Supply::image(video_of)
    }
}

/// The video of `source`, if it is a video source.
fn video_of(source: &Source) -> Option<SourceImage> {
    let data = SourceData::<VideoSourceType>::recover(source)?;
    let frames = data.description::<Video>().map(|video| Arc::clone(video.frames()));
    Some(SourceImage { image: frames.map(SourcePixels::Stream), coordinates: data.options.coordinates })
}

/// The default players for video sources. Hosts can override these with
/// [`MapOptions::video_players`](mln_engine::MapOptions::video_players).
///
/// In the browser, where the map may run in a Web Worker without `<video>`
/// elements, the host supplies the players (`WebPlayers`), so these fail to
/// open each video, saying so.
#[must_use]
pub fn platform_players() -> Arc<dyn VideoPlayers> {
    #[cfg(target_family = "wasm")]
    let players: Arc<dyn VideoPlayers> = Arc::new(web::Unsupplied);
    #[cfg(not(target_family = "wasm"))]
    let players: Arc<dyn VideoPlayers> = Arc::new(mln_engine::video::NoPlayers);
    players
}
