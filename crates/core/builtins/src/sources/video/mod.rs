//! Video sources: a video at four coordinates, which a player plays
//! ([`platform_players`]), and raster layers draw as an image source's image.
//!
//! A source's description is the engine's [`Video`]: the map opens a player
//! for it and drops it with the source, and the renderer draws the newest
//! frame that the player pushed.

#[cfg(target_os = "android")]
mod android;
#[cfg(target_vendor = "apple")]
mod apple;
#[cfg(any(target_os = "android", target_env = "ohos"))]
mod codec_player;
#[cfg(all(
    unix,
    not(target_vendor = "apple"),
    not(target_os = "android"),
    not(target_env = "ohos"),
    not(target_family = "wasm")
))]
mod gstreamer;
#[cfg(target_env = "ohos")]
mod ohos;
// The players that decode on a device or an emulator.
#[cfg(test)]
#[cfg(any(target_os = "android", target_env = "ohos"))]
mod player_tests;
#[cfg(any(target_family = "wasm", test))]
mod urls;
#[cfg(target_family = "wasm")]
mod web;
#[cfg(windows)]
mod windows;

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

/// Runs `work`, a callback of a platform's player, and returns `fallback`
/// where it panics, so that the panic doesn't unwind into the platform's
/// code.
#[cfg(all(unix, not(target_family = "wasm")))]
pub(crate) fn callback<R>(fallback: R, work: impl FnOnce() -> R) -> R {
    mln_engine::exec::panic::catch(work).unwrap_or_else(|message| {
        tracing::error!(target: crate::log_target::RENDER, error = %message, "A video player's callback panicked");
        fallback
    })
}

/// The default players for video sources: `AVFoundation` on Apple platforms,
/// Media Foundation on Windows, GStreamer on Linux and the BSDs (which fails
/// to open each video, saying so, where GStreamer 1.x isn't installed), the
/// NDK's media API on Android, `AVCodec` on `OpenHarmony`, or no player
/// elsewhere unless overridden with
/// [`MapOptions::video_players`](mln_engine::MapOptions::video_players).
///
/// `AVFoundation` steps its players on the main thread: in a process whose
/// main thread doesn't run its run loop, such as a command-line tool, each
/// video fails after a few seconds.
///
/// In the browser, where the map may run in a Web Worker without `<video>`
/// elements, the host supplies the players (`WebPlayers`), so these fail to
/// open each video, saying so.
#[must_use]
pub fn platform_players() -> Arc<dyn VideoPlayers> {
    #[cfg(target_vendor = "apple")]
    let players: Arc<dyn VideoPlayers> = Arc::new(apple::AvFoundationPlayers);
    #[cfg(target_os = "android")]
    let players: Arc<dyn VideoPlayers> = Arc::new(android::AndroidPlayers);
    #[cfg(target_env = "ohos")]
    let players: Arc<dyn VideoPlayers> = Arc::new(ohos::OhosPlayers);
    #[cfg(target_family = "wasm")]
    let players: Arc<dyn VideoPlayers> = Arc::new(web::Unsupplied);
    #[cfg(windows)]
    let players: Arc<dyn VideoPlayers> = Arc::new(windows::MediaFoundationPlayers);
    #[cfg(all(
        unix,
        not(target_vendor = "apple"),
        not(target_os = "android"),
        not(target_env = "ohos"),
        not(target_family = "wasm")
    ))]
    let players: Arc<dyn VideoPlayers> = Arc::new(gstreamer::GstreamerPlayers);
    #[cfg(not(any(unix, windows, target_family = "wasm")))]
    let players: Arc<dyn VideoPlayers> = Arc::new(mln_engine::video::NoPlayers);
    players
}
