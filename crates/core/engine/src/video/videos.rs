//! The players that a map opened for its style's video sources: one for
//! each source that a [`Video`] describes, dropped with the source or its
//! description.

use std::sync::Arc;

use mln_style::Style;
use mln_style::error::Error;
use mln_style::hash::HashMap;

use crate::render::events::{RendererEvent, RendererEvents};
use crate::storage::FileSource;
use crate::video::{FrameSink, FrameSlot, OpenRequest, Video, VideoPlayer, VideoPlayers};

/// The players that the map opened, by source ID.
#[derive(Default)]
pub(crate) struct Videos {
    players: Option<Arc<dyn VideoPlayers>>,
    open: HashMap<String, OpenVideo>,
}

struct OpenVideo {
    frames: Arc<FrameSlot>,
    /// `None` when it failed to open.
    player: Option<Box<dyn VideoPlayer>>,
}

impl Drop for OpenVideo {
    fn drop(&mut self) {
        self.frames.set_waker(None);
    }
}

impl Videos {
    pub(crate) fn new(players: Option<Arc<dyn VideoPlayers>>) -> Self {
        Self { players, open: HashMap::default() }
    }

    /// Opens a player for each source of `style` that a [`Video`] describes
    /// and that has none, and drops those of sources gone or described anew.
    /// A player's frames and failures push an invalidation to `events`,
    /// which brings the map back to its update.
    pub(crate) fn sync(
        &mut self,
        style: &Style,
        file_source: Option<&Arc<dyn FileSource>>,
        context: Option<&crate::context::Context>,
        events: &RendererEvents,
    ) {
        let videos: Vec<(&str, &Video)> = style
            .sources()
            .iter()
            .filter_map(|source| {
                let video = source.data().description()?.downcast_ref::<Video>()?;
                Some((source.id(), video))
            })
            .collect();
        self.open.retain(|id, open| {
            videos.iter().any(|(source, video)| *source == id && Arc::ptr_eq(video.frames(), &open.frames))
        });
        for (id, video) in videos {
            if self.open.contains_key(id) {
                continue;
            }
            let frames = Arc::clone(video.frames());
            let wake = events.clone();
            frames.set_waker(Some(Arc::new(move || wake.push(RendererEvent::Invalidate))));
            let sink = FrameSink::new(Arc::clone(&frames));
            let request = OpenRequest {
                urls: video.urls().to_vec(),
                file_source: file_source.cloned(),
                url_transform: context.and_then(crate::context::Context::resource_transform),
                frames: sink.clone(),
            };
            let players = self.players.as_ref().unwrap_or(&video.players);
            let player = players.open(request).map_err(|error| sink.fail(error)).ok();
            self.open.insert(id.to_owned(), OpenVideo { frames, player });
        }
    }

    /// Drops retained GPU-backed video frames across all open video sources
    /// so decoder leases and host textures release promptly on teardown or
    /// context loss.
    pub(crate) fn clear_gpu_frames(&self) {
        for open in self.open.values() {
            open.frames.clear_gpu_frames();
        }
    }

    pub(crate) fn player(&mut self, id: &str) -> Result<&mut dyn VideoPlayer, Error> {
        let open = self
            .open
            .get_mut(id)
            .ok_or_else(|| Error::invalid_argument(format!("source \"{id}\" is not a video source")))?;
        if let Some(reason) = open.frames.failure() {
            return Err(failed(id, &reason));
        }
        let player = open.player.as_deref_mut().ok_or_else(|| failed(id, "the video failed to open"))?;
        Ok(player)
    }
}

/// The error of the video source `id` whose video doesn't play, as its
/// player said: `failure`.
fn failed(id: &str, failure: &str) -> Error {
    Error::failed(format!("Video source \"{id}\" doesn't play: {failure}"))
}
