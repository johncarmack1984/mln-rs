//! The video of a style's video sources.
//!
//! The map never decodes video. A source type whose sources play a video
//! describes each with a [`Video`]: its URLs and the [`FrameSlot`] its frames
//! go to. For each source so described, the map opens a [`VideoPlayer`] of
//! the source's [`VideoPlayers`] or the override in [`MapOptions::video_players`].
//! Native players read through the map's storage (`ByteSource`). Players
//! push decoded frames to the slot. Each frame asks the map for an
//! update, and the renderer draws the slot's newest frame where the type
//! supplies it ([`Supply::image`]).
//!
//! A player plays at once, muted, from the start and in a loop; the map
//! steers it ([`Map::video_player`]) and drops it with its source, or when
//! the source's URLs change.
//!
//! [`MapOptions::video_players`]: crate::map::MapOptions::video_players
//! [`Map::video_player`]: crate::map::Map::video_player
//! [`Supply::image`]: crate::source::Supply::image

#[cfg(not(target_arch = "wasm32"))]
mod bytes;
mod player;
mod slot;
pub(crate) mod videos;

use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
pub use bytes::{ByteRead, ByteSource};
use mln_gfx::Size;
pub use mln_gfx::gpu::GpuImage;
#[cfg(unix)]
pub use mln_gfx::video::DmaBufPlane;
pub use mln_gfx::video::{CpuPlane, GpuFrame, ImportedPlanes, PlaneLayout, YuvColor, YuvMatrix, YuvRange};
#[cfg(target_family = "wasm")]
pub use mln_wire::host_bitmap::HostBitmap as WebImage;
pub use player::{NoPlayers, OpenRequest, VideoPlayer, VideoPlayers};
pub use slot::{FrameSink, FrameSlot, Newest};

/// A frame's pixels.
#[derive(Debug)]
#[non_exhaustive]
pub enum VideoPixels {
    /// Premultiplied RGBA8 pixels or a region of a host GPU texture.
    Image(crate::image::ImageFrame),
    /// Premultiplied browser-decoded pixels (`createImageBitmap` with
    /// `premultiplyAlpha: "premultiply"`) uploaded without passing through Wasm memory.
    #[cfg(target_family = "wasm")]
    Bitmap(WebImage),
    /// 8-bit 4:2:0 YUV: a full-size luma plane, and a plane of interleaved
    /// Cb and Cr samples at half the width and height (rounded up).
    Nv12 { y: CpuPlane, uv: CpuPlane, color: YuvColor },
    /// 8-bit 4:2:0 YUV in three planes: luma, then Cb and Cr at half the
    /// width and height (rounded up).
    I420 { y: CpuPlane, u: CpuPlane, v: CpuPlane, color: YuvColor },
    /// A frame in GPU memory whose planes a backend imports through
    /// [`Gpu::import_sampled_planes`](mln_gfx::gpu::Gpu::import_sampled_planes).
    /// Attach decoder buffer leases with [`GpuImage::with_owner`].
    Gpu(GpuImage),
}

/// A decoded frame of a video.
#[derive(Debug)]
pub struct VideoFrame {
    /// The frame's size in pixels.
    pub size: Size,
    pub pixels: VideoPixels,
    /// The frame's time in the video, in seconds from its start, if the
    /// player knows it.
    pub time: Option<f64>,
}

impl VideoPixels {
    /// Shares a native decoder frame with the rendering devices.
    #[must_use]
    pub fn gpu(frame: impl Into<GpuImage>) -> Self {
        Self::Gpu(frame.into())
    }

    /// Takes tightly packed premultiplied RGBA8 bytes, top row first.
    #[must_use]
    pub fn rgba(size: Size, data: Vec<u8>) -> Self {
        let size = mln_style::size::Size::new(size.width, size.height);
        Self::Image(mln_style::bitmap::PremultipliedImage::from_vec(size, data).into())
    }

    pub(crate) fn on_gpu(&self) -> bool {
        match self {
            Self::Image(crate::image::ImageFrame::Texture { .. }) | Self::Gpu(_) => true,
            #[cfg(target_family = "wasm")]
            Self::Bitmap(_) => true,
            _ => false,
        }
    }

    /// Whether this frame holds a texture bound to a specific host GPU device.
    /// Portable decoder buffers (`Gpu`), browser bitmaps, and CPU frames survive
    /// target detach.
    pub(crate) fn is_device_bound(&self) -> bool {
        matches!(self, Self::Image(crate::image::ImageFrame::Texture { .. }))
    }
}

/// What a video source's description is: the video's URLs, which its player
/// tries in order, and the slot its frames go to. A new description, as
/// a change of the URLs loads, plays the video anew in a new slot.
#[derive(Debug)]
pub struct Video {
    players: Arc<dyn VideoPlayers>,
    urls: Arc<[String]>,
    frames: Arc<FrameSlot>,
}

impl Video {
    /// The video at the first of `urls` a player plays, which no frame has
    /// come of yet.
    #[must_use]
    pub fn new(urls: Arc<[String]>, players: Arc<dyn VideoPlayers>) -> Video {
        Video { players, urls, frames: FrameSlot::new() }
    }

    /// The video's URLs, in the order a player tries them.
    #[must_use]
    pub fn urls(&self) -> &Arc<[String]> {
        &self.urls
    }

    /// Where the video's player pushes its frames.
    #[must_use]
    pub fn frames(&self) -> &Arc<FrameSlot> {
        &self.frames
    }
}
