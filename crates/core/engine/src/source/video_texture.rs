//! The texture that a video source's frames go into, which raster layers
//! sample as they sample an image source's image.

use std::sync::Arc;

use mln_gfx::gpu::{Gpu, GpuError, TextureFormat};

use crate::draw::context::Context;
use crate::draw::store::Texture;
use crate::draw::texture2d::texture_size;
use crate::image::ImageFrame;
use crate::source::render_source::UploadStatus;
use crate::video::{FrameSlot, VideoFrame, VideoPixels};

/// A rejection belongs to this renderer and frame. Another device or the
/// next frame may succeed.
enum Upload {
    Empty,
    Drawn(u64),
    Rejected(u64, String),
}

/// Uploads a video source's frames into the shared standalone texture owned by
/// [`ImageTile`](super::render_image_source::ImageTile).
pub(crate) struct VideoTexture {
    frames: Arc<FrameSlot>,
    last: Upload,
}

impl VideoTexture {
    pub(crate) fn new(frames: Arc<FrameSlot>) -> VideoTexture {
        VideoTexture { frames, last: Upload::Empty }
    }

    /// Whether this uploader tracks the exact same `FrameSlot`.
    pub(crate) fn is_same_stream(&self, frames: &Arc<FrameSlot>) -> bool {
        Arc::ptr_eq(&self.frames, frames)
    }

    /// Resets GPU state on context loss so the next frame re-uploads cleanly.
    pub(crate) fn reset(&mut self) {
        self.last = Upload::Empty;
    }

    /// Writes the slot's newest frame into `target` through `gpu`, if `target`
    /// doesn't hold it yet.
    pub(crate) fn upload(
        &mut self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
        target: &mut Option<Texture>,
    ) -> UploadStatus {
        let newest = match self.frames.current() {
            Ok(Some(newest)) => newest,
            Ok(None) => return UploadStatus::Pending,
            Err(reason) => return UploadStatus::Failed(reason),
        };
        let generation = newest.generation;
        match &self.last {
            Upload::Drawn(id) if *id == generation => return UploadStatus::Unchanged,
            Upload::Rejected(id, reason) if *id == generation => return UploadStatus::Failed(reason.clone()),
            _ => {}
        }
        let size = newest.frame.size;
        // Publish a replacement texture only once it holds a drawable frame.
        let existing = target.as_ref().filter(|texture| context.texture(texture).is_some_and(|t| t.size() == size));
        let rebound = existing.is_none();
        let texture = existing.cloned().unwrap_or_else(|| {
            context.add_texture_with(|texture| {
                texture.set_format(TextureFormat::Rgba8Unorm);
            })
        });
        match Self::write(gpu, context, &texture, &newest.frame) {
            Ok(()) => {
                self.last = Upload::Drawn(generation);
                *target = Some(texture);
                UploadStatus::Updated { rebound }
            }
            Err(error) => {
                let reason = format!("Drawing a video frame failed: {error}");
                if !matches!(error, GpuError::OutOfMemory(_)) {
                    self.last = Upload::Rejected(generation, reason.clone());
                }
                context.fail(reason);
                UploadStatus::Unchanged
            }
        }
    }

    fn write(gpu: &mut dyn Gpu, context: &mut Context, texture: &Texture, frame: &VideoFrame) -> Result<(), GpuError> {
        let size = frame.size;
        if size.is_empty() || size.width.max(size.height) > context.caps().max_texture_size {
            return Err(GpuError::Invalid("invalid video frame dimensions".to_owned()));
        }
        match &frame.pixels {
            VideoPixels::Image(image) => {
                if texture_size(image.size()) != size || matches!(image, ImageFrame::Pixels(pixels) if !pixels.valid())
                {
                    return Err(GpuError::Invalid("invalid video image".into()));
                }
                context.upload_image_frame(gpu, texture, image)
            }
        }
    }
}
