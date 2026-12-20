//! The platform's own frames for the GPU, drawn in place by the backend the
//! session renders with, or refused by one that doesn't import them.

#[cfg(target_os = "android")]
mod android;

use std::sync::{Arc, mpsc};

use mln_engine::video::{FrameSink, OpenRequest, VideoFrame, VideoPlayer, VideoPlayers};
use mln_style::bitmap::PremultipliedImage;
use parking_lot::Mutex;

use super::{Player, QUARTERS, quarter_colors, rgba_frame, video_map};

/// Hands the video its frame for the GPU, once, and keeps its sink. Once the
/// renderer refuses the frame, sends the same quarters in memory, as a
/// player does, so that a still render that waits for a frame it can draw
/// ends.
#[derive(Debug)]
struct OneGpuFrame {
    frame: Mutex<Option<VideoFrame>>,
    sink: Mutex<Option<FrameSink>>,
}

impl VideoPlayers for OneGpuFrame {
    fn open(&self, request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
        let frame = self.frame.lock().take().ok_or("one video only")?;
        let size = frame.size;
        request.frames.push(frame);
        *self.sink.lock() = Some(request.frames.clone());
        let (refused, refusal) = mpsc::sync_channel(1);
        let frames = request.frames;
        frames.on_gpu_frames_refused(move |_| {
            let _ = refused.try_send(());
        });
        std::thread::spawn(move || {
            if refusal.recv().is_ok() {
                frames.push(rgba_frame(size));
            }
        });
        Ok(Box::new(Player(Arc::default())))
    }
}

/// Renders `frame`: the image, and whether the renderer refused the frame
/// (and drew the same quarters from memory).
fn render_gpu(frame: VideoFrame) -> (PremultipliedImage, bool) {
    let players = Arc::new(OneGpuFrame { frame: Mutex::new(Some(frame)), sink: Mutex::new(None) });
    let image = video_map(Arc::<OneGpuFrame>::clone(&players)).render();
    let refused = players.sink.lock().as_ref().expect("the video opened").gpu_frames_refused();
    (image, refused)
}

/// The backend that the session renders with.
fn backend() -> String {
    std::env::var("MLN_RENDER_BACKEND").map_or_else(|_| "default".to_owned(), |backend| backend.to_ascii_lowercase())
}

/// Whether each quarter of `image` is opaque and, in each channel, within
/// `tolerance` of `expected`'s.
fn shows_quarters(image: &PremultipliedImage, expected: [[u8; 3]; 4], tolerance: u8) -> bool {
    quarter_colors(image).iter().zip(expected).all(|(actual, expected)| {
        actual[3] == 255 && actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= tolerance)
    })
}

/// The color that the quarters of a frame of the platform's buffers draw
/// within, where the backend imports them: the external sampler converts
/// YUV as the driver knows the buffer.
const YUV_TOLERANCE: u8 = 40;

/// Asserts that `image` shows [`QUARTERS`], a frame of YUV buffers that the
/// renderer imported, or the frame in memory that replaced one it `refused`.
#[track_caller]
fn assert_yuv_quarters(image: &PremultipliedImage, refused: bool, what: &str) {
    if refused {
        super::assert_quarters(image, &format!("the frame in memory after {what} was refused"));
    } else {
        assert!(shows_quarters(image, QUARTERS, YUV_TOLERANCE), "{what}: {:?}", quarter_colors(image));
    }
}
