//! Where a player's frames wait for the renderers that draw them.

use std::sync::Arc;

use parking_lot::Mutex;

use super::VideoFrame;
use crate::exec::event_queue::Waker;

/// The newest frame of one video source, and how its player fares.
///
/// A player pushes frames through its [`FrameSink`]; each replaces the one
/// before, which renderers that didn't draw it skip. Renderers read the
/// newest frame, which stays in the slot, so a renderer made later still
/// draws a paused video. The slot's waker runs on the player's thread for
/// each frame and failure, to ask the map for a new frame.
#[derive(Default)]
pub struct FrameSlot {
    state: Mutex<State>,
    waker: Mutex<Option<Waker>>,
}

#[derive(Default)]
struct State {
    frame: Option<Arc<VideoFrame>>,
    /// Counts the frames pushed.
    generation: u64,
    failure: Option<String>,
}

impl std::fmt::Debug for FrameSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.lock();
        f.debug_struct("FrameSlot")
            .field("generation", &state.generation)
            .field("failure", &state.failure)
            .finish_non_exhaustive()
    }
}

/// The newest frame of a slot, and the count of frames before and with it.
#[derive(Clone, Debug)]
pub struct Newest {
    pub frame: Arc<VideoFrame>,
    pub generation: u64,
}

impl FrameSlot {
    #[must_use]
    pub fn new() -> Arc<FrameSlot> {
        Arc::new(FrameSlot::default())
    }

    /// Sets what runs when a frame or a failure arrives.
    pub fn set_waker(&self, waker: Option<Waker>) {
        *self.waker.lock() = waker;
    }

    /// The newest frame, if it isn't the one of `seen`, a generation that
    /// [`newest`](Self::newest) returned before.
    #[must_use]
    pub fn newer_than(&self, seen: u64) -> Option<Newest> {
        let state = self.state.lock();
        let frame = state.frame.as_ref().filter(|_| state.generation != seen)?;
        Some(Newest { frame: Arc::clone(frame), generation: state.generation })
    }

    /// Takes the frame and the player's status under one lock.
    pub(crate) fn current(&self) -> Result<Option<Newest>, String> {
        let state = self.state.lock();
        if let Some(reason) = &state.failure {
            return Err(reason.clone());
        }
        Ok(state.frame.as_ref().map(|frame| Newest { frame: Arc::clone(frame), generation: state.generation }))
    }

    /// The newest frame, if a frame came.
    #[must_use]
    pub fn newest(&self) -> Option<Newest> {
        self.newer_than(0)
    }

    /// Why the video doesn't play, once its player failed.
    #[must_use]
    pub fn failure(&self) -> Option<String> {
        self.state.lock().failure.clone()
    }

    /// Whether a frame or a failure came: a still render waits until then.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        let state = self.state.lock();
        state.frame.is_some() || state.failure.is_some()
    }

    fn push(&self, frame: VideoFrame) {
        let previous = {
            let mut state = self.state.lock();
            state.generation += 1;
            state.frame.replace(Arc::new(frame))
        };
        // Releasing a host texture can call back into the player.
        drop(previous);
        self.wake();
    }

    fn fail(&self, message: &str) {
        {
            let mut state = self.state.lock();
            if state.failure.is_some() {
                return;
            }
            state.failure = Some(message.to_owned());
        }
        tracing::warn!(target: crate::log_target::STYLE, reason = %message, "A video source failed");
        self.wake();
    }

    /// Drops any retained GPU-backed frame outside the slot lock (for example
    /// on target detach or context loss) so host release callbacks fire
    /// promptly. CPU pixel frames stay intact.
    pub fn clear_gpu_frames(&self) {
        let dropped = {
            let mut state = self.state.lock();
            if state.frame.as_ref().is_some_and(|frame| frame.pixels.on_gpu()) { state.frame.take() } else { None }
        };
        drop(dropped);
    }

    fn wake(&self) {
        let waker = self.waker.lock().clone();
        if let Some(waker) = waker {
            waker();
        }
    }
}

/// A player's handle on its source's [`FrameSlot`].
#[derive(Clone, Debug)]
pub struct FrameSink {
    slot: Arc<FrameSlot>,
}

impl FrameSink {
    #[must_use]
    pub fn new(slot: Arc<FrameSlot>) -> FrameSink {
        FrameSink { slot }
    }

    /// Hands the map the frame that the video shows now.
    pub fn push(&self, frame: VideoFrame) {
        self.slot.push(frame);
    }

    /// Tells the map that the video can't play, and why: none of its URLs
    /// plays, or the player broke. Any frame already uploaded stays drawn,
    /// and only the first failure counts.
    pub fn fail(&self, message: impl AsRef<str>) {
        self.slot.fail(message.as_ref());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use mln_gfx::Size;
    use mln_gfx::gpu::{GpuImage, GpuImageSource, TextureRegion};

    use super::*;
    use crate::image::ImageFrame;
    use crate::video::VideoPixels;

    #[derive(Debug)]
    struct DummyGpuImage;

    impl GpuImageSource for DummyGpuImage {}

    fn frame() -> VideoFrame {
        VideoFrame { size: Size::new(1, 1), pixels: VideoPixels::rgba(Size::new(1, 1), vec![0; 4]), time: None }
    }

    #[test]
    fn readers_see_each_new_frame_once_and_frames_wake_the_map() {
        let slot = FrameSlot::new();
        let wakes = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&wakes);
        slot.set_waker(Some(Arc::new(move || {
            counted.fetch_add(1, Ordering::Relaxed);
        })));
        let sink = FrameSink::new(Arc::clone(&slot));
        assert!(slot.newest().is_none());
        assert!(!slot.is_settled());

        sink.push(frame());
        sink.push(frame());
        let newest = slot.newest().unwrap();
        assert_eq!(2, newest.generation);
        assert!(slot.newer_than(newest.generation).is_none());
        assert!(slot.is_settled());
        assert_eq!(2, wakes.load(Ordering::Relaxed));
    }

    #[test]
    fn clear_gpu_frames_drops_gpu_frame_and_keeps_cpu_frame() {
        let slot = FrameSlot::new();
        let sink = FrameSink::new(Arc::clone(&slot));
        let gpu_image = GpuImage::new(DummyGpuImage);
        let weak = gpu_image.downgrade();
        let region = TextureRegion { x: 0, y: 0, size: Size::new(1, 1) };
        sink.push(VideoFrame {
            size: Size::new(1, 1),
            pixels: VideoPixels::Image(ImageFrame::texture(gpu_image, region)),
            time: None,
        });
        assert!(weak.is_live());

        slot.clear_gpu_frames();
        assert!(!weak.is_live());
        assert!(slot.newest().is_none());

        sink.push(frame());
        slot.clear_gpu_frames();
        assert!(slot.newest().is_some());
    }

    #[test]
    fn the_first_failure_counts() {
        let slot = FrameSlot::new();
        let sink = FrameSink::new(Arc::clone(&slot));
        sink.fail("no codec");
        sink.fail("later");
        assert_eq!(Some("no codec".to_owned()), slot.failure());
        assert!(slot.is_settled());
    }
}
