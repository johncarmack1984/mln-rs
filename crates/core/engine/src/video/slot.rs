//! Where a player's frames wait for the renderers that draw them.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use super::VideoFrame;
use crate::exec::event_queue::Waker;

type RefusalCallback = Box<dyn FnOnce(FrameSink) + Send>;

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
    gpu_frames_refused: AtomicBool,
}

#[derive(Default)]
struct State {
    frame: Option<Arc<VideoFrame>>,
    /// Counts the frames pushed.
    generation: u64,
    failure: Option<String>,
    /// What runs once a renderer refuses the GPU frames.
    on_refused: Vec<RefusalCallback>,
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

    /// Sets what runs when a frame or a failure arrives. Clearing the waker
    /// on teardown also drops any pending refusal callbacks.
    pub fn set_waker(&self, waker: Option<Waker>) {
        if waker.is_none() {
            let dropped = std::mem::take(&mut self.state.lock().on_refused);
            drop(dropped);
        }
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

    /// Whether a frame that renderers draw, or a failure, came: a still
    /// render waits until then. A GPU frame after renderers refused GPU
    /// frames doesn't count: the frame in memory that replaces it does.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        let state = self.state.lock();
        let drawable = state.frame.as_ref().is_some_and(|frame| !(frame.pixels.on_gpu() && self.gpu_frames_refused()));
        drawable || state.failure.is_some()
    }

    fn refuse_inner(self: &Arc<Self>, require_fallback: bool) -> Option<bool> {
        let (dropped, on_refused) = {
            let mut state = self.state.lock();
            if self.gpu_frames_refused.load(Ordering::Acquire) {
                return Some(false);
            }
            if require_fallback && state.on_refused.is_empty() {
                return None;
            }
            self.gpu_frames_refused.store(true, Ordering::Release);
            (state.frame.take_if(|frame| frame.pixels.on_gpu()), std::mem::take(&mut state.on_refused))
        };
        // Release the decoder buffer lease before notifying the player so a
        // player waiting on its buffer pool can switch to CPU output at once.
        drop(dropped);
        for run in on_refused {
            run(FrameSink::new(Arc::clone(self)));
        }
        self.wake();
        Some(true)
    }

    /// Tells the player to send frames in memory from now on: a renderer
    /// couldn't import one of its GPU frames.
    pub fn refuse_gpu_frames(self: &Arc<Self>) {
        let _ = self.refuse_inner(false);
    }

    /// Refuses GPU frames when a fallback callback is registered (or GPU frames
    /// were already refused). Returns `Some(true)` on the first refusal,
    /// `Some(false)` if already refused, or `None` when no fallback exists.
    pub(crate) fn try_refuse_gpu_frames(self: &Arc<Self>) -> Option<bool> {
        self.refuse_inner(true)
    }

    /// Whether a renderer refused the player's GPU frames.
    #[must_use]
    pub fn gpu_frames_refused(&self) -> bool {
        self.gpu_frames_refused.load(Ordering::Acquire)
    }

    fn on_gpu_frames_refused(self: &Arc<Self>, run: RefusalCallback) {
        {
            let mut state = self.state.lock();
            if !self.gpu_frames_refused() {
                state.on_refused.push(run);
                return;
            }
        }
        run(FrameSink::new(Arc::clone(self)));
    }

    fn push(&self, frame: VideoFrame) {
        let previous = {
            let mut state = self.state.lock();
            // Reject in-flight GPU frames once renderers refused GPU frames so
            // they can never overwrite a CPU replacement and unsettle the slot.
            if frame.pixels.on_gpu() && self.gpu_frames_refused() {
                drop(state);
                drop(frame);
                return;
            }
            state.generation += 1;
            state.frame.replace(Arc::new(frame))
        };
        // Releasing a decoder buffer can call back into the player.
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

    /// Drops any retained device-bound host texture outside the slot lock (for
    /// example on target detach or context loss) so host release callbacks fire
    /// promptly. Portable decoder buffers and CPU frames stay intact.
    pub fn clear_gpu_frames(&self) {
        let dropped = self.state.lock().frame.take_if(|frame| frame.pixels.is_device_bound());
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

    /// Whether the player should send frames in memory: a renderer couldn't
    /// import its GPU frames.
    #[must_use]
    pub fn gpu_frames_refused(&self) -> bool {
        self.slot.gpu_frames_refused()
    }

    /// Runs `run` with a [`FrameSink`] once a renderer refuses the player's GPU
    /// frames, on the thread that refuses them, or at once if one did: a player
    /// that decodes no frame for a while, such as a paused one, sends its frame
    /// in memory then without capturing the sink in a reference cycle.
    pub fn on_gpu_frames_refused(&self, run: impl FnOnce(FrameSink) + Send + 'static) {
        self.slot.on_gpu_frames_refused(Box::new(run));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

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
    fn a_refused_gpu_frame_leaves_the_slot_unsettled() {
        let slot = FrameSlot::new();
        let sink = FrameSink::new(Arc::clone(&slot));
        let gpu = VideoFrame { size: Size::new(1, 1), pixels: VideoPixels::gpu(DummyGpuImage), time: None };
        sink.push(gpu);
        assert!(slot.is_settled());
        slot.refuse_gpu_frames();
        assert!(!slot.is_settled());
        sink.push(frame());
        assert!(slot.is_settled());
        // A late in-flight GPU frame after refusal must not overwrite the CPU frame.
        sink.push(VideoFrame { size: Size::new(1, 1), pixels: VideoPixels::gpu(DummyGpuImage), time: None });
        assert!(slot.is_settled());
        assert!(!slot.newest().unwrap().frame.pixels.on_gpu());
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

        let portable = GpuImage::new(DummyGpuImage);
        let portable_weak = portable.downgrade();
        sink.push(VideoFrame { size: Size::new(1, 1), pixels: VideoPixels::gpu(portable), time: None });
        slot.clear_gpu_frames();
        assert!(portable_weak.is_live());
        assert!(slot.newest().is_some());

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
