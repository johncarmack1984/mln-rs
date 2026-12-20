//! Shared playback engine for synchronous platform codec players (Android
//! `MediaCodec` and `OpenHarmony` `AVCodec`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use mln_engine::exec::thread;
use mln_engine::video::{ByteSource, CpuPlane, FrameSink, OpenRequest, VideoFrame, VideoPixels, VideoPlayer, YuvColor};
use mln_gfx::Size;
use mln_style::hash::HashMap;
use parking_lot::{Condvar, Mutex};

const OUTPUT_WAIT: Duration = Duration::from_millis(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Gpu,
    Cpu,
}

/// Native buffer imports bypass the surface transform. Decode rotated
/// tracks to memory so the plane copy can apply their rotation.
pub(super) fn open_decoder<T>(
    prefer_gpu: bool,
    rotation: i32,
    open: impl Fn(Mode) -> Result<T, String>,
) -> Result<T, String> {
    if prefer_gpu && rotation == 0 {
        match open(Mode::Gpu) {
            Ok(decoder) => return Ok(decoder),
            Err(error) => tracing::info!(target: crate::log_target::RENDER, %error, "Video frames go through memory"),
        }
    }
    open(Mode::Cpu)
}

pub(super) struct DecodedOutput<H> {
    pub(super) handle: H,
    pub(super) pts_us: i64,
    pub(super) size: i32,
    pub(super) eos: bool,
}

pub(super) enum Dequeue<H> {
    Buffer(DecodedOutput<H>),
    FormatChanged,
    None,
}

/// Platform-specific container demuxer and video decoder driven by [`Playback`].
pub(super) trait CodecBackend: Sized {
    type Context: Copy;
    type Buffer;

    fn init() -> Result<Self::Context, String>;
    fn open(
        ctx: Self::Context,
        bytes: Arc<ByteSource>,
        is_cancelled: &dyn Fn() -> bool,
        prefer_gpu: bool,
    ) -> Result<Self, String>;
    /// Track start PTS in microseconds if known up front, or `None` to learn it
    /// from the first decoded frame.
    fn start_time_us(&self) -> Option<i64>;
    fn duration_us(&self) -> Option<i64>;
    fn mode(&self) -> Mode;
    fn recreate_decoder(&mut self, mode: Mode) -> Result<(), String>;
    fn seek_demuxer(&mut self, time_us: i64, origin_us: i64) -> Result<(), String>;
    fn flush_decoder(&mut self) -> Result<(), String>;
    /// Queues one sample, returning whether it ended the track, or `None` if no input buffer is free.
    fn queue_input(&mut self) -> Result<Option<bool>, String>;
    fn dequeue_output(&mut self, timeout: Duration) -> Result<Dequeue<Self::Buffer>, String>;
    /// Refreshes output metadata; returns `true` if GPU output must fall back to CPU.
    fn on_format_changed(&mut self) -> bool;
    fn discard_output(&mut self, buffer: Self::Buffer) -> Result<(), String>;
    /// Produces a [`VideoFrame`] for `buffer`, or `Ok(None)` when GPU output
    /// cannot be used directly and playback should switch to CPU mode.
    fn publish_output(&mut self, buffer: Self::Buffer, time_us: i64) -> Result<Option<VideoFrame>, String>;
}

/// Spawns a player thread driving `B` for `request`.
pub(super) fn spawn<B: CodecBackend + 'static>(request: OpenRequest) -> Result<Box<dyn VideoPlayer>, String> {
    let shared = Arc::new(Shared {
        control: Mutex::new(Control { playing: true, seek: None, closed: false }),
        changed: Condvar::new(),
        bytes: Mutex::new(None),
    });
    // Wake a paused player immediately when GPU frames are refused.
    let refused = Arc::downgrade(&shared);
    request.frames.on_gpu_frames_refused(move |_| {
        if let Some(shared) = refused.upgrade() {
            // Pair with the worker's refusal check so the wakeup cannot race its wait.
            let _guard = shared.control.lock();
            shared.changed.notify_one();
        }
    });
    let thread_shared = Arc::clone(&shared);
    let thread = thread::spawn("video", move || run::<B>(request, &thread_shared))
        .map_err(|error| format!("starting the video's thread failed: {error}"))?;
    Ok(Box::new(PlayerHandle { shared, thread: Some(thread) }))
}

struct Control {
    playing: bool,
    seek: Option<Duration>,
    closed: bool,
}

struct Shared {
    control: Mutex<Control>,
    changed: Condvar,
    bytes: Mutex<Option<Arc<ByteSource>>>,
}

impl Shared {
    fn update(&self, f: impl FnOnce(&mut Control)) {
        f(&mut self.control.lock());
        self.changed.notify_one();
    }

    fn closed(&self) -> bool {
        self.control.lock().closed
    }
}

struct PlayerHandle {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl VideoPlayer for PlayerHandle {
    fn play(&mut self) {
        self.shared.update(|control| control.playing = true);
    }

    fn pause(&mut self) {
        self.shared.update(|control| control.playing = false);
    }

    fn seek(&mut self, position: Duration) {
        self.shared.update(|control| control.seek = Some(position));
    }
}

impl Drop for PlayerHandle {
    fn drop(&mut self) {
        self.shared.update(|control| control.closed = true);
        if let Some(bytes) = self.shared.bytes.lock().as_ref() {
            bytes.cancel();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run<B: CodecBackend>(request: OpenRequest, shared: &Shared) {
    let OpenRequest { urls, file_source, frames, .. } = request;
    let Some(file_source) = file_source else {
        frames.fail("the map has no file source to read the video from");
        return;
    };
    let ctx = match B::init() {
        Ok(ctx) => ctx,
        Err(error) => {
            frames.fail(error);
            return;
        }
    };
    let mut errors = Vec::new();
    let mut pending_seek = None;
    for (index, url) in urls.into_iter().enumerate() {
        let attempt = index + 1;
        let bytes = Arc::new(ByteSource::new(Arc::clone(&file_source), url));
        *shared.bytes.lock() = Some(Arc::clone(&bytes));
        if shared.closed() {
            bytes.cancel();
            return;
        }
        let backend = match B::open(ctx, bytes, &|| shared.closed(), !frames.gpu_frames_refused()) {
            Ok(backend) => backend,
            Err(error) => {
                if shared.closed() {
                    return;
                }
                errors.push(format!("video URL {attempt}: {error}"));
                continue;
            }
        };
        let mut playback = Playback::new(backend, frames.clone(), shared);
        match playback.run(pending_seek) {
            Ok(()) => return,
            Err(_) if shared.closed() => return,
            Err(error) if !playback.published_any_frame => {
                pending_seek = playback.seeking_to.filter(|&position| position > 0);
                errors.push(format!("video URL {attempt}: {error}"));
            }
            Err(error) => {
                frames.fail(format!("video URL {attempt}: {error}"));
                return;
            }
        }
    }
    if errors.is_empty() {
        frames.fail("the video source has no URLs");
    } else {
        frames.fail(format!("none of the video's URLs plays: {}", errors.join("; ")));
    }
}

/// Maps video timestamps to deadlines. Seeks and loop boundaries are
/// discontinuities, so only adjacent frames estimate the last frame's length.
#[derive(Default)]
struct Clock {
    anchor: Option<(Instant, i64)>,
    position_us: i64,
    interval_us: Option<i64>,
}

impl Clock {
    fn due(&mut self, time_us: i64, now: Instant) -> Instant {
        let (start, origin_us) = *self.anchor.get_or_insert((now, time_us));
        let elapsed = Duration::from_micros(time_us.saturating_sub(origin_us).max(0) as u64);
        start.checked_add(elapsed).unwrap_or(now)
    }

    fn on_publish(&mut self, time_us: i64, now: Instant, from_seek: bool) {
        if from_seek {
            self.anchor = Some((now, time_us));
        } else if time_us > self.position_us {
            self.interval_us = Some(time_us - self.position_us);
        }
        self.position_us = time_us;
    }

    fn wrap_to_start(&mut self, duration_us: Option<i64>, now: Instant) {
        // A one-frame track has no timestamp delta. If it also lacks
        // duration metadata, hold it for a second instead of busy-looping.
        let end = duration_us
            .filter(|&d| d > self.position_us)
            .unwrap_or_else(|| self.position_us.saturating_add(self.interval_us.unwrap_or(1_000_000)));
        self.anchor = Some((self.due(end, now), 0));
    }
}

struct Playback<'a, B: CodecBackend> {
    backend: B,
    frames: FrameSink,
    shared: &'a Shared,
    samples_queued: bool,
    /// Flushing before the first output or format change can discard CSD.
    saw_output_or_format: bool,
    input_ended: bool,
    pending: Option<DecodedOutput<B::Buffer>>,
    skipped: Option<DecodedOutput<B::Buffer>>,
    clock: Clock,
    playing: bool,
    pts_origin_us: Option<i64>,
    seeking_to: Option<i64>,
    shown_since_start: bool,
    published_any_frame: bool,
}

impl<'a, B: CodecBackend> Playback<'a, B> {
    fn new(backend: B, frames: FrameSink, shared: &'a Shared) -> Self {
        Self {
            pts_origin_us: backend.start_time_us(),
            backend,
            frames,
            shared,
            samples_queued: false,
            saw_output_or_format: false,
            input_ended: false,
            pending: None,
            skipped: None,
            clock: Clock::default(),
            playing: false,
            seeking_to: Some(0),
            shown_since_start: false,
            published_any_frame: false,
        }
    }

    fn normalize_pts(&self, pts: i64) -> i64 {
        pts.saturating_sub(self.pts_origin_us.unwrap_or(0)).max(0)
    }

    fn recreate_decoder(&mut self, mode: Mode) -> Result<(), String> {
        self.backend.recreate_decoder(mode)?;
        self.pending = None;
        self.skipped = None;
        self.samples_queued = false;
        self.saw_output_or_format = false;
        Ok(())
    }

    fn needs_cpu(&self) -> bool {
        self.backend.mode() == Mode::Gpu && self.frames.gpu_frames_refused()
    }

    fn wait(&self, deadline: Option<Instant>) {
        let mut control = self.shared.control.lock();
        if control.closed || control.playing != self.playing || control.seek.is_some() || self.needs_cpu() {
            return;
        }
        if let Some(deadline) = deadline {
            self.shared.changed.wait_until(&mut control, deadline);
        } else {
            self.shared.changed.wait(&mut control);
        }
    }

    fn run(&mut self, mut initial_seek: Option<i64>) -> Result<(), String> {
        loop {
            let (playing, seek) = {
                let mut control = self.shared.control.lock();
                if control.closed {
                    return Ok(());
                }
                (control.playing, control.seek.take())
            };
            let seek = seek.map(micros).or(initial_seek.take());
            if playing && !self.playing {
                self.clock.anchor = Some((Instant::now(), self.clock.position_us));
            }
            self.playing = playing;
            if self.needs_cpu() {
                let target = seek.or(self.seeking_to).unwrap_or(self.clock.position_us);
                self.recreate_decoder(Mode::Cpu)?;
                self.seek(target)?;
            } else if let Some(target) = seek {
                if self.pts_origin_us.is_some() {
                    self.seek(target)?;
                } else {
                    // Decode the first timestamp before translating a relative seek.
                    self.seeking_to = Some(target);
                }
            }
            if !self.playing && self.seeking_to.is_none() {
                self.wait(None);
                continue;
            }
            while !self.input_ended {
                let Some(ended) = self.backend.queue_input()? else { break };
                self.samples_queued = true;
                self.input_ended = ended;
            }
            self.step()?;
        }
    }

    fn seek(&mut self, time_us: i64) -> Result<(), String> {
        self.seeking_to = Some(time_us);
        let (target, origin) = self.pts_origin_us.map_or((0, 0), |origin| (time_us, origin));
        self.backend.seek_demuxer(target, origin)?;
        if self.samples_queued {
            if self.saw_output_or_format {
                self.backend.flush_decoder()?;
                self.samples_queued = false;
            } else {
                // Flushing before the first output or format change can discard CSD.
                let mode = self.backend.mode();
                self.recreate_decoder(mode)?;
            }
        }
        self.pending = None;
        self.skipped = None;
        self.input_ended = false;
        Ok(())
    }

    fn step(&mut self) -> Result<(), String> {
        let output = match self.pending.take() {
            Some(pending) => pending,
            None => match self.backend.dequeue_output(OUTPUT_WAIT)? {
                Dequeue::Buffer(output) => {
                    self.saw_output_or_format = true;
                    output
                }
                Dequeue::FormatChanged => {
                    self.saw_output_or_format = true;
                    if self.backend.on_format_changed() {
                        self.recreate_decoder(Mode::Cpu)?;
                        self.seek(self.seeking_to.unwrap_or(self.clock.position_us))?;
                    }
                    return Ok(());
                }
                Dequeue::None => return Ok(()),
            },
        };
        if output.eos && output.size <= 0 {
            self.backend.discard_output(output.handle)?;
            if let Some(last) = self.skipped.take()
                && !self.publish(last.handle, self.normalize_pts(last.pts_us), true)?
            {
                return Ok(());
            }
            return self.start_over();
        }
        if self.pts_origin_us.is_none() {
            self.pts_origin_us = Some(output.pts_us);
            if let Some(target) = self.seeking_to.filter(|&target| target > 0) {
                self.backend.discard_output(output.handle)?;
                return self.seek(target);
            }
        }
        let time_us = self.normalize_pts(output.pts_us);
        let eos = output.eos;
        let from_seek = if let Some(target) = self.seeking_to {
            if time_us < target && !eos {
                if let Some(earlier) = self.skipped.replace(output) {
                    self.backend.discard_output(earlier.handle)?;
                }
                return Ok(());
            }
            if let Some(earlier) = self.skipped.take() {
                self.backend.discard_output(earlier.handle)?;
            }
            true
        } else {
            let now = Instant::now();
            let due = self.clock.due(time_us, now);
            if now < due {
                self.pending = Some(output);
                self.wait(Some(due));
                return Ok(());
            }
            false
        };
        if self.publish(output.handle, time_us, from_seek)? && eos {
            self.start_over()?;
        }
        Ok(())
    }

    fn publish(&mut self, buffer: B::Buffer, time_us: i64, from_seek: bool) -> Result<bool, String> {
        let Some(frame) = self.backend.publish_output(buffer, time_us)? else {
            self.recreate_decoder(Mode::Cpu)?;
            self.seek(time_us)?;
            return Ok(false);
        };
        self.frames.push(frame);
        if from_seek {
            self.seeking_to = None;
        }
        self.clock.on_publish(time_us, Instant::now(), from_seek);
        self.shown_since_start = true;
        self.published_any_frame = true;
        Ok(true)
    }

    fn start_over(&mut self) -> Result<(), String> {
        if !self.shown_since_start {
            return Err("the video has no frames".to_owned());
        }
        self.shown_since_start = false;
        let seeking = self.seeking_to.is_some();
        self.seek(0)?;
        if !seeking {
            self.seeking_to = None;
            self.clock.wrap_to_start(self.backend.duration_us(), Instant::now());
        }
        Ok(())
    }
}

fn micros(position: Duration) -> i64 {
    i64::try_from(position.as_micros()).unwrap_or(i64::MAX)
}

#[derive(Default)]
struct Signal {
    ready: Mutex<bool>,
    changed: Condvar,
}

fn callback_signals() -> &'static Mutex<HashMap<usize, Arc<Signal>>> {
    static SIGNALS: OnceLock<Mutex<HashMap<usize, Arc<Signal>>>> = OnceLock::new();
    SIGNALS.get_or_init(|| Mutex::new(HashMap::default()))
}

/// Native listeners receive an opaque ID. A callback racing teardown can
/// only reach the signal, never the reader or surface being destroyed.
pub(super) struct CallbackSignal {
    id: usize,
    signal: Arc<Signal>,
}

impl CallbackSignal {
    pub(super) fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
        let signal = Arc::new(Signal::default());
        let id = std::iter::repeat_with(|| NEXT_ID.fetch_add(1, Ordering::Relaxed)).find(|&id| id != 0).unwrap_or(1);
        callback_signals().lock().insert(id, Arc::clone(&signal));
        Self { id, signal }
    }

    pub(super) fn context(&self) -> *mut c_void {
        std::ptr::without_provenance_mut(self.id)
    }

    pub(super) fn clear(&self) {
        *self.signal.ready.lock() = false;
    }

    pub(super) fn wait_until(&self, deadline: Instant) -> bool {
        let mut ready = self.signal.ready.lock();
        *ready || !self.signal.changed.wait_until(&mut ready, deadline).timed_out()
    }

    pub(super) fn notify(context: *mut c_void) {
        let signal = callback_signals().lock().get(&context.addr()).cloned();
        if let Some(signal) = signal {
            *signal.ready.lock() = true;
            signal.changed.notify_one();
        }
    }
}

impl Drop for CallbackSignal {
    fn drop(&mut self) {
        callback_signals().lock().remove(&self.id);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Yuv420Format {
    Nv12,
    Nv21,
    I420,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Yuv420Layout {
    pub(super) format: Yuv420Format,
    pub(super) stride: usize,
    pub(super) slice_height: usize,
    pub(super) left: usize,
    pub(super) top: usize,
    pub(super) size: Size,
    pub(super) color: YuvColor,
    /// Clockwise track rotation in degrees.
    pub(super) rotation: i32,
}

impl Yuv420Layout {
    pub(super) fn display_size(&self) -> Size {
        match self.rotation {
            90 | 270 => Size::new(self.size.height, self.size.width),
            _ => self.size,
        }
    }
}

/// Copy the crop directly into display order. An interleaved UV pair
/// moves as one sample, even when a quarter turn exchanges rows and columns.
fn copy_plane<const N: usize>(
    data: &[u8],
    stride: usize,
    (left, top): (usize, usize),
    (width, height): (usize, usize),
    rotation: i32,
) -> Result<CpuPlane, String> {
    let invalid = || "a decoded frame's crop exceeds its plane".to_owned();
    if width == 0 || height == 0 || left.checked_add(width).is_none_or(|end| end > stride / N) {
        return Err(invalid());
    }
    let start = top.checked_mul(stride).and_then(|n| n.checked_add(left * N)).ok_or_else(invalid)?;
    let len = (height - 1).checked_mul(stride).and_then(|n| n.checked_add(width * N)).ok_or_else(invalid)?;
    let crop = data.get(start..).and_then(|d| d.get(..len)).ok_or_else(invalid)?;
    let mut out = Vec::with_capacity(width * height * N);
    if rotation == 0 {
        for row in crop.chunks(stride) {
            out.extend_from_slice(&row[..width * N]);
        }
    } else {
        let (cols, rows) = if rotation == 180 { (width, height) } else { (height, width) };
        for y in 0..rows {
            for x in 0..cols {
                let (sx, sy) = match rotation {
                    90 => (y, height - 1 - x),
                    180 => (width - 1 - x, height - 1 - y),
                    270 => (width - 1 - y, x),
                    _ => return Err("invalid video rotation".to_owned()),
                };
                let offset = sy * stride + sx * N;
                out.extend_from_slice(&crop[offset..offset + N]);
            }
        }
    }
    let stride = if matches!(rotation, 90 | 270) { height } else { width } * N;
    Ok(CpuPlane { data: out, stride })
}

/// Copies a 4:2:0 YUV frame (NV12, NV21 with chroma-pair swap, or I420).
pub(super) fn copy_yuv_420(data: &[u8], layout: &Yuv420Layout) -> Result<VideoPixels, String> {
    let (width, height) = (layout.size.width as usize, layout.size.height as usize);
    let (chroma_w, chroma_h) = (width.div_ceil(2), height.div_ceil(2));
    let (cx, cy) = (layout.left / 2, layout.top / 2);
    let chroma_offset = layout.stride.checked_mul(layout.slice_height).ok_or("YUV chroma offset overflows")?;
    let (luma, chroma) =
        data.split_at_checked(chroma_offset).ok_or("YUV output buffer is shorter than its luma plane")?;
    let y = copy_plane::<1>(luma, layout.stride, (layout.left, layout.top), (width, height), layout.rotation)?;
    match layout.format {
        Yuv420Format::Nv12 | Yuv420Format::Nv21 => {
            let mut uv = copy_plane::<2>(chroma, layout.stride, (cx, cy), (chroma_w, chroma_h), layout.rotation)?;
            if layout.format == Yuv420Format::Nv21 {
                for pair in uv.data.as_chunks_mut::<2>().0 {
                    pair.swap(0, 1);
                }
            }
            Ok(VideoPixels::Nv12 { y, uv, color: layout.color })
        }
        Yuv420Format::I420 => {
            let (c_stride, c_slice) = (layout.stride.div_ceil(2), layout.slice_height.div_ceil(2));
            let v_offset = c_stride.checked_mul(c_slice).ok_or("YUV V plane offset overflows")?;
            let (u_plane, v_plane) =
                chroma.split_at_checked(v_offset).ok_or("YUV output buffer is shorter than its U plane")?;
            let u = copy_plane::<1>(u_plane, c_stride, (cx, cy), (chroma_w, chroma_h), layout.rotation)?;
            let v = copy_plane::<1>(v_plane, c_stride, (cx, cy), (chroma_w, chroma_h), layout.rotation)?;
            Ok(VideoPixels::I420 { y, u, v, color: layout.color })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeks_reset_the_deadline_without_changing_the_frame_interval() {
        let now = Instant::now();
        let mut clock = Clock::default();
        clock.on_publish(0, now, true);
        assert_eq!(clock.due(40_000, now), now + Duration::from_millis(40));
        clock.on_publish(40_000, now, false);
        clock.on_publish(900_000, now, true);
        clock.wrap_to_start(None, now);
        assert_eq!(clock.due(0, now), now + Duration::from_millis(40));
    }

    #[test]
    fn a_single_frame_lasts_the_tracks_duration_on_every_loop() {
        let now = Instant::now();
        let mut clock = Clock::default();
        clock.on_publish(0, now, true);
        for n in 1..=3 {
            clock.wrap_to_start(Some(750_000), now);
            let deadline = clock.due(0, now);
            assert_eq!(deadline, now + Duration::from_millis(n * 750));
            clock.on_publish(0, deadline, false);
        }
    }

    #[test]
    fn a_frame_without_duration_or_neighbors_has_a_future_deadline() {
        let now = Instant::now();
        let mut clock = Clock::default();
        clock.on_publish(0, now, true);
        clock.wrap_to_start(None, now);
        assert!(clock.due(0, now) > now);
    }

    #[test]
    fn rotation_preserves_interleaved_chroma_pairs_and_skips_padding() {
        let data = [1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0, 9, 10, 11, 12];
        let turn = |angle| copy_plane::<2>(&data, 6, (0, 0), (2, 3), angle).unwrap();
        assert_eq!(turn(0).data, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(turn(90).stride, 6);
        assert_eq!(turn(90).data, [9, 10, 5, 6, 1, 2, 11, 12, 7, 8, 3, 4]);
        assert_eq!(turn(180).data, [11, 12, 9, 10, 7, 8, 5, 6, 3, 4, 1, 2]);
        assert_eq!(turn(270).data, [3, 4, 7, 8, 11, 12, 1, 2, 5, 6, 9, 10]);
    }

    #[test]
    fn a_luma_crop_cannot_read_into_chroma() {
        let layout = Yuv420Layout {
            format: Yuv420Format::Nv12,
            stride: 2,
            slice_height: 2,
            left: 0,
            top: 1,
            size: Size::new(2, 2),
            color: YuvColor::default(),
            rotation: 0,
        };
        assert!(copy_yuv_420(&[10, 11, 12, 13, 128, 129], &layout).is_err());
    }

    #[test]
    fn a_crop_cannot_cross_a_row_or_run_past_the_buffer() {
        assert!(copy_plane::<1>(&[0; 8], 4, (2, 0), (3, 1), 0).is_err());
        assert!(copy_plane::<2>(&[0; 7], 4, (0, 0), (2, 2), 90).is_err());
    }
}
